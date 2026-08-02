import os
import warnings

def _optimizer_diag_enabled():
    return os.environ.get("VERL_OPT_DIAG", "1") != "0"

def _optimizer_diag_pr_every():
    try:
        return max(1, int(os.environ.get("VERL_OPT_DIAG_PR_EVERY", "20")))
    except (TypeError, ValueError):
        return 20

def _optimizer_diag_sketch_dim():
    try:
        return max(64, int(os.environ.get("VERL_OPT_DIAG_SKETCH_DIM", "512")))
    except (TypeError, ValueError):
        return 512

def _optimizer_diag_max_params():
    try:
        return max(1, min(6, int(os.environ.get("VERL_OPT_DIAG_MAX_PARAMS", "6"))))
    except (TypeError, ValueError):
        return 6

def _optimizer_diag_ema_beta():
    try:
        beta = float(os.environ.get("VERL_OPT_DIAG_EMA_BETA", "0.9"))
    except (TypeError, ValueError):
        return 0.9
    return min(0.999, max(0.0, beta))

def _applied_update_rms_enabled():
    return os.environ.get("VERL_LOG_APPLIED_UPDATE_RMS", "0") == "1"

def _cosine(left, right):
    import torch

    denominator = left.norm() * right.norm()
    if not torch.isfinite(denominator) or denominator <= 0:
        return None
    value = torch.dot(left, right) / denominator
    if not torch.isfinite(value):
        return None
    return float(value.clamp(-1.0, 1.0).item())

def _row_energy_participation_ratio(matrix):
    import torch

    value = matrix
    if value.ndim != 2:
        value = value.reshape(value.shape[0], -1)
    if value.shape[0] < 2:
        return None
    value = value.float()
    row_energy = value.square().sum(dim=1)
    total = row_energy.sum()
    denominator = value.shape[0] * row_energy.square().sum()
    if not torch.isfinite(denominator) or denominator <= 0:
        return None
    ratio = total.square() / denominator
    if not torch.isfinite(ratio):
        return None
    return float(ratio.clamp(0.0, 1.0).item())

class _LightweightUpdateDiagnostics:

    def __init__(self, named_params):
        candidates = [(name, param) for name, param in named_params if _use_muon_update(name, param)]
        count = min(_optimizer_diag_max_params(), len(candidates))
        if count == 0:
            self._slots = {}
        elif count == 1:
            self._slots = {candidates[0][1]: 0}
        else:
            positions = [round(index * (len(candidates) - 1) / (count - 1)) for index in range(count)]
            self._slots = {candidates[position][1]: slot for slot, position in enumerate(positions)}
        self._width = max(1, _optimizer_diag_sketch_dim() // max(1, len(self._slots)))
        self._indices = {}
        self._previous_update = None
        self._gradient_ema = None
        self._ema_beta = _optimizer_diag_ema_beta()
        self._step = 0
        self._grad_sketches = {}
        self._update_sketches = {}
        self._row_pr_pre = []
        self._row_pr_post = []
        self._compute_pr = False
        self._latest_pr_metrics = {}

    @property
    def param_count(self):
        return len(self._slots)

    def begin_step(self):
        self._step += 1
        self._grad_sketches = {}
        self._update_sketches = {}
        self._row_pr_pre = []
        self._row_pr_post = []
        self._compute_pr = self._step % _optimizer_diag_pr_every() == 0

    def observes(self, param):
        return param in self._slots

    def _sketch(self, param, tensor):
        import torch

        flat = tensor.reshape(-1)
        indices = self._indices.get(param)
        if indices is None or indices.device != flat.device:
            slot = self._slots[param]
            seed = (slot + 1) * 2654435761 + flat.numel()
            base = torch.arange(self._width, device=flat.device, dtype=torch.int64)
            indices = (base * 1103515245 + seed) % flat.numel()
            self._indices[param] = indices
        return flat.index_select(0, indices).float()

    def observe(self, param, grad, pre_update, applied_update):
        if param not in self._slots:
            return
        slot = self._slots[param]
        try:
            self._grad_sketches[slot] = self._sketch(param, grad)
            self._update_sketches[slot] = self._sketch(param, applied_update)
            if self._compute_pr:
                pre_ratio = _row_energy_participation_ratio(pre_update)
                post_ratio = _row_energy_participation_ratio(applied_update)
                if pre_ratio is not None:
                    self._row_pr_pre.append(pre_ratio)
                if post_ratio is not None:
                    self._row_pr_post.append(post_ratio)
        except Exception:
            return

    def finish_step(self):
        import torch

        metrics = {}
        slots = sorted(set(self._grad_sketches) & set(self._update_sketches))
        if not slots:
            return metrics
        grad_sketch = torch.cat([self._grad_sketches[slot] for slot in slots])
        update_sketch = torch.cat([self._update_sketches[slot] for slot in slots])
        if self._previous_update is not None and self._previous_update.shape == grad_sketch.shape:
                                                                                 
                                                                             
                                                                                
                         
            value = _cosine(self._previous_update, grad_sketch)
            if value is not None:
                metrics["actor/diag_update_next_grad_cos"] = value
        if self._gradient_ema is not None and self._gradient_ema.shape == grad_sketch.shape:
            value = _cosine(grad_sketch, self._gradient_ema)
            if value is not None:
                metrics["actor/diag_grad_ema_cos"] = value
            self._gradient_ema.mul_(self._ema_beta).add_(grad_sketch, alpha=1 - self._ema_beta)
        else:
            self._gradient_ema = grad_sketch.clone()
        self._previous_update = update_sketch.clone()
        if self._row_pr_pre:
            self._latest_pr_metrics["actor/diag_row_pr_pre"] = sum(self._row_pr_pre) / len(self._row_pr_pre)
        if self._row_pr_post:
            self._latest_pr_metrics["actor/diag_row_pr_post"] = sum(self._row_pr_post) / len(self._row_pr_post)
        metrics.update(self._latest_pr_metrics)
        return metrics

def has_external_muon_optimizer():
    return False

def uses_local_muon_fallback(optimizer_config):
    return optimizer_config.get("type", "adam") == "muon" and not has_external_muon_optimizer()

def _get_muon_adjust_lr_fn(optimizer_config=None):
    value = None
    if optimizer_config is not None:
        value = optimizer_config.get("muon_adjust_lr_fn", None)
    if value is None:
        value = os.environ.get("MUON_ADJUST_LR_FN", "original")
    value = str(value).strip().lower()
    if value not in {"original", "match_rms_adamw"}:
        raise ValueError(
            "MUON_ADJUST_LR_FN must be one of {'original', 'match_rms_adamw'}, "
            f"got {value!r}."
        )
    return value

def _zeropower_via_newtonschulz5(g, steps=5):
    if g.ndim < 2:
        raise ValueError(f"Muon expects an at-least-2D update, got {g.ndim}D.")

    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT

    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        xx_t = x @ x.mT
        bxxt_cxxt2 = b * xx_t + c * xx_t @ xx_t
        x = a * x + bxxt_cxxt2 @ x

    if transposed:
        x = x.mT
    return x

def _muon_effective_scale(matrix_update, adjust_lr_fn):
    import torch

    rows, cols = matrix_update.size(-2), matrix_update.size(-1)
    if adjust_lr_fn == "original":
        return max(1.0, rows / cols) ** 0.5
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * torch.sqrt(torch.tensor(float(max(rows, cols)), device=matrix_update.device)).item()
    raise ValueError(f"Unsupported Muon adjust_lr_fn={adjust_lr_fn!r}")

def _muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True, adjust_lr_fn="original"):
    momentum.lerp_(grad, 1 - beta)
    pre_update = grad.lerp(momentum, beta) if nesterov else momentum
    original_shape = pre_update.shape
    matrix_update = pre_update
    if matrix_update.ndim == 4:
        matrix_update = matrix_update.view(len(matrix_update), -1)
    applied_update = _zeropower_via_newtonschulz5(matrix_update, steps=ns_steps)
    effective_scale = _muon_effective_scale(applied_update, adjust_lr_fn)
    applied_update *= effective_scale
    return applied_update.reshape(original_shape), pre_update, effective_scale

def _adam_update(grad, exp_avg, exp_avg_sq, step, betas, eps):
    exp_avg.lerp_(grad, 1 - betas[0])
    exp_avg_sq.lerp_(grad.square(), 1 - betas[1])
    exp_avg_corrected = exp_avg / (1 - betas[0] ** step)
    exp_avg_sq_corrected = exp_avg_sq / (1 - betas[1] ** step)
    applied_update = exp_avg_corrected / (exp_avg_sq_corrected.sqrt() + eps)
    return applied_update, exp_avg_corrected

def _normalise_params(params):
    named_params = []
    plain_params = []
    for item in list(params):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            name, param = item
        else:
            name, param = None, item
        named_params.append((name, param))
        plain_params.append(param)
    return named_params, plain_params

def _use_muon_update(name, param):
    if param.ndim < 2:
        return False
    if name is None:
        return True
    lower_name = name.lower()
    excluded = ("embed", "embedding", "lm_head", "norm")
    return not any(token in lower_name for token in excluded)

class _AppliedUpdateRMS:
    def __init__(self):
        self._stats = {
            "hidden": self._new_bucket(),
            "fallback": self._new_bucket(),
            "total": self._new_bucket(),
        }
        self._muon_scales = []

    @staticmethod
    def _new_bucket():
        return {
            "grad_sq": 0.0,
            "decay_sq": 0.0,
            "cross": 0.0,
            "actual_total_sq": 0.0,
            "param_sq": 0.0,
            "count": 0,
        }

    def observe(self, param, update, lr, weight_decay, role):
        import torch

        if role not in {"hidden", "fallback"}:
            raise ValueError(f"Unknown applied-update role {role!r}")
        param_f = param.detach().float()
        update_f = update.detach().float()
        lr_f = float(lr)
        wd_f = float(weight_decay)
        grad_sq = (update_f.square().sum() * (lr_f * lr_f)).item()
        decay_sq = (param_f.square().sum() * (lr_f * wd_f) * (lr_f * wd_f)).item()
        cross = (torch.sum(update_f * param_f) * (lr_f * lr_f * wd_f)).item()
                                                                            
                                                                               
                                      
        after = param.detach() * (1 - lr_f * wd_f)
        after.add_(update, alpha=-lr_f)
        actual_delta = after - param.detach()
        actual_total_sq = actual_delta.float().square().sum().item()
        param_sq = param_f.square().sum().item()
        count = param.numel()
        self._add(role, grad_sq, decay_sq, cross, actual_total_sq, param_sq, count)
        self._add("total", grad_sq, decay_sq, cross, actual_total_sq, param_sq, count)

    def observe_muon_scale(self, scale):
        self._muon_scales.append(float(scale))

    def _add(self, role, grad_sq, decay_sq, cross, actual_total_sq, param_sq, count):
        bucket = self._stats[role]
        bucket["grad_sq"] += float(grad_sq)
        bucket["decay_sq"] += float(decay_sq)
        bucket["cross"] += float(cross)
        bucket["actual_total_sq"] += float(actual_total_sq)
        bucket["param_sq"] += float(param_sq)
        bucket["count"] += int(count)

    @staticmethod
    def _rms(sum_sq, count):
        if count <= 0:
            return 0.0
        return max(float(sum_sq) / count, 0.0) ** 0.5

    def _bucket_metrics(self, role):
        bucket = self._stats[role]
        count = bucket["count"]
        total_sq = bucket["actual_total_sq"]
        total_rms = self._rms(total_sq, count)
        weight_rms = self._rms(bucket["param_sq"], count)
        grad_rms = self._rms(bucket["grad_sq"], count)
        decay_rms = self._rms(bucket["decay_sq"], count)
        ratio = total_rms / weight_rms if weight_rms > 0 else 0.0
        return total_rms, ratio, grad_rms, decay_rms

    def finish(self, muon_adjust_lr_fn=None, muon_base_lr=None):
        hidden_rms, hidden_ratio, hidden_grad_rms, hidden_decay_rms = self._bucket_metrics("hidden")
        fallback_rms, fallback_ratio, fallback_grad_rms, fallback_decay_rms = self._bucket_metrics("fallback")
        total_rms, total_ratio, total_grad_rms, total_decay_rms = self._bucket_metrics("total")
        metrics = {
            "actor/applied_update_rms_hidden": hidden_rms,
            "actor/applied_update_rms_fallback": fallback_rms,
            "actor/applied_update_rms_total": total_rms,
            "actor/update_to_weight_rms_hidden": hidden_ratio,
            "actor/update_to_weight_rms_fallback": fallback_ratio,
            "actor/update_to_weight_rms_total": total_ratio,
            "actor/gradient_update_rms_hidden": hidden_grad_rms,
            "actor/gradient_update_rms_fallback": fallback_grad_rms,
            "actor/gradient_update_rms_total": total_grad_rms,
            "actor/weight_decay_update_rms_hidden": hidden_decay_rms,
            "actor/weight_decay_update_rms_fallback": fallback_decay_rms,
            "actor/weight_decay_update_rms_total": total_decay_rms,
            "actor/fallback_adamw_update_rms": fallback_rms,
        }
        if muon_adjust_lr_fn is not None:
            metrics["actor/muon_adjust_lr_code"] = 1.0 if muon_adjust_lr_fn == "match_rms_adamw" else 0.0
        if muon_base_lr is not None:
            metrics["actor/muon_base_lr"] = float(muon_base_lr)
        if self._muon_scales:
            metrics["actor/muon_effective_scale_mean"] = sum(self._muon_scales) / len(self._muon_scales)
            metrics["actor/muon_effective_scale_min"] = min(self._muon_scales)
            metrics["actor/muon_effective_scale_max"] = max(self._muon_scales)
        return metrics

class MuonWithAdamW:

    def __new__(
        cls,
        named_params,
        lr,
        betas,
        eps,
        weight_decay,
        momentum=0.95,
        ns_steps=5,
        nesterov=True,
        muon_lr=None,
        muon_adjust_lr_fn="original",
    ):
        import torch

        class _MuonWithAdamWImpl(torch.optim.Optimizer):
            def __init__(self, named_params):
                named_params = list(named_params)
                self._param_names = {}
                self._param_roles = {}
                muon_params_count = 0
                adamw_params_count = 0
                muon_params = []
                adamw_params = []
                for name, param in named_params:
                    if not param.requires_grad:
                        continue
                    self._param_names[param] = name
                    if _use_muon_update(name, param):
                        self._param_roles[param] = "hidden"
                        muon_params.append(param)
                        muon_params_count += param.numel()
                    else:
                        self._param_roles[param] = "fallback"
                        adamw_params.append(param)
                        adamw_params_count += param.numel()

                param_groups = []
                if adamw_params:
                    param_groups.append(
                        dict(
                            params=adamw_params,
                            lr=lr,
                            betas=betas,
                            eps=eps,
                            weight_decay=weight_decay,
                            use_muon=False,
                        )
                    )
                if muon_params:
                    param_groups.append(
                        dict(
                            params=sorted(muon_params, key=lambda x: x.size(), reverse=True),
                            lr=lr if muon_lr is None else muon_lr,
                            momentum=momentum,
                            weight_decay=weight_decay,
                            ns_steps=ns_steps,
                            nesterov=nesterov,
                            muon_adjust_lr_fn=muon_adjust_lr_fn,
                            use_muon=True,
                        )
                    )

                super().__init__(param_groups, dict())
                if muon_params_count == 0:
                    raise RuntimeError(
                        "Local MuonWithAdamW fallback found 0 matrix parameters for Muon. "
                        "This usually means FSDP is exposing sharded 1D parameter views. "
                        "Run Muon with unsharded original parameters."
                    )
                warnings.warn(
                    "Using local MuonWithAdamW fallback: "
                    f"{muon_params_count} parameters use Muon and {adamw_params_count} parameters use AdamW. "
                    f"Muon lr={lr if muon_lr is None else muon_lr}, AdamW lr={lr}, "
                    f"MUON_ADJUST_LR_FN={muon_adjust_lr_fn}."
                )
                self._optimizer_diag = (
                    _LightweightUpdateDiagnostics(named_params) if _optimizer_diag_enabled() else None
                )
                self.latest_optimizer_diag = {}

            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()

                if self._optimizer_diag is not None:
                    self._optimizer_diag.begin_step()
                applied_update_rms = _AppliedUpdateRMS() if _applied_update_rms_enabled() else None
                muon_base_lr = None

                for group in self.param_groups:
                    if group["use_muon"]:
                        muon_base_lr = group["lr"]
                        for param in group["params"]:
                            if param.grad is None:
                                param.grad = torch.zeros_like(param)
                            if param.grad.is_sparse:
                                raise RuntimeError("MuonWithAdamW does not support sparse gradients.")
                            state = self.state[param]
                            if "momentum_buffer" not in state:
                                state["momentum_buffer"] = torch.zeros_like(param)
                            update, pre_update, effective_scale = _muon_update(
                                param.grad,
                                state["momentum_buffer"],
                                beta=group["momentum"],
                                ns_steps=group["ns_steps"],
                                nesterov=group["nesterov"],
                                adjust_lr_fn=group["muon_adjust_lr_fn"],
                            )
                            if self._optimizer_diag is not None and self._optimizer_diag.observes(param):
                                self._optimizer_diag.observe(param, param.grad, pre_update, update)
                            if applied_update_rms is not None:
                                applied_update_rms.observe(
                                    param,
                                    update,
                                    lr=group["lr"],
                                    weight_decay=group["weight_decay"],
                                    role=self._param_roles[param],
                                )
                                applied_update_rms.observe_muon_scale(effective_scale)
                            param.mul_(1 - group["lr"] * group["weight_decay"])
                            param.add_(update, alpha=-group["lr"])
                    else:
                        for param in group["params"]:
                            if param.grad is None:
                                param.grad = torch.zeros_like(param)
                            if param.grad.is_sparse:
                                raise RuntimeError("MuonWithAdamW does not support sparse gradients.")
                            state = self.state[param]
                            if len(state) == 0:
                                state["exp_avg"] = torch.zeros_like(param)
                                state["exp_avg_sq"] = torch.zeros_like(param)
                                state["step"] = 0
                            state["step"] += 1
                            update, _ = _adam_update(
                                param.grad,
                                state["exp_avg"],
                                state["exp_avg_sq"],
                                state["step"],
                                group["betas"],
                                group["eps"],
                            )
                            if applied_update_rms is not None:
                                applied_update_rms.observe(
                                    param,
                                    update,
                                    lr=group["lr"],
                                    weight_decay=group["weight_decay"],
                                    role=self._param_roles[param],
                                )
                            param.mul_(1 - group["lr"] * group["weight_decay"])
                            param.add_(update, alpha=-group["lr"])

                self.latest_optimizer_diag = {}
                if applied_update_rms is not None:
                    self.latest_optimizer_diag.update(
                        applied_update_rms.finish(
                            muon_adjust_lr_fn=muon_adjust_lr_fn,
                            muon_base_lr=muon_base_lr,
                        )
                    )
                else:
                    self.latest_optimizer_diag["actor/muon_adjust_lr_code"] = (
                        1.0 if muon_adjust_lr_fn == "match_rms_adamw" else 0.0
                    )
                    if muon_base_lr is not None:
                        self.latest_optimizer_diag["actor/muon_base_lr"] = float(muon_base_lr)
                if self._optimizer_diag is not None:
                    self.latest_optimizer_diag.update(self._optimizer_diag.finish_step())

                return loss

        return _MuonWithAdamWImpl(named_params)

def _instrumented_adamw_requested(optimizer_config, instrument_adamw=None):

    if optimizer_config.get("type", "adam") not in {"adam", "adamw"}:
        return False
    if instrument_adamw is not None:
        return instrument_adamw
    return os.environ.get("VERL_INSTRUMENT_ADAMW", "0") == "1"

class InstrumentedAdamW:

    def __new__(cls, named_params, lr, betas, eps, weight_decay):
        import torch

        class _InstrumentedAdamWImpl(torch.optim.Optimizer):
            def __init__(self, named_params):
                named_params = list(named_params)
                params = []
                self._param_roles = {}
                for name, param in named_params:
                    if not param.requires_grad:
                        continue
                    params.append(param)
                    self._param_roles[param] = "hidden" if _use_muon_update(name, param) else "fallback"
                super().__init__(
                    [dict(params=params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)],
                    dict(),
                )
                self._optimizer_diag = (
                    _LightweightUpdateDiagnostics(named_params) if _optimizer_diag_enabled() else None
                )
                warnings.warn(
                    "Using InstrumentedAdamW (matched lightweight diagnostics): "
                    f"{self._optimizer_diag.param_count if self._optimizer_diag is not None else 0} "
                    "matrix params selected. Math matches torch.optim.AdamW."
                )
                self.latest_optimizer_diag = {}

            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()

                if self._optimizer_diag is not None:
                    self._optimizer_diag.begin_step()
                applied_update_rms = _AppliedUpdateRMS() if _applied_update_rms_enabled() else None

                for group in self.param_groups:
                    for param in group["params"]:
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                        if param.grad.is_sparse:
                            raise RuntimeError("InstrumentedAdamW does not support sparse gradients.")
                        state = self.state[param]
                        if len(state) == 0:
                            state["exp_avg"] = torch.zeros_like(param)
                            state["exp_avg_sq"] = torch.zeros_like(param)
                            state["step"] = 0
                        state["step"] += 1
                        update, pre_update = _adam_update(
                            param.grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            state["step"],
                            group["betas"],
                            group["eps"],
                        )
                        if self._optimizer_diag is not None and self._optimizer_diag.observes(param):
                            self._optimizer_diag.observe(param, param.grad, pre_update, update)
                        if applied_update_rms is not None:
                            applied_update_rms.observe(
                                param,
                                update,
                                lr=group["lr"],
                                weight_decay=group["weight_decay"],
                                role=self._param_roles[param],
                            )
                        param.mul_(1 - group["lr"] * group["weight_decay"])
                        param.add_(update, alpha=-group["lr"])

                self.latest_optimizer_diag = {}
                if applied_update_rms is not None:
                    self.latest_optimizer_diag.update(applied_update_rms.finish())
                if self._optimizer_diag is not None:
                    self.latest_optimizer_diag.update(self._optimizer_diag.finish_step())

                return loss

        return _InstrumentedAdamWImpl(named_params)

def get_optimizer_from_config(param_groups, optimizer_config, instrument_adamw=None):
    optimizer_type = optimizer_config.get("type", "adam")
    lr = optimizer_config.lr
    betas = optimizer_config.get("betas", (0.9, 0.999))
    eps = optimizer_config.get("eps", 1e-8)
    weight_decay = optimizer_config.get("weight_decay", 1e-2)
    force_bfloat16_state = optimizer_config.get("force_bfloat16_state", False)
    named_params, plain_params = _normalise_params(param_groups)

    if optimizer_type in {"adam", "adamw"}:
        import torch

        if _instrumented_adamw_requested(optimizer_config, instrument_adamw=instrument_adamw):
            if force_bfloat16_state:
                warnings.warn("InstrumentedAdamW ignores force_bfloat16_state.")
            return InstrumentedAdamW(named_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if force_bfloat16_state:
            warnings.warn("Using torch.optim.AdamW. force_bfloat16_state is not supported.")
        return torch.optim.AdamW(plain_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    if optimizer_type == "muon":
        warnings.warn("Using local MuonWithAdamW implementation.")
        return MuonWithAdamW(
            named_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            momentum=optimizer_config.get("momentum", 0.95),
            ns_steps=optimizer_config.get("ns_steps", 5),
            nesterov=optimizer_config.get("nesterov", True),
            muon_lr=optimizer_config.get("muon_lr", None),
            muon_adjust_lr_fn=_get_muon_adjust_lr_fn(optimizer_config),
        )

    raise ValueError(f"Unsupported optimizer type {optimizer_type!r}.")
