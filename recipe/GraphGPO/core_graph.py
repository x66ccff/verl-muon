import numpy as np
import torch
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from verl import DataProto
                                                                            
                                                                                  
                                                                                    
from gigpo.core_gigpo import episode_norm_reward, build_step_group, step_norm_reward
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch
import time

def to_hashable(x):

    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

class StateCanonicalizer:

    def __init__(self, enable: bool = False, threshold: float = 0.95):
        self.enable = enable
        self.threshold = threshold
                                                               
        self._clusters: list = []
                                                   
        self._cache: dict = {}

    def canonicalize(self, state):

        h = to_hashable(state)
        if not self.enable:
            return h

                           
        if h in self._cache:
            return self._cache[h]

        raw_str = state if isinstance(state, str) else str(state)

                                        
        for canonical_h, canonical_str in self._clusters:
            if SequenceMatcher(None, raw_str, canonical_str).ratio() >= self.threshold:
                self._cache[h] = canonical_h
                return canonical_h

                                                                      
        self._clusters.append((h, raw_str))
        self._cache[h] = h
        return h

def nested_defaultdict():
    return defaultdict(list)

class ComplexGraph:
    def __init__(self):
                                                                                
        self.graph = defaultdict(nested_defaultdict)
        self.nodes = set()
        self.uids = set()
        self.traj_to_uid = {}
        self.episode_rewards = None                                   
        self.final_state=None
        self.first_state=None
        self.shortest_path_to_final=None

    def add_edge(self, u, v, **attrs):
        self.graph[to_hashable(u)][to_hashable(v)].append(attrs)
        self.nodes.update([u, v])
        if "uid" in attrs:
            self.uids.add(attrs["uid"])
        if "traj_uid" in attrs and "uid" in attrs:
            self.traj_to_uid[attrs["traj_uid"]] = attrs["uid"]

    def neighbors(self, u):
        return list(self.graph[to_hashable(u)].keys())

    def edges(self, data=False):
        for u, targets in self.graph.items():
            for v, edges in targets.items():
                if data:
                    for attr in edges:
                        yield (u, v, attr)
                else:
                    yield (u, v)

    def has_edge(self, u, v):
        return v in self.graph[to_hashable(u)]

    def get_traj_path(self, traj_uid):
        traj_edges = []
        for u, targets in self.graph.items():
            for v, edges in targets.items():
                for attr in edges:
                    if attr.get("traj_uid") == traj_uid:
                        traj_edges.append((attr.get("data_id", 0), u, attr.get("action"), v))
        if not traj_edges:
            raise ValueError(f"Trajectory {traj_uid} not found in graph.")

        traj_edges.sort(key=lambda x: x[0])
        path = [(u, action, v) for _, u, action, v in traj_edges]
        return path

    def get_edges(self, u, v):
        return self.graph[to_hashable(u)][to_hashable(v)]

    def all_simple_paths(self, source, target, path=None, visited=None):
        source=to_hashable(source)
        target=to_hashable(target)
        if path is None:
            path = [source]
        if visited is None:
            visited = set([source])
        if source == target:
            yield list(path)
            return
        for neighbor in self.neighbors(source):
            if neighbor not in visited:
                yield from self.all_simple_paths(neighbor, target, path + [neighbor], visited | {neighbor})

    def __repr__(self):
        return f"ComplexGraph(num_nodes={len(self.nodes)}, num_edges={sum(len(v) for u in self.graph.values() for v in u.values())})"

    @classmethod
    def from_data(cls, data, enable_similarity=False, similarity_thresh=0.95):
        Gs = {}
        canonicalizers = {}
        for uid in set(data.non_tensor_batch['uid']):
            g = cls()
            canon = StateCanonicalizer(enable=enable_similarity, threshold=similarity_thresh)
            uid_indices = np.where(data.non_tensor_batch['uid'] == uid)[0]

            for i in uid_indices:
                weight = 1.0
                anchor_h = canon.canonicalize(data.non_tensor_batch['anchor_obs'][i])
                next_h   = canon.canonicalize(data.non_tensor_batch['next_obs'][i])
                g.add_edge(
                    anchor_h,
                    next_h,
                    action=data.non_tensor_batch['text_actions'][i],
                    traj_uid=data.non_tensor_batch['traj_uid'][i],
                    uid=data.non_tensor_batch['uid'][i],
                    data_id=i,
                    episode_rewards=data.non_tensor_batch['episode_rewards'][i],
                    weight=weight
                )

                                                                                 
                                                           
            g.final_state = canon.canonicalize('success')

                                                                             
                                                                                   
                                                                                
            traj_first_counts: Counter = Counter()
            for traj_uid in set(data.non_tensor_batch['traj_uid'][uid_indices]):
                traj_mask = uid_indices[
                    data.non_tensor_batch['traj_uid'][uid_indices] == traj_uid
                ]
                if len(traj_mask) == 0:
                    continue
                first_step = traj_mask[np.argmin(traj_mask)]                     
                state = canon.canonicalize(
                    data.non_tensor_batch['anchor_obs'][first_step]
                )
                traj_first_counts[state] += 1
            g.first_state = traj_first_counts.most_common(1)[0][0]

            g.canonicalizer = canon
            Gs[uid] = g
            canonicalizers[uid] = canon
        return Gs

    @staticmethod
    def find_success_states_per_task(data):
        success_states_per_task = defaultdict(list)
        success_idx = data.non_tensor_batch['episode_rewards'] > 0
        for traj_uid in set(data.non_tensor_batch['traj_uid'][success_idx]):
            traj_uid_ids = np.where(data.non_tensor_batch['traj_uid'] == traj_uid)[0]
            uid = data.non_tensor_batch['uid'][traj_uid_ids[0]]
            for anchor_obs in data.non_tensor_batch['anchor_obs'][traj_uid_ids]:
                success_states_per_task[(uid, traj_uid)].append(anchor_obs)
            success_states_per_task[(uid, traj_uid)].append(data.non_tensor_batch['next_obs'][traj_uid_ids[-1]])
        return success_states_per_task

    @staticmethod
    def Calculate_all_shortest_path(Gs:dict):
        for key in Gs.keys():
            Gs[key].calculate_path()

    def is_mandatory(self, s_from, s_mid, s_to):
        has_path = False
        for path in self.all_simple_paths(s_from, s_to):
            has_path = True
            if s_mid not in path:
                return False
        if not has_path:
            raise Exception("no path")
        return True

    @classmethod
    def get_golden_states(cls, golden_candidate, Gs):
        final_golden_states = defaultdict(list)
        for uid, candidates in golden_candidate.items():
            g = Gs[uid]
            remove_state = []
            if len(candidates) <= 2:
                final_golden_states[uid] = candidates
                continue
            for i in range(1, len(candidates) - 1):
                if not g.is_mandatory(candidates[0], candidates[i], candidates[-1]):
                    remove_state.append(i)
            final_golden_states[uid] = [candidates[i] for i in range(len(candidates)) if i not in remove_state]
        return final_golden_states

    def shortest_path(self, source, target):
        source=to_hashable(source)
        target=to_hashable(target)
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("source or target not in graph")

        from collections import deque
        queue = deque([[source]])
        visited = set([source])

        while queue:
            path = queue.popleft()
            node = path[-1]
            if node == target:
                return path

            for neighbor in self.neighbors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None

    def shortest_path_weighted(self, source, target, weight_key="weight"):
        source=to_hashable(source)
        target=to_hashable(target)
        import heapq
        pq = [(0, source, [source])]
        visited = {}

        while pq:
            cost, node, path = heapq.heappop(pq)
            if node == target:
                return path, cost
            if node in visited and visited[node] <= cost:
                continue
            visited[node] = cost
            for neighbor in self.neighbors(node):
                edges = self.graph[node][neighbor]
                w = min(e.get(weight_key, 1) for e in edges)
                heapq.heappush(pq, (cost + w, neighbor, path + [neighbor]))
        return None, 51

    def all_to_target_shortest_paths(self, target, weight_key="weight"):
        if target is not None:
            target=to_hashable(target)

        import heapq

        reverse_graph = defaultdict(list)
        for u in self.graph:
            for v in self.graph[u]:
                for attr in self.graph[u][v]:
                    w = attr.get(weight_key, 1)
                    reverse_graph[v].append((u, w))

                                        
        distances = {n: float("inf") for n in self.nodes}
        paths = {n: [] for n in self.nodes}
        pq = [(0, target, [target])]
        distances[target] = 0

        while pq:
            cost, node, path = heapq.heappop(pq)
            if cost > distances[node]:
                continue

            for neighbor, w in reverse_graph[node]:
                new_cost = cost + w
                if new_cost < distances[neighbor]:
                    distances[neighbor] = new_cost
                    paths[neighbor] = [neighbor] + path
                    heapq.heappush(pq, (new_cost, neighbor, [neighbor] + path))
        
        far_distance=0
        for key,value in distances.items():
            if (value !=float("inf")) and (value>far_distance):
                far_distance=value
        
        for key,value in distances.items():
            if value==float("inf"):
                distances[key]=far_distance+1
        return distances, paths
    
    def calculate_path(self,weight_key="weight"):
        self.shortest_path_to_final=self.all_to_target_shortest_paths(self.final_state,weight_key="weight")

    def print_shortest_path(self, source, target, weighted: bool = False, weight_key: str = "weight"):
        source_hash = to_hashable(source)
        target_hash = to_hashable(target)
        if source_hash not in self.nodes:
            print(f"❌  {source}")
            return
        if target_hash not in self.nodes:
            print(f"❌ {target}")
            return
        
        if weighted:
            path, total_cost = self.shortest_path_weighted(source_hash, target_hash, weight_key)
            if path is None:
                print(f"❌")
                return
            print(f"✅")
        else:
            path = self.shortest_path(source_hash, target_hash)
            if path is None:
                print(f"❌")
                return
            print(f"✅")
        
        self._print_path_details(path, weighted, weight_key)

    def _print_path_details(self, path: list, weighted: bool, weight_key: str):
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            edges = self.get_edges(u, v)
            
            if weighted and edges:
                edge = min(edges, key=lambda x: x.get(weight_key, 1))
            else:
                edge = edges[0] if edges else {}
            
            action = edge.get("action", "")
            weight = edge.get(weight_key, 1.0) if weighted else "-"
            traj_uid = edge.get("traj_uid", "")
            print(f"  {i+1}: {u}")
            print(f"    ↳ : {action} | : {weight} | UID: {traj_uid}")
        print(f"  {len(path)}: {path[-1]}")

    def print_all_uid_shortest_paths(self, weighted: bool = False, weight_key: str = "weight"):

        if not self.first_state:
            print("❌")
            return
        if not self.final_state:
            print("❌")
            return
        
        self.print_shortest_path(
            source=self.first_state,
            target=self.final_state,
            weighted=weighted,
            weight_key=weight_key
        )

def _rank_percentile(vals: np.ndarray) -> np.ndarray:

    if len(vals) == 1:
        return np.array([0.5], dtype=np.float32)
    order = np.argsort(vals)
    ranks = np.empty(len(vals), dtype=np.float32)
    ranks[order] = np.arange(len(vals), dtype=np.float32)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        if j > i:
            avg = ranks[order[i:j + 1]].mean()
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks / (len(ranks) - 1)

def visualize_complex_graph_hierarchical(
    G,
    batch=None,
    color_by='advantage',                                  
    adv_mode='rank',                             
    highlight_traj=None,                                                                
    show_info=True,
    output_path="graph.pdf",
    dpi=150,
    title=None,
):

    from collections import defaultdict

    if G.shortest_path_to_final is None:
        G.calculate_path()
    distances, _ = G.shortest_path_to_final

                         
    all_states = set()
    for u, targets in G.graph.items():
        all_states.add(u)
        for v in targets.keys():
            all_states.add(v)
    if G.final_state is not None:
        all_states.add(G.final_state)

    sorted_states = sorted(all_states, key=lambda s: str(s))
    state_id_map = {state: idx + 1 for idx, state in enumerate(sorted_states)}
    id_state_map  = {idx: state for state, idx in state_id_map.items()}

                                            
    level_nodes = defaultdict(list)
    max_finite_dist = 0
    for state in all_states:
        d = distances.get(state, None)
        if d is None or d == float('inf'):
            level = -1
        else:
            level = int(round(d))
            max_finite_dist = max(max_finite_dist, level)
        level_nodes[level].append(state)

    x_spacing, y_spacing = 4.0, 2.0
    node_positions = {}
    for dist, nodes in level_nodes.items():
        x = (-x_spacing) if dist == -1 else (max_finite_dist - dist) * x_spacing
        n = len(nodes)
        for i, state in enumerate(sorted(nodes, key=lambda s: str(s))):
            node_positions[state] = (x, (i - (n - 1) / 2.0) * y_spacing)

                             
    all_edge_list = []                 
    for u, targets in G.graph.items():
        for v, edges in targets.items():
            for attr in edges:
                all_edge_list.append((u, v, attr))

    adv_cmap = cm.RdYlGn

                                                       
    if color_by == 'trajectory':
        traj_uids = sorted(set(attr.get('traj_uid', 'unknown') for _, _, attr in all_edge_list))
        tab_colors = plt.cm.tab20.colors
        traj_color_map = {uid: tab_colors[i % len(tab_colors)] for i, uid in enumerate(traj_uids)}

        def edge_color(idx, alpha_override=None):
            tuid = all_edge_list[idx][2].get('traj_uid', 'unknown')
            c = traj_color_map[tuid]
            a = alpha_override if alpha_override is not None else 0.75
            return (*c[:3], a)

        use_adv_colorbar = False
        legend_extra = [plt.Line2D([], [], color=traj_color_map[t], lw=2,
                                   label=t[:12] + ('…' if len(t) > 12 else ''))
                        for t in traj_uids[:14]]
        if len(traj_uids) > 14:
            legend_extra.append(mpatches.Patch(color='white', ec='white',
                                               label=f'… +{len(traj_uids)-14} more'))

    else:                           
                                       
        raw_adv = []
        for _, _, attr in all_edge_list:
            if batch is not None:
                data_id = attr.get('data_id')
                raw_adv.append(float(batch.batch['advantages'][data_id][0])
                               if data_id is not None else 0.0)
            else:
                raw_adv.append(0.0)

        if batch is not None:
            raw_adv_arr = np.array(raw_adv, dtype=np.float32)

            if adv_mode == 'value':
                                                                           
                                                          
                                                                  
                                              
                max_abs = np.abs(raw_adv_arr).max()
                if max_abs > 0:
                    edge_pct = (raw_adv_arr / max_abs) * 0.5 + 0.5
                else:
                    edge_pct = np.full(len(all_edge_list), 0.5, dtype=np.float32)
            else:
                                          
                                                                                 
                                                                          
                                                                             
                src_to_indices = defaultdict(list)
                for i, (u, *_) in enumerate(all_edge_list):
                    src_to_indices[u].append(i)

                edge_pct = np.full(len(all_edge_list), 0.5, dtype=np.float32)
                for u, indices in src_to_indices.items():
                    vals = np.array([raw_adv[i] for i in indices], dtype=np.float32)
                    if np.all(vals == vals[0]):
                                                                                  
                                                                           
                        v = vals[0]
                        pct = 1.0 if v > 0 else (0.0 if v < 0 else 0.5)
                        edge_pct[np.array(indices)] = pct
                    else:
                        edge_pct[np.array(indices)] = _rank_percentile(vals)

            if highlight_traj is not None:
                traj_idx_set = {i for i, (_, _, a) in enumerate(all_edge_list)
                                if a.get('traj_uid') == highlight_traj}

                def edge_color(idx):
                    if idx in traj_idx_set:
                        return adv_cmap(float(edge_pct[idx]))
                    return (0.75, 0.75, 0.75, 0.15)                         

            else:
                def edge_color(idx):
                    return adv_cmap(float(edge_pct[idx]))

            use_adv_colorbar = True
        else:
            use_adv_colorbar = False
            def edge_color(_):
                return (0.5, 0.5, 0.5, 0.6)

        legend_extra = []

                  
    fig, ax = plt.subplots(figsize=(max(16, max_finite_dist * 2 + 4), 12), dpi=dpi)
    ax.set_aspect('equal')
    ax.axis('off')

                                                                     
                                                                   
    uv_counts: dict = defaultdict(int)
    uv_slot:   dict = {}                                                   
    for idx, (u, v, attr) in enumerate(all_edge_list):
        if u not in node_positions or v not in node_positions:
            continue
        key = (u, v)
        uv_slot[idx] = uv_counts[key]
        uv_counts[key] += 1

    has_reverse = {key for key in uv_counts if (key[1], key[0]) in uv_counts}

                      
    RAD_STEP = 0.13                                                       
    LOOP_R   = y_spacing * 0.28                                   
    for idx, (u, v, attr) in enumerate(all_edge_list):
        if u not in node_positions or v not in node_positions:
            continue

        color = edge_color(idx)
        is_highlighted = (highlight_traj is None or
                          attr.get('traj_uid') == highlight_traj)
        lw     = 1.2 if is_highlighted else 0.5
        zorder = 3   if is_highlighted else 1
        alpha  = color[3] if len(color) == 4 else 0.75

        key  = (u, v)
        n    = uv_counts[key]
        slot = uv_slot[idx]

        if u == v:
                                                                              
                                                                                  
                                                                                   
            x, y = node_positions[u]
            eps = 0.18                                                                
            loop_rad = -(2.5 + 0.6 * slot)                               
            ax.add_patch(FancyArrowPatch(
                (x - eps, y), (x + eps, y),
                connectionstyle=f"arc3,rad={loop_rad}",
                arrowstyle='-|>',
                color=color, lw=lw, alpha=alpha,
                mutation_scale=8 if is_highlighted else 5,
                shrinkA=0, shrinkB=0, zorder=zorder,
            ))
        else:
                               
            offset = (slot - (n - 1) / 2.0) * RAD_STEP
            base_rad = RAD_STEP if key in has_reverse else 0.0
            rad = base_rad + offset

            ax.add_patch(FancyArrowPatch(
                node_positions[u], node_positions[v],
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle='-|>',
                color=color, lw=lw, alpha=alpha,
                mutation_scale=8 if is_highlighted else 5,
                shrinkA=8, shrinkB=8, zorder=zorder,
            ))

                      
    fontsize = 5 if len(all_states) > 40 else 7
    for state, (x, y) in node_positions.items():
        if G.final_state is not None and state == G.final_state:
            face, edge_c, size, lw = 'limegreen', 'darkgreen', 450, 2.5
        elif G.first_state is not None and state == G.first_state:
            face, edge_c, size, lw = 'tomato', 'darkred', 450, 2.5
        else:
            face, edge_c, size, lw = '#6baed6', '#2171b5', 200, 0.8

        ax.scatter(x, y, s=size, c=[face], edgecolors=edge_c, linewidths=lw, zorder=4)
        if show_info:
            ax.text(x, y, str(state_id_map[state]), fontsize=fontsize,
                    ha='center', va='center', zorder=5, fontweight='bold')

                                 
    labeled_x = set()
    for dist, nodes in sorted(level_nodes.items()):
        x = (-x_spacing) if dist == -1 else (max_finite_dist - dist) * x_spacing
        if x in labeled_x:
            continue
        labeled_x.add(x)
        label = "unreachable" if dist == -1 else f"d={dist}"
        valid_ys = [node_positions[n][1] for n in nodes if n in node_positions]
        if valid_ys:
            ax.text(x, max(valid_ys) + y_spacing, label,
                    fontsize=7, ha='center', va='bottom', color='gray', style='italic')

                       
    xs = [p[0] for p in node_positions.values()]
    ys = [p[1] for p in node_positions.values()]
    ax.set_xlim(min(xs) - x_spacing * 1.5, max(xs) + x_spacing * 1.5)
    ax.set_ylim(min(ys) - y_spacing * 2.5, max(ys) + y_spacing * 2.5)

                  
    node_legend = [
        mpatches.Patch(color='tomato',    label='Start state'),
        mpatches.Patch(color='limegreen', label='Final state'),
        mpatches.Patch(color='#6baed6',   label='Intermediate state'),
    ]
    ax.legend(handles=node_legend + legend_extra,
              title="Legend", bbox_to_anchor=(1.02, 1),
              loc='upper left', fontsize=6, title_fontsize=7)

                    
    if use_adv_colorbar:
        rank_label = ('Advantage value (normalized)\n' if adv_mode == 'value'
                      else 'Advantage rank per source node\n')
        norm01 = mcolors.Normalize(vmin=0, vmax=1)
        sm = cm.ScalarMappable(cmap=adv_cmap, norm=norm01)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.35, pad=0.01, aspect=18)
        cbar.set_label(rank_label + 'red=worst  →  green=best', fontsize=7)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(['worst', 'median', 'best'])

                 
    n_nodes  = len(all_states)
    n_edges  = len(all_edge_list)
    n_trajs  = len(set(a.get('traj_uid') for _, _, a in all_edge_list))
    auto_title = f"nodes={n_nodes}  edges={n_edges}  trajs={n_trajs}"
    ax.set_title(title or auto_title, fontsize=10, pad=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=dpi, format='pdf')
    plt.close(fig)
    print(f"Saved → {output_path}")

    return id_state_map

def compute_graph_step_discounted_returns(batch: DataProto, golden_states_dict: dict, gamma: float):

    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    uids=batch.non_tensor_batch['uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    next_obs_=batch.non_tensor_batch['next_obs']
    old_obs_=batch.non_tensor_batch['anchor_obs']
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
                                         
        traj_indices = np.where(traj_uids == uid)[0]
        uid_uid=uids[traj_indices[0]]
                                                       
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        new_obs=next_obs_[traj_indices]
        old_obs=old_obs_[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"
        
                           
        traj_returns = np.zeros_like(traj_rewards)
        running_return = 0.0

        if uid_uid in golden_states_dict.keys():
            golden_states=golden_states_dict[uid_uid][1:]
            golden_state=golden_states[0]
            golden_states=golden_states[1:]
            
            flag=0

            for t in range(len(traj_rewards)):
                if new_obs[t]==golden_state:
                    if len(golden_states)>0:
                        golden_state=golden_states[0]
                        golden_states=golden_states[1:]
                    traj_rewards[t]=10.0
                    running_return=0.0
                    for rt in reversed(range(flag,t+1)):
                        running_return = traj_rewards[rt] + gamma * running_return
                        traj_returns[rt] = running_return
                    flag=t+1
        else:
            for t in reversed(range(len(traj_rewards))):
                running_return = traj_rewards[t] + gamma * running_return
                traj_returns[t] = running_return
            
                           
        returns_by_traj[uid] = traj_returns
    
                                                         
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]                                        
        all_returns[i] = returns_by_traj[uid][idx_in_traj]
    
    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns

def compute_graph_path_returns(batch: DataProto, Gs: dict, gamma: float, normalize_distance: bool):

    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    uids=batch.non_tensor_batch['uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    next_obs_=batch.non_tensor_batch['next_obs']
    old_obs_=batch.non_tensor_batch['anchor_obs']
    is_action_valid_=batch.non_tensor_batch['is_action_valid']
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
                                         
        traj_indices = np.where(traj_uids == uid)[0]
        uid_uid=uids[traj_indices[0]]
                                                       
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        new_obs=next_obs_[traj_indices]
        old_obs=old_obs_[traj_indices]
        is_action_valid=is_action_valid_[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"

                           
        traj_returns = np.zeros_like(traj_rewards)
        g=Gs[uid_uid]
        distances_dict,distances_path_dict=g.shortest_path_to_final

                                                                                 
        canon = getattr(g, 'canonicalizer', None)

        for t in range(len(traj_rewards)):
            weight=1.0
            if canon is not None:
                new_h = canon.canonicalize(new_obs[t])
                old_h = canon.canonicalize(old_obs[t])
            else:
                new_h = to_hashable(new_obs[t])
                old_h = to_hashable(old_obs[t])
            if normalize_distance:
                traj_returns[t] = 10*gamma**(distances_dict[new_h]-distances_dict[old_h]+weight)
            else:
                traj_returns[t] = 10*gamma**(distances_dict[new_h]+weight-1)

                           
        returns_by_traj[uid] = traj_returns

                                                         
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]                                        
        all_returns[i] = returns_by_traj[uid][idx_in_traj]

    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns

def compute_graphgpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.ndarray,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    step_advantage_w: float = 1.0,
    episode_advantage_w: float = 1.0,
    mode: str = "mean_std_norm",
):

    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

                                                                            
                                                                            
                                                                        
    step_group_uids = build_step_group(anchor_obs, index)
    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)

    if episode_advantage_w != 0.0:
                                                                                
                                                                
        episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)
        scores = step_advantage_w * step_advantages + episode_advantage_w * episode_advantages
    else:
                                                                                 
        scores = step_advantage_w * step_advantages

    return scores, scores