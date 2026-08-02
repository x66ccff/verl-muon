# GraphGPO Component

GraphGPO is a graph-augmented reinforcement learning algorithm for agent training. It extends GiGPO by building a state-transition graph from rollout trajectories and using shortest-path distances to assign step-level returns, providing denser and more informative reward signals.

## Key Idea

During each training iteration, GraphGPO:

1. Collects multi-turn trajectories via the agent-environment loop (same as GiGPO).
2. Builds a `ComplexGraph` per task group from the observed state transitions.
3. Runs reverse Dijkstra from the goal state (`next_obs = 'success'`) to compute the shortest-path distance of every observed state to the goal.
4. Assigns step returns as `10 × gamma^d` where `d` is the distance of `next_obs` to the goal — states closer to the goal receive higher returns.
5. Normalizes step-level advantages within same-state groups and optionally combines with episode-level advantages (same normalization as GiGPO).


## Configuration

GraphGPO has its own trainer entry point (`recipe.GraphGPO.main_graphgpo`) and Hydra config (`recipe/GraphGPO/config/graphgpo_trainer.yaml`). Set `algorithm.adv_estimator=graphgpo` to activate it.

### Core algorithm parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `algorithm.adv_estimator` | `graphgpo` | Must be set to `graphgpo`. |
| `algorithm.gamma` | `0.10` | Decay factor for graph-distance returns. Step return = `10 × gamma^d`, so smaller gamma creates steeper reward differences between states at different distances. Typically much smaller than GiGPO's `0.95`. |
| `algorithm.graphgpo.step_advantage_w` | `1.0` | Weight on the graph-derived step-level advantage. |
| `algorithm.graphgpo.episode_advantage_w` | `1.0` | Weight on the episode-level outcome advantage (same normalization as GiGPO). Set to `0.0` to rely solely on the graph step signal. |
| `algorithm.graphgpo.mode` | `mean_std_norm` | Normalization mode for both step and episode advantages. `mean_std_norm`: subtract mean and divide by std. `mean_norm`: subtract mean only. |
| `algorithm.graphgpo.normalize_distance` | `False` | If `False`, step return = `10 × gamma^(d_new)` where `d_new` is the distance of `next_obs` to the goal. If `True`, step return = `10 × gamma^(d_new − d_old + 1)`, which rewards progress (closing distance) rather than proximity. |
| `algorithm.graphgpo.enable_similarity` | `False` | If `True`, merge observations with similarity ≥ `similarity_thresh` into a single graph node, reducing graph fragmentation from minor text differences. |
| `algorithm.graphgpo.similarity_thresh` | `0.95` | String similarity threshold used when `enable_similarity=True`. |

## Paper Launches

Use `scripts/experiments/run_0p5b_alfworld_main.sh` and
`scripts/experiments/run_scale_extensions.sh` for the Paper GraphGPO
experiments. The supported paper-aligned launchers are in
`scripts/experiments/`.

## Visualization

Two visualization scripts are provided in `recipe/GraphGPO/`.

### `compare_advantages.py` — advantage comparison across methods

Loads a saved rollout batch (`.pth`), builds the state-transition graph, and generates PDF plots comparing GRPO / GiGPO / GraphGPO advantages side-by-side.

```bash
# Interactive — pick a task from a menu
python -m recipe.GraphGPO.compare_advantages <path_to_batch.pth>

# Non-interactive — specify task by index or UID
python -m recipe.GraphGPO.compare_advantages <path_to_batch.pth> 0
python -m recipe.GraphGPO.compare_advantages <path_to_batch.pth> <uid>
```

Output is written to `vis_<uid8>/`. Per-task contents:

| File | Description |
|------|-------------|
| `00_trajectories.pdf` | Graph with edges colored by trajectory (each trajectory gets a unique color). |
| `01_grpo_full.pdf` | Graph with edges colored by GRPO advantage (all trajectories). |
| `02_gigpo_full.pdf` | Graph with edges colored by GiGPO advantage (all trajectories). |
| `03_graphgpo_full.pdf` | Graph with edges colored by GraphGPO advantage (all trajectories). |
| `traj00–N_*_{grpo,gigpo,graphgpo}.pdf` | Per-trajectory highlight: only one trajectory's edges are colored (by advantage rank), all others are greyed out. |

Edge color encodes advantage rank per source node: red = worst action from that state, green = best.

### `visualize_task.py` — single task graph viewer

Quick interactive viewer that prints all tasks in a batch and saves a PNG graph for the selected one.

```bash
python -m recipe.GraphGPO.visualize_task <path_to_batch.pth>
```

### Example output

Visualization outputs are generated locally by the commands above and are not
included in this package.
