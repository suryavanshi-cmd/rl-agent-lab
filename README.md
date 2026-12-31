# RL Agent Lab

Reinforcement learning from scratch in NumPy, with a small web UI to train agents live,
watch them play, and compare algorithms.

- **Environments** written by hand: CartPole (same physics, termination rules and 500-step limit as
  Gym's `CartPole-v1`) and an 8×8 GridWorld maze (walls, goal, optional slippery moves).
- **Algorithms** written by hand: tabular Q-learning, DQN (MLP with hand-written backprop, Adam,
  replay buffer, target network, Huber loss, Double DQN), and REINFORCE with a learned value baseline.
- **No ML frameworks**: only NumPy for the maths, FastAPI/uvicorn for the server, pytest for tests.
  No PyTorch, no Gym, no Stable-Baselines.
- **Web UI** (vanilla JS, all charts and animations drawn on `<canvas>`): live training charts
  streamed over Server-Sent Events, CartPole animation, GridWorld Q-value heatmap, algorithm comparison,
  and an explainer page.
- Ships a **pre-trained DQN checkpoint**, so the Watch page works immediately.

## How to run

```bash
pip install -r requirements.txt        # numpy, fastapi, uvicorn, pytest
python -m uvicorn app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

On Replit, the included `.replit` runs the same command.

```bash
python -m pytest -q                    # 13 unit tests, < 1 s
python train_checkpoint.py             # re-create checkpoints/ (about 4 minutes on one core)
```

## Architecture

```
 Browser (static/index.html + app.js, canvas drawing)
   │  fetch JSON                          ▲  Server-Sent Events: one message per episode
   ▼                                      │
 app.py  (FastAPI) ─────────────────────────────────────────────────────────────
   │  POST /api/train        → JobManager.start()
   │  GET  /api/jobs/{id}/stream  (SSE)  reads job.history as it grows
   │  POST /api/episode      → GreedyPolicy(snapshot of the net) → rollout states
   │  GET  /api/gridworld    → Q-table, greedy policy, greedy path
   │  POST/GET /api/compare  → parallel jobs + reward curves + reference runs
   ▼
 rl/jobs.py   Job = background thread running agent.train() (a generator)
   │          appends one stats dict per episode to job.history; stop via threading.Event
   ▼
 rl/qlearning.py   rl/dqn.py   rl/reinforce.py      (agents, each exposes train() + act())
   │                  │            │
   │                  └─── rl/nn.py  (MLP forward/backward, Adam)
   ▼
 rl/envs.py   CartPole, GridWorld          rl/rollout.py  greedy episodes, evaluation
```

Design choices worth knowing:
- Each agent's `train()` is a **generator** that yields stats after every episode. That one idea gives
  streaming, stopping (check a flag between episodes) and testability without callbacks.
- `job.history` is an append-only list, so the SSE handler can read it while the training thread writes,
  without extra locks.
- `/api/episode` runs on a **copy** of the network (`MLP.clone()`), so watching an agent mid-training
  never touches the forward-pass cache that training's backward pass relies on.
- Environments return separate `terminated` and `truncated` flags. DQN stores only `terminated` as
  "done", so hitting the 500-step time limit still bootstraps from the next state.

## Key concepts (short version; the "How it works" page has more)

| Concept | Where in the code |
|---|---|
| Bellman optimality: `Q*(s,a) = E[r + γ max_a' Q*(s',a')]` | `qlearning.py` update, `dqn.bellman_targets` |
| Q-learning TD update `Q ← Q + α(target − Q)` | `QLearningAgent.train` |
| ε-greedy exploration with linear decay | `linear_schedule`, `act(state, epsilon)` |
| Experience replay (decorrelate samples, reuse data) | `dqn.ReplayBuffer` |
| Target network (stable regression target) | `DQNAgent.q_target`, hard copy every 500 steps |
| Double DQN (reduce over-estimation) | `bellman_targets(..., next_q_online)` |
| Huber loss (bounded gradient) | `dqn.huber` |
| Backprop through Linear + ReLU by hand | `MLP.backward` |
| Adam with bias correction, gradient clipping | `nn.Adam` |
| Policy gradient, `∇ log softmax = π − onehot(a)` | `ReinforceAgent.update` |
| Baseline / advantage `A_t = G_t − V(s_t)` | `ReinforceAgent.update` |
| Discounted returns computed backwards in O(T) | `reinforce.discounted_returns` |

## Streamlit demo (locked)

`demo/streamlit_app.py` runs this project as one Streamlit app, without FastAPI. It opens only with an
access code of 32 or more characters. The code lives in Streamlit's Secrets and never in this repository.

```bash
pip install -r demo/requirements.txt
mkdir -p .streamlit
python -c "import secrets; print(f'ACCESS_CODE = \"{secrets.token_urlsafe(32)}\"')" > .streamlit/secrets.toml   # git ignores this file
streamlit run demo/streamlit_app.py
```

On Streamlit Community Cloud: main file `demo/streamlit_app.py`, Python 3.12, and the same
`ACCESS_CODE = "..."` line under **Advanced settings > Secrets**. Changing the code locks every open page.

## File-by-file guide

| File | What it does |
|---|---|
| `app.py` | FastAPI server: REST endpoints, SSE stream, serves the static UI, loads the checkpoint. |
| `rl/envs.py` | `CartPole` (Gym CartPole-v1 physics, Euler integration) and `GridWorld` (maze, slippery option). |
| `rl/nn.py` | `MLP` (He init, ReLU, forward with cache, manual backward, clone) and `Adam`. |
| `rl/qlearning.py` | Tabular Q-learning agent, `linear_schedule`, greedy path for the Watch page. |
| `rl/dqn.py` | `ReplayBuffer`, `bellman_targets`, `huber`, `DQNAgent` (train loop, save/load). |
| `rl/reinforce.py` | `discounted_returns`, `softmax`, `ReinforceAgent` (policy net + value baseline). |
| `rl/rollout.py` | `GreedyPolicy` (thread-safe snapshot), one recorded episode, 100-episode evaluation. |
| `rl/jobs.py` | Background training jobs (threads), hyperparameter validation, concurrency cap. |
| `train_checkpoint.py` | Reproducible training of the shipped checkpoint and of the reference curves. |
| `tests/test_rl.py` | Physics, termination/truncation, replay buffer, Bellman targets, Huber, returns, gradient check, Q-learning optimality. |
| `static/index.html`, `app.js`, `style.css` | The UI: Train, Watch, Compare, How it works. |
| `checkpoints/dqn_cartpole.npz` | Pre-trained DQN weights (4-128-128-2 MLP). |
| `checkpoints/results.json` | Numbers and reward curves recorded by `train_checkpoint.py`. |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/algorithms` | Algorithms and default hyperparameters |
| POST | `/api/train` | `{"algo": "dqn" \| "reinforce" \| "qlearning", "params": {...}}` starts a job |
| POST | `/api/jobs/{id}/stop` | Stop a job after its current episode |
| GET | `/api/jobs`, `/api/jobs/{id}?since=N` | Job list / job status and history |
| GET | `/api/jobs/{id}/stream` | SSE: `data:` per episode (reward, avg, epsilon, loss), then `event: done` |
| POST | `/api/episode` | `{"source": "checkpoint" \| job_id, "seed": int?}` → states for the animation |
| GET | `/api/gridworld?job_id=&slippery=` | Q-table, greedy policy, greedy path |
| POST | `/api/compare` | `{"algos": [...], "episodes": N}` starts one job per algorithm |
| GET | `/api/compare?ids=1,2` | Reward curves + 100-episode moving averages + reference runs |

## Results (measured)

All numbers come from `python train_checkpoint.py` (seed 0), run on a 4-core Linux container,
single-threaded NumPy, and are stored in `checkpoints/results.json`.
"Solved" uses the classic CartPole threshold: 100-episode moving average of training returns ≥ 195.

| | DQN (CartPole) | REINFORCE + baseline (CartPole) | Q-learning (GridWorld) |
|---|---|---|---|
| Training episodes | 1,200 (165,320 env steps) | 1,000 | 400 |
| Wall time | 227.8 s | 8.1 s | 0.1 s |
| First episode with avg(100) ≥ 195 | 863 | 343 | n/a |
| Best avg(100) training return | 311.0 | 494.7 | 0.863 |
| Greedy evaluation, 100 unseen episodes | **500.0 ± 0.0** (checkpoint) | 500.0 ± 0.0 (final weights) | greedy path 14 steps = BFS shortest path |

How the DQN checkpoint was chosen: every 20 training episodes the greedy policy was scored on
20 validation episodes (seeds 1000–1019); the best weights (from episode 880, validation score 500)
were saved. The reported 500.0 ± 0.0 comes from 100 *different* episodes (seeds 12345–12444), so the
selection step does not inflate it. As an extra check the checkpoint was run on another 1,000 unseen
start states and every one reached the 500-step limit.

Honest caveats:
- DQN training is noisy. The training moving average peaks at 311 and then drops (catastrophic
  forgetting is a known DQN issue on CartPole), which is why the best checkpoint is kept rather than
  the last weights. Other seeds and settings reached the 195 threshold at very different episodes
  (from ~650 to ~1,180 in a small sweep), and in exploratory runs with other settings some
  800-episode runs never reached it.
- On this task REINFORCE + baseline learned in fewer episodes and far less wall time than DQN. CartPole is
  small; that ranking should not be generalised.
- The UI defaults train DQN for 800 episodes (about 2 minutes when it runs alone); expect varying results from run to run.

## Not included

- PPO (clipped objective + GAE) was optional and is not implemented.
- Jobs are threads inside one process; they share the GIL, so concurrent jobs slow each other down,
  and nothing persists across server restarts except the shipped checkpoint.
