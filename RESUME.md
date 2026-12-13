# Resume bullets (personal project)

**RL Agent Lab** — personal project, Python / NumPy / FastAPI

- Implemented reinforcement learning from scratch in NumPy (no ML frameworks): CartPole and GridWorld
  environments, tabular Q-learning, DQN (hand-written MLP backprop, Adam, experience replay, target network,
  Double DQN, Huber loss) and REINFORCE with a learned value baseline; the DQN agent's selected checkpoint
  scored the maximum return of 500 on all 100 held-out evaluation episodes after 1,200 training episodes (~4 min on one CPU core).
- Built a FastAPI app that runs training as background jobs and streams per-episode metrics to a vanilla-JS
  canvas dashboard over Server-Sent Events (live reward charts, CartPole animation, GridWorld Q-value heatmap,
  algorithm comparison), backed by 13 pytest unit tests including a numerical gradient check of the backprop.
