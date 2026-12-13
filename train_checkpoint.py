"""Train the shipped checkpoint and record the numbers quoted in the README.

    python train_checkpoint.py

1. Trains DQN on CartPole for 1200 episodes. Every 20 episodes the greedy policy
   is scored on 20 validation episodes; the best-scoring weights are kept (DQN performance
   oscillates, so "last weights" are often not the best ones).
2. Evaluates the kept weights on 100 *different* episodes (fresh seeds, so the
   selection step can't inflate the reported number).
3. Trains REINFORCE and Q-learning with default settings for reference curves.
Writes checkpoints/dqn_cartpole.npz and checkpoints/results.json.
"""
import json
import os
import time

# Tiny matrices: single-threaded BLAS is faster. Must be set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from rl.dqn import DQNAgent
from rl.qlearning import QLearningAgent
from rl.reinforce import ReinforceAgent
from rl.rollout import evaluate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")


def first_episode_reaching(history, threshold=195.0):
    """First episode where the 100-episode moving average reaches the threshold (None if never)."""
    return next((h["episode"] for h in history if h["avg"] >= threshold), None)


def run(agent, on_episode=None):
    history, t0 = [], time.time()
    for stats in agent.train():
        history.append(stats)
        if on_episode:
            on_episode(stats)
    return history, time.time() - t0


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}

    # ---- DQN with periodic validation + best-checkpoint selection ----
    dqn = DQNAgent(episodes=1200, seed=0)
    best = {"score": -1.0, "episode": None}
    ckpt = os.path.join(OUT, "dqn_cartpole.npz")

    def validate(stats):
        if stats["episode"] % 20 == 0:
            score, _, _ = evaluate(dqn, n_episodes=20, seed=1000)
            if score > best["score"]:
                best.update(score=score, episode=stats["episode"])
                dqn.save(ckpt)
            print(f"ep {stats['episode']:4d}  avg100 {stats['avg']:6.1f}  val {score:6.1f}", flush=True)

    hist, secs = run(dqn, validate)
    final = DQNAgent.load(ckpt)
    mean, std, _ = evaluate(final, n_episodes=100, seed=12345)
    results["dqn"] = dict(train_seconds=round(secs, 1), episodes=len(hist), env_steps=dqn.total_steps,
                          first_episode_avg100_ge_195=first_episode_reaching(hist),
                          best_avg100=round(max(h["avg"] for h in hist), 1),
                          checkpoint_from_episode=best["episode"], checkpoint_val_score=best["score"],
                          eval_100_mean=round(mean, 1), eval_100_std=round(std, 1),
                          curve=[round(h["reward"], 2) for h in hist])
    print("DQN", {k: v for k, v in results["dqn"].items() if k != "curve"})

    # ---- Reference runs for the Compare page ----
    for name, agent in [("reinforce", ReinforceAgent(seed=0)), ("qlearning", QLearningAgent(seed=0))]:
        hist, secs = run(agent)
        entry = dict(train_seconds=round(secs, 1), episodes=len(hist),
                     best_avg100=round(max(h["avg"] for h in hist), 3),
                     curve=[round(h["reward"], 2) for h in hist])
        if name == "reinforce":
            entry["first_episode_avg100_ge_195"] = first_episode_reaching(hist)
            mean, std, _ = evaluate(agent, n_episodes=100, seed=12345)
            entry.update(eval_100_mean=round(mean, 1), eval_100_std=round(std, 1))
        else:
            entry["greedy_path_length"] = len(agent.greedy_path()) - 1
        results[name] = entry
        print(name, {k: v for k, v in entry.items() if k != "curve"})

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
