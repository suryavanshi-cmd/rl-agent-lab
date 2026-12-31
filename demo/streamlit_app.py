"""RL Agent Lab as a Streamlit app. Run from the repository root:

    streamlit run demo/streamlit_app.py
"""
import json
import sys
import threading
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "demo")) if p not in sys.path]

from access_gate import lock_button, require_access  # noqa: E402

st.set_page_config(page_title="RL Agent Lab", page_icon="🎯")
require_access("RL Agent Lab")

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from rl.dqn import DQNAgent  # noqa: E402
from rl.qlearning import QLearningAgent  # noqa: E402
from rl.reinforce import ReinforceAgent  # noqa: E402
from rl.rollout import GreedyPolicy, run_cartpole_episode  # noqa: E402

PLAYER = (ROOT / "demo" / "cartpole.html").read_text(encoding="utf-8")
ARROWS = "↑→↓←"


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, _state):
        return int(self.rng.integers(2))


@st.cache_resource
def shared():
    threadpool_limits(1)        # the networks are tiny; more threads only add waiting
    return GreedyPolicy(DQNAgent.load(str(ROOT / "checkpoints" / "dqn_cartpole.npz")).q), threading.BoundedSemaphore(2)


@st.cache_data
def recorded():
    return json.loads((ROOT / "checkpoints" / "results.json").read_text(encoding="utf-8"))


@st.cache_data(max_entries=200, show_spinner=False)
def play(kind, seed):
    trained, _ = shared()
    # A copy per run: forward() keeps state inside the network.
    policy = GreedyPolicy(trained.net) if kind == "trained" else RandomPolicy(seed)
    total, states, _ = run_cartpole_episode(policy, seed=seed)
    return int(total), [[round(s[0], 3), round(s[2], 4)] for s in states]


def show(states):
    """Send the run once and let the browser draw it: smooth, and no server work."""
    st.iframe(PLAYER.replace("__STATES__", json.dumps(states)), height=270)


def maze(slippery):
    agent = QLearningAgent(slippery=slippery)
    for _ in agent.train():
        pass
    path = set(agent.greedy_path())
    best = agent.Q.argmax(axis=1)
    cells = []
    for r, row in enumerate(agent.env.layout):
        for c, ch in enumerate(row):
            style = "background:#334155" if ch == "#" else "background:#bfdbfe" if (r, c) in path else "background:#f1f5f9"
            text = "" if ch == "#" else ch if ch in "SG" else ARROWS[best[r * agent.env.width + c]]
            cells.append(f'<div style="{style};color:#0f172a;aspect-ratio:1;display:grid;place-items:center;border-radius:4px">{text}</div>')
    return (f'<div style="display:grid;grid-template-columns:repeat({agent.env.width},1fr);gap:4px;max-width:420px">'
            + "".join(cells) + "</div>"), len(path) - 1


_, slots = shared()

st.title("RL Agent Lab")
st.write("Agents that learn by trial and error, written with only NumPy.")
watch_tab, learn_tab, maze_tab = st.tabs(["Balance the pole", "Watch one learn", "Solve a maze"])

with watch_tab:
    st.write("The agent pushes the cart left or right to keep the pole up. The top score is 500.")
    kind = st.radio("Agent", ["trained", "random"], horizontal=True,
                    format_func={"trained": "Trained (DQN)", "random": "Not trained (random)"}.get)
    if st.button("New run", type="primary") or "seed" not in st.session_state:
        st.session_state["seed"] = int(np.random.default_rng().integers(1_000_000))
    score, states = play(kind, st.session_state["seed"])
    st.metric("Score", f"{score} / 500")
    show(states)
    dqn = recorded()["dqn"]
    st.caption(f"Recorded test: average score {dqn['eval_100_mean']:.0f} over 100 new runs.")

with learn_tab:
    st.write("A new agent (REINFORCE) starts with no skill and learns from its own mistakes. It takes a few seconds.")
    rounds = st.slider("Practice runs", 100, 600, 400, 50)
    if st.button("Start learning", type="primary"):
        if not slots.acquire(blocking=False):
            st.warning("The demo is busy. Try again in a few seconds.")
        else:
            try:
                learner = ReinforceAgent(episodes=rounds, seed=int(np.random.default_rng().integers(10_000)))
                bar, chart, scores, averages, shown = st.progress(0.0), st.empty(), [], [], 0.0
                for m in learner.train():
                    scores.append(m["reward"])
                    averages.append(m["avg"])
                    if time.perf_counter() - shown > 0.25 or m["episode"] == rounds:
                        bar.progress(m["episode"] / rounds, f"Run {m['episode']} of {rounds}, average {m['avg']:.0f}")
                        chart.line_chart({"score": scores, "average": averages}, height=260)
                        shown = time.perf_counter()
            finally:
                slots.release()
            total, states, _ = run_cartpole_episode(GreedyPolicy(learner.policy), seed=1)
            st.metric("Score after learning", f"{total:.0f} / 500")
            show([[round(s[0], 3), round(s[2], 4)] for s in states])

with maze_tab:
    st.write("Q-learning finds a way from S to G. Arrows show the best move from each square.")
    slippery = st.toggle("Slippery floor", help="Sometimes the agent slides sideways.")
    if st.button("Learn the maze", type="primary"):
        html, steps = maze(slippery)
        st.html(html)
        st.caption(f"{steps} different squares visited after the start, following the arrows once.")

lock_button()
