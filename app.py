"""FastAPI server for RL Agent Lab.

Run:  python -m uvicorn app:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
import os

# Our matrices are tiny; multi-threaded BLAS only adds overhead. Must be set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rl.dqn import DQNAgent
from rl.jobs import ALGORITHMS, JobManager
from rl.qlearning import QLearningAgent
from rl.rollout import GreedyPolicy, run_cartpole_episode

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(ROOT, "checkpoints", "dqn_cartpole.npz")
RESULTS = os.path.join(ROOT, "checkpoints", "results.json")

app = FastAPI(title="RL Agent Lab")
app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "static")), name="static")
jobs = JobManager()
pretrained = DQNAgent.load(CKPT) if os.path.exists(CKPT) else None


class TrainRequest(BaseModel):
    algo: str
    params: dict = {}


class EpisodeRequest(BaseModel):
    source: str = "checkpoint"  # "checkpoint" or a job id
    seed: int | None = None


class CompareRequest(BaseModel):
    algos: list[str] = ["dqn", "reinforce"]
    episodes: int = 300
    seed: int = 0


def moving_average(xs, window=100):
    """Trailing mean over the last `window` values (shorter at the start)."""
    c = np.cumsum(np.insert(np.asarray(xs, dtype=float), 0, 0.0))
    idx = np.arange(1, len(xs) + 1)
    lo = np.maximum(0, idx - window)
    return ((c[idx] - c[lo]) / (idx - lo)).round(2).tolist()


def get_job(job_id):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id}")
    return job


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "static", "index.html"))


@app.get("/api/algorithms")
def algorithms():
    return {k: {"label": label, "defaults": d} for k, (_, d, label) in ALGORITHMS.items()}


@app.post("/api/train")
def train(req: TrainRequest):
    try:
        job = jobs.start(req.algo, req.params)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))
    return job.summary()


@app.post("/api/jobs/{job_id}/stop")
def stop(job_id: str):
    job = get_job(job_id)
    job.stop_event.set()
    return {"id": job.id, "stopping": True}


@app.get("/api/jobs")
def list_jobs():
    return [j.summary() for j in jobs.jobs.values()]


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str, since: int = 0):
    job = get_job(job_id)
    return {**job.summary(), "history": job.history[since:]}


@app.get("/api/jobs/{job_id}/stream")
async def stream(job_id: str, request: Request):
    """Server-Sent Events: one `data:` line per finished episode, then `event: done`."""
    job = get_job(job_id)

    async def events():
        sent = 0
        while True:
            if await request.is_disconnected():
                break
            n = len(job.history)  # snapshot length; the list only grows
            for stats in job.history[sent:n]:
                yield f"data: {json.dumps(stats)}\n\n"
            sent = n
            if job.status != "running" and sent == len(job.history):
                yield f"event: done\ndata: {json.dumps(job.summary())}\n\n"
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.post("/api/episode")
def episode(req: EpisodeRequest):
    """Play one greedy CartPole episode and return every state for the animation."""
    if req.source == "checkpoint":
        if pretrained is None:
            raise HTTPException(404, "no checkpoint; run python train_checkpoint.py")
        policy, label = GreedyPolicy(pretrained.q), "pre-trained DQN checkpoint"
    else:
        job = get_job(req.source)
        if job.algo == "dqn":
            policy = GreedyPolicy(job.agent.q)
        elif job.algo == "reinforce":
            policy = GreedyPolicy(job.agent.policy)
        else:
            raise HTTPException(400, "that job is a GridWorld agent; use /api/gridworld")
        label = f"job {job.id} ({job.algo}, {len(job.history)} episodes trained)"
    seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(1_000_000))
    total, states, actions = run_cartpole_episode(policy, seed=seed)
    return {"source": label, "seed": seed, "reward": total, "states": states, "actions": actions}


@app.get("/api/gridworld")
def gridworld(job_id: str | None = None, slippery: bool = False):
    """Q-table, greedy policy and greedy path of a Q-learning agent.

    Uses the given job, else trains a fresh agent on the spot (takes well under a second).
    """
    if job_id:
        job = get_job(job_id)
        if job.algo != "qlearning":
            raise HTTPException(400, "not a Q-learning job")
        agent, label = job.agent, f"job {job.id}"
    else:
        agent = QLearningAgent(slippery=slippery)
        history = list(agent.train())
        label = f"fresh agent, {len(history)} episodes, slippery={slippery}"
    env = agent.env
    return {"source": label, "layout": env.layout, "width": env.width, "height": env.height,
            "q": agent.Q.round(3).tolist(), "policy": agent.Q.argmax(axis=1).tolist(),
            "path": agent.greedy_path(), "slippery": env.slippery}


@app.post("/api/compare")
def start_compare(req: CompareRequest):
    """Start one job per algorithm with the same episode budget and seed."""
    started = []
    for algo in req.algos:
        try:
            started.append(jobs.start(algo, {"episodes": req.episodes, "seed": req.seed}).id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
    return {"job_ids": started}


@app.get("/api/compare")
def compare(ids: str = ""):
    """Reward curves (raw + 100-episode moving average) for the listed jobs,
    plus the reference curves recorded by train_checkpoint.py."""
    curves = []
    for job_id in [i for i in ids.split(",") if i]:
        job = get_job(job_id)
        rewards = [h["reward"] for h in job.history]
        curves.append({"name": f"{job.algo} (job {job.id})", "algo": job.algo, "status": job.status,
                       "rewards": rewards, "avg": moving_average(rewards)})
    reference = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            for algo, r in json.load(f).items():
                reference.append({"name": f"{algo} (reference run)", "algo": algo,
                                  "rewards": r["curve"], "avg": moving_average(r["curve"]),
                                  "stats": {k: v for k, v in r.items() if k != "curve"}})
    return {"curves": curves, "reference": reference}
