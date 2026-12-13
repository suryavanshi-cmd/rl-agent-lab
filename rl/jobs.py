"""Background training jobs.

Each job runs an agent's `train()` generator in a daemon thread and appends
every per-episode stats dict to `job.history`. The web layer only reads
`history` (append-only list), so no extra locking is needed for streaming.
"""
import itertools
import threading
import time

from .dqn import DQNAgent, DEFAULTS as DQN_DEFAULTS
from .qlearning import QLearningAgent, DEFAULTS as Q_DEFAULTS
from .reinforce import ReinforceAgent, DEFAULTS as RF_DEFAULTS

ALGORITHMS = {
    "dqn": (DQNAgent, DQN_DEFAULTS, "DQN (CartPole)"),
    "reinforce": (ReinforceAgent, RF_DEFAULTS, "REINFORCE + baseline (CartPole)"),
    "qlearning": (QLearningAgent, Q_DEFAULTS, "Tabular Q-learning (GridWorld)"),
}

# Jobs are threads, so they share Python's GIL: running several at once makes each
# one slower. The cap keeps the server responsive.
MAX_CONCURRENT = 4


class Job:
    _ids = itertools.count(1)

    def __init__(self, algo, params):
        cls, defaults, _ = ALGORITHMS[algo]
        # Only accept known hyperparameters, cast to the default's type.
        clean = {}
        for k, v in (params or {}).items():
            if k in defaults:
                clean[k] = type(defaults[k])(v) if not isinstance(defaults[k], bool) else bool(v)
        self.id = str(next(self._ids))
        self.algo = algo
        self.params = {**defaults, **clean}
        self.agent = cls(**self.params)
        self.history = []
        self.status = "running"
        self.error = None
        self.started = time.time()
        self.finished = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            for stats in self.agent.train(self.stop_event):
                self.history.append(stats)
            self.status = "stopped" if self.stop_event.is_set() else "finished"
        except Exception as exc:  # surface errors to the UI instead of dying silently
            self.status, self.error = "error", repr(exc)
        self.finished = time.time()

    def summary(self):
        last = self.history[-1] if self.history else {}
        end = self.finished or time.time()
        return dict(id=self.id, algo=self.algo, status=self.status, error=self.error,
                    params=self.params, episodes_done=len(self.history),
                    last=last, elapsed=round(end - self.started, 1))


class JobManager:
    def __init__(self):
        self.jobs = {}

    def running(self):
        return [j for j in self.jobs.values() if j.status == "running"]

    def start(self, algo, params=None):
        if algo not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {algo!r}")
        if len(self.running()) >= MAX_CONCURRENT:
            raise RuntimeError(f"at most {MAX_CONCURRENT} jobs can run at once")
        job = Job(algo, params)
        self.jobs[job.id] = job
        job.thread.start()
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def latest(self, algo):
        """Most recent job for an algorithm that has produced at least one episode."""
        cands = [j for j in self.jobs.values() if j.algo == algo and j.history]
        return cands[-1] if cands else None
