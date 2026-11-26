"""Register authentic legacy RWARE tasks in Gymnasium. Run setup_paper_env.py first.

The simulator is upstream d1c3e87 (November 2020; a descendant of the v1 tag),
with Gym 0.18.0, not a v2 simulator. Observations come from the unmodified v1
fast path (71 values per agent); casting its integral float64 values to its
space's declared float32 dtype is lossless. All legacy dones, including the
internal 500-step limit, are terminations, not Gymnasium wrapper truncations.

Legacy Warehouse.seed() was a no-op. With seed in [0, 2**32-1], reset(seed=...)
uses the same MT19937 state as np.random.seed(seed) in a direct original run.
Larger seeds are expanded with SeedSequence. Each adapter keeps its own stream
and reset() continues it; nothing reads or replaces the process-wide RNG.
For delivery replacement only, candidates are ordered by shelf ID rather than
object hash order so unpickling does not change which shelf an RNG draw selects.
Selection remains uniform, but historical runs may diverge after a delivery.
Exact replay is for the same runtime, not a promise across NumPy/NetworkX
versions or of identical seeds/results in the original paper stack. Tested
with Python 3.11, NumPy 1.26.4, NetworkX 3.6.1 and Gymnasium 1.4.0.
"""

from contextvars import ContextVar
from copy import copy
from importlib import import_module
from operator import attrgetter
from pathlib import Path
import sys
from threading import Lock

import gymnasium as gym
import numpy as np
from rware.warehouse import RewardType


_VENDOR = Path(__file__).resolve().parents[1] / "paper_env_vendor"


def _import_vendored(name, directory):
    path = _VENDOR / directory
    expected = path / name / "__init__.py"
    if not expected.is_file():
        raise ImportError(f"Missing {expected}; run setup_paper_env.py first")
    existing = sys.modules.get(name)
    if existing is not None and Path(existing.__file__).resolve() != expected.resolve():
        raise ImportError(f"{name} is already imported from outside the pinned snapshot")
    sys.path.insert(0, str(path))
    try:
        return import_module(name)
    finally:
        sys.path.pop(0)


_old_gym = _import_vendored("gym", "gym-0.18.0")
_import_vendored("robotic_warehouse", "robotic-warehouse")
_legacy = import_module("robotic_warehouse.warehouse")
_rng = ContextVar("rware_v1_rng", default=None)
_reset_lock = Lock()  # Upstream also uses shared Agent/Shelf ID counters in reset.


class _LegacyNumpy:
    """Route only simulator RNG calls made inside an adapter's scope."""

    def __getattr__(self, name):
        return getattr(np, name)

    @property
    def random(self):
        return np.random if _rng.get() is None else self

    def choice(self, candidates, *args, **kwargs):
        # Reset already supplies shelves in ID order; step supplies a set-to-list.
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], _legacy.Shelf):
            candidates = sorted(candidates, key=attrgetter("id"))
        return _rng.get().choice(candidates, *args, **kwargs)


_legacy.np = _LegacyNumpy()


class PaperWarehouse(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    reward_type = RewardType.INDIVIDUAL  # Current trainer/eval check enum identity.

    def __init__(self, legacy_id, render_mode=None):
        self._warehouse = _old_gym.make(legacy_id)
        self._random = np.random.RandomState()
        self.render_mode = render_mode
        self.action_space = gym.spaces.Tuple(tuple(
            gym.spaces.Discrete(space.n) for space in self._warehouse.action_space
        ))
        self.observation_space = gym.spaces.Tuple(tuple(
            gym.spaces.Box(space.low, space.high, dtype=space.dtype)
            for space in self._warehouse.observation_space
        ))

    def _call(self, method, *args):
        token = _rng.set(self._random)
        try:
            return method(*args)
        finally:
            _rng.reset(token)

    @staticmethod
    def _observations(obs):
        return tuple(vector.astype(np.float32, copy=False) for vector in obs)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            seed = int(seed)
            self._random.seed(seed if seed < 2**32 else np.random.SeedSequence(seed).generate_state(4))
        with _reset_lock:
            obs = self._call(self._warehouse.reset)
        return self._observations(obs), {}

    def step(self, actions):
        obs, rewards, dones, info = self._call(self._warehouse.step, actions)
        return self._observations(obs), rewards, all(dones), False, info

    @property
    def native(self):
        """Original v1 Warehouse for state inspection (step via the adapter)."""
        return self._warehouse

    @property
    def renderer(self):
        return self._warehouse.renderer

    def render(self):
        if self.render_mode is None:
            return None
        frame = self._warehouse.render(mode=self.render_mode)
        return frame if self.render_mode == "rgb_array" else None

    def close(self):
        self._warehouse.close()
        self._warehouse.renderer = None

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.renderer is not None:
            # Do not pickle a window; rendering restarts lazily on the restored env.
            state["_warehouse"] = copy(self._warehouse)
            state["_warehouse"].renderer = None
        return state


for _size in ("tiny", "small"):
    _id = f"rware-{_size}-4ag-v1"
    gym.register(
        id=_id, entry_point="paper_env:PaperWarehouse", kwargs={"legacy_id": _id},
        disable_env_checker=True,  # RWARE is multi-agent; rewards are not scalars.
    )
