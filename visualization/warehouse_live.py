"""Headless RWARE playback for original actors and cross-map policies.

Changing a layout does not retrain the policy. Original actors observe absolute
coordinates, so matching observation dimensions does not guarantee transfer.
"""

from collections import deque
import json
from pathlib import Path
import pickle

import gymnasium as gym
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from warehouse_eval import load_actors  # Also selects the local RWARE checkout.
from rware.warehouse import Action, Direction, RewardType
from transfer_models import TRAFFIC_POLICY_VERSION, make_checkpoint_model


ROLLING_WINDOW = 100
_DELTAS = {
    Direction.UP: (0, -1), Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0), Direction.RIGHT: (1, 0),
}
_TRANSFER_FIELDS = {"algo", "n_agents", "map_split", "map_index"}
_STATION_FIELDS = {"layout_file", "orders_file", "max_active"}
_CONFIG_FIELDS = {
    "checkpoint", "env_id", "seed", "max_steps", "queue_size", "layout", "initial_requests", "initial_robots",
} | _TRANSFER_FIELDS | _STATION_FIELDS | {"scenario"}
_POLICY_INPUT = {
    "seac": "relative_features_and_pooled_teammates",
    "acppo": "relative_features_and_communicated_prefix",
}


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def _load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Warehouse config must be a JSON object")
    unknown = config.keys() - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"Unknown config fields: {', '.join(sorted(unknown))}")

    if "scenario" in config:
        if config["scenario"] != "parcel_station":
            raise ValueError("scenario must be 'parcel_station' when specified")
        incompatible = config.keys() & {"env_id", "layout", "map_split", "map_index", "queue_size", "initial_requests"}
        if incompatible:
            raise ValueError(f"parcel_station does not support: {', '.join(sorted(incompatible))}")
    elif config.keys() & _STATION_FIELDS:
        raise ValueError("layout_file, orders_file and max_active require scenario='parcel_station'")

    filename = config.get("checkpoint")
    if not isinstance(filename, str) or not filename.strip() or "\0" in filename:
        raise ValueError("checkpoint must be a path to an existing local .pt file")
    checkpoint_path = path.parent / filename
    if str(checkpoint_path).startswith(("\\\\", "//")) or checkpoint_path.suffix.lower() != ".pt":
        raise ValueError("checkpoint must be a path to an existing local .pt file")
    checkpoint_path = checkpoint_path.resolve()
    if str(checkpoint_path).startswith(("\\\\", "//")) or not checkpoint_path.is_file():
        raise ValueError(f"checkpoint must be an existing local .pt file: {checkpoint_path}")
    return config, checkpoint_path


def _read_station_file(config_dir, config, field):
    name = config.get(field)
    if not isinstance(name, str) or not name.strip() or "\0" in name:
        raise ValueError(f"{field} must be a local path relative to the config")
    relative = Path(name)
    if relative.anchor:
        raise ValueError(f"{field} must be a local path relative to the config")
    path = (config_dir / relative).resolve()
    if str(path).startswith(("\\\\", "//")) or not path.is_file():
        raise ValueError(f"{field} must be an existing local file: {path}")
    return path.read_text(encoding="utf-8-sig")


def _layout(rows, allow_walls=False):
    cells = ".xXgG#" if allow_walls else ".xXgG"
    if (not isinstance(rows, list) or not 1 <= len(rows) <= 100
            or not all(isinstance(row, str) for row in rows)
            or not 1 <= len(rows[0]) <= 100
            or any(len(row) != len(rows[0]) or set(row) - set(cells) for row in rows)):
        allowed = "'.', 'x', 'g' or '#'" if allow_walls else "'.', 'x' or 'g'"
        raise ValueError(f"layout must be 1–100 equal-width rows of 1–100 cells: {allowed}")
    result = "\n".join(rows).lower()
    if "g" not in result:
        raise ValueError("layout must contain at least one goal ('g')")
    return result


def _request_coordinates(coordinates, storage_cells):
    if (not isinstance(coordinates, list)
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int for value in pair) for pair in coordinates)):
        raise ValueError("initial_requests must be a list of [x, y] integer shelf coordinates")
    positions = [tuple(pair) for pair in coordinates]
    if len(set(positions)) != len(positions):
        raise ValueError("initial_requests cannot contain duplicate shelves")
    if not set(positions) <= storage_cells:
        raise ValueError("initial_requests must identify shelf cells in this layout (zero-based x, y)")
    return positions


class _TrackedQueue(list):
    """Keep the native list/RNG behavior and observe replacements in delivery order."""

    def __init__(self, shelves):
        super().__init__(shelves)
        self.replacements = []

    def __setitem__(self, index, shelf):
        self.replacements.append((self[index].id, shelf.id))
        super().__setitem__(index, shelf)


class LiveWarehouse:
    """A single CPU inference episode. Constructed at step 0; reset repeats its seed."""

    def __init__(self, config_path):
        config_path = Path(config_path).resolve()
        config, checkpoint_path = _load_config(config_path)
        self._station = config.get("scenario") == "parcel_station"
        self.seed = _integer(config.get("seed", 10000), "seed", 0, 2**32 - 1)
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as err:
            raise ValueError(f"Cannot load checkpoint as tensor weights: {checkpoint_path}") from err
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain RWARE actor or transfer policy metadata")
        self.algo = checkpoint.get('algo')
        if 'algo' in checkpoint and (not isinstance(self.algo, str) or self.algo not in _POLICY_INPUT):
            raise ValueError("Transfer checkpoint algo must be 'seac' or 'acppo'")
        self._traffic_v2 = self.algo is not None and checkpoint.get('policy_version') == TRAFFIC_POLICY_VERSION
        self._modules = checkpoint.get('modules') if self._traffic_v2 else None
        self.author_reference = self.algo is None and checkpoint.get('method') == 'author-released-seac'
        self.checkpoint_steps = (None if self.author_reference and checkpoint.get('steps') is None else
                                 _integer(checkpoint.get('steps'), 'checkpoint steps', 0, 2**53 - 1))
        self.parent_steps = _integer(checkpoint['parent_training_steps'], 'parent steps', 0, 2**53-1) if 'parent_training_steps' in checkpoint else None
        self.transfer = self.algo is not None or 'layout' in config
        if self._station and self.algo is None:
            raise ValueError('parcel_station requires a relative transfer checkpoint')
        if self.algo is not None:
            self._env = self._warehouse = self._make_transfer_env(config, config_path.parent)
        else:
            self._env, self._warehouse = self._make_actor_env(config, checkpoint)
        try:
            warehouse = self._warehouse
            default_limit = warehouse.max_steps
            self.max_steps = _integer(config.get('max_steps', default_limit), 'max_steps', 1, 1_000_000)
            warehouse.max_steps = self.max_steps
            if self._env.unwrapped.reward_type is not RewardType.INDIVIDUAL:
                raise ValueError("Delivery metrics require RWARE individual rewards")
            self.height, self.width = warehouse.grid_size
            self._walls = frozenset(warehouse.walls) if self.algo is not None else frozenset()
            if self.height * self.width - len(self._walls) < warehouse.n_agents:
                raise ValueError("layout must have at least as many usable cells as robots")
            self._storage_cells = [
                (x, y) for y in range(self.height) for x in range(self.width)
                if (x, y) not in self._walls and not warehouse._is_highway(x, y)
            ]
            self._initial = None
            self._spawns = config.get('initial_robots')
            self.scenario_modified = (self.transfer or self._spawns is not None or self.max_steps != default_limit)
            if not self._station:
                self._configure_native_queue(config)
            if self._spawns is not None:
                if not isinstance(self._spawns, list) or len(self._spawns) != warehouse.n_agents:
                    raise ValueError('initial_robots needs one {x,y,dir} entry per robot in ID order')
                positions = set()
                for spawn in self._spawns:
                    if not isinstance(spawn, dict) or set(spawn) != {'x','y','dir'} or spawn['dir'] not in ('UP','DOWN','LEFT','RIGHT'):
                        raise ValueError('initial_robots entries require x, y, dir (UP, DOWN, LEFT or RIGHT)')
                    pos = (_integer(spawn['x'], 'spawn x', 0, self.width-1),
                           _integer(spawn['y'], 'spawn y', 0, self.height-1))
                    if pos in self._walls:
                        raise ValueError('robots cannot start inside a wall')
                    if pos in positions:
                        raise ValueError('robots cannot start on the same cell')
                    positions.add(pos)
            if self.algo is None:
                try:
                    self._actors = load_actors(checkpoint, self._env, torch.device("cpu"))
                except (KeyError, RuntimeError, TypeError, IndexError, AttributeError) as err:
                    raise ValueError(f"Invalid RWARE actor weights: {err}") from err
                for actor in self._actors:
                    layers = [layer for layer in actor if isinstance(layer, torch.nn.Linear)]
                    if (any(a.out_features != b.in_features for a, b in zip(layers, layers[1:]))
                            or any(not torch.isfinite(p).all() for p in actor.parameters())):
                        raise ValueError("Actor layers must be dimensionally compatible and finite")
            self.reset()
            if self.algo is not None:
                self._load_transfer_model(checkpoint)
        except Exception:
            self.close()
            raise

    def _configure_native_queue(self, config):
        if "initial_requests" in config:
            self._initial = _request_coordinates(config["initial_requests"], set(self._storage_cells))
        default_queue = self._warehouse.request_queue_size
        queue_size = config.get("queue_size", default_queue if self._initial is None else len(self._initial))
        # Native delivery replacement requires an unrequested shelf every time.
        if len(self._storage_cells) < 2:
            raise ValueError("layout must have at least two shelves for request replacement")
        self.queue_size = _integer(queue_size, "queue_size", 1, len(self._storage_cells) - 1)
        if self._initial is not None and len(self._initial) != self.queue_size:
            raise ValueError("initial_requests must contain exactly queue_size shelves")
        self._warehouse.request_queue_size = self.queue_size
        self.scenario_modified = self.scenario_modified or self._initial is not None or self.queue_size != default_queue

    def _make_actor_env(self, config, checkpoint):
        if not isinstance(checkpoint.get('env_id'), str):
            raise ValueError("Checkpoint must contain RWARE actor metadata (env_id)")
        if _TRANSFER_FIELDS & config.keys():
            raise ValueError("algo, n_agents, map_split and map_index require a transfer checkpoint")
        self.env_id = checkpoint['env_id']
        if config.get('env_id', self.env_id) != self.env_id:
            raise ValueError("env_id must match the checkpoint; use layout for a transfer test")
        from warehouse_scenarios import register_paper_env_if_needed
        register_paper_env_if_needed(self.env_id)
        spec = gym.registry.get(self.env_id)
        legacy = spec is not None and spec.entry_point == 'paper_env:PaperWarehouse'
        if spec is None or (not legacy and spec.entry_point != 'rware.warehouse:Warehouse'):
            raise ValueError(f"Checkpoint environment is not a registered RWARE scenario: {self.env_id}")
        if legacy and self.transfer:
            raise ValueError('The 2020 simulator uses fixed layouts; use a v2 policy/config for custom maps')
        overrides = {'layout': _layout(config['layout'])} if self.transfer else {}
        env = gym.make(self.env_id, disable_env_checker=True, **overrides)
        return env, env.unwrapped.native if legacy else env.unwrapped

    def _make_transfer_env(self, config, config_dir):
        from transfer_env import make_env, make_layout

        if config.get('algo', self.algo) != self.algo:
            raise ValueError('algo must match the transfer checkpoint')
        if self._station:
            from parcel_station import ParcelStation

            rows = _layout(_read_station_file(config_dir, config, 'layout_file').splitlines(),
                           allow_walls=True).splitlines()
            orders = json.loads(_read_station_file(config_dir, config, 'orders_file'))
            usable = sum(len(row) - row.count('#') for row in rows)
            n_agents = _integer(config.get('n_agents', 5), 'n_agents', 1, usable)
            max_steps = _integer(config.get('max_steps', 500), 'max_steps', 1, 1_000_000)
            self.env_id = f"parcel_station-{Path(config['layout_file']).stem}"
            return ParcelStation(rows, n_agents, orders, max_active=config.get('max_active', 6), max_steps=max_steps)
        if 'env_id' in config:
            raise ValueError('env_id is for original RWARE checkpoints; use layout or map_split/map_index')
        if 'layout' in config:
            if {'map_split', 'map_index'} & config.keys():
                raise ValueError('Specify layout or map_split/map_index, not both')
            rows = _layout(config['layout'], allow_walls=True).splitlines()
            self.env_id = 'transfer-custom'
        else:
            split = config.get('map_split', 'validation')
            if not isinstance(split, str):
                raise ValueError('map_split must be a string')
            index = _integer(config.get('map_index', 0), 'map_index', 0, 2**53 - 1)
            rows = make_layout(split, index)
            self.env_id = f'transfer-{split}-{index}'
        usable = sum(len(row) - row.count('#') for row in rows)
        n_agents = _integer(config.get('n_agents', 4), 'n_agents', 1, usable)
        return make_env(rows, n_agents)

    def _load_transfer_model(self, checkpoint):
        self.obs_dim = _integer(checkpoint.get('obs_dim'), 'checkpoint obs_dim', 1, 2**53 - 1)
        try:
            with torch.random.fork_rng(devices=[]):
                model = make_checkpoint_model(checkpoint)
        except (KeyError, RuntimeError, TypeError) as err:
            raise ValueError(f'Invalid transfer model weights: {err}') from err
        self._transfer_obs()  # Check the encoder's feature width before playback.
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('Transfer model parameters must be finite')
        self._model = model.eval()

    def _transfer_obs(self):
        if self._traffic_v2:
            from transfer_traffic import coord_features

            feat, _ = coord_features(self._warehouse, potentials=False, diagnostics=False)
        else:
            from transfer_features import features

            feat, _ = features(self._warehouse)
        if feat.shape != (self._warehouse.n_agents, self.obs_dim):
            raise ValueError(f'Transfer checkpoint obs_dim {self.obs_dim} does not match features {feat.shape}')
        return torch.from_numpy(feat).unsqueeze(0)

    def reset(self):
        self._observations, _ = self._env.reset(seed=self.seed)
        warehouse = self._warehouse
        if self._initial is not None:
            # Keep native spawns and RNG draws, then replace only the initial requests.
            shelves = {(s.x, s.y): s for s in warehouse.shelfs}
            warehouse.request_queue = [shelves[pos] for pos in self._initial]
        if self._spawns is not None:
            for agent, spawn in zip(warehouse.agents, self._spawns):
                agent.x = agent.prev_x = spawn['x']
                agent.y = agent.prev_y = spawn['y']
                agent.dir = type(agent.dir)[spawn['dir']]
            warehouse._recalc_grid()
        if self._initial is not None or self._spawns is not None:
            self._observations = tuple(warehouse._make_obs(a) for a in warehouse.agents)
        if not self._station:
            warehouse.request_queue = _TrackedQueue(warehouse.request_queue)
            self._issued = {s.id: 0 for s in warehouse.request_queue}
        if self.algo is None:
            self._action_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))
        else:
            self._policy_rng_state = torch.Generator(device='cpu').manual_seed(self.seed).get_state()
        self._step = self._deliveries = self._forward = self._eligible = self._conflicts = 0
        self._latency_total = self._moved = 0
        self._done = False
        self._recent = deque(maxlen=ROLLING_WINDOW)
        return self.state()

    @torch.inference_mode()
    def _sample_actions(self, obs=None):
        if self.algo is not None:
            if obs is None:
                obs = self._transfer_obs()
            # act() samples from categorical probabilities using the CPU default RNG.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self._policy_rng_state)
                actions, _, _ = self._model.act(obs)
                self._policy_rng_state = torch.get_rng_state()
            if (actions.shape != obs.shape[:2] or actions.dtype != torch.long
                    or not ((0 <= actions) & (actions < len(Action))).all()):
                raise ValueError('Transfer model must produce one valid action per robot')
            return actions.squeeze(0).tolist()
        logits = torch.stack([
            actor(torch.as_tensor(gym.spaces.flatten(space, obs), dtype=torch.float32))
            for actor, space, obs in zip(self._actors, self._env.observation_space, self._observations)
        ])
        cumulative = logits.softmax(dim=-1).cpu().numpy().cumsum(axis=-1, dtype=np.float64)
        if not np.isfinite(cumulative[:, -1]).all():
            raise ValueError("Checkpoint policy produced non-finite action probabilities")
        thresholds = self._action_rng.random(len(self._actors)) * cumulative[:, -1]
        return (cumulative <= thresholds[:, None]).sum(axis=-1).tolist()

    def _eligible_forwards(self, actions, obs):
        forward = Action.FORWARD.value
        if obs is not None:
            # Use the exact static candidates already encoded for ACPPO's intent model.
            feasible = (obs[0, :, 90:92] != obs[0, :, 92:94]).any(dim=-1).tolist()
            return [i for i, action in enumerate(actions) if action == forward and feasible[i]]

        agents = self._warehouse.agents
        carriers = {(a.x, a.y) for a in agents if a.carrying_shelf is not None}
        shelves = {(s.x, s.y) for s in self._warehouse.shelfs}
        eligible = []
        for i, (agent, action) in enumerate(zip(agents, actions)):
            if action != forward:
                continue
            dx, dy = _DELTAS[Direction[agent.dir.name]]
            target = x, y = agent.x + dx, agent.y + dy
            if not (0 <= x < self.width and 0 <= y < self.height) or target in self._walls:
                continue  # Static obstacles are not robot conflicts.
            if agent.carrying_shelf is not None and target in shelves and target not in carriers:
                continue  # Loaded robots cannot enter cells with a standing shelf.
            eligible.append(i)
        return eligible

    def step(self):
        if self._done:
            return self.state()
        warehouse = self._warehouse
        obs = self._transfer_obs() if self._traffic_v2 else None
        actions = self._sample_actions(obs) if self._traffic_v2 else self._sample_actions()
        agents = warehouse.agents
        before = [(a.x, a.y) for a in agents]
        possible_forwards = self._eligible_forwards(actions, obs)
        self._forward += actions.count(Action.FORWARD.value)
        self._eligible += len(possible_forwards)

        self._observations, rewards, terminated, truncated, _ = self._env.step(actions)
        self._step += 1
        self._done = bool(terminated or truncated)
        moved = [(a.x, a.y) != pos for a, pos in zip(agents, before)]
        self._moved += sum(moved)
        # Of forwards possible without other robots, use the actual RWARE result
        # to count losses (contention, swaps and blocked chains, but not valid cycles).
        self._conflicts += sum(not moved[i] for i in possible_forwards)
        if self._station:
            status = warehouse.station_status()
            deliveries = status['delivered'] - self._deliveries
        else:
            status = None
            deliveries = int(sum(rewards))
            for delivered, replacement in warehouse.request_queue.replacements:
                self._latency_total += self._step - self._issued.pop(delivered)
                self._issued[replacement] = self._step
            warehouse.request_queue.replacements.clear()
        self._deliveries += deliveries
        self._recent.append(deliveries)
        return self._snapshot(status)

    def state(self):
        """Return a fresh JSON snapshot; both conflict metrics are percentages."""
        return self._snapshot(self._warehouse.station_status() if self._station else None)

    def _snapshot(self, status):
        warehouse = self._warehouse
        requested = set(warehouse.request_queue)
        latency = (status['mean_delivery_latency'] if status is not None else
                   self._latency_total / self._deliveries if self._deliveries else None)
        state = {
            "step": self._step, "done": self._done, "width": self.width, "height": self.height,
            "goals": [[int(x), int(y)] for x, y in warehouse.goals],
            "walls": [[x, y] for x, y in sorted(self._walls)],
            "storage_cells": [[x, y] for x, y in self._storage_cells],
            "shelves": [
                {"x": int(s.x), "y": int(s.y), "requested": s in requested} for s in warehouse.shelfs
            ],
            "robots": [
                {"id": a.id, "x": int(a.x), "y": int(a.y), "dir": a.dir.name,
                 "loaded": a.carrying_shelf is not None} for a in warehouse.agents
            ],
            "deliveries": self._deliveries,
            "rate": 100 * self._deliveries / self._step if self._step else 0.0,
            "rolling_rate": 100 * sum(self._recent) / len(self._recent) if self._recent else 0.0,
            "conflict_rate": 100 * self._conflicts / self._forward if self._forward else 0.0,
            "blocked_per_eligible": 100 * self._conflicts / self._eligible if self._eligible else None,
            "forward_attempts": self._forward, "eligible_forwards": self._eligible, "blocked_forwards": self._conflicts,
            "avg_latency": latency,
            "avg_speed": self._moved / (warehouse.n_agents * self._step) if self._step else 0.0,
            "seed": self.seed, "env_id": self.env_id, "max_steps": self.max_steps,
            "rolling_window": ROLLING_WINDOW,
            "checkpoint_steps": self.checkpoint_steps, "author_reference": self.author_reference, "transfer": self.transfer,
            "scenario_modified": self.scenario_modified,
        }
        if status is not None:
            state.update(scenario='parcel_station', station={**status, 'max_active': warehouse.max_active})
        else:
            state['queue_size'] = self.queue_size
        if self.algo is not None:
            policy_input = 'traffic_v2' if self._traffic_v2 else _POLICY_INPUT[self.algo]
            state.update(algo=self.algo, policy_input=policy_input)
        if self._traffic_v2:
            state.update(policy_version=TRAFFIC_POLICY_VERSION, modules=self._modules)
        if self.parent_steps is not None:
            state['parent_training_steps'] = self.parent_steps
        return state

    def close(self):
        self._env.close()
