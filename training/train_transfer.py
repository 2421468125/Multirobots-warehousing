"""Train a transferable SEAC or AC-PPO policy in procedurally laid out warehouses."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import cycle
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rware.warehouse import Action

from traffic_diagnostics import REPEAT_WINDOW, motion_events
from transfer_env import make_env, make_layout
from transfer_features import OBS_DIM, features, shaped_reward
from transfer_models import TRAFFIC_POLICY_VERSION, make_model
from transfer_traffic import (
    CLEARANCE_ROWS, FLOW_WEIGHT, OBS_DIM as TRAFFIC_OBS_DIM, PICK_WEIGHT, RAY_ORDER,
    WARM_START_CANDIDATES, WARM_START_STEPS, choose_start, coord_features, team_shaped_reward,
)


GAMMA = 0.99
MAX_EPISODE_STEPS = 500
LEARNING_RATE = 3e-4
TRAIN_INDICES = tuple(range(32))


def layout_schedule(mode, seed):
    """Sample without replacement within each pass over the training split."""
    if mode == "fixed":
        yield from cycle(TRAIN_INDICES[:1])
    rng = np.random.default_rng(seed)
    while True:
        yield from (int(index) for index in rng.permutation(TRAIN_INDICES))


def potential_components(info, team_shaping):
    if team_shaping:
        return {"loaded": float(info["phi1"]) - float(info["pick"]) - float(info["flow"]),
                "pick": float(info["pick"]), "flow": float(info["flow"])}
    return {"individual": float(info["phi0"])}


@dataclass
class TrafficEpisode:
    provenance: dict
    modules: str
    initial_components: dict
    components: dict
    recent: list
    steps: int = 0
    first_delivery_step: int | None = None
    raw_deliveries: float = 0.0
    discounted_raw_return: float = 0.0
    discounted_shaped_return: float = 0.0
    discount: float = 1.0
    potential_delta: Counter = field(default_factory=Counter)
    pbrs: Counter = field(default_factory=Counter)
    discounted_pbrs: Counter = field(default_factory=Counter)
    actions: Counter = field(default_factory=Counter)
    eligible: int = 0
    blocked: int = 0
    repeat: int = 0

    def transition(self, env, obs, chosen, raw, next_components, done):
        if done:
            next_components = dict.fromkeys(self.components, 0.0)
        reward = team_shaped_reward(raw, sum(self.components.values()), sum(next_components.values()),
                                    done, gamma=GAMMA)
        for name, now in self.components.items():
            following = next_components[name]
            delta = GAMMA * following - now
            self.potential_delta[name] += following - now
            self.pbrs[name] += delta
            self.discounted_pbrs[name] += self.discount * delta
        self.components = next_components

        self.steps += 1
        deliveries = float(raw.sum())
        if deliveries and self.first_delivery_step is None:
            self.first_delivery_step = self.steps
        self.raw_deliveries += deliveries
        self.discounted_raw_return += self.discount * deliveries
        self.discounted_shaped_return += self.discount * float(reward.sum())
        self.discount *= GAMMA
        self.actions.update(chosen)
        _, eligible, blocked, repeat = motion_events(
            obs[:, 90:92], obs[:, 92:94], chosen,
            [(agent.x, agent.y) for agent in env.agents], self.recent,
        )
        self.eligible += sum(eligible)
        self.blocked += sum(blocked)
        self.repeat += sum(repeat)
        return reward

    def record(self, end_steps, completed):
        return {**self.provenance, "modules": self.modules, "end_env_steps": end_steps,
                "episode_steps": self.steps, "completed": completed,
                "first_delivery_step": self.first_delivery_step,
                "first_delivery_censored": self.first_delivery_step is None,
                "raw_deliveries": self.raw_deliveries,
                "robot_steps": self.steps * len(self.recent),
                "eligible": self.eligible, "blocked": self.blocked, "repeat": self.repeat,
                "action_counts": {a.name.lower(): self.actions[a.value] for a in Action},
                "discounted_raw_return": self.discounted_raw_return,
                "discounted_shaped_return": self.discounted_shaped_return,
                "initial_components": self.initial_components,
                "end_components": self.components,
                "potential_delta": dict(self.potential_delta),
                "pbrs": dict(self.pbrs), "discounted_pbrs": dict(self.discounted_pbrs)}


@dataclass
class Episode:
    env: object
    layout_index: int
    team_size: int
    obs: np.ndarray
    phi: np.ndarray
    traffic: TrafficEpisode | None = None


def start_episode(rows, index, count, seed, *, modules=None, creation_index=0, env_steps=0, cold_start=True):
    env = make_env(rows[index], count, max_steps=MAX_EPISODE_STEPS)
    traffic = None
    try:
        if modules is None:
            env.reset(seed=seed)
            obs, phi = features(env)
        else:
            screen = cold_start and env_steps < WARM_START_STEPS and creation_index % 2 == 0
            start = choose_start(env, seed, screen)
            team_shaping = modules[2] == "1"
            obs, info = coord_features(env, diagnostics=False)
            phi = info["phi_individual"]
            components = potential_components(info, team_shaping)
            estimate = start["estimated_steps"]
            provenance = {
                "creation_index": creation_index, "start_env_steps": env_steps,
                "screened": screen, "warm_start_steps": WARM_START_STEPS if cold_start else 0,
                "base_seed": seed, "selected_seed": int(start["selected_seed"]),
                "candidate_index": int(start["candidate_index"]),
                "estimated_steps": (int(estimate) if estimate is not None and math.isfinite(estimate) else None),
                "layout_index": index, "team_size": count, "request_queue_size": env.request_queue_size,
            }
            traffic = TrafficEpisode(provenance, modules, components, components,
                                     [deque(maxlen=REPEAT_WINDOW) for _ in range(count)])
    except Exception:
        env.close()
        raise
    return Episode(env, index, count, obs, phi, traffic)


@dataclass
class Window:
    steps: int = 0
    deliveries: float = 0.0
    shaped_return: float = 0.0
    episodes: int = 0
    map_steps: Counter = field(default_factory=Counter)
    team_size_steps: Counter = field(default_factory=Counter)
    action_counts: Counter = field(default_factory=Counter)


def obs_batch(episodes, device):
    return torch.as_tensor(np.stack([episode.obs for episode in episodes]),
                           dtype=torch.float32, device=device)


@torch.no_grad()
def collect(model, episodes, horizon, device, shaping, window):
    """Gather a homogeneous batch, ending before any replacement can change N."""
    observations, actions, log_probs, rewards, dones = [], [], [], [], []
    obs = obs_batch(episodes, device)
    for _ in range(horizon):
        action, logp, _ = model.act(obs)
        reward_step, done_step = [], []
        for episode, chosen in zip(episodes, action.tolist()):
            _, raw, terminated, truncated, _ = episode.env.step(chosen)
            done = bool(terminated or truncated)
            traffic = episode.traffic
            if done:
                # The learner masks this slot. Do not pass a reset observation as
                # the bootstrap value, especially if its next team size differs.
                next_obs = np.zeros_like(episode.obs)
                next_phi = np.zeros_like(episode.phi)
            elif traffic is None:
                next_obs, next_phi = features(episode.env)
            else:
                team_shaping = traffic.modules[2] == "1"
                next_obs, info = coord_features(episode.env, diagnostics=False)
                next_phi = info["phi_individual"]
                next_components = potential_components(info, team_shaping)
            if traffic is None:
                raw = np.asarray(raw, dtype=np.float32)
                reward = (shaped_reward(raw, episode.phi, next_phi, done, shaping, gamma=GAMMA)
                          if shaping else raw)
            else:
                raw = np.asarray(raw, dtype=np.float64)
                reward = traffic.transition(episode.env, episode.obs, chosen, raw,
                                            None if done else next_components, done)
            episode.obs, episode.phi = next_obs, next_phi
            reward_step.append(reward)
            done_step.append(done)
            window.deliveries += float(raw.sum())
            window.shaped_return += float(reward.sum())
            window.action_counts.update(chosen)
        observations.append(obs)
        actions.append(action)
        log_probs.append(logp)
        rewards.append(reward_step)
        dones.append(done_step)
        obs = obs_batch(episodes, device)
        if any(done_step):
            break

    length = len(observations)
    window.steps += length * len(episodes)
    window.episodes += sum(done_step)
    for episode in episodes:
        window.map_steps[episode.layout_index] += length
        window.team_size_steps[episode.team_size] += length
    batch = (torch.stack(observations), torch.stack(actions), torch.stack(log_probs),
             torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device),
             torch.as_tensor(dones, dtype=torch.bool, device=device), obs)
    return batch, done_step


def save_checkpoint(path, model, steps, config):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save({**config, "steps": steps, "model": model.state_dict()}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(args, device):
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("--out must be a new or empty directory")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    modules = getattr(args, "acppo_modules", None)
    obs_dim = TRAFFIC_OBS_DIM if modules is not None else OBS_DIM
    model = (make_model(args.algo, obs_dim, modules=modules) if modules is not None
             else make_model(args.algo, obs_dim)).to(device)
    lineage = {}
    if getattr(args, 'init_from_acppo', None) is not None:
        from traffic_initialization import inherit_base
        lineage = inherit_base(model, args.init_from_acppo)
    continued = getattr(args, 'init_from_traffic', None) is not None
    if continued:
        from traffic_initialization import inherit_traffic
        lineage = inherit_traffic(model, args.init_from_traffic, modules)
    rate = 1e-4 if continued else LEARNING_RATE
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    layouts = layout_schedule(args.maps, args.seed)
    indices = TRAIN_INDICES if args.maps == "multi" else TRAIN_INDICES[:1]
    demo_rows = getattr(args, 'demo_rows', None)
    rows = {0: demo_rows} if demo_rows is not None else {index: make_layout("train", index) for index in indices}
    # Map selection and episode randomness are independent. Matching runs use
    # the same sequence of reset seeds with or without map randomization.
    seed_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))

    creation_index = steps = 0

    def new_episode(count):
        nonlocal creation_index
        episode = start_episode(rows, next(layouts), count, int(seed_rng.integers(2**32)),
                                modules=modules, creation_index=creation_index, env_steps=steps, cold_start=not continued)
        creation_index += 1
        return episode

    slots = []
    try:
        with ExitStack() as files:
            metrics = files.enter_context((args.out / "metrics.jsonl").open("x", encoding="utf-8"))
            episode_log = (files.enter_context((args.out / "training_episodes.jsonl").open("x", encoding="utf-8"))
                           if modules is not None else None)

            def log_episode(episode, completed):
                print(json.dumps(episode.traffic.record(steps, completed), allow_nan=False),
                      file=episode_log, flush=True)

            def log(event, **data):
                line = json.dumps({"event": event, **data}, allow_nan=False, sort_keys=True)
                print(line, file=metrics, flush=True)
                print(line, flush=True)

            for _ in range(min(args.num_envs, args.steps)):
                slots.append(new_episode(args.train_counts[0]))
            config = {
                **lineage, "algo": args.algo, "obs_dim": obs_dim, "seed": args.seed,
                "maps": args.maps, "train_layout_indices": list(indices),
                "train_counts": list(args.train_counts), "shaping": args.shaping,
                "reward_mode": "potential_shaped" if args.shaping else "sparse",
                "gamma": GAMMA, "num_envs": len(slots), "rollout": args.rollout,
                "max_episode_steps": MAX_EPISODE_STEPS, "learning_rate": rate,
            }
            if demo_rows is not None:
                config.update(maps='demo-layout', train_layout_indices=[], train_layout=list(demo_rows))
            if modules is not None:
                config.update(
                    policy_version=TRAFFIC_POLICY_VERSION, modules=modules, clearance_rows=CLEARANCE_ROWS,
                    ray_order=list(RAY_ORDER), flow_weight=FLOW_WEIGHT, pick_weight=PICK_WEIGHT,
                    repeat_window=REPEAT_WINDOW, warm_start_steps=0 if continued else WARM_START_STEPS,
                    warm_start_candidates=WARM_START_CANDIDATES,
                )
            save_checkpoint(args.out / "baseline.pt", model, 0, config)
            log("start", **config, device=str(device), steps=0, target_steps=args.steps)

            start = perf_counter()
            updates = cursor = episodes = 0
            deliveries = shaped_return = 0.0
            window = Window()

            def report(event):
                elapsed = perf_counter() - start
                peak = (torch.cuda.max_memory_allocated(device) / 2**20
                        if device.type == "cuda" else None)
                peak_reserved = (torch.cuda.max_memory_reserved(device) / 2**20
                                 if device.type == "cuda" else None)
                raw_rate = 100 * deliveries / steps
                log(event, steps=steps, updates=updates, deliveries=deliveries, episodes=episodes,
                    shaped_return=shaped_return, deliveries_per_100_steps=raw_rate,
                    window_steps=window.steps, window_deliveries=window.deliveries,
                    window_shaped_return=window.shaped_return, window_episodes=window.episodes,
                    window_deliveries_per_100_steps=100 * window.deliveries / window.steps,
                    window_map_steps=window.map_steps, window_team_size_steps=window.team_size_steps,
                    window_action_counts={action.name.lower(): window.action_counts[action.value]
                                          for action in Action},
                    loss=loss, seconds=elapsed, env_steps_per_second=steps / elapsed,
                    cuda_peak_allocated_mib=peak, cuda_peak_reserved_mib=peak_reserved)

            while steps < args.steps:
                budget = args.steps - steps
                if args.save_every:
                    budget = min(budget, args.save_every - steps % args.save_every)
                # Rotate the starting slot so a small cohort is not starved.
                order = [(cursor + offset) % len(slots) for offset in range(len(slots))]
                count = slots[cursor].team_size
                selected = [i for i in order if slots[i].team_size == count][:budget]
                cursor = (cursor + 1) % len(slots)
                cohort = [slots[i] for i in selected]
                horizon = min(args.rollout, budget // len(cohort))
                batch, ended = collect(model, cohort, horizon, device, args.shaping, window)
                loss = float(model.learn(optimizer, *batch))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at {steps} steps: {loss}")
                previous_steps = steps
                steps += batch[0].shape[0] * len(cohort)
                updates += 1
                if args.save_every and steps % args.save_every == 0:
                    save_checkpoint(args.out / f"step_{steps}.pt", model, steps, config)
                if steps < args.steps and args.log_every and steps // args.log_every > previous_steps // args.log_every:
                    # Compute totals once per report, not by summing sparse rewards
                    # across all previously collected transitions.
                    deliveries += window.deliveries
                    shaped_return += window.shaped_return
                    episodes += window.episodes
                    report("progress")
                    window = Window()
                for i, done in zip(selected, ended):
                    if done:
                        if episode_log is not None:
                            log_episode(slots[i], completed=True)
                        if steps < args.steps:
                            next_count = (args.train_counts.index(count) + 1) % len(args.train_counts)
                            replacement = new_episode(args.train_counts[next_count])
                            slots[i].env.close()
                            slots[i] = replacement

            if episode_log is not None:
                completed = {i for i, done in zip(selected, ended) if done}
                for i, episode in enumerate(slots):
                    if i not in completed:
                        log_episode(episode, completed=False)
            deliveries += window.deliveries
            shaped_return += window.shaped_return
            episodes += window.episodes
            save_checkpoint(args.out / "final.pt", model, steps, config)
            report("complete")
    finally:
        for episode in slots:
            episode.env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("seac", "acppo"), required=True)
    parser.add_argument("--steps", type=int, required=True, help="Joint environment steps across all environments")
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--maps", choices=("multi", "fixed"), default="multi")
    parser.add_argument("--shaping", type=float,
                        help="Potential shaping weight; defaults to 0 for legacy training, fixed at 1 for traffic v2")
    parser.add_argument("--acppo-modules", choices=tuple(f"{i:03b}" for i in range(8)), metavar="BITS",
                        help="Enable ACPPO traffic v2 with three binary switches in V/I/C order")
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument("--rollout", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=100_000, help="Exact step checkpoint interval; 0 disables")
    parser.add_argument("--log-every", type=int, default=10_000, help="Progress reporting interval; 0 disables")
    parser.add_argument("--train-counts", nargs="+", default=["2,3,4"], metavar="N",
                        help="Rotate team sizes on episode resets, e.g. 2 3 4 (default) or 4")
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument('--init-from-acppo', type=Path, help='Initialize from a trained 60-feature base')
    parent.add_argument('--init-from-traffic', type=Path, help='Load a matching 94-feature traffic policy; fresh Adam, no cold-start screening')
    parser.add_argument('--demo-config', type=Path, help='Fine-tune on the inline demo layout and team size, with natural resets')
    args = parser.parse_args(argv)
    if args.init_from_traffic is not None and args.acppo_modules is None:
        parser.error('--init-from-traffic requires --acppo-modules')
    if args.init_from_acppo is not None and args.acppo_modules is None:
        parser.error('--init-from-acppo requires a traffic v2 module selection')
    if args.acppo_modules is not None:
        if args.algo != "acppo":
            parser.error("--acppo-modules requires --algo acppo")
        if args.shaping is not None and args.shaping != 1.0:
            parser.error("--acppo-modules requires shaping weight 1")
        args.shaping = 1.0
    elif args.shaping is None:
        args.shaping = 0.0
    try:
        args.train_counts = tuple(int(n) for token in args.train_counts for n in token.split(","))
    except ValueError:
        parser.error("--train-counts must be a list of integers")
    if (not set(args.train_counts) <= {2, 3, 4}
            or len(set(args.train_counts)) != len(args.train_counts)):
        parser.error("--train-counts must list distinct team sizes from 2, 3, and 4")
    if args.demo_config is not None:
        if args.init_from_traffic is None:
            parser.error('--demo-config is for fine-tuning a traffic checkpoint')
        demo = json.loads(args.demo_config.read_text(encoding='utf-8-sig'))
        if set(demo) - {'checkpoint','algo','seed','layout','n_agents','max_steps'} or demo.get('max_steps', 500) != 500:
            parser.error('--demo-config supports an inline layout, default requests, natural resets and 500 steps only')
        args.demo_rows = demo['layout']
        args.maps, args.train_counts = 'fixed', (demo['n_agents'],)
    if min(args.steps, args.num_envs, args.rollout) <= 0:
        parser.error("--steps, --num-envs, and --rollout must be positive")
    if min(args.seed, args.save_every, args.log_every) < 0 or not math.isfinite(args.shaping) or args.shaping < 0:
        parser.error("--seed, --shaping, and save/log intervals must be finite and nonnegative")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if (device.type not in {"cpu", "cuda"} or device.type == "cuda"
            and (not torch.cuda.is_available() or device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error("--device must select CPU or an available CUDA device")
    try:
        train(args, device)
    except (ValueError, FileExistsError, NotADirectoryError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
