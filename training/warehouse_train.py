"""Standalone PyTorch port of SEAC for the registered RWARE v2 tasks."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4

import gymnasium as gym
import networkx as nx
import numpy as np
import rware
import rware.warehouse
import warehouse_scenarios  # Registers the optional mini-map for learning diagnostics.
import torch
from torch import nn


METHOD = "seac-rware-v2-port"
ENV_ID = "rware-tiny-4ag-v2"
GAMMA = 0.99
RESUME_VERSION = 1
RESUME_FILE = "resume.pt"


def network(obs_dim, output_dim, output_gain):
    model = nn.Sequential(
        nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, output_dim),
    )
    for layer, gain in zip(model[::2], (2**0.5, 2**0.5, output_gain)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
    return model


class Agent(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.actor = network(obs_dim, n_actions, 0.01)
        self.critic = network(obs_dim, 1, 2**0.5)


def stack_observations(observations, device):
    return torch.as_tensor(np.asarray(observations, dtype=np.float32), device=device)


def own_values(agents, observations):
    return torch.stack([
        agent.critic(observations[..., i, :]).squeeze(-1)
        for i, agent in enumerate(agents)
    ], dim=-1)


@torch.no_grad()
def collect(envs, agents, observations, horizon, device):
    obs_history, actions_history, logp_history = [], [], []
    rewards_history, ended_history, truncated_history = [], [], []
    for _ in range(horizon):
        # observations: [environment, agent, feature]. Only the owner's actor acts.
        logp = torch.stack([
            agent.actor(observations[:, i]) for i, agent in enumerate(agents)
        ], dim=1).log_softmax(dim=-1)
        actions = torch.multinomial(logp.exp().flatten(0, 1), 1).reshape(logp.shape[:2])
        obs_history.append(observations)
        actions_history.append(actions)
        logp_history.append(logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1))

        next_obs, rewards, ended, truncated = [], [], [], []
        for env, action in zip(envs, actions.tolist()):
            obs, reward, terminal, time_limit, _ = env.step(action)
            done = terminal or time_limit
            if done:
                obs, _ = env.reset()
            next_obs.append(obs)
            rewards.append(reward)
            ended.append(done)
            truncated.append(time_limit and not terminal)
        rewards_history.append(rewards)
        ended_history.append(ended)
        truncated_history.append(truncated)
        observations = stack_observations(next_obs, device)

    batch_obs = torch.stack(obs_history)
    rewards = torch.tensor(rewards_history, dtype=torch.float32, device=device)
    alive = ~torch.tensor(ended_history, dtype=torch.bool, device=device)
    target = own_values(agents, observations)
    returns = torch.empty_like(rewards)
    # Match upstream's bad-mask rule for wrapper truncations. The registered RWARE
    # environment's 500th step is a termination, not a wrapper truncation.
    truncated = np.asarray(truncated_history)
    if truncated.any():
        timeout_values = own_values(agents, batch_obs)
        timeout_mask = torch.as_tensor(truncated, device=device).unsqueeze(-1)
    for t in reversed(range(horizon)):
        target = rewards[t] + GAMMA * target * alive[t].unsqueeze(-1)
        if truncated.any():
            target = torch.where(timeout_mask[t], timeout_values[t], target)
        returns[t] = target
    batch = batch_obs, torch.stack(actions_history), torch.stack(logp_history), returns
    deliveries = sum(sum(sum(reward) for reward in step) for step in rewards_history)
    episodes = sum(sum(step) for step in ended_history)
    return observations, batch, int(deliveries), episodes


def update(agents, optimizers, batch):
    observations, actions, behavior_logp, returns = batch
    for i, (agent, optimizer) in enumerate(zip(agents, optimizers)):
        # One agent evaluates all agents' observations/actions together. Each
        # column's target came from that behavior agent's rewards and bootstrap.
        all_logp = agent.actor(observations).log_softmax(dim=-1)
        logp = all_logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        advantage = returns - agent.critic(observations).squeeze(-1)
        weights = (logp.exp() / (behavior_logp.exp() + 1e-7)).detach()
        weights[..., i] = 1.0  # Own A2C term; SEAC coefficient is 1 for other agents.
        policy_loss = -(weights * logp * advantage.detach()).sum(dim=-1).mean()
        value_loss = (weights * advantage.square()).sum(dim=-1).mean()
        own_logp = all_logp[..., i, :]
        entropy = -(own_logp.exp() * own_logp).sum(dim=-1).mean()
        optimizer.zero_grad(set_to_none=True)
        (policy_loss + 0.5 * value_loss - 0.01 * entropy).backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        optimizer.step()


def atomic_save(state, path):
    # Same directory and a closed file before replace (also required on Windows).
    handle = NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.",
                                suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, agents, args, steps):
    atomic_save({
        "agents": [{k: v.detach().cpu() for k, v in agent.actor.state_dict().items()}
                   for agent in agents],
        "env_id": args.env_id, "seed": args.seed, "steps": steps,
        "activation": "relu", "method": METHOD,
    }, path)


def resume_config(args, device, envs):
    return {
        "method": METHOD, "env_id": args.env_id, "env_spec": repr(envs[0].spec),
        "seed": args.seed, "num_envs": args.num_envs, "active_envs": len(envs),
        "rollout_steps": args.rollout_steps, "device": str(device),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "gymnasium": gym.__version__, "networkx": nx.__version__,
        "warehouse_sha256": sha256(Path(rware.warehouse.__file__).read_bytes()).hexdigest(),
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if device.type == "cuda" else [],
    }


def load_resume(args, config):
    print("--resume uses pickle: only load a resume.pt you generated and trust.", file=sys.stderr)
    state = torch.load(args.resume, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("resume_version") != RESUME_VERSION:
        raise ValueError("Unsupported training resume format; an actor checkpoint cannot resume training.")
    mismatches = [key for key, value in config.items() if state["config"].get(key) != value]
    if mismatches:
        raise ValueError(f"Resume configuration differs: {', '.join(mismatches)}")
    if args.steps < state["steps"]:
        raise ValueError("--steps is the total target and is below the saved training step.")
    if (args.steps > state["steps"] and args.steps != state["target_steps"]
            and state["steps"] % (args.num_envs * args.rollout_steps)):
        raise ValueError("Cannot change the target after a shortened rollout and match uninterrupted training; "
                         "plan extension targets at multiples of --num-envs * --rollout-steps.")
    return state


def cuda_memory(device):
    if device.type != "cuda":
        return None
    return {
        "allocated": torch.cuda.memory_allocated(device) / 2**20,
        "reserved": torch.cuda.memory_reserved(device) / 2**20,
        "peak_allocated": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def log(handle, event, **metrics):
    line = json.dumps({"event": event, **metrics}, allow_nan=False)
    handle.write((line + "\n").encode("utf-8"))
    handle.flush()
    print(line, flush=True)


def train(args, device, envs, stop_signal):
    env = envs[0]
    if env.unwrapped.reward_type is not rware.RewardType.INDIVIDUAL:
        raise ValueError("The trainer expects RWARE individual delivery rewards.")
    obs_spaces, action_spaces = env.observation_space.spaces, env.action_space.spaces
    if not all(isinstance(s, gym.spaces.Box) and len(s.shape) == 1
               and s.shape == obs_spaces[0].shape for s in obs_spaces):
        raise ValueError("The trainer expects identically sized flat observations.")
    if not all(isinstance(s, gym.spaces.Discrete) and s.n == action_spaces[0].n
               for s in action_spaces):
        raise ValueError("The trainer expects identical discrete action spaces.")

    config = resume_config(args, device, envs)
    state = load_resume(args, config) if args.resume else None
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        gpu_name = None
    memory_before = cuda_memory(device)
    agents = [Agent(s.shape[0], a.n).to(device) for s, a in zip(obs_spaces, action_spaces)]
    optimizers = [torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-3)
                  for agent in agents]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "metrics.jsonl").open("r+b" if state else "x+b") as metrics:
        if state:
            run_id = state["run_id"]
            metrics_offset = state["metrics_offset"]
            if (json.loads(metrics.readline()).get("run_id") != run_id
                    or metrics.seek(0, os.SEEK_END) < metrics_offset):
                raise ValueError("metrics.jsonl does not match the training resume checkpoint.")
            final = args.out / "final.pt"
            if (state["complete"] and state["steps"] == args.steps and final.is_file()
                    and torch.load(final, map_location="cpu", weights_only=True)["steps"] == args.steps):
                metrics.truncate(metrics_offset)
                print(f"Training already complete at {args.steps} steps.")
                return
            for agent, optimizer, weights, slots in zip(
                agents, optimizers, state["agents"], state["optimizers"]
            ):
                agent.load_state_dict(weights)
                optimizer.load_state_dict(slots)
            for env in envs:
                env.close()
            # Each pickled wrapper retains its own simulator, object graph and Generator.
            envs[:] = state["envs"]
            observations = state["observations"].to(device)
            steps, updates = state["steps"], state["updates"]
            deliveries, episodes = state["deliveries"], state["episodes"]
            prior_seconds = state["seconds"]
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            # A hard stop can leave log rows newer than the committed model.
            metrics.seek(metrics_offset)
            metrics.truncate()
        else:
            run_id = uuid4().hex
            steps = deliveries = episodes = updates = 0
            prior_seconds = 0.0
            observations = stack_observations(
                [env.reset(seed=args.seed + i)[0] for i, env in enumerate(envs)], device
            )
            save_checkpoint(args.out / "baseline.pt", agents, args, 0)

        log(metrics, "resume" if state else "start", run_id=run_id, method=METHOD,
            env_id=args.env_id, seed=args.seed, steps=steps, target_steps=args.steps,
            device=str(device), gpu=gpu_name, num_envs=len(envs), rollout_steps=args.rollout_steps,
            cuda_before_model_mib=memory_before, cuda_before_updates_mib=cuda_memory(device))
        start = perf_counter()

        def elapsed_seconds():
            return prior_seconds + (perf_counter() - start)

        def report(event):
            elapsed = elapsed_seconds()
            log(metrics, event, steps=steps, updates=updates, deliveries=deliveries, episodes=episodes,
                deliveries_per_100_steps=100 * deliveries / steps if steps else 0.0,
                seconds=elapsed, env_steps_per_second=steps / elapsed if elapsed else 0.0,
                cuda_memory_mib=cuda_memory(device))

        def save_resume(complete=False):
            os.fsync(metrics.fileno())
            atomic_save({
                "resume_version": RESUME_VERSION, "config": config, "run_id": run_id,
                "complete": complete, "steps": steps, "target_steps": args.steps, "updates": updates,
                "deliveries": deliveries, "episodes": episodes, "seconds": elapsed_seconds(),
                "metrics_offset": metrics.tell(),
                "agents": [agent.state_dict() for agent in agents],
                "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                "envs": envs, "observations": observations.detach().cpu(),
                "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }, args.out / RESUME_FILE)

        if not state:
            save_resume()

        while steps < args.steps and not stop_signal():
            previous_steps = steps
            remaining = args.steps - steps
            # Only the final tail may use fewer environments or a shorter horizon.
            n_envs = min(len(envs), remaining)
            horizon = min(args.rollout_steps, remaining // n_envs)
            next_obs, batch, delivered, finished = collect(
                envs[:n_envs], agents, observations[:n_envs], horizon, device
            )
            update(agents, optimizers, batch)
            observations = torch.cat((next_obs, observations[n_envs:])) if n_envs < len(envs) else next_obs
            steps += horizon * n_envs
            updates += 1
            deliveries += delivered
            episodes += finished
            interval = args.checkpoint_every
            if interval and steps // interval > previous_steps // interval:
                save_checkpoint(args.out / f"step_{steps}.pt", agents, args, steps)
            interval = args.log_every
            if interval and steps < args.steps and steps // interval > previous_steps // interval:
                report("progress")
            interval = args.resume_every
            if interval and steps < args.steps and steps // interval > previous_steps // interval and not stop_signal():
                save_resume()

        if steps == args.steps:
            save_checkpoint(args.out / "final.pt", agents, args, steps)
            report("complete")
            save_resume(complete=True)
        else:
            report("interrupted")
            save_resume()
            return 128 + stop_signal()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True, help="Total warehouse steps across environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--out", required=True, type=Path, help="New/empty run directory, or the run to resume")
    parser.add_argument("--resume", type=Path,
                        help="Load your trusted OUT/resume.pt (pickle); repeat the original training settings")
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--num-envs", type=int, default=4, help="Number of environments batched per rollout")
    parser.add_argument("--rollout-steps", type=int, default=5, help="Steps per environment per update")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Interval for actor snapshots; 0 disables")
    parser.add_argument("--resume-every", type=int, default=100_000,
                        help="Interval for the rolling resume.pt; 0 saves only at start, finish or graceful stop")
    parser.add_argument("--log-every", type=int, default=10_000, help="Log after crossing interval; 0 disables")
    args = parser.parse_args()
    if min(args.steps, args.num_envs, args.rollout_steps) <= 0:
        parser.error("--steps, --num-envs and --rollout-steps must be positive")
    if min(args.seed, args.checkpoint_every, args.resume_every, args.log_every) < 0:
        parser.error("--seed and save/log intervals must be non-negative")
    if args.resume:
        if args.resume.resolve() != (args.out / RESUME_FILE).resolve() or not args.resume.is_file():
            parser.error("--resume must point to the existing resume.pt in --out")
        if not all((args.out / name).is_file() for name in ("baseline.pt", "metrics.jsonl")):
            parser.error("--out must contain the matching baseline.pt and metrics.jsonl")
    elif args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory for a fresh run")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("choose cpu or an available CUDA device")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    # Do not interrupt in the middle of a rollout or partially update the agents.
    requested_stop = None

    def request_stop(signum, _frame):
        nonlocal requested_stop
        requested_stop = signum

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    envs = []
    try:
        warehouse_scenarios.register_paper_env_if_needed(args.env_id)
        # RWARE returns one reward per robot, not a scalar as the checker expects.
        for _ in range(min(args.num_envs, args.steps)):
            envs.append(gym.make(args.env_id, disable_env_checker=True))
        return train(args, device, envs, lambda: requested_stop)
    except ValueError as error:
        parser.error(str(error))
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for env in envs:
            env.close()


if __name__ == "__main__":
    sys.exit(main())
