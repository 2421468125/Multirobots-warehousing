"""Compare initial and trained RWARE v2 actors using paired evaluation seeds."""

import argparse
from collections import OrderedDict
import csv
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

# Use the sibling checkout, not an older installed RWARE release.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robotic-warehouse"))
from rware.warehouse import RewardType
import warehouse_scenarios  # Register the same diagnostic scene as the trainer.


def make_actor(state, activation):
    weights = [
        (key.removesuffix(".weight"), weight)
        for key, weight in state.items()
        if key.endswith(".weight") and weight.ndim == 2
    ]
    act = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    layers = OrderedDict()
    for i, (name, weight) in enumerate(weights):
        outputs, inputs = weight.shape
        layers[name] = nn.Linear(inputs, outputs, bias=f"{name}.bias" in state)
        if i + 1 < len(weights):
            layers[f"_eval_activation_{i}"] = act()
    actor = nn.Sequential(layers)
    actor.load_state_dict(state)
    return actor


def load_actors(checkpoint, env, device):
    actors = []
    states = checkpoint["agents"]
    if len(states) != len(env.action_space):
        raise ValueError("Checkpoint agent count does not match the environment")
    for state, obs_space, action_space in zip(states, env.observation_space, env.action_space):
        actor = make_actor(state, checkpoint["activation"])
        if actor[0].in_features != gym.spaces.flatdim(obs_space):
            raise ValueError("Actor input width does not match the local observation")
        if not isinstance(action_space, gym.spaces.Discrete) or actor[-1].out_features != action_space.n:
            raise ValueError("Actor output width does not match the discrete action space")
        actors.append(actor.to(device).eval())
    return actors


@torch.inference_mode()
def evaluate_episode(env, actors, seed, device, render_fps=0):
    observations, _ = env.reset(seed=seed)
    action_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    steps = deliveries = 0
    while True:
        logits = torch.stack([
            actor(torch.as_tensor(gym.spaces.flatten(space, obs), dtype=torch.float32, device=device))
            for actor, space, obs in zip(actors, env.observation_space, observations)
        ])
        cumulative = logits.softmax(dim=-1).cpu().numpy().cumsum(axis=-1, dtype=np.float64)
        # One shared uniform draw per agent per step, independent of the policy.
        thresholds = action_rng.random(len(actors)) * cumulative[:, -1]
        actions = (cumulative <= thresholds[:, None]).sum(axis=-1).tolist()
        observations, rewards, terminated, truncated, _ = env.step(actions)
        deliveries += int(sum(rewards))  # Individual rewards: +1 per delivered shelf.
        steps += 1
        if render_fps:
            env.render()
            env.unwrapped.renderer.window.set_caption(
                f"Trained SEAC | seed {seed} | step {steps} | deliveries {deliveries} | "
                f"{100 * deliveries / steps:.2f} per 100 steps"
            )
            time.sleep(1 / render_fps)
        if terminated or truncated:
            return steps, deliveries, 100.0 * deliveries / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="final actor checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, help="initial actor checkpoint (default: sibling baseline.pt)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000, help="first evaluation episode seed")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda or cuda:0")
    parser.add_argument("--render-fps", type=int, default=0, help="show the final policy at the requested FPS (0: off)")
    parser.add_argument("--out", type=Path, required=True, help="paired per-episode CSV path")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed non-negative")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    init_path = args.init_checkpoint or args.checkpoint.with_name("baseline.pt")
    paths = (init_path, args.checkpoint)
    initial, final = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    if initial["env_id"] != final["env_id"] or initial["seed"] != final["seed"]:
        parser.error("initial and final checkpoints must share the environment and training seed")

    env_id = final["env_id"]
    warehouse_scenarios.register_paper_env_if_needed(env_id)
    if args.render_fps < 0:
        parser.error("--render-fps must be non-negative")
    env = gym.make(env_id, disable_env_checker=True, render_mode="human" if args.render_fps else None)
    rows = []
    try:
        if env.unwrapped.reward_type is not RewardType.INDIVIDUAL:
            raise ValueError("Delivery counts require RWARE's individual reward mode")
        init_actors = load_actors(initial, env, device)
        final_actors = load_actors(final, env, device)
        for seed in range(args.seed, args.seed + args.episodes):
            init_metrics = evaluate_episode(env, init_actors, seed, device)
            final_metrics = evaluate_episode(env, final_actors, seed, device, args.render_fps)
            rows.append((seed, *init_metrics, *final_metrics))
    finally:
        env.close()

    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "seed", "init_steps", "init_deliveries", "init_deliveries_per_100_steps",
            "final_steps", "final_deliveries", "final_deliveries_per_100_steps",
        ))
        writer.writerows(rows)

    values = np.asarray(rows)
    init_mean = values[:, 2:4].mean(axis=0)
    final_mean = values[:, 5:7].mean(axis=0)
    print(f"{env_id}: {args.episodes} paired episodes, training steps {initial['steps']} -> {final['steps']}")
    for label, (deliveries, rate) in (
        ("init", init_mean), ("final", final_mean), ("final - init", final_mean - init_mean),
    ):
        print(f"{label}: {deliveries:.4f} deliveries/episode, {rate:.4f} deliveries/100 steps")
    print(f"CSV: {args.out}")


if __name__ == "__main__":
    main()
