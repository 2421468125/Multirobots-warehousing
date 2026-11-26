"""Evaluate one frozen policy, without learning. Record both team and per-agent return."""
import argparse
import csv
import statistics
from pathlib import Path

import gymnasium as gym
import torch
from warehouse_eval import evaluate_episode, load_actors
from warehouse_scenarios import register_paper_env_if_needed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=30000)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error('episodes must be positive and seed nonnegative')
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    register_paper_env_if_needed(ck['env_id'])
    env = gym.make(ck['env_id'], disable_env_checker=True)
    rows = []
    try:
        if env.unwrapped.reward_type.name != 'INDIVIDUAL':
            raise ValueError('Delivery counting requires individual rewards')
        actors = load_actors(ck, env, 'cpu')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(('env_id','method','training_seed','training_steps','eval_seed','steps','team_return','mean_agent_return','deliveries_per_100_steps'))
            for seed in range(args.seed, args.seed + args.episodes):
                steps, team_return, rate = evaluate_episode(env, actors, seed, 'cpu')
                rows.append(team_return)
                writer.writerow((ck['env_id'],ck['method'],ck['seed'],ck['steps'],seed,steps,team_return,team_return/len(actors),rate))
    finally:
        env.close()
    mean = statistics.mean(rows)
    print(f"{ck['env_id']} | {ck['method']} | {len(rows)} evaluation episodes | mean deliveries/team return = {mean:.4f}, mean agent return = {mean/len(actors):.4f}; {args.out}")


if __name__ == '__main__':
    main()
