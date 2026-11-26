"""CPU frozen evaluation on paired warehouse resets and a pinned corridor fixture."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from rware.warehouse import Direction
import torch

from traffic_diagnostics import EpisodeDiagnostics, PICKUP_WINDOW, REPEAT_WINDOW, lock_step
from transfer_env import make_env, make_layout
from transfer_models import make_checkpoint_model
from transfer_traffic import coord_features


# (number of maps, ordered (N,Q) cases, default episodes/map/case, seed base)
SUITES = {
    "validation": (8, ((4, 4),), 4, 1_730_000),
    "test": (12, ((4, 4), (2, 2), (2, 4), (4, 2)), 4, 2_740_000),
    "stress": (4, ((4, 4), (6, 4)), 4, 2_750_000),
    "corridor": (2, ((2, 2),), 16, 3_810_000),
    "confirmation": (8, ((4, 4),), 2, 4_130_000),  # fresh maps and episodes for pretrained-policy refinement
}
ACTION_SEED_OFFSET = 16_127


def corridor_layout(double):
    special = {(1, 4): "x", (1, 2): "x", (9, 4): "x", (9, 3): "g"}
    passage = (2, 3) if double else (3,)
    return tuple("".join(
        "#" if (x in (0, 10) or y in (0, 6) or (4 <= x <= 6 and y not in passage))
        else special.get((x, y), ".")
        for x in range(11)) for y in range(7))


def reset_corridor(env, seed):
    env.reset(seed=seed)
    by_cell = {(shelf.x, shelf.y): shelf for shelf in env.shelfs}
    a, b = by_cell[(1, 4)], by_cell[(1, 2)]
    loaded, empty = env.agents
    loaded.x, loaded.y, loaded.dir = 2, 3, Direction.RIGHT
    loaded.carrying_shelf, loaded.has_delivered = a, False
    a.x, a.y = loaded.x, loaded.y
    empty.x, empty.y, empty.dir = 8, 3, Direction.LEFT
    env.request_queue = [a, b]
    env._recalc_grid()


def seeds(suite, index, episode):
    base = SUITES[suite][3]
    if suite == "corridor":
        # The prescribed range is for actions, paired across the two layouts.
        action_seed = base + episode
        return action_seed - ACTION_SEED_OFFSET, action_seed
    episode_seed = base + 317 * index + episode
    return episode_seed, episode_seed + ACTION_SEED_OFFSET


def _trajectory_step(env, actions=None):
    return {
        "positions": [(a.x, a.y) for a in env.agents],
        "directions": [a.dir.name for a in env.agents],
        "carried_shelf_ids": [None if a.carrying_shelf is None else a.carrying_shelf.id for a in env.agents],
        "actions_from_previous_step": actions,
    }


@torch.inference_mode()
def score(env, model, obs_dim, episode_seed, action_seed, corridor=False):
    if corridor:
        reset_corridor(env, episode_seed)
    else:
        env.reset(seed=episode_seed)
    torch.manual_seed(action_seed)
    stats = EpisodeDiagnostics(len(env.agents))
    if corridor:
        trajectory = [_trajectory_step(env)]
        exits = [None, None]
    while True:
        obs, info = coord_features(env, potentials=corridor and stats.steps == 0, diagnostics=True)
        actions = model.act(torch.from_numpy(obs[:, :obs_dim]).unsqueeze(0))[0][0].tolist()
        before = lock_step(env, obs, info, actions)
        _, raw, terminal, truncated, _ = env.step(actions)
        stats.update(before, env, raw)
        if corridor:
            trajectory.append(_trajectory_step(env, actions))
            for i, crossed in enumerate((env.agents[0].x >= 7, env.agents[1].x <= 3)):
                if crossed and exits[i] is None:
                    exits[i] = stats.steps
            if None not in exits:
                break
        if terminal or truncated:
            break
    row = stats.row()
    row["deliveries_per_500"] = None if corridor else 500 * row["deliveries"] / row["steps"]
    if corridor:
        complete = None not in exits
        row.update(corridor_complete=int(complete), corridor_robot0_exit_step=exits[0],
                   corridor_robot1_exit_step=exits[1], corridor_both_exit_step=max(exits) if complete else None)
        return row, trajectory
    return row, None


def _condition(text):
    try:
        n, q = map(int, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected N:Q, got {text!r}") from error
    return n, q


def run(checkpoint, suite, out, *, episodes=None, maps=None, conditions=None):
    size, available_conditions, default_episodes, base = SUITES[suite]
    if conditions is None:
        conditions = available_conditions
    elif (not conditions or len(conditions) != len(set(conditions))
          or not set(conditions).issubset(available_conditions)):
        available = " ".join(f"{n}:{q}" for n, q in available_conditions)
        raise ValueError(f"conditions for {suite} must be a nonempty subset without duplicates of: {available}")
    else:
        conditions = tuple(pair for pair in available_conditions if pair in conditions)
    if episodes is None:
        episodes = default_episodes
    if not 1 <= episodes <= 317:
        raise ValueError("episodes must be between 1 and 317 (non-overlapping map seed blocks)")
    if maps is not None and not 1 <= maps <= size:
        raise ValueError(f"maps must be between 1 and {size} for {suite}")
    map_count = size if maps is None else maps
    checkpoint, out = Path(checkpoint), Path(out)
    corridor = suite == "corridor"
    if corridor and map_count != size:
        raise ValueError("corridor requires both paired widths; reduce --episodes instead")
    max_steps = 80 if corridor else 500
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = make_checkpoint_model(ck).eval()
    checkpoint_config = {k: v for k, v in ck.items() if k != "model"}
    out.mkdir(parents=True, exist_ok=False)
    layouts = {}
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as csv_file:
        trace_writer = (out / "trajectories.jsonl").open("x", encoding="utf-8") if corridor else None
        writer = None
        try:
            for index in range(map_count):
                rows = corridor_layout(index == 1) if corridor else make_layout(suite, index)
                layout_hash = hashlib.sha256("\n".join(rows).encode("ascii")).hexdigest()
                layout = {"rows": rows, "sha256": layout_hash}
                if corridor:
                    layout["corridor_width"] = index + 1
                layouts[index] = layout
                for n, q in conditions:
                    env = make_env(rows, n, max_steps=max_steps)
                    env.request_queue_size = q
                    try:
                        for ep in range(episodes):
                            episode_seed, action_seed = seeds(suite, index, ep)
                            metadata = dict(training_seed=ck.get("seed"), modules=ck.get("modules"),
                                            training_steps=ck.get("steps"), split=suite, map=index,
                                            layout_sha256=layout_hash, N=n, Q=q, episode_index=ep,
                                            episode_seed=episode_seed, action_seed=action_seed)
                            if corridor:
                                metadata["corridor_width"] = index + 1
                            metrics, trajectory = score(env, model, ck["obs_dim"], episode_seed, action_seed, corridor)
                            row = {**metadata, **metrics}
                            if writer is None:
                                writer = csv.DictWriter(csv_file, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            csv_file.flush()
                            if trace_writer is not None:
                                trace_writer.write(json.dumps({**metadata, "trajectory": trajectory}) + "\n")
                                trace_writer.flush()
                    finally:
                        env.close()
        finally:
            if trace_writer is not None:
                trace_writer.close()
    code = Path(__file__).resolve().parent
    source_names = ("eval_traffic.py", "traffic_diagnostics.py", "transfer_env.py", "transfer_features.py",
                    "transfer_traffic.py", "transfer_models.py", "traffic_model.py")
    manifest = {
        "suite": suite, "checkpoint": str(checkpoint.resolve()), "checkpoint_config": checkpoint_config,
        "source_sha256": {name: hashlib.sha256((code / name).read_bytes()).hexdigest()
                          for name in source_names if (code / name).is_file()},
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "layouts": layouts, "conditions": conditions, "suite_conditions": available_conditions,
        "sampled_conditions": conditions != available_conditions,
        "map_count": map_count, "suite_map_count": size, "sampled": map_count != size,
        "map_selection": "first indices of canonical suite" if maps is not None else "full suite",
        "episodes_per_map_per_condition": episodes, "default_episodes_per_map_per_condition": default_episodes,
        "total_episodes": map_count * len(conditions) * episodes, "max_steps": max_steps,
        "device": "cpu", "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "rware_version": version("rware"),
        "gymnasium_version": version("gymnasium"),
        "seed_base": base, "action_seed_offset": ACTION_SEED_OFFSET,
        "seed_rule": ("action=base+episode_index; reset=action-16127; paired widths" if corridor else
                      "reset=base+317*map_index+episode_index; action=reset+16127"),
        "reset": "native then pin corridor fixture" if corridor else "native; no warm-start filtering",
        "pickup_window_steps": PICKUP_WINDOW, "repeat_window_steps": REPEAT_WINDOW,
        "pickup_windows": "[distinct robot count, distinct shelf count] per window; includes any final partial window",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--episodes", type=int, help="episodes per map and condition (default: 4, corridor: 16)")
    parser.add_argument("--maps", type=int, help="explicit pilot subset: use the first K maps")
    parser.add_argument("--conditions", nargs="+", type=_condition, metavar="N:Q",
                        help="explicit subset of N:Q conditions (default: all for the suite)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = run(args.checkpoint, args.suite, args.out, episodes=args.episodes, maps=args.maps,
                       conditions=args.conditions)
    except ValueError as error:
        parser.error(str(error))
    print(f"{args.suite}: {manifest['map_count']}/{manifest['suite_map_count']} maps, "
          f"{manifest['total_episodes']} episodes -> {args.out}")


if __name__ == "__main__":
    main()
