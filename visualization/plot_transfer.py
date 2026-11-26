"""Plot a completed transfer evaluation from episodes.csv; no checkpoints are loaded."""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

SERIES = (
    ("single-absolute", "#257de0", "o"),
    ("seac", "#f36c1b", "s"),
    ("acppo", "#00a783", "D"),
)
MAP_COUNTS = {"validation": 8, "test": 12}  # eval_transfer.py suite sizes
ROBOTS, STEPS = 4, 500
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def summarize(path, split):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    split = split or ("test" if any(r["split"] == "test" for r in rows) else "validation")
    labels = [label for label, _, _ in SERIES]
    scores, budgets, layouts = defaultdict(dict), defaultdict(set), defaultdict(set)
    maps = range(MAP_COUNTS[split])
    for row in rows:
        label = row["label"]
        if row["split"] != split or int(row["robots"]) != ROBOTS or label not in labels:
            continue
        map_id, seed = int(row["map"]), int(row["episode_seed"])
        group = scores[map_id, label]
        if map_id not in maps or seed in group or int(row["steps"]) != STEPS:
            raise ValueError(f"unexpected map, duplicate seed, or non-{STEPS}-step episode: {map_id}, {label}, {seed}")
        group[seed] = int(row["deliveries"])
        budgets[label].add(int(row["training_steps"]))
        layouts[map_id].add(row["layout_sha256"])

    if any(len(budgets[label]) != 1 for label in labels):
        raise ValueError(f"{split}: expected exactly one checkpoint budget per method")
    counts = set()
    for map_id in maps:
        paired = set(scores[map_id, labels[0]])
        if not paired or len(layouts[map_id]) != 1 or any(set(scores[map_id, label]) != paired for label in labels):
            raise ValueError(f"{split} map {map_id}: missing rows, mismatched layouts, or unpaired evaluation seeds")
        counts.add(len(paired))
    if len(counts) != 1:
        raise ValueError(f"{split}: different episode counts across maps; use a completed evaluation")

    budgets = {label: next(iter(budgets[label])) for label in labels}
    values = {label: [mean(scores[i, label].values()) for i in maps] for label in labels}
    return split, maps, counts.pop(), budgets, values


def budget_text(steps):
    return f"{steps // 10_000} 万步" if steps >= 10_000 and steps % 10_000 == 0 else f"{steps:,} 步"


def plot(png, source, split, maps, episodes, budgets, values, font):
    height = 2.45 + 0.50 * len(maps)
    fig, ax = plt.subplots(figsize=(8.8, height), facecolor="white")
    fig.subplots_adjust(left=0.145, right=0.96, top=1 - 1.37 / height, bottom=1.08 / height)
    split_name = {"validation": "验证集", "test": "最终测试集"}[split]

    def note(y, text, size=10, color=MUTED):
        fig.text(0.07, y, text, fontproperties=font, size=size, color=color, va="top")

    note(1 - 0.22 / height, "跨地图交付表现", 20, INK)
    note(1 - 0.67 / height, f"{split_name} · {ROBOTS} 台机器人 · {len(maps)} 张地图 · 每图 {episodes} 个配对回合（每回合 {STEPS} 步）", 11)

    highest = max(max(series) for series in values.values())
    ticks = MaxNLocator(nbins=7, integer=True).tick_values(0, max(1, highest * 1.04))
    xmax = ticks[-1]
    ax.set_xticks(ticks)
    ax.set_xlim(-0.025 * xmax, xmax)
    ax.set_ylim(len(maps) - 0.5, -0.5)
    ax.set_yticks(maps, [f"地图 {i}" for i in maps], fontproperties=font)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    for i in maps[:-1]:
        ax.axhline(i + 0.5, color=GRID, linewidth=0.65, zorder=0)
    for (label, color, marker), offset in zip(SERIES, (-0.25, 0, 0.25)):
        series = values[label]
        ax.plot(series, [i + offset for i in maps], linestyle="none", marker=marker,
                markersize=7, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.85,
                label=f"{label} · {budget_text(budgets[label])}")
        side = -1 if series[0] > 0.72 * xmax else 1
        ax.annotate(label, (series[0], offset), xytext=(side * 7, 0), textcoords="offset points",
                    ha="right" if side < 0 else "left", va="center", fontsize=8, color=INK)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(length=0, pad=7, colors=MUTED)
    ax.set_xlabel("平均真实交付数（单 / 回合）", fontproperties=font, color=INK, labelpad=8)
    fig.legend(loc="upper left", bbox_to_anchor=(0.07, 1 - 0.97 / height), ncol=3, frameon=False,
               borderaxespad=0, prop=font, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    note(0.51 / height, "每种方法仅有 1 个训练种子；这里只比较所示检查点，不据此归因。")
    note(0.27 / height, f"来源：{source.name} · split={split} · robots={ROBOTS} · 精确值见同目录 CSV", 9)
    fig.savefig(png, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="path to a completed episodes.csv")
    parser.add_argument("--split", choices=MAP_COUNTS, help="defaults to test if present, otherwise validation")
    parser.add_argument("--font", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
                        help="local CJK font file (default: Windows Microsoft YaHei)")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("supply a local Chinese font file with --font")
    try:
        split, maps, episodes, budgets, values = summarize(args.episodes, args.split)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    png = args.episodes.with_name("transfer_by_map.png")
    table = png.with_suffix(".csv")
    plot(png, args.episodes, split, maps, episodes, budgets, values, FontProperties(fname=args.font))
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "robots", "map", "label", "training_steps", "episodes", "mean_deliveries_per_episode"])
        for i in maps:
            for label, _, _ in SERIES:
                writer.writerow([split, ROBOTS, i, label, budgets[label], episodes, values[label][i]])
    print(f"Wrote {png} and {table}")


if __name__ == "__main__":
    main()
