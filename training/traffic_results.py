"""Summarize completed ACPPO frozen evaluations (design §6.2–6.3)."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


STAGES = {
    "warm-validation": ("validation", "冷启动验证"),
    "final-validation": ("validation", "最终权重验证"),
    "primary-test": ("test", "主比较（N=4、Q=4）"),
    "low-NQ": ("test", "低车数与低订单诊断"),
    "stress": ("stress", "大图压力与人数外推"),
    "corridor": ("corridor", "单宽与双宽会车片段"),
}
SCENE = ("stage", "split", "training_steps", "modules", "N", "Q")
IDENTITY = (*SCENE, "training_seed", "map", "layout_sha256", "episode_seed", "action_seed")
WIDTHS = ("0", "1", "2_3", "4")
COUNTS = (
    "steps", "deliveries", "robot_steps", "forward", "eligible", "blocked", "repeat", "noop",
    "turn", "toggle_load", "intent_opportunities", "intent_forward", "distant_visible",
    "distant_blocked", "wait_candidates", "wait_success", "pickup_target_steps",
    "shared_pickup_target_steps", "pickup_events", "pickup_robot_window_sum",
    "pickup_shelf_window_sum", "pickup_window_count",
    *(f"width_{w}_{c}" for w in WIDTHS for c in
      ("robot_steps", "eligible", "blocked", "noop", "wait_candidates", "wait_success")),
)
# Both tables are built from sums, never by averaging the evaluator's episode ratios.
RATES = {
    "deliveries_per_500": ("deliveries", "steps", 500),
    "deliveries_per_robot": ("deliveries", "robots", 1),
    "nonzero_delivery_episode_rate": ("nonzero_delivery_episodes", "episodes", 1),
    "conflict_rate": ("blocked", "forward", 1),
    "blocked_per_eligible": ("blocked", "eligible", 1),
    "repeat_per_100_robot_steps": ("repeat", "robot_steps", 100),
    "noop_rate": ("noop", "robot_steps", 1),
    "forward_rate": ("forward", "robot_steps", 1),
    "turn_rate": ("turn", "robot_steps", 1),
    "toggle_load_rate": ("toggle_load", "robot_steps", 1),
    "intent_forward_rate": ("intent_forward", "intent_opportunities", 1),
    "distant_visible_rate": ("distant_visible", "robot_steps", 1),
    "distant_blocked_rate": ("distant_blocked", "distant_visible", 1),
    "useful_wait_rate": ("wait_success", "wait_candidates", 1),
    "shared_pickup_target_rate": ("shared_pickup_target_steps", "pickup_target_steps", 1),
    "mean_pickup_robots_per_window": ("pickup_robot_window_sum", "pickup_window_count", 1),
    "mean_pickup_shelves_per_window": ("pickup_shelf_window_sum", "pickup_window_count", 1),
    **{f"width_{w}_{rate}": (f"width_{w}_{num}", f"width_{w}_{den}", 1)
       for w in WIDTHS for rate, num, den in (
           ("blocked_per_eligible", "blocked", "eligible"), ("noop_rate", "noop", "robot_steps"),
           ("useful_wait_rate", "wait_success", "wait_candidates"),
       )},
}
FIRST_DELIVERY = ("first_delivery_censored_episodes", "first_delivery_step_mean_observed")
SUMMARY_FIELDS = (*SCENE, "training_seeds", "maps", "episodes", "robots", *COUNTS,
                  "nonzero_delivery_episodes", *FIRST_DELIVERY, *RATES)
EXITS = ("corridor_robot0_exit_step", "corridor_robot1_exit_step", "corridor_both_exit_step")
CORRIDOR_FIELDS = ("corridor_width", "corridor_completed_episodes", "corridor_completion_rate",
                   *(f"{field}_mean_completed" for field in EXITS))
EFFECT_FIELDS = ("effect", "contrast", "metric", "scope", "training_steps", "training_seed", "mean", "sample_sd",
                 "maps_used", "maps_total", "paired_episodes", "seeds_used", "seeds_total")
THROUGHPUT = "deliveries_per_500"
BLOCKING = "blocked_per_eligible"
REPEAT = "repeat_per_100_robot_steps"
MECHANISMS = {
    "V": ("distant_visible_rate", "distant_blocked_rate", *(k for k in RATES if k.startswith("width_"))),
    "I": ("intent_forward_rate",),
    "C": (BLOCKING, REPEAT, "noop_rate", "useful_wait_rate", "shared_pickup_target_rate",
          "mean_pickup_robots_per_window", "mean_pickup_shelves_per_window"),
}


def _key(row, fields):
    return tuple(row[f] for f in fields)


def _group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[_key(row, fields)].append(row)
    return groups


def _read_episodes(out, evaluations):
    rows, seen = [], set()
    modules = {f"{i:03b}" for i in range(8)}
    required = (set(IDENTITY) - {"stage"}) | {"steps", "deliveries"}
    integers = ("training_steps", "training_seed", "N", "Q", "episode_seed", "action_seed", "steps", "deliveries")
    for stage, directory in evaluations:
        # The full run has intermediate validation checkpoints in addition to the named stages.
        if stage in STAGES:
            split = STAGES[stage][0]
        elif stage.startswith("validation-") and stage.removeprefix("validation-").isdigit():
            split = "validation"
        else:
            raise ValueError(f"Unknown evaluation stage: {stage!r}")
        directory = Path(directory).resolve()
        trace = directory / "trajectories.jsonl"
        trace_ref = trace.relative_to(out) if trace.is_relative_to(out) else trace
        source = directory / "episodes.csv"
        with source.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if missing := required - set(reader.fieldnames or ()):
                raise ValueError(f"{source}: missing columns {sorted(missing)}")
            trace_file = trace_ref.as_posix() if trace.is_file() else None
            start = len(rows)
            for raw in reader:
                row = {**raw, "stage": stage, "trajectory_file": trace_file}
                if (row["split"] != split or row["modules"] not in modules
                        or not row["map"] or not row["layout_sha256"]):
                    raise ValueError(f"{source}:{reader.line_num}: invalid split, modules, map or layout hash")
                try:
                    row.update({field: int(row[field]) for field in integers})
                    if stage == "corridor":
                        row["corridor_width"] = int(row["corridor_width"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{source}:{reader.line_num}: invalid numeric episode field") from error
                episode = _key(row, (*SCENE, "training_seed", "map", "episode_seed"))
                if episode in seen:
                    raise ValueError(f"{source}:{reader.line_num}: duplicate evaluation episode {episode}")
                seen.add(episode)
                rows.append(row)
            if len(rows) == start:
                raise ValueError(f"{source}: no evaluation episodes")
    return rows


def _int_values(rows, field):
    return [int(row[field]) for row in rows if row.get(field) not in (None, "")]


def _total(rows, field):
    values = _int_values(rows, field)
    return sum(values) if len(values) == len(rows) else None


def _ratio(num, den, scale=1):
    return scale * num / den if num is not None and den else None


def _mean(values):
    return mean(values) if values else None


def _aggregate(rows):
    observed = [r for r in rows if r.get("first_delivery_censored") != "1"]
    first_deliveries = _int_values(observed, "first_delivery_step")
    counts = {name: _total(rows, name) for name in COUNTS}
    counts.update(
        episodes=len(rows), robots=sum(row["N"] for row in rows),
        training_seeds=len({row["training_seed"] for row in rows}),
        maps=len({_key(row, ("map", "layout_sha256")) for row in rows}),
        nonzero_delivery_episodes=sum(row["deliveries"] > 0 for row in rows),
        first_delivery_censored_episodes=_total(rows, "first_delivery_censored"),
        first_delivery_step_mean_observed=_mean(first_deliveries),
    )
    return {**counts, **{name: _ratio(counts[num], counts[den], scale)
                        for name, (num, den, scale) in RATES.items()}}


def _summaries(episodes, corridor=False):
    fields = (*SCENE, "corridor_width") if corridor else SCENE
    groups = _group((row for row in episodes if (row["stage"] == "corridor") == corridor), fields)
    for key, rows in sorted(groups.items()):
        result = {**dict(zip(fields, key)), **_aggregate(rows)}
        if corridor:
            complete = [row for row in rows if row.get("corridor_complete") == "1"]
            completed = _total(rows, "corridor_complete")
            result.update(deliveries_per_500=None, corridor_completed_episodes=completed,
                          corridor_completion_rate=_ratio(completed, len(rows)))
            result.update({f"{field}_mean_completed": _mean(_int_values(complete, field)) for field in EXITS})
        yield result


def _contrasts():
    yield "full_vs_000", (("111", "000"),), 1, (THROUGHPUT, BLOCKING, REPEAT)
    for i, factor in enumerate("VIC"):
        bit = 4 >> i
        pairs = tuple((f"{low | bit:03b}", f"{low:03b}") for low in range(8) if not low & bit)
        yield f"{factor}_independent", pairs[:1], 1, (THROUGHPUT,)
        yield f"{factor}_removed_from_full", pairs[-1:], 1, (THROUGHPUT,)
        yield f"{factor}_main", pairs, 4, (THROUGHPUT, *MECHANISMS[factor])
    yield "VxI_C0", (("110", "100"), ("000", "010")), 1, (THROUGHPUT,)
    yield "VxI_C1", (("111", "101"), ("001", "011")), 1, (THROUGHPUT,)


def _paired_effects(episodes):
    primary = [r for r in episodes if r["stage"] == "primary-test" and (r["N"], r["Q"]) == (4, 4)]
    if not primary:
        return []
    budgets = {r["training_steps"] for r in primary}
    if len(budgets) != 1:
        raise ValueError(f"Primary test checkpoints must share a training step count; got {sorted(budgets)}")
    matched = {}
    reference_modules = None
    for (seed,), rows in sorted(_group(primary, ("training_seed",)).items()):
        cells = {bits: cell for (bits,), cell in sorted(_group(rows, ("modules",)).items())}
        if reference_modules is None:
            reference_modules = set(cells)
        elif set(cells) != reference_modules:
            raise ValueError(f"Primary test module coverage differs between training seeds (seed {seed})")
        maps = _group(rows, ("map",))
        for (map_id,), group in maps.items():
            if len({r["layout_sha256"] for r in group}) != 1:
                raise ValueError(f"Primary test seed {seed}: inconsistent layout hash for map {map_id}")
        reference = None
        for bits, cell in cells.items():
            coverage = {_key(r, ("map", "layout_sha256", "episode_seed", "action_seed")) for r in cell}
            if reference is None:
                reference = coverage
            elif coverage != reference:
                raise ValueError(f"Primary test seed {seed} modules {bits}: mismatched map/layout/seed coverage")
        matched[seed] = {
            bits: {map_id: _aggregate(group) for (map_id,), group in _group(cell, ("map",)).items()}
            for bits, cell in cells.items()
        }

    effects = []
    for name, pairs, divisor, metrics in _contrasts():
        if not all(bits in reference_modules for pair in pairs for bits in pair):
            continue  # Explicit subset of the eight cells, so this contrast is not estimable.
        formula = "+".join(f"({on}-{off})" for on, off in pairs)
        if divisor != 1:
            formula = f"({formula})/{divisor}"
        for metric in metrics:
            effect = dict(effect=name, metric=metric, contrast=formula, training_steps=next(iter(budgets)))
            seed_values = []
            for seed, cells in matched.items():
                reference = cells[pairs[0][0]]
                values, n_paired = [], 0
                for map_id in sorted(reference):
                    terms = [(cells[on][map_id][metric], cells[off][map_id][metric]) for on, off in pairs]
                    if any(a is None or b is None for a, b in terms):
                        continue
                    values.append(sum(a - b for a, b in terms) / divisor)
                    n_paired += reference[map_id]["episodes"]
                estimate = _mean(values)
                if estimate is not None:
                    seed_values.append(estimate)
                effects.append(dict(**effect, scope="training_seed", training_seed=seed, mean=estimate,
                                    maps_used=len(values), maps_total=len(reference), paired_episodes=n_paired))
            effects.append(dict(**effect, scope="across_seeds", mean=_mean(seed_values),
                                sample_sd=stdev(seed_values) if len(seed_values) > 1 else None,
                                seeds_used=len(seed_values), seeds_total=len(matched)))
    return effects


METRIC_ZH = {
    THROUGHPUT: "团队交付/500 步", BLOCKING: "受阻/可前进", REPEAT: "重复受阻/100 机器人步",
    "noop_rate": "等待率", "useful_wait_rate": "有效等待/候选", "distant_visible_rate": "远处可见率",
    "distant_blocked_rate": "远处可见时受阻率", "intent_forward_rate": "遇意图冲突仍前进比例",
    "shared_pickup_target_rate": "取货目标重合率", "mean_pickup_robots_per_window": "每窗口真实取货的不同车数",
    "mean_pickup_shelves_per_window": "每窗口真实取货的不同货架数",
}


def _metric_label(metric):
    for width in WIDTHS:
        prefix = f"width_{width}_"
        if metric.startswith(prefix):
            return f"宽度 {width.replace('_', '–')}：{METRIC_ZH[metric.removeprefix(prefix)]}"
    return METRIC_ZH[metric]


def _fmt(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+.4f}" if signed else f"{value:.4f}" if isinstance(value, float) else str(value)


def _table(headers, rows):
    def line(values):
        return "| " + " | ".join(_fmt(v) for v in values) + " |"
    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def _report(summary, effects, corridor):
    lines = ["# ACPPO 冻结评估结果", "",
             "`000` 是同预算的本协议基线：仍启用共同的冷启动筛选、备选订单提示和基础塑形，不是旧稀疏奖励模型。"
             "主测试沿用旧模型评估时同一组未参与训练的地图；筛选版可只取协议地图的子集。", "",
             "这是当前训练预算与样本上的相对证据，不作显著性检验；一个训练种子不能估计种子间波动。"
             "表中 `—` 表示没有可定义的数值，不等于零。先累加分子和分母再算比率。"
             "首单步数只平均已送达回合，未送达回合按其实际步数右删失，不当作送达。", ""]
    groups = _group(summary, ("stage",))
    order = ("warm-validation", *sorted(s for (s,) in groups if s.startswith("validation-")),
             "final-validation", "primary-test", "low-NQ", "stress")
    for stage in order:
        if (stage,) not in groups:
            continue
        _, label = STAGES.get(stage, ("validation", f"中间权重验证（{stage.removeprefix('validation-')} 步）"))
        lines += [f"## {label}", ""]
        if stage == "warm-validation":
            lines += ["使用未筛选的 validation 初态评估冷启动，不沿用训练时的初态筛选。", ""]
        if stage == "low-NQ":
            lines += ["诊断密度时固定 Q 比较 N=2 与 N=4（Q=4 的 N=4 见主表）；跨 N/Q 只按布局和种子区组比较。", ""]
        headers = ("权重步数", "VIC", "N/Q", "种子数", "地图数", "回合数", "交付总数", "交付/500 步",
                   "交付/车", "受阻/可前进", "重复受阻/100 机器人步", "等待率", "非零交付率", "首单步（已送达）", "首单删失回合")
        lines += _table(headers, ((r["training_steps"], r["modules"], f"{r['N']}/{r['Q']}",
                                   r["training_seeds"], r["maps"], r["episodes"], r["deliveries"], r[THROUGHPUT],
                                   r["deliveries_per_robot"], r[BLOCKING], r[REPEAT], r["noop_rate"],
                                   r["nonzero_delivery_episode_rate"], r[FIRST_DELIVERY[1]], r[FIRST_DELIVERY[0]])
                                  for r in groups[(stage,)]))

    lines += ["## 主比较配对效应", "",
              "同一训练种子内匹配地图、布局哈希、回合种子和动作种子。按地图汇总计数后计算差值，地图等权，"
              "再对训练种子等权。若某地图的任一对照项分母为零，该地图不计入相应效应；表内标明实际地图数。"
              "标准差是训练种子间的样本标准差。移除比较用 `111 − 移除后组`，不是反向差值。", ""]
    by_effect = _group(effects, ("effect", "metric"))
    labels = {"full_vs_000": "完整方法", "VxI_C0": "V×I（C 关）", "VxI_C1": "V×I（C 开）",
              **{f"{factor}_{suffix}": f"{factor} {zh}" for factor in "VIC" for suffix, zh in
                 (("independent", "独立贡献"), ("removed_from_full", "完整组合中的边际贡献"), ("main", "平均主效应"))}}
    missing = [labels[name] for name, *_ in _contrasts() if (name, THROUGHPUT) not in by_effect]
    if missing:
        lines += ["主测试缺少所需组别或场景，以下配对效应未估计：" + "、".join(missing) + "。", ""]
    full = by_effect.get(("full_vs_000", THROUGHPUT))
    if full and full[-1]["seeds_used"] == full[-1]["seeds_total"] == 3 and all(r["mean"] > 0 for r in full[:-1]):
        lines += ["完整方法的吞吐量在三个训练种子上均有提升。", ""]
    for name in ("full_vs_000", "C_main"):
        if (name, THROUGHPUT) not in by_effect:
            continue
        delivery = by_effect[name, THROUGHPUT][-1]["mean"]
        block = by_effect[name, BLOCKING][-1]["mean"]
        repeat = by_effect[name, REPEAT][-1]["mean"]
        tradeoff = " 减少重试，付出了吞吐代价。" if repeat is not None and delivery is not None and repeat < 0 and delivery < 0 else ""
        lines += [f"{labels[name]}：每 500 步交付差 {_fmt(delivery, True)}，受阻率差 {_fmt(block, True)}，"
                  f"每 100 机器人步的重复受阻差 {_fmt(repeat, True)}。{tradeoff}", ""]
    if effects:
        lines += _table(("比较", "配对式", "指标", "种子: 差值（地图数）", "种子均值", "样本标准差", "有效种子数"),
                        ((labels[name], rows[-1]["contrast"], _metric_label(metric),
                          "；".join(f"{r['training_seed']}: {_fmt(r['mean'], True)} ({r['maps_used']}/{r['maps_total']})"
                                   for r in rows[:-1]),
                          _fmt(rows[-1]["mean"], True), rows[-1]["sample_sd"],
                          f"{rows[-1]['seeds_used']}/{rows[-1]['seeds_total']}")
                         for (name, metric), rows in by_effect.items()))
    lines += ["不能只靠受阻下降判定拥塞改善：也要看吞吐、前进和等待。V 的远处可见与宽度分层描述策略实际访问的状态，"
              "各宽度下的样本量和原始计数见 `summary.csv`。I 的冲突机会离线统计，包含 I 关闭组。"
              "C 的目标重合、每 25 步窗口的真实取货覆盖和等待是行为证据，不能拆成各自的因果效应；"
              "有效等待仅指伴随队友推进。", ""]
    if corridor:
        lines += ["## 单宽与双宽会车片段", "",
                  "协议要求两版使用相同动作种子；80 步内未双向完成的样本仍计入受阻和等待总数。"
                  "通过步数只平均双方都完成的样本。轨迹仍保存于原评估目录，见 `episodes.csv` 的 `trajectory_file`。"
                  "手绘小图只作行为演示，不决定模块优劣。", ""]
        lines += _table(("权重步数", "VIC", "通道宽度", "完成/总数", "完成率", "车 0 通过步", "车 1 通过步",
                         "双方通过步", "受阻次数", "NOOP 次数"),
                        ((r["training_steps"], r["modules"], r["corridor_width"],
                          f"{_fmt(r['corridor_completed_episodes'])}/{r['episodes']}", r["corridor_completion_rate"],
                          *(r[f"{field}_mean_completed"] for field in EXITS), r["blocked"], r["noop"])
                         for r in corridor))
    return "\n".join(lines).rstrip() + "\n"


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(out: Path, evaluations: list[tuple[str, Path]]):
    """Write root CSVs and RESULTS.md from explicitly listed, completed evaluation directories."""
    out = Path(out).resolve()
    episodes = _read_episodes(out, evaluations)
    summary = list(_summaries(episodes))
    corridor = list(_summaries(episodes, corridor=True))
    effects = _paired_effects(episodes)
    report = _report(summary, effects, corridor)
    fields = list(dict.fromkeys((*IDENTITY, *(field for row in episodes for field in row))))
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "episodes.csv", fields, episodes)
    _write_csv(out / "summary.csv", SUMMARY_FIELDS, summary)
    _write_csv(out / "paired_effects.csv", EFFECT_FIELDS, effects)
    _write_csv(out / "corridor_summary.csv", (*SUMMARY_FIELDS, *CORRIDOR_FIELDS), corridor)
    (out / "RESULTS.md").write_text(report, encoding="utf-8")
