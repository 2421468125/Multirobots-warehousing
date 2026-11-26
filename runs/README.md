# 交接索引：要看什么结果，加载哪份权重

先读[中期报告](../docs/MIDTERM.md)。演示在根目录执行 `./demo.ps1 -Config configs/配置名.json`。最后一个联合环境步的 `final.pt` 是一项训练的终点，并不自动表示论文的最终成绩，也不一定含优化器。

| 需要 | 当前入口 | 为什么留 |
|---|---|---|
| 教学演示／配对验证 | [mini-160k-s0](mini-160k-s0/)；`demo-mini` | 5×5 初始和 16 万步最终策略、32 回合 CSV、截图和指标 |
| 作者权重复测 | [author-small](author-small/)；`author-small` | 作者 small 权重及 100 回合独立结果，不是自训 |
| 固定图原基线 | [paper-tiny-s0](paper-tiny-s0/)；`paper-tiny` | 演示配置加载 `step_28000000.pt`（2800 万步）；`step_2000000.pt` 是跨图比较用的同预算权重；`resume.pt` 才是 2850 万步的训练断点，不要当演示模型加载 |
| 标准 v2 短训 | [standard-500k-s0](standard-500k-s0/)；`standard` | 保留已有演示，初始/最终策略配套，不能与 v1 论文目标混算 |
| 跨图、变人数主实验 | [transfer-final](transfer-final/)；`transfer-seac`、`transfer-acppo` | 两份 200 万步最终权重和预览配置用的 30 万步 SEAC。[最终逐回合 CSV](transfer-final/final-test/episodes.csv)、[阶段/消融成绩](transfer-final/RESULTS.md) |
| 拥堵从零筛选 | [traffic-v2-screen](traffic-v2-screen/)；`traffic-v2-baseline`、`traffic-v2` | 主实验汇总、底层计数、源码/协议、审计和图；只留 `000`、`111` 两个演示模型。[对照表](traffic-v2-screen/RESULTS.md) |
| 实用的拥堵策略 | [traffic-v2-refine](traffic-v2-refine/)；`traffic-refined` | 同父模型的 `000` 和 `111` 各微调 8 万步；[分子分母与比较结果](traffic-v2-refine/comparison.csv)。驿站也用 `111/final.pt`，不另复制模型 |
| 外部到单驿站 | [parcel-station](parcel-station/)；`station-easy`、`station-hard` | 两张图各 3 个种子的逐回合 CSV 和运行截图，无驿站专训权重 |

## 清理边界

交接时，清理前的 561 个运行文件中移除了 464 个（约 24.95 MiB），模型类 `.pt` 文件从 197 个减到 21 个。移除的是六个冒烟/试跑目录、短程 `*-fixed` / `*-sparse` 模型目录、重复评估副本、临时日志和不再引用的中间快照。没有为清理而重训或重算历史成绩。

保留了 14 个演示配置的全部依赖；保留论文预算脚本使用的 100–500 万步整百万节点、最近的 2800 万步评估快照、以及完整恢复所需的 `resume.pt`、`metrics.jsonl` 和 `baseline.pt`。并非所有历史训练时刻都可再回放；短程消融和筛选中未保留的模型可以核查当时评估记录，但精确重放须另行训练。不要把归档的 `manifest.json` 当作当前批处理配置跑：它们故意保留当时的路径和哈希，旧 `runs/transfer-night/` 对应现在的 `runs/transfer-final/`。要重做实验，请向一个新目录写入。
