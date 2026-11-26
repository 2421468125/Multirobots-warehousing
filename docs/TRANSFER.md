# 跨地图与变规模仓储实验

**研究问题**：不重新训练，同一组权重能否在未见过的可达仓库里继续送货？单独测试地图变化和机器人数变化。目标不是保证所有手绘地图都有效（例如被墙封死的交付点不可能完成任务）。这是基于已有方法的课程实验，不把程序化地图、集合池化或势函数本身声称为原创。

## 怎么看结果、怎么演示

从项目根目录执行：

```powershell
# 看已归档的各阶段与最终评估，不重算、不写文件
Get-Content -Encoding utf8 runs/transfer-final/RESULTS.md
# 已保存的 30 万步预览（不是最终成绩）
./demo.ps1 -Config configs/transfer-preview.json
# 当前手绘五车图，用 200 万步通信链式 PPO，不重训
./demo.ps1 -Config configs/transfer-detour.json
# 完成 200 万步后，同一张未见验证图上的两种策略
./demo.ps1 -Config configs/transfer-seac.json
./demo.ps1 -Config configs/transfer-acppo.json
```

复制 [SEAC 配置](../configs/transfer-seac.json) 即可改 `n_agents`、`seed` 或 `map_index`。观察从 4 台变为 6 台时固定权重如何表现。要输入自定义地图，用 `layout` 字符串数组替换 `map_split` 和 `map_index`；`#` 是真正的墙，空车、载架都不能穿，`x` 仍是可以从底下穿过的货架，`g` 是交付点。初次演示建议从预设开始，避免把不可达地图误当成算法失败。评估时只取原始送达奖励，每个成功交付记一件；不把辅助奖励换算成货物。

要检验自己画的地图，而不是只看一个演示种子：

```powershell
./.venv/Scripts/python.exe training/score_map_config.py --config configs/transfer-detour.json --episodes 16 --seed 81000 --out runs/my-map-eval.csv
```

历史手绘演示（不是当前 `transfer-detour` 配置）：训练只用过 2、3、4 台的 SEAC 30 万步快照直接控制 6 台；16 个回合平均 **22.25 单/500 步**，16/16 回合均有真实交付。[原始 CSV](../runs/transfer-final/handdrawn-6robots-seac-300k.csv)。[同一场景的实测界面截图](../runs/transfer-final/handdrawn-dashboard.png)。这是额外演示，不代表所有手绘图的平均成绩。

## 三项改动

1. **从绝对位置到相对任务表示。** 每台车有 60 个输入：车身坐标系内 3×3 邻域 × 6 类特征（墙/边界、他车、货架、被请求的架子、交付点、储位），再加 3 个任务阶段、目标是否存在及其前后/左右位移。调度器根据当前订单和地图挑选可达目标：空车找被请求货架，载着请求货架找工作站，其余载架找空储位。**这不是只用局部传感器的策略**：执行时需要当前订单和地图；但不提供专家动作、未来订单或下一步路线。[特征实现](../training/transfer_features.py)
2. **固定宽度编码不同数量的机器人。** SEAC 变体使用两个交替分配的独立策略角色，池化队友特征，再通过行为策略的重要性比值共享经验，不是把同一个 A2C 网络叫作 SEAC。链式 PPO 变体依次采样当前各机器人的动作，后续位置读取前序动作消息的池化表示，critic 汇总全队观测；动作仍然一起交给仿真器。它保留 PPO 裁剪和链式优势估计，但**使用实际前序动作通信，不是原 ACPPO 的分散式信念网络复现**。链有顺序，池化不意味着整个策略对任意重排不变。折扣和 GAE 衰减按物理步施加一次。[模型与损失](../training/transfer_models.py)
3. **仅训练时做势函数奖励塑形。** `r_train = r_delivery + β(0.99 × Φ(next) − Φ(now))`，本轮 β=1；真实回合终止时下一势函数取零，普通 rollout 切段不清零。势函数按取货、送货和还架分阶段，用考虑墙/静止货架的路程评价接近程度。不额外奖励反复举起、放下货架。训练日志把原始交付和塑形回报分开；学习变快是实验问题，不是理论承诺。

## 同预算独立测试（已完成）

三份策略各训练 200 万个环境步后冻结，不在测试图上继续学习。12 张未见测试图，各跑 4 个相同种子的 500 步回合：固定图旧 SEAC 平均交付 **0.60** 单（18/48 回合有交付）；多图 SEAC **31.31** 单、通信链式 PPO **31.44** 单（均 48/48）。按每张图的均值，两种新策略各自都在 12/12 张图上胜过旧基线；两种变体之间的 0.13 单差异不足以判定谁更好。

增大地图时表现下降：4 台机器人在 4 张压力图 × 4 回合上，两种变体均值为 **9.06 / 10.63** 单，旧基线为 **0**。相同压力图改用训练没见过的 **6 台**，无需重训即可达到 **17.25 / 19.19** 单，且均有 16/16 个非零交付回合；原基线不支持 6 台。比较团队数变化时，以上是团队总量而非每台效率。

**冷启动没有得到一致结论。** 固定其他条件的 5 万步多图短程对照中，32 个验证回合的平均交付：SEAC 不塑形/塑形均为 **0.125**；链式 PPO 从 **0.188** 到 **0.313**。数据支持本轮两套组合改善跨图交付，不足以声称势函数本身普遍加速。

[最终逐图图表](../runs/transfer-final/final-test/transfer_by_map.png) · [逐回合实测](../runs/transfer-final/final-test/episodes.csv) · [消融数据](../runs/transfer-final/ablation-validation/summary.csv) · [完整汇总](../runs/transfer-final/RESULTS.md)

## 30 万步阶段结果

在 8 张未参与训练的验证图上，各跑同样的 4 个 500 步回合（每策略 32 回合、4 台车）。旧 SEAC 固定图 200 万步的平均值为 **0.53 单**，多图 SEAC 30 万步为 **5.53 单**，多图链式 PPO 30 万步为 **9.22 单**。这是验证集阶段结果，不是 200 万步同预算独立测试，也不单独证明势函数加速。[逐回合原始数据](../runs/transfer-final/mid-validation/episodes.csv) · [可用于 PPT 的逐图对照](../runs/transfer-final/mid-validation/transfer_by_map.png) · [逐图数值表](../runs/transfer-final/mid-validation/transfer_by_map.csv)。

## 可比较的实验

- **地图**：32 张训练图、8 张验证图、12 张同分布独立测试图、4 张较大压力图。按实际布局检查无重复；生成图中通道连通且每个储位可从通道进出。地图随机性与机器人起点、订单随机性独立。生成器和障碍物动力学见 [transfer_env.py](../training/transfer_env.py)。
- **预算**：两个变体各 2,000,000 个联合环境步（不是每机器人步数），训练种子 7，8 个环境，20 步 rollout，训练团队按回合在 2、3、4 台之间轮换。每 50,000 步保存策略权重。新实验的快照用于回放/评估，不是包含优化器的完整断点。原版 SEAC 的历史长作业独立保存，现按课程算力约束在 2850 万步暂停。
- **基线**：旧 SEAC 用其固定论文地图上训练到 **2,000,000 步**的快照，不取作者权重，不挑分数最高的一份。评估在统一 v2 物理规则下进行，`source` 还原旧训练图的几何；`train` 特指生成器的第 0 张训练图。主对比固定 4 台。6 台时旧网络不支持，用“不适用”而非填零。原基线的输入、通信、训练种子与新方法不同，所以它只能比较整套方案。
- **冻结测试**：不按测试成绩挑 checkpoint；使用最终步数。每张测试图 4 个配对回合，每回合 500 步。另在同一批大图上分别用 4、6 台，区分地图尺度和人数外推。基线未获墙输入通道，新策略获得相对目标，这些差异必须披露。
- **短程消融**：同一算法、特征、人数日程和训练种子，统一比较 50,000 步的 `多图+塑形`、`单图+塑形`、`多图+原稀疏奖励`。基于验证集只讨论早期效果，不用它声称长程一定加速。每条件仅一个训练种子；跨地图胜率不替代跨训练种子的误差估计。

交接目录 `runs/transfer-final/` 保留两种最终权重及训练指标、预览配置需要的 30 万步 SEAC、最终测试和阶段/消融原始评估表。`RESULTS.md` 是实验当时生成的静态汇总。短程消融权重、密集快照及后台日志已清理，不能靠精简目录重新执行旧报告的所有训练汇总；历史 manifest 中的原路径不改写。复做完整训练请输出到新目录，如 `./.venv/Scripts/python.exe training/overnight_transfer.py --out runs/transfer-repeat`（同预算旧基线权重已保留）。

## 依据

- [Cobbe 等，Procgen，ICML 2020](https://proceedings.mlr.press/v119/cobbe20a.html)：将训练关卡和未见测试关卡分开，而不是只换同一地图的出生点。
- [Zaheer 等，Deep Sets，NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)：共享编码器将长度不定的实体集合聚合成固定宽度。
- [Ng、Harada 和 Russell，ICML 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)：势函数差分奖励及其适用条件。
- [Christianos 等，SEAC，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/7967cc8e3ab559e68cc944c44b1cf3e8-Paper.pdf)；[Matsunaga 等，ACPO，2026](https://arxiv.org/abs/2606.30072)：分别提供经验共享和链式策略优化的算法依据。
