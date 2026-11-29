# 多机器人仓库：让机器人把货架送到人面前

四台机器人共享一个仓库，各自根据局部观测决定等待、前进、转向或装卸货架。项目用 **SEAC（共享经验 Actor-Critic）** 训练策略：机器人除了从自己的轨迹学习，也利用队友的经验。核心问题是：在通道有限、订单不断补充的情况下，团队在 **500 个仿真步**内能送达多少个被请求的货架？

**中期交接入口：** [Word 中期报告](docs/MIDTERM.docx) · [PDF 阅读版](docs/MIDTERM.pdf) · [正文与源码链接](docs/MIDTERM.md) · [保留的运行结果与权重](runs/README.md)。新接手先看报告第六节，复核改进幅度看第四节。

**从 Git 接手：** 克隆时加 `--recurse-submodules`；若已普通克隆，在根目录运行 `git submodule update --init --recursive`。然后按[环境说明](docs/SEAC-QUICKSTART.md#环境)创建本地 `.venv`；需要论文 v1 演示时再执行 `./.venv/Scripts/python.exe training/setup_paper_env.py`。当前交接用的权重、CSV 和报告已入库，新产生的 `runs/` 文件默认忽略。要保留新结果，请仅对选定文件用 `git add -f -- <文件>`，不要强制添加整个运行目录。

## 先看一次真实运货

在工作区根目录打开 PowerShell 7，运行：

```powershell
./demo.ps1
```

浏览器打开后点 **播放**。左侧是机器人和货架，右侧是实时送货率、移动速度、订单延迟和移动冲突率。可暂停、单步、重置，或下载当前回合的 CSV。播放速度只影响观看速度，不影响按仿真步计算的指标。演示加载已有权重，在本机 CPU 上实时推理，不需要临时训练或连接外部服务。首次在新机器运行，请先按[安装与运行手册](docs/SEAC-QUICKSTART.md#环境)准备 uv 环境和所用权重。

![教学地图实测画面：左侧是四台机器人，右侧是交付指标和滚动送货率](runs/mini-160k-s0/dashboard.png)

## 为什么机器人能“走进”货架？

这是**货到人拣选**，不是机械臂逐件抓货。可以把机器人想成一台矮扁的顶升小车，把货架想成底部留有通行空间的移动架。俯视图把不同高度画在同一格：机器人和货架重叠时，小车其实在架子**下面**。

| 画面里看到的事 | 对应的作业动作 |
|---|---|
| 空车穿过货架，或者停在高亮货架上 | 空车可以从架底通过；停到目标架正下方后，才能把整架顶起来。 |
| 原储位空了，机器人带着货架移动 | 货架跟着机器人走，并没有消失。载架后不能穿过另一个停放的货架。 |
| 到达交付点，原货架的订单高亮消失 | 相当于工作站完成了一次拣选。仿真省略人工取货过程，记一次交付；架子仍在车上。原版仓库立即补单，独立驿站则按时间表到单。 |
| 机器人又把架子运走 | 它要找空储位放下货架，才能再搬下一架。**不必放回原储位。** |

因此，演示中的“送一单”是**一个被请求的货架到站一次**，不是机器人抓起了一件商品。移动很快也不一定送得多，所以界面把“每台机器人每步走几格”和“团队每百步送几单”分开显示。

## 换地图，不改代码

| 场景 | 启动命令 | 适合看什么 |
|---|---|---|
| 5×5 教学仓库 | `./demo.ps1` | 本机从零训练的策略，适合讲解完整运货循环 |
| 10×20 论文仓库 | `./demo.ps1 -Config configs/author-small.json` | 作者发布的权重在论文时期 v1 环境中的表现 |
| 10×11 论文仓库 | `./demo.ps1 -Config configs/paper-tiny.json` | 本机重训的阶段权重；以界面上的训练步数为准 |
| 自定义仓库 | `./demo.ps1 -Config configs/custom-orders.json` | 指定地图、机器人起点与朝向、首批订单，观察现有策略的迁移表现 |

在 [configs/](configs/) 内复制一份 [custom-orders.json](configs/custom-orders.json) 就能改场景。`layout` 从上往下画地图：`.` 是通道，`x` 是初始货架，`g` 是交付点；`[x,y]` 从左上角的 `[0,0]` 算起。`initial_robots` 决定机器人从哪里出发，`initial_requests` 指定首批要送的**货架**，不指定由哪台机器人接单。`checkpoint` 相对于该 JSON 文件定位。自定义布局使用 v2 环境；不要把迁移成绩当作论文基准成绩。

## 独立场景：按时间到单的包裹驿站

```powershell
./demo.ps1 -Config configs/station-easy.json   # 成排货架，宽通道通往集中柜台
./demo.ps1 -Config configs/station-hard.json   # 不规则平面，进出柜台共用一格宽门口
```

两图共用一份[可编辑订单表](configs/station/orders/weekday.json)，送一单不会自动生成下一单。货架可以换位：**只能放到地图最初标为 `x` 且已腾空的储位，不按架号归还**。在界面上对照「已交付」与「已归位」，就能区分柜台取件和机器人把架子放下这两个时刻。两图用同一份已有策略，不是驿站专训模型。见[地图尺寸、策略输入、改订单与实测](docs/PARCEL-STATION.md)。

## 实验结果怎么看

- **教学场景**：同一组 32 个测试回合，训练前平均 **4.31** 单，训练 16 万步后 **37.53** 单。这验证了训练流程，不是论文地图的分数。[逐回合数据](runs/mini-160k-s0/eval.csv)
- **作者权重复测**：10×20 仓库，100 回合实测平均 **22.29** 单/回合。[论文表 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/7967cc8e3ab559e68cc944c44b1cf3e8-Paper.pdf)报告 **23.96 ± 1.92**；论文的误差来自五个训练种子，本地复测是一份发布权重，二者不能当作同一次实验。[原始数据](runs/author-small/eval100.csv)
- **受限预算下的论文基线**：10×11 仓库的论文目标为 4000 万步，论文报告的 **45.11 ± 2.90** 不是本机成绩。历史长训练已在 **2850 万步**保存并暂停。`./train_paper.ps1 -Seed 0` 默认只用 100 万步预算，优先复用对应历史快照作评估，绝不自动续跑到 4000 万。[复现协议与断点说明](docs/SEAC-QUICKSTART.md#原论文的训练与评估)

## 课程扩展：换地图、加墙、变更机器人数

在 32 张程序生成的地图上训练两个变体：用相对目标与队友池化的 SEAC、传递前序动作的链式 PPO。训练时用势函数改善稀疏反馈，但最终成绩只数真送达。新配置支持不可穿越的 `#` 墙；用独立布局以及 6 台机器人检验泛化。这里的链式 PPO 是通信变体，不是复现原论文的信念网络。

- [实验设计、文献、消融与运行命令](docs/TRANSFER.md) · [本机阶段 / 最终结果](runs/transfer-final/RESULTS.md)
- 直接演示 200 万步权重：`./demo.ps1 -Config configs/transfer-seac.json` 或 `./demo.ps1 -Config configs/transfer-acppo.json`。在 12 张独立测试图、48 个配对回合上，旧基线与两个变体平均分别交付 **0.60 / 31.31 / 31.44 单**（每回合 500 步）。这是整套方案、单一训练种子的对照，不单独证明奖励塑形加速。[PPT 用逐图对照](runs/transfer-final/final-test/transfer_by_map.png)

## 拥堵控制：小预算配对实验

新一轮把视线和通道宽度（V）、前序占格意图（I）、订单匹配与通行势（C）分别做成开关。八组 **合计 80 万训练步**，不改变原仓库的移动或送货规则。`000` 与 `111` 用相同训练步数和自然测试起点，既比真实交付，也检查是否只是因为少动才降低了受阻率。单独从头筛选没有证明拥堵改善。追加实验从同一份 200 万步已有权重出发，两组各微调 8 万步：在五车手绘图的 8 个配对回合中，完整组比同预算基线平均多送 10.625 单，可行前进受阻率从 6.68% 降至 3.42%；单格通道对头死锁仍未解决。直接看实用候选：`./demo.ps1 -Config configs/traffic-refined.json`。见[两轮协议与运行说明](docs/TRAFFIC-SCREEN.md)、[交付与阻塞对照图](runs/traffic-v2-refine/traffic-refinement.png)、[首轮原始结果](runs/traffic-v2-screen/RESULTS.md)。

### 汇报演示：从 8 万步权重接着练，而不是重新从零开始

**现场汇报推荐 `111` 最终版。** 两组各从已有交通权重再训练 100 万联合环境步，累计每条 **308 万步**（200 万预训练 + 8 万微调 + 100 万同图续训）。保留原 8 万步版做对照，不改两个驿站预设。

五车手绘图、相同 8 个种子、每回合 500 步：`111`（视野、前车占格意图、团队协调势）从 **87.25 → 112.50 单**，可行前进受阻率 **3.42% → 1.09%**；`000` 同期从 **76.625 → 108.50 单**，受阻率 **6.68% → 2.10%**。默认演示种子 10000 的最终 `111` 送达 **120 单**。两组都在这张图上续训，不能把全部提升归功于让路机制或解释成未见图泛化；单宽会车测试均为 0/8，双宽均为 8/8。

[两份最终 checkpoint、配置和实测数据](checkpoints/traffic-demo/) · [成绩对照表](checkpoints/traffic-demo/RESULTS.md) · [权重来源和 SHA-256](checkpoints/traffic-demo/manifest.json)。只需交接这个目录，不用上传中间快照或训练日志。运行：

```powershell
./demo.ps1 -Config checkpoints/traffic-demo/111.json   # 完整组
./demo.ps1 -Config checkpoints/traffic-demo/000.json   # 同预算对照组
```

## 文件放在哪里

| 路径 | 内容 |
|---|---|
| [demo.ps1](demo.ps1) · [train_paper.ps1](train_paper.ps1) | 根目录的演示、训练入口；另保留一个供目录调整前已启动作业使用的 [评估转发脚本](paper_select.py) |
| [visualization/](visualization/) | 实时仿真、指标采集、本地 HTTP 接口、浏览器界面 |
| [training/](training/) | SEAC 训练、环境适配、权重转换、评估、曲线数据导出和显存测量 |
| [test/](test/) | 仿真一致性、断点续训回归测试，以及 GPU 训练冒烟脚本 |
| [configs/](configs/) · [runs/](runs/) | 场景配置；训练产物、检查点、日志、CSV 和截图 |
| [docs/](docs/) | 操作手册、课程要求与开题材料 |
| [upstream/seac/](upstream/seac/) · [agent-chained-policy-optimization/](agent-chained-policy-optimization/) | 两种算法的上游参考仓库；课程扩展的两份变体与原版论文评估分开记录 |
| [robotic-warehouse/](robotic-warehouse/) · [paper_env_vendor/](paper_env_vendor/) | 当前 v2 仿真环境与固定版本的 v1 仿真源码；保留各自路径，供环境安装和断点恢复使用 |

**检查安装或目录改动**（CPU，不启动长训练）：

```powershell
uv run --no-project --python .venv/Scripts/python.exe python -m unittest discover -s test -v
```

需要训练、配对评估、导出数据或调用本地 API 时，见[详细操作手册](docs/SEAC-QUICKSTART.md)。
