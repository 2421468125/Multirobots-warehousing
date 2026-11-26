# Windows 上的 SEAC 仓储验证

下文所有命令都从工作区根目录用 PowerShell 7 运行，不要切换到 `docs/`。这里区分三种结果：2020 原版 v1 仓库中的论文预算重训、作者已发布策略的独立评估、v2 教学/迁移演示。它们的地图、权重来源和成绩不能混用。

## 一条命令看实时地图

```powershell
./demo.ps1                                    # 自训教学地图；启动后点「播放」
./demo.ps1 -Config configs/author-small.json   # 作者公开的 10×20 策略，运行在原版 v1 仿真器
./demo.ps1 -Config configs/custom-orders.json  # 自定义地图、起点、方向和初始订单
./demo.ps1 -Config configs/paper-tiny.json     # 自己在论文 10×11 地图上训练的权重；看页面上的实际步数
```

每次运行会打印本地地址。按 Ctrl+C 关闭服务。[演示界面](../visualization/)实时显示地图和最近 100 步吞吐曲线，可暂停、单步、调速或下载逐步 CSV。它是真实推进环境并用策略采样动作，不是预录视频。配置文件中 `checkpoint` 相对该 JSON 定位；可在 `configs/` 内复制一份 [`custom-orders.json`](../configs/custom-orders.json) 独立编辑。`layout` 自上而下排列：`.` 通道，`x` 初始货架，`g` 交付点；`[x,y]` 从左上角 (0,0) 起。`initial_robots` 按机器人编号指定初始位置与朝向（UP/DOWN/LEFT/RIGHT），`initial_requests` 指定首批被请求的货架，不绑定某个机器人；交付后由环境随机补单。未指定的初始状态由 `seed` 生成。任意布局是 v2 功能；v1 正式训练使用论文预设。现有权重只支持与训练一致的机器人数量、观测和动作维度，换布局不保证效果。

本地接口：`GET /api/state` 取快照、`POST /api/step` 推进一步、`POST /api/reset` 按原种子重置、`GET /api/csv` 下载本回合。每个服务只有一个共享回合；不要让多个页面同时播放。`--port` 的 PowerShell 写法是 `-Port 8765`；服务只绑定 127.0.0.1。

| 指标 | 分子 / 分母 |
|---|---|
| 回合团队回报（论文主指标） | 500 个联合步内送达的被请求货架总数；每次送达仅负责的机器人 +1 |
| 平均 / 滚动送货率 | 交付数 ÷ 仿真步数 × 100；滚动值只用最近 min(100, 已运行步数) 步 |
| 平均送货延迟 | 已完成订单的「送达步 − 签发步」的平均；无交付时不报告，不把未完成订单记作零 |
| 机器人实际移动速度 | 实际移动格数 ÷ (机器人数 × 仿真步数)；与播放帧率无关 |
| 移动冲突率 | 因机器人争道等取消的前进动作 ÷ 全部前进尝试 × 100%；不把边界/静止货架计入分子 |

## 原论文的训练与评估

[NeurIPS 2020 论文](https://proceedings.neurips.cc/paper_files/paper/2020/file/7967cc8e3ab559e68cc944c44b1cf3e8-Paper.pdf)表 1：10×11、4 机器人 **45.11 ± 2.90**；10×20、4 机器人 **23.96 ± 1.92**。单位都是件/500 步回合，误差是五个独立训练种子之间的标准差。作者只发布了后一张地图的权重；本地同任务的 100 回合测试得到 **22.29 件/回合**，见 [`runs/author-small/eval100.csv`](../runs/author-small/eval100.csv)。这不是从零重训的成绩。

本机接入上游 2020 年快照 `d1c3e87` 和 Gym 0.18.0；SEAC 用现代 PyTorch 实现，保留 4 环境 × 5 步更新、两个 64 单元隐藏层及重要性加权跨机器人经验共享。旧版随机数流改为每环境独立，并将抽取候选货架按 ID 排序，仍均匀采样，但不声称逐种子复刻历史轨迹。日志中的 `seac-rware-v2-port` 是现代训练实现的标识，实际仿真版本以 `env_id` 为准。

如果在新机器准备 v1 数据，先完成下节 uv 环境安装，再执行 `./.venv/Scripts/python.exe training/setup_paper_env.py`，将 v1 环境准备到根目录的 `paper_env_vendor/`。需要作者演示权重时，再执行 `./.venv/Scripts/python.exe training/paper_weights.py`，从作者仓库 [`upstream/seac/`](../upstream/seac/) 提取权重。已准备好的本机无需重复执行。

```powershell
./train_paper.ps1 -Seed 0  # 默认 100 万步，优先只评估同预算历史快照；-Steps 上限 500 万
```

每 10 万步保留可恢复的 `resume.pt`，每 100 万步留下可单独评估的 `step_*.pt`；Ctrl+C 后重跑同一命令继续。只加载自己生成的恢复文件。`final.pt` 可能仍属于之前完成的短阶段；回放确认步数或把 JSON 的 checkpoint 换成所需里程碑。训练后，[`training/paper_select.py`](../training/paper_select.py) 在固定的 16 个验证回合上选 checkpoint（同分选较早者），再用另 100 个种子测试；这是本地预先规定的选择规则，不声称与论文未披露细节完全相同。完整五种子复验需分别跑 0–4，再对每个种子的独立测试均值求均值和标准差，而非把 500 个测试回合当作 500 次独立训练。

导出训练曲线数据（非独立测试成绩）：`./.venv/Scripts/python.exe training/paper_curve.py runs/paper-tiny-s0 --out training-curve.csv`。每个 2 万步窗口包含 40 个完整回合；可传入多个已训练种子目录，合并同一步数上的均值与标准差。

## 环境

使用 uv 管理的 CPython 3.11，不激活 Conda。仅首次安装（如根目录已有 `.venv`，跳过创建步骤）：

```powershell
uv python install 3.11.14
$py = Join-Path (uv python dir) 'cpython-3.11.14-windows-x86_64-none/python.exe'
uv venv --python $py .venv
uv pip install --python .venv/Scripts/python.exe numpy==1.26.4 gymnasium==1.4.0 pyglet==1.5.31 networkx==3.6.1 six==1.17.0
uv pip install --python .venv/Scripts/python.exe --no-deps -e ./robotic-warehouse
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

## 本机已验证的入口

- 完整流程：`./test/test_warehouse.ps1`（2000 步冒烟、10 万步标准场景短训、独立配对评估、显存采样）。
- 教学场景实时演示：

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/warehouse_eval.py --checkpoint runs/mini-160k-s0/final.pt --episodes 1 --seed 10000 --render-fps 20 --out runs/mini-160k-s0/replay.csv
```

`rware-course-mini-4ag-v0` 是自定义 5×5 短路径地图，沿用四机器人、四个请求、500 步及原始稀疏奖励。它验证学习能力，不是论文基准。可从零重训：

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/warehouse_train.py --env-id rware-course-mini-4ag-v0 --steps 160000 --seed 0 --device cuda --out runs/mini-repeat
```

## 训练和测显存

下面的 `--out` 和 `--csv` 每次使用新的运行名，保留旧结果。`--steps` 是环境联合步数，不乘机器人数量。

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/measure_gpu.py --csv runs/example-gpu.csv -- training/warehouse_train.py --steps 10000 --seed 0 --device cuda --out runs/example
```

`training/measure_gpu.py` 从启动训练前开始，通过 `nvidia-smi` 约每半秒采样整卡占用，包含桌面等其他进程。峰值是采样峰值，启动前后的差不是精确进程显存。训练脚本另报 PyTorch 张量峰值（allocated）和缓存分配器峰值（reserved），单位均为 MiB；CUDA 上下文和驱动内存不计入张量峰值。

## 配对评估

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/warehouse_eval.py --checkpoint runs/example/final.pt --episodes 32 --seed 10000 --out runs/example/eval.csv
```

要看策略实际运货，把 `--episodes 32` 改为 `--episodes 1 --render-fps 20` 并指定新的 `--out` 文件。只播放训练后策略；窗口标题随仿真更新交付数与每百步吞吐量，评估数据不依赖播放速度。

评估重新加载同次运行的初始和训练后策略，使用相同场景和动作采样种子，不更新参数。默认标准仓库使用个体交付奖励，每交付一件货，负责送货的机器人得到 1，故四台机器人的奖励之和正好是团队交付数。每回合 500 步，每百步吞吐量为 `100 × 总交付数 / 总环境步数`。单一训练种子的小幅变化只用来验证流程；算法优劣需要更长训练和多个独立训练种子。
