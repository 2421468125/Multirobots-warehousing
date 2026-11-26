# 包裹驿站：按表到单，送架到人

这是独立的 `parcel_station` 场景。模拟的是取件柜台向库区请求移动货架，不模拟逐件抓取、柜台人工服务时间或真实网点业务数据。原版 RWARE 仍使用交付后即时补单的规则。

## 起两种地图

在项目根目录选一条运行，浏览器中点「播放」。

```powershell
./demo.ps1 -Config configs/station-easy.json
./demo.ps1 -Config configs/station-hard.json
```

| 地图（宽×高） | 非墙格（含储位） | 初始货架 | 柜台 | 区别 |
|---|---:|---:|---:|---|
| [宽通道，28×22](../configs/station/maps/easy.txt) | 520 | 138 | 4 个相邻格 | 双排架之间留有较宽通道，去柜台不只有一条路 |
| [窄门，28×23](../configs/station/maps/hard.txt) | 491 | 160 | 4 个相邻格 | 不规则轮廓；仓区和柜台之间只有 `(14,17)` 一个门格，出入必须共用 |

两图均为 6 车、600 步、最多 6 个活跃订单。地图用 `#` 表示墙，`.` 表示通道，`g` 表示柜台，`x` **同时表示初始货架和永久储位**。空车可从架下穿过，载架车不能穿过停放的架子。储位固定而架号不固定：如果 A、B 都被取走，A 可以归还到 B 腾出的 `x`；不能为了省路把架子卸在柜台或普通通道上。

## 改到单时间，不改代码

[简单配置](../configs/station-easy.json) 和 [困难配置](../configs/station-hard.json) 的 `layout_file`、`orders_file`、`checkpoint` 路径都相对于配置文件。[示例订单表](../configs/station/orders/weekday.json) 是 JSON 数组；可以复制后改时间、删单、加单或留空，再把配置指向新文件并重新启动。每条记录例如：

```json
{"id": "P005", "step": 25, "shelf_at_start": [20, 3]}
```

- `id` 唯一，`step` 是非负整数，数组按 `step` 从小到大排列，允许同一步多单。第 0 步到单在重置时可见；标为 25 的单在第 25 次动作执行完毕后可见，从下一次决策起可处理。样例共 35 单，开场 4 单，之后每 25 步到单，中段高峰同一步到两单，最后一单在第 575 步。
- `shelf_at_start` 以左上角为 `[0,0]`，从初始地图的一个 `x` 识别**哪一架**被请求，不是指定它必须归还到哪儿。即使这架换过储位，后续订单仍找该架。
- 到单先排队。调度按到达顺序激活有空闲货架的订单，最多激活 `max_active` 单；若前一单所需货架正在工作，后面可处理的单不用陪等。只有活跃订单的货架能被顶起。一架到柜台只记一次交付；若同架又有订单，必须等它归还到有效储位才能再次激活。
- **已到单 = 等待 + 处理中 + 已交付；已交付 = 已归位 + 待归位。** 延迟从下单算到交付（含排队），只对已交付订单求均值。临近回合结束到达的单不一定来得及完成。

## 策略看得到什么？

模拟器需要绝对坐标画图、判墙、处理占位和维护货架身份；调度器也用地图和当前订单选目标。**这些不等于把机器人自己的绝对坐标喂给策略。** 两个迁移模型共用的 60 维表示是：以车头为前方的 3×3 局部地图（每格记录墙/界外、其他车、货架、请求架、柜台、储位，共 54 项），加 3 项任务阶段、1 项有无目标和 2 项目标相对位移。所以目标在视野外也可以有方向提示；这不是单凭视野探索未知地图。

驿站用的 traffic-v2 另有视线、通道宽度、备选订单提示和队友意图。94 维输入包的最后 4 个数确实是当前位置和候选落点的坐标，但只用来比较两车是否想进同一格、是否想交换位置；不把这 4 个数直接输入可学习层。界面上看到整张地图，不代表每台机器人都看到整张图。实现见[局部表示](../training/transfer_features.py)、[交通特征](../training/transfer_traffic.py)和[策略](../training/traffic_model.py)。

## 换一张图和一批单

生成器基于宽通道/窄门两种模板，用种子变化架排长度、柜台位置，困难图还变化窄门位置。给输出文件起**新名字**，不会覆盖现有地图或订单表：

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/generate_station.py --difficulty hard --seed 17 --output configs/station/maps/hard17.txt
uv run --no-project --python .venv/Scripts/python.exe python training/generate_station_orders.py configs/station/maps/hard17.txt --seed 7 --horizon 600 --interval 25 --out configs/station/orders/day17.json
```

复制困难配置，把两个路径分别改为 `station/maps/hard17.txt` 和 `station/orders/day17.json`。要配对比较多张图，把所有地图路径一起传给订单生成器，它只从各图共有的初始架位选架。

## 首次迁移实测（无驿站训练）

冻结[已有交通策略](../runs/traffic-v2-refine/111/final.pt)（在其他地图预训练 200 万步，再微调 8 万步）。两个场景用完全相同的 35 单和三个配对种子 10000、10001、10002。每回合跑满 600 步；不是从三个回合中挑一个好结果。

| 场景 | 三回合分别交付（单） | 平均交付 / 35 | 三回合分别归位 | 结束时仍在等待激活（逐回合） |
|---|---|---:|---|---|
| [宽通道原始 CSV](../runs/parcel-station/easy.csv) | 30、29、28 | 29.00 | 28、27、26 | 0、0、1 |
| [窄门原始 CSV](../runs/parcel-station/hard.csv) | 15、13、12 | 13.33 | 10、8、7 | 14、16、17 |

这份策略能完成新任务，但在窄门图的三个回合都有明显积单。两图还同时改变了架排密度、柜台距离和外形，不能把分数差全归因于窄门，更不能据此声称解决了单通道会车。这里的分母是每回合 35 个外部订单，不与原论文无限补单的 500 步成绩直接对比。

复测一张图的命令如下，另一张替换配置与输出名即可；输出文件必须不存在：

```powershell
uv run --no-project --python .venv/Scripts/python.exe python training/score_map_config.py --config configs/station-easy.json --episodes 3 --seed 10000 --out runs/parcel-station/easy-repeat.csv
```
