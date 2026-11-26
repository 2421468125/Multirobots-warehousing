# 跨地图实验 · 本机数据

下表均按真实交付计。训练中的累计交付与冻结权重在独立地图上的成绩分开。

## 训练进度

| 方法 | 环境步 | 训练累计交付 | 步/秒 | PyTorch 峰值预留 MiB |
|---|---:|---:|---:|---:|
| seac | 2,000,000 | 64818 | 1056.7 | 24.0 |
| acppo | 2,000,000 | 57176 | 941.1 | 24.0 |
| seac-sparse | 50,000 | 6 | 944.9 | 24.0 |
| acppo-sparse | 50,000 | 6 | 810.2 | 24.0 |
| seac-fixed | 50,000 | 5 | 928.7 | 24.0 |
| acppo-fixed | 50,000 | 10 | 811.8 | 24.0 |

## 早期验证：各方法与自身初始权重

| 方法 | 地图集 | 机器人 | 回合数 | 交付/500步 | 至少交付一次的回合 |
|---|---|---:|---:|---:|---:|
| seac | source | 4 | 2 | 0.000 | 0.0% |
| acppo | source | 4 | 2 | 0.000 | 0.0% |
| seac-init | source | 4 | 2 | 0.000 | 0.0% |
| acppo-init | source | 4 | 2 | 0.000 | 0.0% |
| seac | train | 4 | 2 | 0.000 | 0.0% |
| acppo | train | 4 | 2 | 0.000 | 0.0% |
| seac-init | train | 4 | 2 | 0.000 | 0.0% |
| acppo-init | train | 4 | 2 | 0.000 | 0.0% |
| seac | validation | 4 | 16 | 0.125 | 12.5% |
| acppo | validation | 4 | 16 | 0.375 | 37.5% |
| seac-init | validation | 4 | 16 | 0.062 | 6.2% |
| acppo-init | validation | 4 | 16 | 0.000 | 0.0% |

[逐回合数据](early-validation/episodes.csv) · [布局与种子协议](early-validation/manifest.json)

## 30 万步变体与 200 万步旧策略：同一验证集（预算不同）

| 方法 | 地图集 | 机器人 | 回合数 | 交付/500步 | 至少交付一次的回合 |
|---|---|---:|---:|---:|---:|
| single-absolute | source | 4 | 4 | 4.000 | 100.0% |
| seac | source | 4 | 4 | 4.500 | 100.0% |
| acppo | source | 4 | 4 | 5.750 | 100.0% |
| random | source | 4 | 4 | 0.000 | 0.0% |
| single-absolute | train | 4 | 4 | 0.500 | 50.0% |
| seac | train | 4 | 4 | 4.500 | 100.0% |
| acppo | train | 4 | 4 | 5.500 | 100.0% |
| random | train | 4 | 4 | 0.500 | 50.0% |
| single-absolute | validation | 4 | 32 | 0.531 | 37.5% |
| seac | validation | 4 | 32 | 5.531 | 100.0% |
| acppo | validation | 4 | 32 | 9.219 | 100.0% |
| random | validation | 4 | 32 | 0.188 | 18.8% |

[逐回合数据](mid-validation/episodes.csv) · [布局与种子协议](mid-validation/manifest.json)

## 冻结的最终策略：同布局配对测试

| 方法 | 地图集 | 机器人 | 回合数 | 交付/500步 | 至少交付一次的回合 |
|---|---|---:|---:|---:|---:|
| single-absolute | source | 4 | 4 | 4.000 | 100.0% |
| seac | source | 4 | 4 | 38.250 | 100.0% |
| acppo | source | 4 | 4 | 31.250 | 100.0% |
| random | source | 4 | 4 | 0.000 | 0.0% |
| single-absolute | train | 4 | 4 | 0.000 | 0.0% |
| seac | train | 4 | 4 | 21.000 | 100.0% |
| acppo | train | 4 | 4 | 17.000 | 100.0% |
| random | train | 4 | 4 | 0.000 | 0.0% |
| single-absolute | test | 4 | 48 | 0.604 | 37.5% |
| seac | test | 4 | 48 | 31.312 | 100.0% |
| acppo | test | 4 | 48 | 31.438 | 100.0% |
| random | test | 4 | 48 | 0.104 | 10.4% |
| single-absolute | stress | 4 | 16 | 0.000 | 0.0% |
| seac | stress | 4 | 16 | 9.062 | 93.8% |
| acppo | stress | 4 | 16 | 10.625 | 93.8% |
| random | stress | 4 | 16 | 0.000 | 0.0% |
| seac | stress | 6 | 16 | 17.250 | 100.0% |
| acppo | stress | 6 | 16 | 19.188 | 100.0% |
| random | stress | 6 | 16 | 0.062 | 6.2% |

seac 对固定图原 SEAC，按未见地图平均：12 胜、0 平、0 负；每图平均差 +30.71 单/回合。

acppo 对固定图原 SEAC，按未见地图平均：12 胜、0 平、0 负；每图平均差 +30.83 单/回合。

[逐回合数据](final-test/episodes.csv) · [布局与种子协议](final-test/manifest.json)

## 同等短预算验证：塑形和地图分布消融

| 方法 | 地图集 | 机器人 | 回合数 | 交付/500步 | 至少交付一次的回合 |
|---|---|---:|---:|---:|---:|
| seac-multi-shaped | source | 4 | 4 | 0.000 | 0.0% |
| seac-sparse | source | 4 | 4 | 0.000 | 0.0% |
| seac-fixed | source | 4 | 4 | 0.250 | 25.0% |
| acppo-multi-shaped | source | 4 | 4 | 0.000 | 0.0% |
| acppo-sparse | source | 4 | 4 | 0.000 | 0.0% |
| acppo-fixed | source | 4 | 4 | 0.250 | 25.0% |
| seac-multi-shaped | train | 4 | 4 | 0.250 | 25.0% |
| seac-sparse | train | 4 | 4 | 0.000 | 0.0% |
| seac-fixed | train | 4 | 4 | 0.000 | 0.0% |
| acppo-multi-shaped | train | 4 | 4 | 0.750 | 25.0% |
| acppo-sparse | train | 4 | 4 | 0.500 | 50.0% |
| acppo-fixed | train | 4 | 4 | 0.250 | 25.0% |
| seac-multi-shaped | validation | 4 | 32 | 0.125 | 12.5% |
| seac-sparse | validation | 4 | 32 | 0.125 | 12.5% |
| seac-fixed | validation | 4 | 32 | 0.188 | 15.6% |
| acppo-multi-shaped | validation | 4 | 32 | 0.312 | 28.1% |
| acppo-sparse | validation | 4 | 32 | 0.188 | 15.6% |
| acppo-fixed | validation | 4 | 32 | 0.219 | 21.9% |

[逐回合数据](ablation-validation/episodes.csv) · [布局与种子协议](ablation-validation/manifest.json)

每个训练条件只有一个训练种子。压力图六机器人是人数外推，原版四机器人策略对此不适用，并非零分。新策略使用订单调度信息和通信；与旧 SEAC 的差是整套方案的差。
