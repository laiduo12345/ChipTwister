<div align="center">

<img src="docs/assets/banner.svg" alt="ChipTwister V7.5 — 9-Max No-Limit Hold'em Cash Game Policy" width="100%" />

<br />

<p>
  <strong>轻量、高性能的 9-Max 无限注德州扑克现金桌策略模型与自博弈训练引擎。</strong><br />
  全面支持 2–9 人桌，仅 1.80M 参数的翻后神经网络 Actor，结合冻结翻前蓝图，单次决策 CPU p95 延迟仅 5.55 ms。
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Version-V7.5%20u360-0ea5e9?style=flat-square" alt="Version: V7.5 u360" />
  <img src="https://img.shields.io/badge/Game-9--Max%20NLHE%20Cash-f59e0b?style=flat-square" alt="Game: 9-Max NLHE Cash" />
  <img src="https://img.shields.io/badge/Python-3.13-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.13" />
  <img src="https://img.shields.io/badge/Actor-1.80M%20Params-8b5cf6?style=flat-square" alt="Actor: 1.80M Params" />
  <img src="https://img.shields.io/badge/CPU%20p95-5.55%20ms-14b8a6?style=flat-square" alt="CPU p95: 5.55 ms" />
</p>

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p>
  <a href="#-核心亮点">核心亮点</a> •
  <a href="#-支持场景">支持场景</a> •
  <a href="#-优势场景">优势场景</a> •
  <a href="#-对战评测与战绩">评测战绩</a> •
  <a href="#-部署指南">部署指南</a> •
  <a href="#-训练指南">训练指南</a> •
  <a href="#-架构与目录结构">结构说明</a> •
  <a href="#-开源协议与致谢">开源协议</a>
</p>

</div>

---

## ✨ 核心亮点

**ChipTwister V7.5 u360** 是一款面向 **9-Max 无限注德州扑克现金桌** 的紧凑型策略模型，遵循标准无抽水现金桌规则，覆盖 **2 至 9 人桌**完整对局。

| 🎯 适用赛制 | 🧠 轻量神经网络 | ⚡ CPU 实时推理 | 🏆 密封评测战绩 |
| :--- | :--- | :--- | :--- |
| **9-Max 现金桌 · 2–9 人**<br/>支持 15–200 BB 对称及混合筹码 | **1,797,619 参数** · compact-7slot-v7<br/>Transformer + 双头 FiLM 调制 | **5.55 ms p95** 单次决策延迟<br/>纯 CPU 即可低延迟部署 | 常规赛 **+12.59 ~ +14.80 BB/100**<br/>高压赛 **+9.19 ~ +28.77 BB/100** |

- **三层混合路由架构**：翻前由冻结 GTO 蓝图查表决策；翻后 2–4 人底池由 V7.5 神经网络 Actor 直接推理；翻后 5 人及以上多人底池罕见情况自动回退。
- **V7.5 针对性微调**：基于 V7 主线 u300 继续自博弈微调 60 轮，新增 245,760 副不重复牌局，重点强化深筹码单挑、3-bet/4-bet+ 底池及大尺度下注/超池应对能力。

---

## 🃏 支持场景

ChipTwister V7.5 专注于**标准无抽水现金桌**。

### 覆盖范围

| 维度 | 支持能力 |
| :--- | :--- |
| **人数规模** | **2 人单挑**、**3–5 人短桌**、**6 人桌**、**7–9 人满员现金桌** |
| **筹码深度** | 标准对称深度 **25 / 50 / 100 / 200 BB**，重点覆盖 100–200 BB，同时支持 **15–200 BB** 混合筹码 |
| **街次覆盖** | 完整支持 **翻前、翻牌、转牌、河牌** 全流程 |
| **V7.5 翻后动作槽** | 7 槽位按街次约束动作集：Fold、Check/Call、0.33P 翻牌领先下注、0.5P、1.0P、1.5P 转/河牌领先下注、有效筹码低于 4× 底池时的 All-In |
| **扩展与兼容** | 支持通过 search_hook 接入翻后实时搜索覆盖；提供 combo_policies 批量手牌组合评估 |

### 策略路由机制

路由器依据**进入翻牌圈的存活人数**决定整手翻后策略，确保后续有人弃牌时策略模型保持一致：

| 对局阶段 | 路由策略 | 动作空间 |
| :--- | :--- | :--- |
| **翻前 · 2–9 人** | 冻结蓝图查表，按桌型、位置、有效 BB 深度、公共下注历史与 169 起手牌类索引 | 映射至当前合法翻前尺度 |
| **翻后 · 翻牌圈 2–4 人** | **ChipTwister V7.5 神经网络 Actor** | 7 槽位按街次动态动作集 |
| **翻后 · 翻牌圈 5 人及以上** | **Fullhouse Deep CFR 回退策略** | 5 动作集：Fold、Check/Call、0.5P、1.0P、All-In |

---

## 🎯 优势场景

结合密封测试集表现与 V7.5 分层训练配方，模型在以下场景表现尤为突出：

- **🔥 深筹码高 SPR 两人底池**：V7.5 微调重点加大了 100–200 BB 深筹码两人底池样本比例，在高 SPR 两人底池专项面板中取得对 Metacap **+129.85 BB/100**、对 V6 u280 **+70.56 BB/100** 的显著优势。
- **💥 3-Bet / 4-Bet+ 底池与面对大额超池**：专属 **FiLM 条件调制面对下注头**配合 35% 合成大尺度下注与超池训练样本，在高压固定路线测试集中取得对 Metacap **+28.77 BB/100**、对 V6 u280 **+14.97 BB/100** 的战绩。
- **🌐 2–9 人全场景常规现金局**：在涵盖 2–9 人共 32 种场景的常规测试集中，对所有参测基线均取得统计显著胜率，Holm p = 0.0010，并在 51,200 手直接对决中以 **+5.13 BB/100** 击败上一阶段版本 V7 u300。
- **⚡ 中低 SPR 套池与全下决策**：针对 SPR 小于 4 的边界及中低 SPR 牌局优化，在中低 SPR 专项面板中对 Metacap 取得 **+95.25 BB/100**。
- **💻 低成本实时 CPU 部署**：仅 1.80M 参数、单步 CPU p95 推理耗时 **5.55 ms**，无需 GPU 即可支撑实时对战服务与大规模策略仿真。

---

## 📊 对战评测与战绩

发布版本 **V7.5 u360** 在与训练集**零重叠的原始密封牌库**上，与以下 **4 个对比模型**进行了系统对战测试：
1. **[Fullhouse](https://github.com/advitrocks9/fullhouse-bot)** — 基于 Deep CFR 的德扑基线模型
2. **Metacap** — 外部基线策略模型
3. **ChipTwister V6 u280** — 上一代 direct-pot-v6 架构模型
4. **ChipTwister V7 u300** — 微调前的 V7 主线 300 轮检查点

### 评测协议
- **常规集**：每个对手 **16,384 副牌**，覆盖 **2–9 人共 32 个场景**，双向换座复式对局。
- **高压集**：每个对手 **9,216 副牌**，覆盖 **24 条固定公共牌局路线**，双向换座复式对局。
- **总手数与统计检验**：每个评估窗口累计 **204,800 手**；收益单位为 **BB/100**，正值表示 ChipTwister 领先，报告配对 95% 置信区间及各测试集内双侧 Holm 校正 p 值。

### 密封对战成绩

| 测试集 | 对战模型 | V7 u300 BB/100 [95% CI] | **V7.5 u360 BB/100 [95% CI]** | u360 Holm p |
| :--- | :--- | :---: | :---: | :---: |
| **常规集** | **Fullhouse** | +12.27 [7.43, 17.36] | **+12.71 [8.12, 17.34]** | 0.0010 ✅ |
| **常规集** | **Metacap** | +11.54 [7.48, 15.63] | **+12.59 [8.57, 16.46]** | 0.0010 ✅ |
| **常规集** | **V6 u280** | +10.95 [5.99, 16.00] | **+14.80 [9.85, 19.76]** | 0.0010 ✅ |
| **常规集 · 51,200 手直赛** | **V7 u300** | — | **+5.13 [2.49, 7.80]** | 显著领先 ✅ |
| **高压集** | **Fullhouse** | +8.79 [-0.59, 18.32] | **+9.19 [0.10, 17.99]** | 0.0913 ⚠️ |
| **高压集** | **Metacap** | +29.04 [19.16, 38.95] | **+28.77 [19.27, 38.45]** | 0.0010 ✅ |
| **高压集** | **V6 u280** | +15.74 [5.94, 25.75] | **+14.97 [4.88, 24.87]** | 0.0095 ✅ |

> [!TIP]
> 在常规集中，V7.5 u360 对全部对手均以 p = 0.0010 显著胜出，并在 51,200 手直接对抗中领先 V7 u300 **+5.13 BB/100**；高压集对阵 Fullhouse 点估计为 +9.19 BB/100，95% 置信区间为 [0.10, 17.99]，经 Holm 多重校正后 p = 0.0913 暂未达显著性阈值。

<details>
<summary>📈 <strong>专项诊断面板与不变量审计详情</strong></summary>

<br />

专项面板包含 **818 个高 SPR 两人底池根节点**与 **256 个中低 SPR 根节点**，每个根节点使用 3 组共享随机流：

| u360 专项面板 | 对战模型 | BB/100 [95% 聚类 CI] |
| :--- | :--- | :---: |
| **高 SPR 两人底池** | Fullhouse | +43.26 [-18.58, 103.93] |
| **高 SPR 两人底池** | Metacap | **+129.85 [63.44, 198.31]** |
| **高 SPR 两人底池** | V6 u280 | **+70.56 [8.96, 133.09]** |
| **中低 SPR 底池** | Fullhouse | +93.96 [-17.61, 201.44] |
| **中低 SPR 底池** | Metacap | **+95.25 [10.16, 177.05]** |
| **中低 SPR 底池** | V6 u280 | +24.76 [-50.77, 97.01] |

</details>

---

## 🚀 部署指南

### 1. 环境要求
- **Python 3.13**
- **[uv](https://docs.astral.sh/uv/)** 包管理工具
- **C 编译器**，用于从源码编译 eval7

### 2. 安装依赖

在仓库根目录执行：

```bash
# CPU 版本，推荐用于推理部署及轻量本地测试
uv sync --locked --extra cpu

# CUDA 13 版本，用于 Windows / Linux GPU 推理与训练
uv sync --locked --extra cuda
```

### 3. 准备运行时资产

模型权重与数据资产通过 **GitHub Releases** 单独分发，不直接提交至 Git。请按以下路径放置：

```text
ChipTwister/
├── model/
│   └── current.pt                       # V7.5 u360 Actor 权重
├── data/chiptwister/
│   └── preflop.npz                      # 冻结翻前蓝图表
└── artifacts/fullhouse/
    ├── preflop_equity.npz               # 固定版本翻前胜率查表
    └── deep_cfr_model.npz               # Fullhouse 5+ 人底池回退权重
```

1. **模型权重**：从 GitHub Releases 下载并解压 V7.5 u360 Actor 权重至 model/current.pt。
2. **翻前蓝图表**：从推理发布包拷贝 preflop.npz 至 data/chiptwister/preflop.npz；若拥有原始源文件 range_v2_blueprint.index.json 与 range_v2_preflop_policy.npy，也可重新导入并自动校验 SHA-256 与花色对称性：
   ```bash
   uv run --extra cpu python -m pokermodel.shared.chart /path/to/frozen-chart-source
   ```
3. **Fullhouse 胜率表与回退权重**：运行以下命令自动下载并校验 SHA-256：
   ```bash
   uv run --extra cpu python -m pokermodel.fullhouse.artifacts
   ```

### 4. 快速推理示例

```python
from pokermodel.shared.game import TreeHand
from pokermodel.chiptwister_v7.router import V7Router

# 在 CPU 上加载 1.80M 参数的 V7.5 模型，也可指定 device="cuda"
policy = V7Router.load("model/current.pt", device="cpu")

# 构建 100 BB 现金桌牌局，支持 2–9 人
hand = TreeHand({0: 1000, 1: 1000}, button=0, seed=7, sb=5, bb=10)
hand.play("CALL", 10)
hand.play("CHECK", 10)

# 获取合法动作概率分布、路由来源与推理耗时
actions, probabilities, info = policy.decide_distribution(hand)
print(f"路由来源: {info['source']} | 耗时: {info['ms']:.2f} ms")
for (kind, target), prob in zip(actions, probabilities, strict=True):
    print(f"  {kind:<6} target={target:<4} p={float(prob):.4f}")
```

<details>
<summary>🔧 <strong>9 人桌调用、动作采样与旧版 V6 兼容示例</strong></summary>

<br />

**9-Max 满员现金桌与确定性采样**：
```python
# 9 人 100 BB 现金桌
stacks = {seat: 1000 for seat in range(9)}
hand = TreeHand(stacks, button=0, seed=42, sb=5, bb=10)

# 使用公共随机数流 index 直接采样并执行动作
policy.act(hand, index=0)
```

**加载旧版 V6 权重**：
```python
from pokermodel.chiptwister_v6.router import V6Router

v6_policy = V6Router.load("model/v6_u280.pt", device="cpu")
actions, probs = v6_policy.distribution(hand)
```

</details>

---

## 🏋️ 训练指南

ChipTwister V7.5 采用两阶段自博弈训练流程，结合特权 Critic、河牌深度 2 精确分支展开与 KL 信任域正则化更新。

> [!IMPORTANT]
> 开始训练前，请确保 data/chiptwister/preflop.npz 和 artifacts/fullhouse/preflop_equity.npz 已就位。

### 本地 CPU 冒烟测试与断点续训

在本地快速验证训练链路与续训机制，续训时只需调大 --through 并保持其余参数与资产不变：

```bash
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 1 --workers 2 --roots-per-round 128
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 2 --workers 2 --roots-per-round 128
```

### 第一阶段：V7 主线自博弈训练 · u001 至 u300

每轮生成 **4,096 个分层采样根节点**，覆盖 2–9 人桌与 2–4 人翻后底池；KL 回溯上限 0.008，每 10 轮同步锚点，u201 起学习率减半，u101 起维护 80 轮自然回放窗口：

```bash
uv run --extra cuda chiptwister-train \
  --run-dir runs/v7 \
  --through 300 \
  --device cuda \
  --workers 8
```

- 可通过可重复参数 --prior-decks 传入 int64 牌组指纹数组，严格避免与保留评测集产生牌组碰撞。
- 若需在 u200 后启用平均策略锚点，请从首轮起通过 --average-validation-bank 传入至少 256 个独立的保留验证根节点。

### 第二阶段：V7.5 针对性微调 · u301 至 u360

基于已完成的主线 u300 目录在独立目录中续训，自动排除全部历史与主线 300 轮牌组：

```bash
uv run --extra cuda chiptwister-finetune \
  --base-run runs/v7 \
  --run-dir runs/v7.5 \
  --through 360 \
  --device cuda \
  --workers 8
```

| V7.5 微调核心配置 | 参数说明 |
| :--- | :--- |
| **分层根节点配比** | 每轮 4,096 个：2,782 标准样本 + 576 6-Max 3-bet/4-bet+ 两人底池 + 492 200 BB 深筹码两人底池 + 246 6-Max 四人底池与 9-Max 两人底池 |
| **合成面对下注比例** | 由 25% 提升至 35%，重点加强 0.75P–2.0P 大额下注与超池暴露 |
| **学习率与 KL 约束** | Actor LR 2.5e-5、Critic LR 1.0e-4、KL 上限收紧至 0.005 |

训练产物保存在 banks/ 与 online/uNNN/ 目录下，包含轻量化推理权重 current.pt、完整续训检查点 checkpoint.pt 与审计指标 training.json。完整参数说明见 [docs/training.md](docs/training.md)。

---

## 🏗️ 架构与目录结构

### 混合路由与神经网络结构

```mermaid
flowchart LR
    State["🃏 牌局状态<br/>2–9 人现金桌"] --> Router{"V7Router 路由器"}
    Router -->|"翻前 Preflop"| Chart["📘 冻结蓝图查表<br/>169 起手牌类"]
    Router -->|"翻后 · 翻牌圈 5+ 人"| FH["🏛️ Fullhouse 回退<br/>5 动作 Deep CFR"]
    Router -->|"翻后 · 翻牌圈 2–4 人"| Enc["🧠 V7.5 特征编码器<br/>牌面 CNN · 历史 TF · 座位 TF<br/>+ 公共 · 动作 · 结构"]
    Enc --> Shared["共享主干<br/>384 维 LayerNorm + SiLU"]
    Shared -->|"面对下注"| FiLM["🎛️ FiLM 面对下注头<br/>11 维上下文 → Scale/Shift + 2×ResBlock"]
    Shared -->|"主动行动"| Open["⚡ 主动行动头<br/>2×ResBlock"]
    FiLM --> Softmax["合法动作掩码 Softmax → 7 动作槽"]
    Open --> Softmax
```

| 模块 | 参数量 / 维度 | 核心设计 |
| :--- | :--- | :--- |
| **牌面编码器** | 6×4×13 → 128 维 | 24 通道局部卷积 + 独立 32 通道花色与点数卷积，含花色规范化排序 |
| **历史编码器** | T×8 → 128 维 | 2 层 4 头 64 维 Transformer + 各街末事件、注意力池化与 20 维摘要特征 |
| **座位编码器** | 4×21 → 192 维 | 2 层 4 头 96 维 Transformer，融合公共状态与蓝图推导范围特征 |
| **双策略头** | **总计 1,797,619 参数** | 384 维共享表示接独立的**主动头**与 **FiLM 面对下注头**，输出 7 动作 logits |
| **特权 Critic** | **总计 1,846,958 参数** | 仅训练期使用，可见全部存活座位私有底牌；输出筹码守恒单座价值、7 动作 Q 值与优势值 |

详细张量维度、FiLM 公式与动作合法性规则请参阅 [docs/model.md](docs/model.md)。

### 仓库目录概览

```text
ChipTwister/
├── docs/
│   ├── assets/banner.svg              # 项目头图 SVG 图标
│   ├── model.md                       # V7.5 网络结构、输入特征、Critic 与动作槽详解
│   ├── training.md                    # 环境安装、资产导入、主线训练与 V7.5 微调指南
│   └── evaluation.md                  # 密封评测数据、专项面板与不变量审计报告
├── src/pokermodel/
│   ├── chiptwister_v7/                # V7 / V7.5 核心实现与训练 CLI
│   │   ├── nets.py                    # compact-7slot-v7 神经网络 Actor 与特权 Critic
│   │   ├── router.py                  # V7Router 三层策略路由器
│   │   ├── actions.py                 # 7 槽位按街次约束动作集
│   │   ├── banks.py                   # 2–9 人分层根节点采样与牌组指纹排重
│   │   ├── branch.py                  # 河牌深度 2 展开与 Critic 价值回推
│   │   ├── trainer.py                 # 正则化 Actor-Critic 更新与 KL 回溯
│   │   ├── pipeline.py                # chiptwister-train 训练入口
│   │   └── finetune.py                # chiptwister-finetune 微调入口
│   ├── chiptwister_v6/                # 旧版 V6 模型与 V6Router
│   ├── shared/                        # 跨版本通用模拟器 TreeHand、编码器与蓝图模块
│   ├── fullhouse/                     # Fullhouse Deep CFR 回退策略与资产校验下载器
│   ├── training/                      # 原子检查点持久化与运行目录锁
│   ├── simulation.py                  # 权威 2–9 人 NLHE 状态机
│   ├── rules.py                       # 扑克牌编码、合法下注边界与历史校验
│   └── contracts.py / constants.py    # 公共无抽水现金桌规则契约与常量
├── pyproject.toml                     # Python 3.13 + uv / Hatchling 项目配置
├── uv.lock                            # 锁定依赖版本
└── LICENSE                            # MIT 开源协议
```

---

## 📚 详细文档

- **[模型架构文档](docs/model.md)** — 张量输入定义、编码器结构、FiLM 调制机制、动作槽规则与特权 Critic 设计。
- **[安装与训练指南](docs/training.md)** — 环境搭建、SHA-256 资产校验导入、300 轮主线训练与 V7.5 专项微调。
- **[评测报告](docs/evaluation.md)** — 完整密封对战结果、置信区间、专项 SPR 面板与审计指标。

---

## 📄 开源协议与致谢

本项目基于 **[MIT License](LICENSE)** 开源。

- **第三方组件声明**：src/pokermodel/fullhouse/upstream/ 目录下的文件改编自 [advitrocks9/fullhouse-bot](https://github.com/advitrocks9/fullhouse-bot)，保留其原始 [MIT License](src/pokermodel/fullhouse/upstream/LICENSE)，详见 [NOTICE.md](src/pokermodel/fullhouse/upstream/NOTICE.md)。
