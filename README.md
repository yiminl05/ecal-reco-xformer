# ⚡ ecal-reco-xformer

**🌐 Language / 语言:** [English](./README.en.md) · **简体中文**

ECAL 能量重建 Transformer 训练与评估框架（ECAL **Reco** **X**former）。

[Python 3.11](environment.yml)

## ✨ 特性

- 🔢 **变长 cell 序列回归**：8 维 cell token + 3 维 CLS token，支持 padding mask 与 `max_cells_cap` 截断
- 📝 **配置驱动训练**：所有超参数通过 `TrainingConfig` / 配置文件管理，CLI 仅保留 `--config`
- 📈 **Step 级训练监控**：optimizer step 粒度 loss、显存、早停与诊断图
- 📂 **自动实验目录**：每次运行写入 `output/run_XXXX/`，避免覆盖历史结果
- 🔗 **GNN 对齐输出**：分辨率、效率曲线与 ROOT 诊断产物可直接对比 GNN 基线

## 📑 目录

- [安装](#-安装)
- [快速开始](#-快速开始)
- [配置](#️-配置)
- [输出](#-输出)
- [文档](#-文档)
- [项目结构](#️-项目结构)
- [开发](#️-开发)
- [许可证](#-许可证)

## 📦 安装

提供 **两种方式**，任选其一。依赖定义分别位于 `environment.yml`（conda）与 `pyproject.toml`（pip）。

### 方式 A：Conda（推荐）

在新服务器上创建 GPU 环境时，conda 可一并安装带 CUDA 的 PyTorch，通常最省事：

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

可按需修改 `environment.yml` 中的 `pytorch-cuda` 版本。详细说明见 [docs/zh/setup.md](docs/zh/setup.md#方式-aconda推荐)。

更新已有环境：

```bash
conda env update -f environment.yml --prune
```

### 方式 B：pip + pyproject.toml

适合已有 Python 虚拟环境、或希望用 `pip install -e .`  editable 安装的场景。**请先按 [PyTorch 官网](https://pytorch.org/) 安装与本地 CUDA 匹配的 `torch`**，再安装本项目：

```bash
git clone <repository-url>
cd ecal-reco-xformer
python -m venv .venv
source .venv/bin/activate

# 示例：CUDA 12.4（请按服务器 CUDA 版本调整）
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -e .
# 开发/测试可选：pip install -e ".[dev]"
```

详细说明见 [docs/zh/setup.md](docs/zh/setup.md#方式-bpip--pyprojecttoml)。

## 🚀 快速开始

### 🏋️ 训练

```bash
conda activate ecalxformer
cd src
python train.py
```

默认读取 `src/config/config.py`。也可显式指定其他配置文件：

```bash
python train.py --config /path/to/other_config.py
```

> **单卡限制：** 当前仅支持单 GPU 训练，请直接运行 `python train.py`；不要使用 `torchrun` 或多卡并行方式。详见 [docs/zh/training.md](docs/zh/training.md#设备策略)。

### 📊 评估

```bash
cd src
python eval.py --ckpt ../output/run_0001/model.pt
```

## ⚙️ 配置

训练入口只接受 `--config`。修改 epochs、batch size、学习率、模型大小、loss 等参数时，请编辑配置文件：

```python
# my_config.py
from config import TrainingConfig

config = TrainingConfig()
config.root_dir = "/path/to/root/files"
config.geopath = "/path/to/geometry.root"
config.epochs = 10
config.batch_size = 8
config.d_model = 128
config.spacal_pb_presel = True
```

```bash
python train.py --config /path/to/my_config.py
```

常用环境变量：

```bash
export ECAL_TRANS_ROOT_DIR=/path/to/data
export ECAL_TRANS_GEOPATH=/path/to/geometry.root
```


| 参数                 | 默认值       | 说明                        |
| ------------------ | --------- | ------------------------- |
| `root_dir`         | 环境变量或内置路径 | ROOT 文件目录                 |
| `geopath`          | 环境变量或内置路径 | 几何文件路径                    |
| `epochs`           | `None`    | 训练轮数；`None` 时启用 auto-stop |
| `batch_size`       | `16`      | 批次大小                      |
| `grad_accum_steps` | `128`     | 梯度累积步数                    |
| `lr`               | `3e-4`    | 学习率                       |
| `d_model`          | `128`     | Transformer 维度            |
| `nhead`            | `8`       | 注意力头数                     |
| `num_layers`       | `4`       | Transformer 层数            |
| `spacal_pb_presel` | `True`    | 是否启用 Spacal Pb 预筛选        |


完整参数说明见 [docs/zh/configuration.md](docs/zh/configuration.md)。

## 📁 输出

每次训练会在 `output/` 下创建递增目录，例如 `output/run_0001/`：

```
output/run_0001/
├── model.pt                       # 最终模型
├── model_best.pt                  # 验证集 loss 最优的 checkpoint
├── training_history.csv
├── loss_per_optimizer_step.csv
├── test_predictions.csv
├── run_summary.log
└── plots/
    ├── metrics/
    ├── test/
    └── splits/{train,val,test}/
```

## 📚 文档


| 语言           | 入口                                     | 环境安装                                 |
| ------------ | -------------------------------------- | ------------------------------------ |
| 🇨🇳 中文      | [docs/zh/README.md](docs/zh/README.md) | [docs/zh/setup.md](docs/zh/setup.md) |
| 🇬🇧 English | [docs/en/README.md](docs/en/README.md) | [docs/en/setup.md](docs/en/setup.md) |


## 🗂️ 项目结构

```
ecal-reco-xformer/
├── src/
│   ├── train.py                  # 训练入口
│   ├── eval.py                   # 评估入口
│   ├── training/                 # 训练 setup / loop / reporting
│   ├── models/                   # ECALTransformer 与相关组件
│   ├── data/                     # ROOT dataset、特征、预筛选
│   ├── config/                   # 配置模块
│   │   ├── config.py             # 默认训练配置（无 --config 时加载）
│   │   ├── schema.py             # TrainingConfig 类与默认值定义
│   │   └── constants.py          # 物理/算法常量
│   ├── logging_utils.py          # 结构化日志配置
│   ├── plotting/                 # 训练与评估可视化
│   ├── loss/                     # 损失函数
│   ├── geometry/                 # 几何信息
│   └── utils/                    # 通用工具
├── docs/
│   ├── zh/                       # 中文文档
│   └── en/                       # English docs
├── tests/                        # 单元测试与 smoke test 配置
├── environment.yml               # 方式 A：conda 环境
├── pyproject.toml                # 方式 B：pip / editable 安装
├── README.md                     # 中文主页
├── README.en.md                  # English homepage
```

## 🧪 运行测试

```bash
conda activate ecalxformer
cd src

# 运行所有单元测试
python -m pytest ../tests/

# 指定文件
python -m pytest ../tests/test_core.py

# 使用 tests/test_config.py 进行端到端 smoke test（2 epoch，小模型）
python train.py --config ../tests/test_config.py
```

单元测试覆盖：特征构建、collate 函数、模型前向、7 种 loss 函数、配置校验、分辨率计算和预筛选逻辑。smoke test 使用实际 ROOT 数据验证完整训练管线。

## 🛠️ 开发

添加新配置项时：

1. 在 `src/config/schema.py` 中增加字段
2. 更新 `to_dict()` / `from_dict()` / `validate()`
3. 在训练或评估流程中读取该字段

代码约定：

- 使用 `from config import TrainingConfig` 等绝对导入
- 保持模块单一职责
- 公共 API 通过各包 `__init__.py` 导出

## 📄 许可证

本项目仅供研究使用。