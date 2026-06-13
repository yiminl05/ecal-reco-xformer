# 环境安装

本项目提供 **两种可选** 的环境安装方式：

| 方式 | 文件 | 适用场景 |
|------|------|----------|
| **A. Conda（推荐）** | `environment.yml` | 新服务器、需要 conda 一键安装 GPU 版 PyTorch |
| **B. pip** | `pyproject.toml` | 已有 venv、或希望 `pip install -e .` editable 安装 |

## 前置要求

- Python **3.11+**
- **NVIDIA GPU** 服务器，驱动支持所选 CUDA 版本
- 方式 A：已安装 [Miniforge](https://github.com/conda-forge/miniforge)/Miniconda/Anaconda
- 方式 B：已安装 `pip` 与 `venv`

---

## 方式 A：Conda（推荐）

### 新建环境

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

### 更新环境

依赖变更后，在已有环境中执行：

```bash
conda env update -f environment.yml --prune
```

### `environment.yml` 内容说明

| 来源 | 包 | 说明 |
|------|-----|------|
| conda | `python=3.11` | Python 版本 |
| conda | `pytorch` + `pytorch-cuda=12.4` | GPU 版 PyTorch |
| conda | `numpy`, `matplotlib`, `seaborn`, `scipy` | 数值与绘图 |
| pip | `uproot`, `awkward` | ROOT 数据读取 |
| pip | `boost-histogram` | 直方图与 ROOT 输出 |

若服务器 CUDA 版本不同，修改 `pytorch-cuda` 即可，例如：

```yaml
  - pytorch-cuda=12.1
```

---

## 方式 B：pip + pyproject.toml

### 新建虚拟环境并安装

```bash
git clone <repository-url>
cd ecal-reco-xformer
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 先安装与本地 CUDA 匹配的 PyTorch（示例：CUDA 12.4）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# editable 安装本项目及其 Python 依赖
pip install -e .

# 可选：安装测试依赖
pip install -e ".[dev]"
```

> **注意：** `pyproject.toml` 中声明了 `torch`，但 GPU 版 wheel 需按 [PyTorch 官网](https://pytorch.org/) 选择正确的 CUDA 索引；建议**先**手动安装 `torch`，再 `pip install -e .`。

### `pyproject.toml` 主要依赖

与 `environment.yml` 对齐：`numpy`、`matplotlib`、`seaborn`、`scipy`、`torch`、`uproot`、`awkward`、`boost-histogram`。可选 extra `[dev]` 包含 `pytest`。

---

## 验证安装

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 运行训练

环境与依赖就绪后，在 `src/` 目录下运行：

```bash
cd src
python train.py
```

默认加载 `src/config/config.py`。编辑该文件设置数据路径与训练参数。

> **单卡训练：** 当前仅支持单 GPU；请使用 `python train.py`，不要使用 `torchrun` 或多卡并行。

## 相关文件

- `environment.yml` — 方式 A：conda 环境定义
- `pyproject.toml` — 方式 B：pip 项目与依赖定义
- `src/config/config.py` — 默认训练配置
- [configuration.md](configuration.md) — 训练参数说明（`TrainingConfig`）
- [training.md](training.md) — 训练流程说明
