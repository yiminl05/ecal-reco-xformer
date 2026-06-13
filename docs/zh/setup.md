# 环境安装

本项目**仅使用**根目录的 `environment.yml` 管理 conda 环境与 Python 依赖，不再使用 `pyproject.toml` 或额外安装脚本。

## 前置要求

- 已安装 [Miniforge](https://github.com/conda-forge/miniforge)/Miniconda/Anaconda
- 目标服务器有 **NVIDIA GPU**，且驱动支持所选 CUDA 版本

## 新建环境

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

## 更新环境

依赖变更后，在已有环境中执行：

```bash
conda env update -f environment.yml --prune
```

## `environment.yml` 内容说明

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

## 验证安装

```bash
conda activate ecalxformer
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 运行训练

环境与依赖就绪后，在 `src/` 目录下运行（无需 `pip install -e .`）：

```bash
conda activate ecalxformer
cd src
python train.py
```

默认加载 `src/config/config.py`。编辑该文件设置数据路径与训练参数。

> **单卡训练：** 当前仅支持单 GPU；请使用 `python train.py`，不要使用 `torchrun` 或多卡并行。

## 相关文件

- `environment.yml` — 唯一的环境/依赖定义文件
- `src/config/config.py` — 默认训练配置
- [configuration.md](configuration.md) — 训练参数说明（`TrainingConfig`）
- [training.md](training.md) — 训练流程说明
