# 概览

## 任务定义

- **任务类型**：监督回归（regression）
- **目标**：根据 ECAL cluster 的 cell 级信息，回归簇真值能量 `sig_flux_eTot`（GeV）
- **输入**：
  - 变长 cell token 序列（每个 token 8 维）
  - 1 个全局 CLS token（3 维）
- **输出**：单标量预测值 `pred`（重建能量，GeV）

## 框架特点

- 变长 token + mask 的标准 Transformer 回归范式
- optimizer step 级日志记录与 step 级早停
- 自动编号实验目录，便于批量实验管理
- 训练过程显存曲线与 wall time 完整记录
- 输出图与 ROOT 结果可直接对齐 GNN 比较
- **单卡训练**：当前仅支持单 GPU 单进程；不支持 DDP、`torchrun` 或多卡 DataParallel

## 推荐阅读顺序

0. [setup.md](setup.md) — 安装 conda 环境
1. [data-and-features.md](data-and-features.md)
2. [model-architecture.md](model-architecture.md)
3. [training.md](training.md)
4. [configuration.md](configuration.md)
5. [outputs-and-metrics.md](outputs-and-metrics.md)
6. [tuning-and-comparison.md](tuning-and-comparison.md)
