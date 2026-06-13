# 文档索引

`ecal-reco-xformer` 详细工程说明（中文版）。

| 文档 | 内容 |
|------|------|
| [setup.md](setup.md) | conda 环境安装（`environment.yml`） |
| [overview.md](overview.md) | 任务定义与框架概览 |
| [data-and-features.md](data-and-features.md) | ROOT 分支、特征构造与 collate |
| [model-architecture.md](model-architecture.md) | ECALTransformer 结构与掩码机制 |
| [training.md](training.md) | 训练流程、早停、损失与 Spacal Pb 预筛选 |
| [configuration.md](configuration.md) | 配置项、默认值与各变量物理意义 |
| [outputs-and-metrics.md](outputs-and-metrics.md) | 日志、输出目录与评估指标 |
| [tuning-and-comparison.md](tuning-and-comparison.md) | 调参建议与 GNN 公平对比 |

## 快速链接

- 项目主页（中文）：[../../README.md](../../README.md)
- Project home (English)：[../../README.en.md](../../README.en.md)
- English docs：[../en/README.md](../en/README.md)
- 环境依赖：`environment.yml`（见 [setup.md](setup.md)）
- 配置类定义：`src/config/schema.py`
- 默认训练配置：`src/config/config.py`
