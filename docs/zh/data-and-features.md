# 数据与特征

## ROOT 分支与物理意义

训练从 ROOT TTree 中读取以下分支。除特别说明外，长度为 `N_cells` 的数组表示一个 cluster 内各 cell 的信息。

| 分支 | 单位/类型 | 物理意义 |
|------|-----------|----------|
| `cell_energies_front` | MeV → GeV | cell 前层（靠近相互作用侧）沉积能量 |
| `cell_energies_back` | MeV → GeV | cell 后层沉积能量 |
| `cell_x`, `cell_y` | 长度 | cell 在 ECAL 平面内的坐标位置 |
| `imodx`, `jmody` | 整数索引 | cell 所在 ECAL 模块的网格坐标，用于查询模块几何与类型 |
| `sig_flux_entry_x`, `sig_flux_entry_y` | 长度 | 信号进入 ECAL 时的横向入口坐标，作为 cluster seed 参考点 |
| `sig_flux_prod_vertex_z` | 长度 | 信号产生顶点 z 坐标；预筛选中用于剔除不符合相空间的事件 |
| `total_energy` | MeV → GeV | cluster 级总沉积能量，作为 CLS 全局特征之一 |
| `sig_flux_eTot` | GeV | **监督目标**：该 cluster 对应信号的真值总能量 |

## 单位与数值约定

- `cell_energies_front/back` 与 `total_energy` 在 ROOT 中为 MeV，训练前统一乘 `1e-3` 转为 GeV
- `sig_flux_eTot` 直接按 GeV 使用
- 模型最终输出 `pred` 也是 GeV，与 `sig_flux_eTot` 直接比较

## Cell Token（8 维）

| 维度 | 变量 | 物理意义 |
|------|------|----------|
| 1 | `cell_energies_total` | 前后层沉积能量之和（GeV），描述该 cell 的总响应 |
| 2 | `cell_energies_front` | 前层沉积（GeV），反映 shower 纵向分布的前端信息 |
| 3 | `cell_energies_back` | 后层沉积（GeV），反映 shower 纵向分布的后端信息 |
| 4 | `rel_cell_x` | cell 相对 seed 的横向 x 偏移，刻画 shower 横向形状 |
| 5 | `rel_cell_y` | cell 相对 seed 的横向 y 偏移 |
| 6 | `rel_cell_dist` | 相对 seed 的横向距离，概括 shower 横向展宽 |
| 7 | `imodx` | 模块 x 网格索引，携带探测器几何位置信息 |
| 8 | `jmody` | 模块 y 网格索引 |

seed 坐标来自 `sig_flux_entry_x/y`。

## CLS Token（3 维）

| 维度 | 变量 | 物理意义 |
|------|------|----------|
| 1 | `total_energy_gev` | cluster 总沉积能量（GeV），提供 shower 能量规模的全局上下文 |
| 2 | `seed_entry_x` | 信号入口 x 坐标 |
| 3 | `seed_entry_y` | 信号入口 y 坐标 |

CLS token 让模型在 cell 序列注意力之外，还能利用簇级/事件级信息辅助能量回归。

## 变长序列处理（Collate）

| 概念 | 物理/工程意义 |
|------|---------------|
| 动态 padding | 同一 batch 内不同 cluster 的 cell 数不同，padding 到 batch 最大长度以便并行计算 |
| `cell_mask` | 标记哪些 cell 是真实沉积，哪些是 padding 占位 |
| `max_cells_cap` | 单个 cluster 保留的最大 cell 数；超过则截断 |

## 相关代码

- `src/data/root_dataset.py`
- `src/data/features.py`
- `src/data/collate.py`
- `src/data/event_io.py`
