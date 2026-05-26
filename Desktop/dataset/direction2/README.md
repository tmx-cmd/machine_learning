# SEED Direction 2: EEG + Eye Movement Emotion Recognition

本目录实现课程大作业方向 2 的可复现实验框架，用于比较 EEG 单模态、眼动单模态和两种 EEG/眼动融合模型。代码直接读取上一级 `dataset/EEG` 与 `dataset/EYE` 中提供的预提取特征，不提交原始数据。

## 已选方案

任务采用三分类情绪识别，标签为 `0/1/2`。输入和模型可以通过命令行切换：

| 配置 | 输入 | 模型角色 |
| --- | --- | --- |
| `--modality eeg` | 310 维 EEG DE 特征 | 单模态 MLP 基线 |
| `--modality eye` | 33 维眼动特征 | 单模态 MLP 基线 |
| `--modality multimodal --fusion early` | EEG + 眼动 | 特征拼接融合基线 |
| `--modality multimodal --fusion gated` | EEG + 眼动 | 双分支门控融合改进模型 |

门控融合模型分别编码 EEG 与眼动特征，再为每个样本学习两类模态的融合权重，从而比较简单拼接是否足够。

## 数据预处理与划分

1. EEG 按固定频带顺序 `delta, theta, alpha, beta, gamma` 拼接为 `310` 维向量。
2. 眼动保留发布数据中的 `33` 维特征，并通过同一 `subject_session` 文件及样本下标与 EEG 对齐。
3. 标准化器仅在训练数据上拟合，然后用于验证集和测试集，避免数据泄漏。
4. 当前选择课程给出的**被试依赖**设置：每个被试的官方前 9 个 trial 为可训练部分、后 6 个 trial 为最终测试集。
5. 为调参和早停，将一个完整会话（默认 session 3）的官方训练部分留作验证，其余两个会话用于训练。发布特征中相邻同类 trial 无法仅根据标签可靠分开，故不在样本层随机切分验证集。

该协议适合先完成公平的单/多模态对照实验。正式报告需明确说明验证会话设置，并对每位被试重复实验后汇报均值与标准差。

## 目录与环境

数据应保持如下位置：

```text
dataset/
├── dataset/
│   ├── EEG/
│   └── EYE/
└── direction2/
    └── seed_multimodal/
```

推荐使用 Python 3.10+：

```powershell
cd C:\Users\T\Desktop\dataset\direction2
pip install -r requirements.txt
```

当前机器可直接使用已有环境：

```powershell
conda run -n d2l python -m seed_multimodal.train --modality multimodal --fusion gated --subject 1 --epochs 50
```

## 运行命令

单独运行任意一种输入方式：

```powershell
python -m seed_multimodal.train --modality eeg --subject 1
python -m seed_multimodal.train --modality eye --subject 1
python -m seed_multimodal.train --modality multimodal --fusion early --subject 1
python -m seed_multimodal.train --modality multimodal --fusion gated --subject 1
```

一次跑完同一被试的四组可比较消融：

```powershell
python run_comparison.py --subject 1 --epochs 50
```

遍历全部具备两类模态数据的被试，并输出均值/标准差汇总：

```powershell
python run_all_subjects.py --epochs 50 --device cuda
```

常用参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--subject` | 被试编号 | `1` |
| `--val-session` | 留作验证的会话 | `3` |
| `--modality` | `eeg`、`eye` 或 `multimodal` | `multimodal` |
| `--fusion` | 多模态的 `early` 或 `gated` 融合 | `gated` |
| `--device` | `auto`、`cpu` 或 `cuda` | `auto` |

每次运行会在 `direction2/outputs/` 写入最佳检查点和 JSON 评估结果，包括 accuracy、macro-F1、混淆矩阵和训练历史。该目录默认不提交到 Git。
批量入口还会生成 `all_subject_results.csv` 和 `summary.json`，可直接用于结果表格和消融分析。

本次服务器完整对照实验的汇总结论见 `RESULTS.md`。

## 组内协作建议

数据处理贡献可以在报告中表述为：完成 EEG/眼动样本对齐、训练集标准化和无样本泄漏的数据划分，实现支持三类输入切换的统一数据管线，并搭建单模态与门控融合模型的复现实验入口。

后续由实验成员对可用的 12 位被试逐一运行四组配置，整理 accuracy 与 macro-F1 的均值/标准差，并以门控融合相对 EEG、眼动和早期拼接的差异作为消融分析。
