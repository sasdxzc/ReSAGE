# THEFINAL · iTransformer 在线时序预测

本项目在冻结的 iTransformer 上应用在线残差校正。每个预测时刻只使用已观测的数据。等整个预测窗口的真实值到齐后，再更新校正头和证据库。

[实验结果](results/report.txt) · [逐组指标](results/test.csv) · [方法和复现范围](docs/protocol.md) · [主干来源](f10/vendor/NOTICE.md)

## 实验结果

下表为 5 个数据集、3 个预测长度的 15 组测试等权平均，种子为 2026。详细结果来自分层整理前的已验证版本。本文档中的数字对应这批单种子实验。

| 方法 | MSE ↓ | MAE ↓ |
| --- | ---: | ---: |
| iTransformer | 2.122384 | 0.514152 |
| F12 v4 | 1.812058 | 0.434052 |
| 当前在线校正版 | 1.812701 | 0.435336 |

输入长度为 96，预测长度为 24、48、96。ETTh2、ETTm1、Weather、ECL、Traffic 均按时间顺序切分为训练集 20%、验证集 5%、测试集 75%。该版本保留上下文特征和状态估计，详见[与论文方法的差异](docs/protocol.md)。

## 目录

```text
THEFINAL/
├── configs/                 数据集、主干和前缀模型配置
├── data_provider/           测试序列、时间特征和时间切分
├── exp/                     训练后缀校准、验证和在线测试
├── models/                  ReSAGE 的预测与延迟反馈流程
├── layers/                  残差头、证据评分和状态估计
├── f10/                     原始前缀模型及 iTransformer 依赖
│   └── vendor/itransformer/ 主干实现
├── scripts/                 双卡调度、全量运行和训练入口
├── utils/                   逐窗核验与结果汇总
├── results/                 历史实验数据和汇总
├── docs/                    协议与实现说明
├── requirements.txt
├── run.py                   单任务入口
└── run.sh                   兼容原有启动命令
```

`f10/` 和 `configs/` 参与既有权重的源码完整性校验。请保留这两个目录中的文件内容和换行格式。主干代码见 [model.py](f10/vendor/itransformer/model.py)，在线推理见 [resage.py](models/resage.py)。

## 快速开始

### 1. 环境

推荐 Linux、Python 3.9 和 CUDA 版 PyTorch。全量脚本需要两张可用显卡，单组验证只需要一张。已验证环境为 Python 3.9.18、PyTorch 2.5.1+cu124、NumPy 1.26.4 和 pandas 2.2.3。

```bash
python -m pip install -r requirements.txt
python run.py --help
```

### 2. 数据和权重

源码包包含代码、配置和实验摘要。完整实验还需要以下资源。完整服务器目录已经按此结构放置。

```text
dataset/
├── ETT-small/{ETTh2,ETTm1}.csv
├── weather/weather.csv
├── electricity/electricity.csv
└── traffic/traffic.csv
checkpoints/iTransformer/<数据集>/L96_H<预测长度>/
├── backbone/{checkpoint.pt,metadata.json,projection.pt}
└── artifact.pt
reference/<数据集>/H<预测长度>/
├── artifact.json
├── {validation,test}_records.npz
└── {validation,test}_summary.json
```

数据路径在 [datasets.json](configs/datasets.json) 中定义。每个任务使用原第 10 轮主干及配套前缀权重。单组验证只需要对应数据和权重。全量核查还需 `reference/` 中的 F12 v4 记录，这些记录仅用于离线比较。

已有旧版完整目录时，可将 `SOURCE_ROOT` 设为该目录的绝对路径，程序会识别原 `F10/outputs/` 布局。也可以把原 `F10/outputs/iTransformer_5x3_20261116/iTransformer/` 复制到当前项目的 `checkpoints/iTransformer/`，同时复制 `dataset/` 和 `reference/`。如需单独指定对照目录，可设置 `REFERENCE_DIR`。

### 3. 运行

先验证一个任务。参数依次为阶段、数据集、预测长度和批次名。

```bash
python run.py val ETTh2 24 quickcheck
```

使用 GPU 0 和 1 执行全部 15 组。程序先验证、核查并固定配置，再从训练后缀的状态启动测试。单独调用 test 需要同一批次生成的 freeze.json。

```bash
bash scripts/run_all.sh experiment01
```

根目录的 `bash run.sh experiment01` 等效。省略批次名时默认使用 d。重复同名批次会跳过已完成的项目。使用新批次名可从头运行。可以通过 `PYTHON` 指定解释器，例如 `PYTHON=python3 bash run.sh experiment02`。

新输出位于 `outputs/<批次名>/`。验证和测试指标分别保存在 `val.csv`、`test.csv`，对应的平均值保存在 `val_mean.json`、`test_mean.json`。

### 4. 主干和前缀模型

原训练入口可通过 `python scripts/f10_cli.py --help` 查看。若使用自己的数据重新训练，可按顺序运行以下示例，默认写入 checkpoints。请使用独立工作副本，以免与已有权重冲突。

```bash
python scripts/f10_cli.py train-backbone --dataset ETTh2 --pred-len 24
python scripts/f10_cli.py train --dataset ETTh2 --pred-len 24
```

新训练的主干需要对应的对照记录，原始记录只用于核对同权重的实验。原有摘要、权重哈希和模型选择信息保存在 [results](results/) 中。

## 代码来源

iTransformer 相关实现保留在 [f10/vendor](f10/vendor/)，其中包含 [来源记录](f10/vendor/PROVENANCE.json)、[提取清单](f10/vendor/ITRANSFORMER_EXTRACTION.json) 和 [署名说明](f10/vendor/NOTICE.md)。上游项目为 [thuml/iTransformer](https://github.com/thuml/iTransformer)。
