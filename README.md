# 颈椎原片与分割掩膜四级分类

全局 ResNet34 编码整张原片。局部 ResNet18 接收颈椎 ROI 的 RGB 像素和对齐的二值掩膜通道。两路各输出 512 维特征，拼接后预测正常、轻微、中度和重度。全局与局部特征融合参考了 X 光分类中的双路 CNN 方法。[Guan 等人的 AG-CNN](https://arxiv.org/abs/1801.09927)

## 数据

同一目录下的 `case01.JPG` 与 `case01_seg.png` 构成一对，要求尺寸一致。分割图支持含二值 Alpha 通道的 PNG 和二值灰度 PNG。四级目录使用 `0/1/2/3` 或 `正常/轻微/中度/重度`。

```text
datasets/
├── 0/
│   ├── case01.JPG
│   └── case01_seg.png
├── 1/
├── 2/
├── 3/
└── splits.csv
```

`splits.csv` 使用 `image_path,patient_id,split` 三列。原片路径相对于数据根目录，同一患者的影像使用同一个编号。已有上一版流程生成的清单可以直接传给 `--split-csv`。如果已按患者分好 `datasets/train/0…3`、`datasets/val/0…3` 和 `datasets/test/0…3`，运行命令时省略 `--split-csv`。

训练、评估与预测共用预处理。ROI 默认在掩膜框每侧外扩 15%，局部原片与掩膜使用相同裁剪、缩放尺寸和补边位置。图像用双线性插值，掩膜用最近邻插值。训练时对两路图像施加相同强度的轻度亮度与对比度扰动。

## 环境与训练

使用 Python 3.10+ 和相互兼容的 PyTorch、TorchVision。GPU 服务器使用支持 CUDA 的 PyTorch。以下命令在 `new_resnet` 目录执行。

```bash

git pull --ff-only --no-tags origin develop

git push origin develop

python -m pip install -r requirements.txt
python train.py --data-root ../datasets --split-csv ../datasets/splits.csv --device cuda --epochs 30 --output-dir runs/cervical_rps
# 新划分的数据集
python train.py --data-root ../datasets --split-csv ./outputemp/csvv/splits_expanded_repartitioned_trial_val500_73.csv --device cuda --epochs 20 --output-dir runs/cervical_rps124

python train.py --data-root ../datasets --split-csv ./outputemp/csvv/splits_expanded_repartitioned_trial_val500_73.csv --device cuda --epochs 20 --head ordinal --output-dir runs/cervical_rps127

```

新训练默认用 ImageNet 权重，并在首次运行时下载所需文件。提前下载可运行 `python load_weights.py`，文件默认在用户目录的 `.cache/torch/hub/checkpoints/`。也可在训练命令里加 `--global-weights /path/resnet34.pth --local-weights /path/resnet18.pth` 使用两个本地 TorchVision 权重字典。CUDA 训练默认使用混合精度，分类头与骨干使用不同学习率。

新训练使用 RPS 序数损失。每张片在三个等级边界上计算预测累计概率与真实累计标签的平方差，并按训练分区的等级频次加权。验证使用不加权的 RPS 调节学习率。`runs/cervical_rps/last.pt` 可续训，`best.pt` 取验证集 MAE 最低的轮次，MAE 相同时取 QWK 较高的一轮。`history.json` 保存 RPS、MAE、QWK、Macro-F1、各级召回率、混淆矩阵和跨两级及以上的错判比例 `error_rate_ge_2`。

使用 `--head ordinal` 开启单分数序数实验。分类头为每张片计算一个严重度分数，学习三个共享且递增的阈值，按跨过的阈值数判级。模型用累计概率计算 RPS，输出仍包含四级概率。每轮阈值写入训练日志和 `history.json`，权重文件记录分类头类型。新训练从新的输出目录启动，默认的 `--head softmax` 可作对照。

两路都从预训练权重初始化的新实验默认使用 `--fine-tune last-block`。训练更新两路最后一个残差块、局部四通道输入卷积和分类头，骨干 BatchNorm 使用固定的运行统计。新实验用真实等级构造 RPS 目标。旧断点续训沿用保存的交叉熵配置和选模规则。评估旧断点也会输出不加权的 `rps`，可与新实验在同一分区对照。

```bash
python train.py --data-root ../datasets --split-csv ../datasets/splits.csv --device cuda --output-dir runs/cervical_rps --resume --epochs 50
```

用本地样例快速检查流程时，可使用以下命令。

```bash
python train.py --data-root ../datatests --train-only --no-pretrained --device cpu --image-size 64 --batch-size 2 --epochs 1 --output-dir runs/smoke
```

## 单路输入消融

`train_ablation.py` 每次只训练一组。每组都使用同一个三通道 ResNet34，只有输入内容和取景范围发生变化。原双路模型仍从 `train.py` 训练，单独作为融合参考。

| 组别 | `--experiment` | 取景范围 | 背景 | 读取分割掩膜 |
| --- | --- | --- | --- | --- |
| A | `original` | 整张原片 | 保留 | 否 |
| B | `segmented` | 整张原片 | 掩膜外置黑 | 是 |
| C | `roi-original` | 掩膜外接框每侧外扩 15% | 保留框内背景 | 是 |
| D | `roi-segmented` | 与 C 相同 | 掩膜外置黑 | 是 |

B、D 的前景取自原片，使用 `_seg.png` 的二值掩膜保留纹理。A 与 B、C 与 D 分别检验去背景的影响。A 与 C、B 与 D 分别检验裁剪的影响。

### 在服务器上运行

先将 `SPLIT` 指向本次对比固定使用的患者划分。下面的清单路径仅为示例。每条命令都可以单独运行，任一组均可先跑。

```bash
SPLIT=../datasets/splits.csv
python train_ablation.py --experiment original      --data-root ../datasets --split-csv "$SPLIT" --device cuda --seed 42 --epochs 50
python train_ablation.py --experiment segmented     --data-root ../datasets --split-csv "$SPLIT" --device cuda --seed 42 --epochs 50
python train_ablation.py --experiment roi-original  --data-root ../datasets --split-csv "$SPLIT" --device cuda --seed 42 --epochs 50
python train_ablation.py --experiment roi-segmented --data-root ../datasets --split-csv "$SPLIT" --device cuda --seed 42 --epochs 50
```

- 默认使用 ImageNet ResNet34 权重、224×224 输入、序数头（一个严重度分数和三个递增阈值）和按等级加权的 RPS。离线服务器可加 `--global-weights /path/resnet34.pth`，只需 ResNet34 权重。各组从相同初始化独立训练。
- 默认只微调最后一个残差块和分类头，固定骨干 BatchNorm 统计量。AdamW 使用批量 8、骨干学习率 `1e-5`、分类头学习率 `3e-4`、权重衰减 `1e-4`。各组用相同策略按验证集 RPS 降低学习率。学习率实际下降的轮次可以不同。
- 训练用清单中的训练分区。若有 `true_grade` 列，验证和测试会排除该列为空的样本，`0` 是有效等级。各组都按患者检查分区互斥。正式评估建议使用独立人工标注、未经模型预测结果筛选的测试集。

### 续训、重新训练和逐轮复核

结果放在 `runs/ablations/<实验名>/seed_<种子>/`。同组同种子的已有结果受到保护。独立重跑可加 `--output-root runs/ablations_repeat`，更换种子可加 `--seed 43`。续训要指定原实验名、种子和输出根目录，`--epochs` 是目标总轮数。无需重新提供初始化权重或清单。

```bash
# 从最近的完整轮继续训练到第 50 轮
python train_ablation.py --experiment segmented --data-root ../datasets --device cuda --seed 42 --resume --epochs 50

RUN=runs/ablations/segmented/seed_42
# 从相同的初始模型重新训练到第 17 轮，逐轮核对权重和指标
python "$RUN/source/train_ablation.py" --experiment segmented --data-root ../datasets --device cuda --seed 42 --replay-from "$RUN" --output-root runs/ablations_replay --epochs 17

# 直接用第 17 轮权重复核验证集，无需训练
python evaluate.py --data-root ../datasets --split-csv "$RUN/splits.csv" --split val --checkpoint "$RUN/epochs/epoch_0017.pt" --device cuda --output "$RUN/val_epoch_0017.json"
python export_validation.py --data-root ../datasets --split-csv "$RUN/splits.csv" --split val --checkpoint "$RUN/best.pt" --device cuda --output "$RUN/val_best.csv"
```

`--replay-from` 自动使用原实验的初始模型和超参数，无需下载权重。它会将每轮模型的 SHA-256 与整条训练记录同原实验对照，遇到差异会报出轮次和字段。省略 `--epochs` 时复跑所有已完成的轮次。复跑需使用新的输出根目录，原实验保持不变。

| 文件 | 用途 |
| --- | --- |
| `config.json`、`splits.csv`、`source/` | 记录有效参数、环境、初始化模型和训练验证输入的 SHA-256，保存清单及训练源码副本。原始图像和掩膜需自行保留。 |
| `initial.pt` | 第一次更新前的完整模型，含骨干和分类头。相同种子和初始化下，四组的 `config.json` 中 `settings.initial_model_sha256` 应相同。 |
| `history.json` | 逐轮记录模型 SHA-256、种子、两组学习率、阈值、训练和验证指标、混淆矩阵。中度召回率在 `val.recall_by_grade[2]`，中度误判为轻微的例数在 `val.moderate_to_mild`。 |
| `epochs/epoch_XXXX.pt` | 对应轮次的推理权重，可直接评估或导出逐片结果。每轮约 82 MiB，50 轮约 4 GiB，另需为最佳权重和续训断点留空间。 |
| `best.pt`、`last.pt` | 最佳轮取最低验证 MAE，平局取更高 QWK，再平局保留更早轮次。续训用 `last.pt` 恢复模型、优化器、调度器、混合精度状态和历史。 |

复现时保持数据、软硬件环境和初始化权重一致。每轮按基础种子加轮次设置随机状态，每张片的增强还绑定相对路径。训练中断后从上一完整轮恢复。续训会核对清单、训练及验证文件内容、训练源码和记录的运行环境。代码更新后可从 `"$RUN/source/train_ablation.py"` 启动原版本。跨设备、跨框架版本的逐位一致性没有保证。

## 评估和预测

```bash

python export_validation.py --data-root ../datasets --split-csv ./outputemp/csvv/splits_expanded_repartitioned_trial_val500_73.csv --checkpoint runs/cervical_rps127lrlr/best.pt --output outputemp/csvv/val_review_lrlr73.csv --device cuda

python evaluate.py --data-root ../datasets --split-csv ../datasets/splits.csv --split test --checkpoint runs/cervical_rps/best.pt --output outputemp/csvv/test.json
python predict.py --image ../unlabeled/case01.JPG --checkpoint runs/cervical_rps/best.pt
python batch_predict.py --input ../unlabeled --checkpoint runs/cervical_rps/best.pt --output runs/cervical_rps/predictions.csv
```

评估和预测自动读取权重中的输入模式。仅 `original` 可以直接使用无掩膜原片，其余模式需要配对的 `_seg.png`。`evaluate.py` 默认评估 `test`，`export_validation.py` 默认导出 `val`，可以显式指定 `--split test`。单张预测输出等级及四级概率。批量预测为每张原片写一行 CSV。
