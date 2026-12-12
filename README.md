# SNN 图像分类与 OpenFHE CKKS 推理

在 WSL 2 中用 PyTorch 训练 MNIST、Fashion-MNIST 和 CIFAR-10 的轻量卷积 SNN，并用 OpenFHE 评估 CKKS 密文推理。三个数据集使用相同架构和各自的权重。

## 目录

| 路径 | 内容 |
| --- | --- |
| `config/experiment.json` | 随机种子、训练轮数、通道数和测试抽样设定 |
| `training/` | 数据读取、LIF 模型、训练、评估和权重导出 |
| `inference/` | OpenFHE C++ 密文前向及 CMake 工程 |
| `scripts/` | 依赖准备、训练、推理和报告入口 |
| `results/` | 按数据集保存权重、评估明细和最终报告 |

WSL 私有目录 `~/snn-ckks-runtime` 保存虚拟环境、数据、OpenFHE 和构建产物。可用 `SNN_RUNTIME_DIR` 指定其他位置。

## 运行

在 WSL 中进入项目目录。准备带 CUDA 的 NVIDIA 驱动及 WSL 里的 `uv`、Git、g++、CMake 和 Ninja。训练使用 Python 3.12、PyTorch 2.10.0 和 torchvision 0.25.0，密文推理使用 OpenFHE 1.6.1。

```bash
bash scripts/setup.sh
bash scripts/experiment.sh train
bash scripts/experiment.sh build
bash scripts/experiment.sh infer
bash scripts/experiment.sh report
```

`train` 和 `infer` 可接一个数据集名 `mnist`、`fashion-mnist` 或 `cifar10`。可以用 `SNN_LIMIT=1` 做单图验证，再运行完整测试。密文默认使用 `SNN_LANES=32`、`OMP_NUM_THREADS=8` 和 `SNN_DEPTH=18`。用单图验证时也可以设置 `SNN_LANES=1`。

## 模型与密文计算

每图像做一次步幅为 2 的卷积，卷积输出重复作为四步 LIF 的输入电流。模型对四步活动取平均，再做平均池化和线性分类。硬阈值基线使用 Sigmoid 替代梯度。多项式版本从入选的基线权重微调，用三次多项式近似阈值，并约束卷积权重和偏置，使像素在 0 到 1 内时的膜电位始终处于三次多项式的拟合区间。约束在训练时作用于权重，推理时仍使用导出的卷积和三次多项式。

图像像素缩放至 0 到 1 后加密。密文中交错打包多张图像，同一槽序列的旋转同时处理各张图像。卷积用旋转和带边界掩码的明文权重实现，时间和空间平均的系数合并到读出权重。程序只解密最终的 10 类分数，随后在明文中取最大分数对应的类。密钥仅在当前进程的内存中生成和使用。

## 结果文件

每个数据集保存 `hard.pt` 和 `polynomial.pt`，其中包含模型配置和权重。还保存供 C++ 读取的 `model.txt` 和 `samples.txt`、训练指标 `training.json`、逐样本对比 `predictions.csv`、逐批次耗时 `batches.csv` 和 `ckks.json`。三组实验完成后，`results/REPORT.md` 汇总完整测试集准确率和密文推理指标。

运行 `bash scripts/experiment.sh latency` 可逐张测量 CKKS 延迟，并在相同样本上对比 PyTorch CPU 和 GPU 的明文前向耗时。结果保存在 `results/latency/REPORT.md`。

## MNIST 共享偏移剪枝

实验使用 N=8192 配置下的 MNIST 二次多项式 IF-SNN。剪掉某个共享偏移时，同一个输入通道的 8 个滤波器都将该位置固定为零，OpenFHE 可跳过该偏移的卷积乘法和槽旋转。

已有 `results/n8192/mnist` 基线权重时，构建后可直接运行剪枝实验。需要生成基线权重时，先执行下面第一条命令。

```bash
SNN_CONFIG=config/experiment_n8192.json SNN_RESULTS_DIR=results/n8192 bash scripts/experiment.sh train mnist
bash scripts/experiment.sh build
bash scripts/experiment.sh prune-mnist
```

结果写入 `results/mnist-pruning/`。`REPORT.md` 汇总完整测试集准确率、CKKS 逐张延迟与打包摊销。子目录保存剪枝权重和 3 轮独立计时的原始数据。
