import csv
import json
import statistics
import sys
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentage(value):
    return f"{100 * value:.2f}%"


def accuracy(rows, column):
    return percentage(sum(row[column] == row["label"] for row in rows) / len(rows))


def describe(root, name):
    directory = root / name
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    hard = training["hard_accuracy"]
    polynomial = training["polynomial_accuracy"]
    plain = f"| {name} | {training['test_images']} | {percentage(hard)} | {percentage(polynomial)} | {(polynomial - hard) * 100:+.2f} | {training['seconds']:.1f} |"
    rows = read_csv(directory / "predictions.csv")
    batches = read_csv(directory / "batches.csv")
    ckks = json.loads((directory / "ckks.json").read_text(encoding="utf-8"))
    if len(rows) != sum(int(batch["images"]) for batch in batches) or len({row["index"] for row in rows}) != len(rows):
        raise ValueError(f"Inconsistent encrypted sample records for {name}")
    agree = percentage(sum(row["polynomial_prediction"] == row["ckks_prediction"] for row in rows) / len(rows))
    mae = statistics.mean(float(row["mae"]) for row in rows)
    max_error = max(float(row["max_abs_error"]) for row in rows)
    encrypted = (
        f"| {name} | {len(rows)} | {accuracy(rows, 'hard_prediction')} | "
        f"{accuracy(rows, 'polynomial_prediction')} | {accuracy(rows, 'ckks_prediction')} | "
        f"{agree} | {mae:.3g} | {max_error:.3g} |"
    )
    elapsed = [sum(float(batch[field]) for batch in batches) / 1000 for field in
               ("encrypt_ms", "evaluate_ms", "decrypt_ms")]
    level = max(int(batch["output_level"]) for batch in batches)
    timing = (
        f"| {name} | {len(batches)} | {ckks['lanes']} | {ckks['omp_threads']} | {ckks['key_generation_ms'] / 1000:.2f} | "
        f"{elapsed[0]:.2f} | {elapsed[1]:.2f} | {elapsed[2]:.2f} | "
        f"{sum(elapsed) * 1000 / len(rows):.1f} | {ckks['peak_rss_kib'] / 1024:.0f} |"
    )
    parameters = (
        f"| {name} | {ckks['security']} | {ckks['ring_dimension']} | {ckks['slots']} | "
        f"{ckks['depth']} | {level} | {ckks['first_mod_bits']} / {ckks['scaling_mod_bits']} |"
    )
    return plain, encrypted, timing, parameters


def main():
    root = Path(sys.argv[1])
    plaintext, encrypted, timing, parameters = zip(*(describe(root, name) for name in
                                                   ("mnist", "fashion-mnist", "cifar10")))
    report = [
        "# SNN 与 OpenFHE CKKS 实验结果", "",
        "## 完整官方测试集", "",
        "| 数据集 | 图像数 | 硬阈值 SNN | 多项式 SNN | 准确率变化（百分点） | 训练及导出（秒） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |", *plaintext, "",
        "## 固定测试子集", "",
        "| 数据集 | 图像数 | 硬阈值明文 | 多项式明文 | CKKS | CKKS 与多项式预测一致率 | Logit MAE | Logit 最大绝对误差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *encrypted, "",
        "子集按固定随机种子从官方测试集按类抽取。每行的三项准确率来自同一批图像。",
        "", "## WSL CPU 密文耗时", "",
        "| 数据集 | 批数 | 每批槽位并行图像数 | OpenMP 线程 | 密钥生成（秒） | 加密总计（秒） | 密文前向总计（秒） | 解密总计（秒） | 平均每图摊销（毫秒） | 峰值 RSS（MiB） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *timing, "",
        "平均每图摊销包含加密、前向和解密。密钥生成单独计时。批次实测时间见各目录的 batches.csv。",
        "", "## CKKS 参数", "",
        "| 数据集 | 安全档位 | 环维数 | 槽数 | 配置深度 | 输出层级 | 首模数位数 / 缩放位数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |", *parameters, "",
    ]
    (root / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
