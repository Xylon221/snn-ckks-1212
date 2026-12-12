import argparse
import csv
import json
import os
import statistics
import subprocess
from pathlib import Path


VARIANTS = ("dense", "prune-1", "prune-2")
PHASES = ("encrypt_ms", "evaluate_ms", "decrypt_ms")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def total_ms(row):
    return sum(float(row[phase]) for phase in PHASES)


def measure(args, settings, variant, lanes, count, repeat):
    model_dir = args.baseline if variant == "dense" else args.output / variant
    target = args.output / variant / f"lanes-{lanes}" / f"run-{repeat}"
    target.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.binary), str(model_dir / "model.txt"), str(model_dir / "samples.txt"),
        str(target), str(lanes), str(count), str(settings["depth"]),
        str(settings["first_mod_bits"]), str(settings["scaling_mod_bits"]),
    ]
    print(f"CKKS {variant}, lanes={lanes}, run={repeat}", flush=True)
    result = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"})
    (target / "run.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr or f"CKKS run failed. See {target / 'run.log'}")
    ckks = read_json(target / "ckks.json")
    expected = {
        "ring_dimension": 8192, "security": "HEStd_128_classic", "depth": settings["depth"],
        "first_mod_bits": settings["first_mod_bits"], "scaling_mod_bits": settings["scaling_mod_bits"],
        "lanes": lanes, "omp_threads": 8,
    }
    if any(ckks[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected CKKS settings in {target}")
    pruned = VARIANTS.index(variant)
    if ckks["conv_multiplications_per_batch"] != 72 - 8 * pruned or ckks["conv_rotations_per_batch"] != 8 - pruned:
        raise ValueError(f"Unexpected convolution operation counts in {target}")
    batches = read_csv(target / "batches.csv")
    predictions = read_csv(target / "predictions.csv")
    if len(predictions) != count or sum(int(row["images"]) for row in batches) != count:
        raise ValueError(f"Incorrect sample count in {target}")
    return {
        "samples": [(row["index"], row["label"]) for row in predictions],
        "batches": batches,
        "correct": sum(row["label"] == row["ckks_prediction"] for row in predictions),
        "agree": sum(row["polynomial_prediction"] == row["ckks_prediction"] for row in predictions),
        "max_error": max(float(row["max_abs_error"]) for row in predictions),
        "conv_mults": ckks["conv_multiplications_per_batch"],
        "conv_rotations": ckks["conv_rotations_per_batch"],
    }


def summarize(single, packed, training):
    single_totals = [total_ms(row) for run in single for row in run["batches"]]
    packed_totals = [sum(total_ms(row) for row in run["batches"]) / len(run["samples"]) for run in packed]
    return {
        "test_accuracy": training["test_accuracy"],
        "validation_accuracy": training["validation_accuracy"],
        "pruned_offsets": training["pruned_offsets"],
        "fine_tune_epochs": len(training["history"]),
        "conv_mults": packed[0]["conv_mults"],
        "conv_rotations": packed[0]["conv_rotations"],
        "ckks_accuracy": sum(run["correct"] for run in packed) / sum(len(run["samples"]) for run in packed),
        "prediction_agreement": sum(run["agree"] for run in packed) / sum(len(run["samples"]) for run in packed),
        "max_error": max(run["max_error"] for run in single + packed),
        "single_forward_ms": statistics.median(
            float(row["evaluate_ms"]) for run in single for row in run["batches"]
        ),
        "single_total_ms": statistics.median(single_totals),
        "packed_ms_per_image": statistics.median(packed_totals),
        "packed_range_ms": [min(packed_totals), max(packed_totals)],
    }


def write_report(output, results, repeats, single_count, packed_count):
    report = [
        "# MNIST 共享卷积偏移剪枝",
        "",
        "实验从已有 N=8192 的二次多项式 IF-SNN 权重出发。按融合 BN 后的权重范数选择共享偏移，"
        "保留中心位置，并用固定验证集选择微调权重。偏移坐标以卷积核中心为原点，顺序为行、列。",
        "",
        "| 模型 | 剪掉的共享偏移 | 验证集准确率 | 完整测试集准确率 | CKKS 子集准确率 | 与同模型明文预测一致率 | 最大 Logit 误差 | 卷积乘法 / 旋转（每批） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = {"dense": "稠密基线", "prune-1": "剪 1 个", "prune-2": "剪 2 个"}
    for variant, stats in results.items():
        offsets = "、".join(str(tuple(offset)) for offset in stats["pruned_offsets"]) or "无"
        report.append(
            f"| {names[variant]} | {offsets} | {stats['validation_accuracy']:.2%} | "
            f"{stats['test_accuracy']:.2%} | {stats['ckks_accuracy']:.2%} | "
            f"{stats['prediction_agreement']:.2%} | {stats['max_error']:.3g} | "
            f"{stats['conv_mults']} / {stats['conv_rotations']} |"
        )
    report.extend([
        "",
        "| 模型 | 单张密文前向（ms） | 单张加密至解密（ms） | 4 张打包摊销（ms/图） | 各轮摊销范围（ms/图） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for variant, stats in results.items():
        low, high = stats["packed_range_ms"]
        report.append(
            f"| {names[variant]} | {stats['single_forward_ms']:.2f} | {stats['single_total_ms']:.2f} | "
            f"{stats['packed_ms_per_image']:.2f} | {low:.2f}–{high:.2f} |"
        )
    epochs = results["prune-1"]["fine_tune_epochs"]
    report.extend([
        "",
        f"两种剪枝强度各微调 {epochs} 轮。CKKS 固定环维数 8192、深度 4、首模数 36 位、缩放 30 位、"
        "HEStd_128_classic 和 8 个 OpenMP 线程。",
        f"每项重复 {repeats} 轮，轮换模型执行顺序。单张模式每轮使用 {single_count} 张固定样本，"
        f"逐张计时取中位数。4 张打包每轮使用同一批 {packed_count} 张分层样本，先算每轮的每图摊销，再取各轮中位数。"
        "准确率和一致率取 4 张打包结果。计时排除密钥生成、模型预编码及网络传输。",
        "",
    ])
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = read_json(args.config)
    settings = config["ckks"]
    counts = {1: 20, 4: config["encrypted_per_class"] * 10}
    runs = {variant: {lanes: [] for lanes in counts} for variant in VARIANTS}
    references = {}
    for repeat in range(args.repeats):
        shift = repeat % len(VARIANTS)
        order = VARIANTS[shift:] + VARIANTS[:shift]
        for lanes, count in counts.items():
            for variant in order:
                result = measure(args, settings, variant, lanes, count, repeat + 1)
                if result["samples"] != references.setdefault(lanes, result["samples"]):
                    raise ValueError("Benchmark variants must use the same sample indices and labels")
                runs[variant][lanes].append(result)
    results = {
        variant: summarize(runs[variant][1], runs[variant][4], read_json(args.output / variant / "training.json"))
        for variant in VARIANTS
    }
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, results, args.repeats, counts[1], counts[4])


if __name__ == "__main__":
    main()
