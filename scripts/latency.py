import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "training"))
from model import SpikingClassifier


DATASETS = ("mnist", "fashion-mnist", "cifar10")
PHASES = ("encrypt_ms", "evaluate_ms", "decrypt_ms")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_images(path, shape, count):
    with path.open(encoding="utf-8") as handle:
        if int(handle.readline()) < count:
            raise ValueError("Insufficient images in " + str(path))
        samples = []
        for _ in range(count):
            index, _, _ = map(int, handle.readline().split())
            handle.readline()
            image = torch.tensor([float(pixel) for pixel in handle.readline().split()], dtype=torch.float32)
            samples.append((index, image.reshape(1, *shape)))
    return samples


@torch.inference_mode()
def measure_plain(checkpoint, samples, device, repeats):
    model = SpikingClassifier(**checkpoint["architecture"]).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    model.polynomial = True
    samples = [(index, image.to(device)) for index, image in samples]
    timings = []
    for index, image in samples:
        for _ in range(20):
            model(image, measure_overflow=False)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            logits, _ = model(image, measure_overflow=False)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed.append((time.perf_counter_ns() - start) / 1_000_000)
        timings.append({"index": index, "prediction": logits.argmax().item(), "forward_ms": elapsed})
    return timings


def median_forward(timings):
    return statistics.median(value for sample in timings for value in sample["forward_ms"])


def measure_dataset(name, args, output):
    source = PROJECT / "results" / name
    target = output / name
    target.mkdir(parents=True, exist_ok=True)
    if not args.reuse_ckks:
        command = [
            str(args.binary), str(source / "model.txt"), str(source / "samples.txt"),
            str(target), "1", str(args.images), str(args.depth),
        ]
        subprocess.run(command, check=True, env={**os.environ, "OMP_NUM_THREADS": str(args.threads)})
    settings = json.loads((target / "ckks.json").read_text(encoding="utf-8"))
    records = read_csv(target / "batches.csv")
    encrypted = read_csv(target / "predictions.csv")
    if settings["lanes"] != 1 or settings["omp_threads"] != args.threads or settings["depth"] != args.depth:
        raise ValueError("Unexpected CKKS settings for " + name)
    if len(records) != args.images or len(encrypted) != args.images or any(row["images"] != "1" for row in records):
        raise ValueError("Expected one image per CKKS batch for " + name)
    checkpoint = torch.load(source / "polynomial.pt", weights_only=True, map_location="cpu")
    samples = read_images(source / "samples.txt", checkpoint["architecture"]["image_shape"], args.images)
    plain = {device: measure_plain(checkpoint, samples, device, args.repeats) for device in ("cpu", "cuda")}
    for device in plain:
        actual = [(entry["index"], entry["prediction"]) for entry in plain[device]]
        expected = [(int(row["index"]), int(row["ckks_prediction"])) for row in encrypted]
        if actual != expected:
            raise ValueError("Prediction mismatch for " + name + " on " + device)
    median_ms = {phase: statistics.median(float(row[phase]) for row in records) for phase in PHASES}
    median_ms["total_ms"] = statistics.median(sum(float(row[phase]) for phase in PHASES) for row in records)
    packed = read_csv(source / "batches.csv")
    median_ms["packed_amortized_ms"] = sum(float(row[phase]) for row in packed for phase in PHASES) / sum(
        int(row["images"]) for row in packed
    )
    median_ms["cpu_forward_ms"] = median_forward(plain["cpu"])
    median_ms["cuda_forward_ms"] = median_forward(plain["cuda"])
    details = {"ckks_parameters": settings, "median_ms": median_ms, "plaintext": plain}
    (target / "latency.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    return median_ms


def write_report(output, results, args):
    report = [
        "# 单张图像的 SNN 明文与 CKKS 延迟",
        "",
        f"每个数据集取前 {args.images} 张固定测试样本，使用同一份多项式 SNN 权重，逐张运行。",
        f"CKKS 和 PyTorch CPU 使用 {args.threads} 线程。PyTorch GPU 使用 {torch.cuda.get_device_name()}。",
        f"明文对每张图预热 20 次，再计时 {args.repeats} 次。GPU 计时包含同步，输入张量已在显卡上。",
        "所有单张数据均为中位数。输入已归一化，计时排除模型加载、密钥生成和网络传输。"
        "CKKS 加密计时包含编码打包，模型前向结束于分类分数。CPU 和 GPU 明文前向只计算分类分数。",
        "",
        "| 数据集 | 明文 CPU（ms） | 明文 GPU（ms） | CKKS 加密（ms） | CKKS 前向（s） | CKKS 解密（ms） | CKKS 合计（s） | 32 张打包每图摊销（ms） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in results.items():
        report.append(
            f"| {name} | {metrics['cpu_forward_ms']:.3f} | {metrics['cuda_forward_ms']:.3f} | "
            f"{metrics['encrypt_ms']:.2f} | {metrics['evaluate_ms'] / 1000:.3f} | "
            f"{metrics['decrypt_ms']:.2f} | {metrics['total_ms'] / 1000:.3f} | "
            f"{metrics['packed_amortized_ms']:.1f} |"
        )
    report.extend(["", "打包每图摊销引用原实验 100 张测试图像的总计时，包含最后一批的 4 张图像。", ""])
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--reuse-ckks", action="store_true")
    args = parser.parse_args()
    if args.images < 1 or args.repeats < 1 or args.threads < 1:
        parser.error("Image count, repeats, and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = PROJECT / "results" / "latency"
    results = {dataset: measure_dataset(dataset, args, output) for dataset in DATASETS}
    write_report(output, results, args)


if __name__ == "__main__":
    main()
