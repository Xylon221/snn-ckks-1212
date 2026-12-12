import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision import datasets

from model import SpikingClassifier


DATASETS = {"mnist": datasets.MNIST, "fashion-mnist": datasets.FashionMNIST, "cifar10": datasets.CIFAR10}


def load_dataset(name, directory, train):
    dataset = DATASETS[name](directory, train=train, download=True)
    images = torch.as_tensor(dataset.data)
    images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
    return images.to(device="cuda", dtype=torch.float32).div_(255).contiguous(), torch.as_tensor(
        dataset.targets, device="cuda", dtype=torch.long
    )


@torch.inference_mode()
def evaluate(model, images, labels, batch_size):
    model.eval()
    predictions, overflow = [], []
    for batch in images.split(batch_size):
        scores, penalty = model(batch)
        predictions.append(scores)
        overflow.append(penalty.expand(len(batch)))
    scores = torch.cat(predictions)
    accuracy = (scores.argmax(dim=1) == labels).float().mean().item()
    return accuracy, scores, torch.cat(overflow).mean().item()


def fit(model, train, validation, settings, epochs, learning_rate, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    best_accuracy, best_state = -1, None
    history = []
    batch_size = settings["batch_size"]
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for ids in torch.randperm(len(train[0]), device="cuda", generator=generator).split(batch_size):
            images, labels = train[0][ids], train[1][ids]
            if images.shape[1] == 3:
                flip = torch.rand(len(ids), 1, 1, 1, device="cuda", generator=generator) < 0.5
                images = torch.where(flip, images.flip(-1), images)
            optimizer.zero_grad(set_to_none=True)
            scores, overflow = model(images)
            loss = F.cross_entropy(scores, labels) + (2.0 if model.polynomial else 0.2) * overflow
            loss.backward()
            optimizer.step()
            if model.polynomial:
                model.constrain_current()
            losses.append(loss.detach().expand(len(ids)))
        accuracy, _, overflow = evaluate(model, *validation, batch_size)
        schedule.step()
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        row = {
            "epoch": epoch,
            "loss": torch.cat(losses).mean().item(),
            "validation_accuracy": accuracy,
            "validation_overflow": overflow,
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        phase = "polynomial" if model.polynomial else "hard"
        print(phase, json.dumps(row), flush=True)
    model.load_state_dict(best_state)
    return history


def write_row(handle, values):
    handle.write(" ".join(format(value, ".10g") for value in values) + "\n")


def export_model(path, model, shape):
    with path.open("w", encoding="utf-8") as handle:
        write_row(handle, [*shape, model.conv.out_channels, model.steps, model.leak])
        write_row(handle, model.coefficients())
        for parameter in (model.conv.weight, model.conv.bias, model.readout.weight, model.readout.bias):
            write_row(handle, parameter.detach().cpu().flatten().tolist())


def export_samples(path, images, labels, hard_scores, polynomial_scores, seed, per_class):
    generator = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    groups = []
    for category in range(10):
        ids = (labels == category).nonzero().flatten()
        order = torch.randperm(len(ids), generator=generator)[:per_class]
        groups.append(ids[order])
    samples = torch.stack(groups, dim=1).flatten()
    values = images[samples.to(images.device)].cpu()
    hard_scores = hard_scores.cpu()
    polynomial_scores = polynomial_scores.cpu()
    with path.open("w", encoding="utf-8") as handle:
        write_row(handle, [len(samples)])
        for index, image in zip(samples.tolist(), values):
            write_row(handle, [index, labels[index].item(), hard_scores[index].argmax().item()])
            write_row(handle, polynomial_scores[index].tolist())
            write_row(handle, image.flatten().tolist())


def train_one(name, settings, data, results):
    options = settings["datasets"][name]
    output = results / name
    output.mkdir(parents=True, exist_ok=True)
    seed = settings["seed"]
    torch.manual_seed(seed)
    start = time.perf_counter()
    print(f"Loading {name}", flush=True)
    images, labels = load_dataset(name, data, train=True)
    test = load_dataset(name, data, train=False)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed)).to(images.device)
    validation_ids = order[:settings["validation_size"]]
    training_ids = order[settings["validation_size"]:]
    validation = images[validation_ids], labels[validation_ids]
    train = images[training_ids], labels[training_ids]
    del images, labels
    shape = tuple(test[0].shape[1:])
    model = SpikingClassifier(
        shape, options["channels"], settings["steps"], settings["leak"], settings["polynomial_radius"]
    ).cuda()
    hard_history = fit(model, train, validation, settings, options["epochs"], 0.003, seed)
    hard_accuracy, hard_scores, _ = evaluate(model, *test, settings["batch_size"])
    architecture = {
        "image_shape": shape,
        "channels": options["channels"],
        "steps": model.steps,
        "leak": model.leak,
        "radius": model.radius,
    }
    torch.save(
        {"state_dict": model.cpu().state_dict(), "architecture": architecture, "polynomial": False},
        output / "hard.pt",
    )
    model.cuda()
    model.polynomial = True
    model.constrain_current()
    polynomial_history = fit(model, train, validation, settings, options["fine_tune_epochs"], 0.003, seed + 1)
    soft_accuracy, soft_scores, overflow = evaluate(model, *test, settings["batch_size"])
    torch.save(
        {"state_dict": model.cpu().state_dict(), "architecture": architecture, "polynomial": True},
        output / "polynomial.pt",
    )
    export_model(output / "model.txt", model, shape)
    export_samples(
        output / "samples.txt", *test, hard_scores, soft_scores, seed, settings["encrypted_per_class"]
    )
    metrics = {
        "dataset": name,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "training_images": len(train[0]),
        "validation_images": len(validation[0]),
        "test_images": len(test[0]),
        "hard_accuracy": hard_accuracy,
        "polynomial_accuracy": soft_accuracy,
        "test_overflow": overflow,
        "seconds": time.perf_counter() - start,
        "hard_history": hard_history,
        "polynomial_history": polynomial_history,
    }
    (output / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: hard={hard_accuracy:.4f}, polynomial={soft_accuracy:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access the WSL GPU")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    for name in (DATASETS if args.dataset == "all" else [args.dataset]):
        train_one(name, settings, args.data, args.results)


if __name__ == "__main__":
    main()
