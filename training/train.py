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


def augment_batch(images, name, generator):
    if name == "cifar10":
        flip = torch.rand(len(images), 1, 1, 1, device=images.device, generator=generator) < 0.5
        images = torch.where(flip, images.flip(-1), images)
        padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
        h, w = images.shape[2], images.shape[3]
        dy = int(torch.randint(0, 9, (1,), device=images.device, generator=generator).item())
        dx = int(torch.randint(0, 9, (1,), device=images.device, generator=generator).item())
        images = padded[:, :, dy : dy + h, dx : dx + w]
    elif name == "fashion-mnist":
        flip = torch.rand(len(images), 1, 1, 1, device=images.device, generator=generator) < 0.5
        images = torch.where(flip, images.flip(-1), images)
    return images


@torch.inference_mode()
def evaluate(model, images, labels, batch_size):
    model.eval()
    predictions = []
    for batch in images.split(batch_size):
        predictions.append(model(batch))
    scores = torch.cat(predictions)
    accuracy = (scores.argmax(dim=1) == labels).float().mean().item()
    return accuracy, scores


def fit(model, train, validation, dataset_name, settings, epochs, learning_rate, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    best_accuracy, best_state = -1.0, None
    history = []
    batch_size = settings["batch_size"]
    phase = "polynomial" if model.polynomial else "hard"
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for ids in torch.randperm(len(train[0]), device="cuda", generator=generator).split(batch_size):
            images, labels = train[0][ids], train[1][ids]
            images = augment_batch(images, dataset_name, generator)
            optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss = F.cross_entropy(scores, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.detach().expand(len(ids)))
        accuracy, _ = evaluate(model, *validation, batch_size)
        schedule.step()
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        row = {
            "epoch": epoch,
            "loss": torch.cat(losses).mean().item(),
            "validation_accuracy": accuracy,
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(phase, json.dumps(row), flush=True)
    model.load_state_dict(best_state)
    return history


def write_row(handle, values):
    handle.write(" ".join(format(value, ".10g") for value in values) + "\n")


def export_model(path, model, shape):
    model.eval()
    with path.open("w", encoding="utf-8") as handle:
        # version=2, inputs, height, width, num_convs, steps
        write_row(handle, [2, *shape, len(model.blocks), model.steps])
        for idx, block in enumerate(model.blocks):
            w, b = block.fused_conv_params(input_scale=1.0 if idx == 0 else 1.0 / model.steps)
            write_row(handle, [w.shape[0]])
            write_row(handle, block.alpha.detach().cpu().flatten().tolist())
            write_row(handle, block.beta.detach().cpu().flatten().tolist())
            write_row(handle, w.cpu().flatten().tolist())
            write_row(handle, b.cpu().flatten().tolist())
        fc_w = (model.readout.weight.detach() / model.steps).cpu().flatten().tolist()
        fc_b = model.readout.bias.detach().cpu().flatten().tolist()
        write_row(handle, fc_w)
        write_row(handle, fc_b)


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
    print(f"Loading {name} ({settings.get('name', 'default')})", flush=True)
    images, labels = load_dataset(name, data, train=True)
    test = load_dataset(name, data, train=False)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed)).to(images.device)
    validation_ids = order[: settings["validation_size"]]
    training_ids = order[settings["validation_size"] :]
    validation = images[validation_ids], labels[validation_ids]
    train = images[training_ids], labels[training_ids]
    del images, labels
    shape = tuple(test[0].shape[1:])

    architecture = {
        "image_shape": shape,
        "channels": options["channels"],
        "steps": settings["steps"],
        "leak": 1.0,
        "activation": "quadratic_shift",
    }

    hard_model = SpikingClassifier(shape, options["channels"], settings["steps"], polynomial=False).cuda()
    hard_history = fit(hard_model, train, validation, name, settings, options["epochs"], 0.003, seed)
    hard_accuracy, hard_scores = evaluate(hard_model, *test, settings["batch_size"])
    torch.save(
        {"state_dict": hard_model.cpu().state_dict(), "architecture": architecture, "polynomial": False},
        output / "hard.pt",
    )

    torch.manual_seed(seed + 1)
    poly_model = SpikingClassifier(shape, options["channels"], settings["steps"], polynomial=True).cuda()
    poly_epochs = options.get("poly_epochs", options["epochs"])
    polynomial_history = fit(poly_model, train, validation, name, settings, poly_epochs, 0.003, seed + 1)
    soft_accuracy, soft_scores = evaluate(poly_model, *test, settings["batch_size"])
    fused_diff = poly_model.verify_fused_export(test[0][:32])
    torch.save(
        {"state_dict": poly_model.cpu().state_dict(), "architecture": architecture, "polynomial": True},
        output / "polynomial.pt",
    )

    export_model(output / "model.txt", poly_model, shape)
    export_samples(
        output / "samples.txt", *test, hard_scores, soft_scores, seed, settings["encrypted_per_class"]
    )
    metrics = {
        "dataset": name,
        "profile": settings.get("name", "default"),
        "architecture": architecture,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "training_images": len(train[0]),
        "validation_images": len(validation[0]),
        "test_images": len(test[0]),
        "hard_accuracy": hard_accuracy,
        "polynomial_accuracy": soft_accuracy,
        "fused_export_max_diff": fused_diff,
        "seconds": time.perf_counter() - start,
        "hard_history": hard_history,
        "polynomial_history": polynomial_history,
    }
    (output / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"{name}: hard={hard_accuracy:.4f}, polynomial={soft_accuracy:.4f}, fused_diff={fused_diff:.2e}",
        flush=True,
    )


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
    for name in DATASETS if args.dataset == "all" else [args.dataset]:
        train_one(name, settings, args.data, args.results)


if __name__ == "__main__":
    main()
