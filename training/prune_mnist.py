import argparse
import json
from pathlib import Path

import torch

from model import SpikingClassifier
from train import evaluate, export_model, export_samples, fit, load_dataset


def restore(path, settings):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    architecture = checkpoint["architecture"]
    expected = settings["datasets"]["mnist"]["channels"]
    if architecture["image_shape"] != (1, 28, 28) or architecture["channels"] != expected:
        raise ValueError("Expected the MNIST checkpoint for the N=8192 profile")
    if architecture["steps"] != settings["steps"] or expected != [8]:
        raise ValueError("Expected one 8-channel convolution and two IF time steps")
    model = SpikingClassifier(
        architecture["image_shape"], architecture["channels"], architecture["steps"],
        polynomial=checkpoint["polynomial"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.cuda(), checkpoint


def weakest_offsets(model):
    block = model.blocks[0]
    weights, _ = block.fused_conv_params()
    scores = weights.flatten(2).square().sum(dim=(0, 1)).tolist()
    return sorted((tap for tap in range(9) if tap != 4), key=scores.__getitem__)


def fine_tune(model, offsets, train, validation, settings, epochs):
    weights = model.blocks[0].conv.weight
    mask = torch.ones_like(weights)
    mask.flatten(2)[:, :, offsets] = 0
    with torch.no_grad():
        weights.mul_(mask)
    handle = weights.register_hook(lambda gradient: gradient * mask)
    try:
        history = fit(model, train, validation, "mnist", settings, epochs, 0.001, settings["seed"])
    finally:
        handle.remove()
    if torch.count_nonzero(weights.detach().flatten(2)[:, :, offsets]).item():
        raise RuntimeError("Pruned weights regrew during fine-tuning")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    seed = settings["seed"]
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    images, labels = load_dataset("mnist", args.data, train=True)
    test = load_dataset("mnist", args.data, train=False)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(images), generator=generator).to(images.device)
    validation_ids = order[:settings["validation_size"]]
    training_ids = order[settings["validation_size"]:]
    train = images[training_ids], labels[training_ids]
    validation = images[validation_ids], labels[validation_ids]
    del images, labels

    hard, _ = restore(args.baseline / "hard.pt", settings)
    if hard.polynomial:
        raise ValueError("Expected a hard-threshold baseline checkpoint")
    _, hard_scores = evaluate(hard, *test, settings["batch_size"])
    dense, _ = restore(args.baseline / "polynomial.pt", settings)
    if not dense.polynomial:
        raise ValueError("Expected a polynomial baseline checkpoint")
    ranked = weakest_offsets(dense)
    for count in range(3):
        offsets = ranked[:count]
        variant = f"prune-{count}" if count else "dense"
        directory = args.output / variant
        directory.mkdir(parents=True, exist_ok=True)
        print(f"{variant}: shared offsets {[(tap // 3 - 1, tap % 3 - 1) for tap in offsets]}", flush=True)
        history = []
        model = dense
        if count:
            model, checkpoint = restore(args.baseline / "polynomial.pt", settings)
            history = fine_tune(model, offsets, train, validation, settings, args.epochs)
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save({**checkpoint, "state_dict": state, "pruned_offsets": offsets}, directory / "polynomial.pt")
        validation_accuracy, _ = evaluate(model, *validation, settings["batch_size"])
        accuracy, scores = evaluate(model, *test, settings["batch_size"])
        fused_diff = model.verify_fused_export(test[0][:32])
        if count:
            export_model(directory / "model.txt", model, model.image_shape)
            export_samples(
                directory / "samples.txt", *test, hard_scores, scores, seed, settings["encrypted_per_class"],
            )
        metrics = {
            "pruned_offsets": [(tap // 3 - 1, tap % 3 - 1) for tap in offsets],
            "validation_accuracy": validation_accuracy,
            "test_accuracy": accuracy,
            "fused_export_max_diff": fused_diff,
            "history": history,
        }
        (directory / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"{variant}: validation={validation_accuracy:.4f}, test={accuracy:.4f}", flush=True)


if __name__ == "__main__":
    main()
