"""Train and evaluate a convolutional network on Fashion-MNIST."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from .inference import DEFAULT_MEAN, DEFAULT_STD
from .model import CLASS_NAMES, FashionCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/fashion_mnist_cnn.pt")
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="'auto' uses CUDA when it is available.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA a été demandé, mais aucun GPU CUDA n'est disponible.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def make_loaders(args: argparse.Namespace, device: torch.device):
    if not 0 < args.validation_ratio < 1:
        raise ValueError("--validation-ratio doit être strictement compris entre 0 et 1.")

    preprocessing = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((DEFAULT_MEAN,), (DEFAULT_STD,)),
        ]
    )
    full_train = datasets.FashionMNIST(
        root=args.data_dir, train=True, download=True, transform=preprocessing
    )
    test_dataset = datasets.FashionMNIST(
        root=args.data_dir, train=False, download=True, transform=preprocessing
    )

    validation_size = int(len(full_train) * args.validation_ratio)
    training_size = len(full_train) - validation_size
    generator = torch.Generator().manual_seed(args.seed)
    training_dataset, validation_dataset = random_split(
        full_train, (training_size, validation_size), generator=generator
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    return (
        DataLoader(training_dataset, shuffle=True, **loader_options),
        DataLoader(validation_dataset, shuffle=False, **loader_options),
        DataLoader(test_dataset, shuffle=False, **loader_options),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


def save_checkpoint(model, output: Path, epoch: int, validation_accuracy: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "mean": DEFAULT_MEAN,
            "std": DEFAULT_STD,
            "epoch": epoch,
            "validation_accuracy": validation_accuracy,
            "architecture": "FashionCNN",
        },
        output,
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs et --batch-size doivent être supérieurs à zéro.")

    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Appareil utilisé : {device}")
    training_loader, validation_loader, test_loader = make_loaders(args, device)

    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    best_accuracy = -1.0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, training_loader, criterion, optimizer, device
        )
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        scheduler.step(validation_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"Époque {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.2%} | "
            f"validation loss={validation_loss:.4f}, acc={validation_accuracy:.2%}"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            save_checkpoint(model, args.output, epoch, validation_accuracy)
            print(f"  -> meilleur modèle sauvegardé dans {args.output}")

    predictor_checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(predictor_checkpoint["model_state_dict"])
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    history_path = args.output.with_name("history.json")
    history_path.write_text(
        json.dumps(
            {
                "epochs": history,
                "best_validation_accuracy": best_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Test | loss={test_loss:.4f}, accuracy={test_accuracy:.2%}")
    print(f"Historique sauvegardé dans {history_path}")


if __name__ == "__main__":
    main()
