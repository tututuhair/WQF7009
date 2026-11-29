import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import ImageFolder
from torchvision.models import VGG16_Weights, vgg16

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "xai-series" / "data" / "brain_mri"
TRAIN_ROOT = DATA / "training"
TEST_ROOT = DATA / "testing"
RESULTS = ROOT / "results"
WEIGHTS = VGG16_Weights.IMAGENET1K_V1
SEED = 7009


class CNNModel(nn.Module):
    """VGG16 with the four-class head used in the supplied 05_lrp.py."""

    def __init__(self, num_classes):
        super().__init__()
        self.vgg16 = vgg16(weights=WEIGHTS)
        self.vgg16.requires_grad_(False)
        self.vgg16.classifier[6] = nn.Linear(self.vgg16.classifier[6].in_features, num_classes)

    def embed(self, images):
        features = self.vgg16.features(images)
        pooled = self.vgg16.avgpool(features)
        return self.vgg16.classifier[:6](torch.flatten(pooled, 1))

    def forward(self, images):
        return self.vgg16(images)


def preprocessing():
    return torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224), antialias=True),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        ),
    ])


def load_data():
    transform = preprocessing()
    train = ImageFolder(TRAIN_ROOT, transform=transform)
    test = ImageFolder(TEST_ROOT, transform=transform)
    inventory = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    for name, dataset in (("training", train), ("testing", test)):
        counts = Counter(dataset.classes[label] for label in dataset.targets)
        if counts != inventory["counts"][name]:
            raise ValueError(f"{name} does not match the downloaded archive inventory")
    if train.class_to_idx != test.class_to_idx or len(train.classes) != 4:
        raise ValueError("Expected the same four class indices in training and testing")
    for dataset in (train, test):
        sample, _ = dataset[0]
        if sample.shape != (3, 224, 224) or not sample.isfinite().all():
            raise ValueError("Unexpected image tensor from loader")
    duplicates = set(inventory["cross_split_exact_rgb_pixel_matches_in_training"])
    indexes = [
        i for i, (path, _) in enumerate(train.samples)
        if Path(path).relative_to(DATA).as_posix() not in duplicates
    ]
    evidence = {
        "TRAIN_ROOT": str(TRAIN_ROOT),
        "TEST_ROOT": str(TEST_ROOT),
        "class_to_idx": train.class_to_idx,
        "source_counts": inventory["counts"],
        "training_images_used": len(indexes),
        "training_images_excluded_for_exact_test_pixel_match": len(train) - len(indexes),
        "testing_images": len(test),
        "sample_tensor_shape": list(sample.shape),
    }
    (RESULTS / "loader_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2), flush=True)
    return Subset(train, indexes), test


def evaluate(model, test, loader, device):
    n = len(test.classes)
    counts = torch.zeros((n, n), dtype=torch.int64)
    position = 0
    with (RESULTS / "test_predictions.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["image", "dataset_label", "prediction", "top_softmax_probability", *[f"logit_{c}" for c in test.classes]])
        with torch.inference_mode():
            for images, labels in loader:
                logits = model(images.to(device, memory_format=torch.channels_last)).cpu()
                prediction = logits.argmax(1)
                counts += torch.bincount(labels * n + prediction, minlength=n*n).reshape(n,n)
                for label, pred, prob, row in zip(labels.tolist(), prediction.tolist(), logits.softmax(1).amax(1).tolist(), logits.tolist()):
                    path = Path(test.samples[position][0]).relative_to(TEST_ROOT).as_posix()
                    writer.writerow([path, test.classes[label], test.classes[pred], prob, *row])
                    position += 1
    assert position == len(test) == counts.sum().item()
    matrix = counts.tolist()
    with (RESULTS / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["actual / predicted", *test.classes])
        writer.writerows([label, *row] for label, row in zip(test.classes, matrix))
    per_class = {}
    for i, label in enumerate(test.classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_class[label] = {
            "support": support, "correct": tp,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support,
            "f1": 2 * tp / (support + predicted),
        }
    return {
        "test_images": position, "correct": counts.trace().item(),
        "accuracy": counts.trace().item() / position,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / n,
        "classes": test.classes, "confusion_matrix": matrix, "per_class": per_class,
        "score_calibration_assessed": False,
    }


def train_and_evaluate(train, test, epochs, batch_size):
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pinned = device.type == "cuda"
    generator = torch.Generator().manual_seed(SEED)
    print(f"Device: {torch.cuda.get_device_name(device) if pinned else device}", flush=True)
    torch.hub.set_dir(str(ROOT / ".cache" / "torch" / "hub"))
    model = CNNModel(len(test.classes)).to(device=device, memory_format=torch.channels_last).eval()
    training_loader = DataLoader(train, batch_size=batch_size, pin_memory=pinned)
    embeddings, labels = [], []
    with torch.no_grad():
        for i, (images, targets) in enumerate(training_loader):
            embeddings.append(model.embed(images.to(device, memory_format=torch.channels_last)))
            labels.append(targets.to(device))
            if (i+1) % 20 == 0 or i+1 == len(training_loader):
                print(f"Training features: {i+1}/{len(training_loader)} batches", flush=True)
    features = TensorDataset(torch.cat(embeddings), torch.cat(labels))
    fit_loader = DataLoader(features, batch_size=batch_size, shuffle=True, generator=generator)
    head = model.vgg16.classifier[6]
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    history = []
    for epoch in range(1, epochs + 1):
        epoch_loss = torch.zeros((), device=device)
        for x, y in fit_loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(x), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(y)
        avg_loss = epoch_loss.item() / len(train)
        history.append(avg_loss)
        print(f"Epoch {epoch:02}/{epochs}: training cross-entropy {avg_loss:.5f}", flush=True)
    configuration = {
        "architecture": "torchvision VGG16 with four-class linear head",
        "base_weights": WEIGHTS.name,
        "base_url": WEIGHTS.url,
        "trainable_layers": ["vgg16.classifier.6"],
        "input": "RGB, resize directly to 224x224 bilinear antialiased, ImageNet normalization",
        "validation_split": None,
        "checkpoint_selection": "fixed final training epoch",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss": "CrossEntropyLoss",
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": SEED,
        "device": torch.cuda.get_device_name(device) if pinned else str(device),
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "training_loss": history,
    }
    checkpoint = RESULTS / "vgg16_brain_mri_head.pt"
    torch.save({"classifier_head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "class_to_idx": test.class_to_idx, "configuration": configuration}, checkpoint)
    # Confirm the saved head restores all fitted parameters before evaluating.
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head.load_state_dict(restored["classifier_head"], strict=True)
    test_loader = DataLoader(test, batch_size=batch_size, pin_memory=pinned)
    metrics = evaluate(model, test, test_loader, device)
    summary = {"configuration": configuration, **metrics}
    (RESULTS / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train, test = load_data()
    if not args.check_data:
        train_and_evaluate(train, test, args.epochs, args.batch_size)

