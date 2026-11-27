"""
Ray Tune hyperparameter search for the Oxford-IIIT Pet classification task.

Run inside your activated virtual environment:
    python FILE_NAME.py

The script tunes on the validation split only, then trains a fresh model with
the best configuration and evaluates the held-out test split once.
"""
import os
import csv
# Avoid excessive CPU thread contention when Ray launches multiple trials.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import random
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from ray import tune
from ray.tune.schedulers import ASHAScheduler

SEED = 42
NUM_CLASSES = 37
IMAGE_SIZE = 128
DATA_ROOT = os.path.abspath("./data")
TUNE_SAMPLES = 10
TUNE_EPOCHS = 12
FINAL_EPOCHS = 40
NUM_WORKERS = 2

def build_model():
    return LeNet5(num_classes=NUM_CLASSES)

class LeNet5(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = torch.relu(self.pool1(self.conv1(x)))
        x = torch.relu(self.pool2(self.conv2(x)))
        x = self.adaptive_pool(x).flatten(1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class Cutout:
    def __init__(self, size=32, p=0.5):
        self.size = size
        self.p = p

    def __call__(self, image):
        if torch.rand(1).item() > self.p:
            return image
        _, height, width = image.shape
        y = torch.randint(0, height, (1,)).item()
        x = torch.randint(0, width, (1,)).item()
        y1, y2 = max(0, y-self.size//2), min(height, y+self.size//2)
        x1, x2 = max(0, x-self.size//2), min(width, x+self.size//2)
        image[:, y1:y2, x1:x2] = 0
        return image

def make_datasets():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        Cutout(size=32, p=0.5),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    trainval_train = datasets.OxfordIIITPet(
        root=DATA_ROOT, split="trainval", target_types="category",
        download=True, transform=train_transform)
    trainval_eval = datasets.OxfordIIITPet(
        root=DATA_ROOT, split="trainval", target_types="category",
        download=True, transform=eval_transform)
    test_dataset = datasets.OxfordIIITPet(
        root=DATA_ROOT, split="test", target_types="category",
        download=True, transform=eval_transform)

    # Reproduce the original fixed 80/20 train/validation split.
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(trainval_train), generator=generator).tolist()
    train_size = int(0.8 * len(trainval_train))
    train_indices, val_indices = indices[:train_size], indices[train_size:]
    return (Subset(trainval_train, train_indices),
            Subset(trainval_eval, val_indices), test_dataset)

def make_optimizer(model, config):
    if config["optimizer"] == "Adam":
        return torch.optim.Adam(
            model.parameters(), lr=config["lr"],
            weight_decay=config["weight_decay"])
    return torch.optim.SGD(
        model.parameters(), lr=config["lr"],
        weight_decay=config["weight_decay"], momentum=0.9)

def run_training_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / max(1, len(loader)), 100.0 * correct / max(1, total)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss_sum += criterion(outputs, labels).item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / max(1, len(loader)), 100.0 * correct / max(1, total)

def make_loaders(train_dataset, val_dataset, batch_size):
    # num_workers=0 is the most robust default inside Ray workers on Linux.
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0,
                            pin_memory=torch.cuda.is_available())
    return train_loader, val_loader

def train_tune_trial(config, train_dataset, val_dataset):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(
        train_dataset, val_dataset, config["batch_size"])
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)

    for epoch in range(TUNE_EPOCHS):
        run_training_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        # ASHA uses this report to compare trials and stop weak ones early.
        tune.report({"val_loss": val_loss, "val_accuracy": val_accuracy,
                     "training_iteration": epoch + 1})

def save_training_plots(history, model_name):
    """Save high-resolution loss and accuracy curves for the final training run."""
    epochs = range(1, len(history["train_loss"]) + 1)
    output_dir = "training_graphs"
    os.makedirs(output_dir, exist_ok=True)

    # Also save the underlying epoch-by-epoch values as a CSV for tables/reporting.
    csv_path = os.path.join(output_dir, f"{model_name}_training_history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "training_loss", "validation_loss",
                         "training_accuracy_percent", "validation_accuracy_percent"])
        for i in range(len(history["train_loss"])):
            writer.writerow([i + 1, history["train_loss"][i], history["val_loss"][i],
                             history["train_accuracy"][i], history["val_accuracy"][i]])

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Training loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Validation loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} - Training and validation loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(output_dir, f"{model_name}_loss.png")
    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Training accuracy", linewidth=2)
    plt.plot(epochs, history["val_accuracy"], label="Validation accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"{model_name} - Training and validation accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    accuracy_path = os.path.join(output_dir, f"{model_name}_accuracy.png")
    plt.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved loss graph to: {loss_path}")
    print(f"Saved accuracy graph to: {accuracy_path}")
    print(f"Saved epoch metrics CSV to: {csv_path}")


def train_final_model(config, train_dataset, val_dataset, test_dataset):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(
        train_dataset, val_dataset, config["batch_size"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"],
                             shuffle=False, num_workers=0,
                             pin_memory=torch.cuda.is_available())
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)

    best_val_loss = float("inf")
    best_state = None
    history = {
        "train_loss": [], "val_loss": [],
        "train_accuracy": [], "val_accuracy": [],
    }
    patience, no_improve = 8, 0
    start = time.time()

    for epoch in range(FINAL_EPOCHS):
        train_loss, train_accuracy = run_training_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        print(f"Final fit epoch {epoch+1}/{FINAL_EPOCHS} | "
              f"train loss {train_loss:.4f} acc {train_accuracy:.2f}% | "
              f"val loss {val_loss:.4f} acc {val_accuracy:.2f}%")
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping final training.")
                break

    # Plot the metrics recorded during the final fit using the best Ray Tune config.
    save_training_plots(history, "lenet5")

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), 'lenet5_best_model.pth')
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(f"\nBest tuning configuration: {config}")
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.2f}%")
    print(f"Saved final model to: {'lenet5_best_model.pth'}")
    print(f"Final training time: {(time.time()-start)/60:.2f} minutes")

def main():
    seed_everything()
    print(f"Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    train_dataset, val_dataset, test_dataset = make_datasets()

    search_space = {
        "lr": tune.loguniform(1e-4, 1e-2),
        "weight_decay": tune.choice([1e-5, 1e-4, 1e-3]),
        "batch_size": tune.choice([8, 16, 32]),
        "optimizer": tune.choice(["Adam", "SGD"]),
    }
    scheduler = ASHAScheduler(
        metric="val_accuracy", mode="max",
        max_t=TUNE_EPOCHS, grace_period=3, reduction_factor=2)

    # A single GPU is assigned to each trial if CUDA is available.
    resources = {"cpu": 2, "gpu": 1 if torch.cuda.is_available() else 0}
    trainable = tune.with_parameters(
        train_tune_trial,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainable = tune.with_resources(trainable, resources=resources)
    tuner = tune.Tuner(
        trainable,
        param_space=search_space,
        tune_config=tune.TuneConfig(
            # ASHAScheduler already defines metric="val_accuracy" and mode="max".
            # Do not repeat them here; Ray versions may reject the duplicate settings.
            num_samples=TUNE_SAMPLES, scheduler=scheduler),
        run_config=tune.RunConfig(name='lenet5_raytune'),
    )
    results = tuner.fit()
    best = results.get_best_result(metric="val_accuracy", mode="max")
    print("\nBest validation accuracy:", best.metrics.get("val_accuracy"))
    print("Best hyperparameters:", best.config)
    train_final_model(best.config, train_dataset, val_dataset, test_dataset)

if __name__ == "__main__":
    main()
