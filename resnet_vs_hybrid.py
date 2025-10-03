import os
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# ============================================================
#  CONFIG
# ============================================================
CONFIG = {
    "seed": 42,
    "image_folder": "filtered_images",
    "image_label_csv": "filtered_image_label.csv",
    "translated_csv": "filtered_translated_fixed.csv",
    "image_size": 224,
    "batch_size": 32,
    "epochs": 10,
    "learning_rate": 1e-4,
    "num_classes": 2,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

# ============================================================
#  SEEDING
# ============================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(CONFIG["seed"])

# ============================================================
#  DATASET
# ============================================================
class HistologyDataset(Dataset):
    def __init__(self, df, image_folder, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_folder, row["path"])
        image = Image.open(img_path).convert("RGB")
        label = int(row["histo_label"])
        if self.transform:
            image = self.transform(image)
        return image, label

# ============================================================
#  DATA PREPROCESSING
# ============================================================
def preprocess_csv(image_label_csv, translated_csv):
    image_df = pd.read_csv(image_label_csv)
    translated_df = pd.read_csv(translated_csv)
    merged_df = pd.merge(image_df, translated_df, on="patient_name", how="inner")
    merged_df = merged_df.dropna().drop_duplicates()
    if not {"path", "histo_label"}.issubset(merged_df.columns):
        raise ValueError("CSV must contain 'path' and 'histo_label'")
    return merged_df

def make_loaders(df, image_folder, batch_size, image_size):
    transform_train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    transform_val = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_df = df.sample(frac=0.8, random_state=CONFIG["seed"])
    val_df = df.drop(train_df.index)

    train_ds = HistologyDataset(train_df, image_folder, transform_train)
    val_ds = HistologyDataset(val_df, image_folder, transform_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, train_df, val_df

# ============================================================
#  MODELS
# ============================================================
class ClassicalResNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.base = models.resnet18(weights="IMAGENET1K_V1")
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.base(x)

class QuantumLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.tanh(self.fc(x))  # fake quantum nonlinearity

class HybridResNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.base = models.resnet18(weights="IMAGENET1K_V1")
        in_features = self.base.fc.in_features
        self.base.fc = nn.Identity()
        self.q_layer = QuantumLayer(in_features, in_features)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        feats = self.base(x)
        q_feats = self.q_layer(feats)
        return self.classifier(q_feats)

# ============================================================
#  TRAINING UTILS
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total

# ============================================================
#  PLOT UTILS (COMBINED PLOTS, SAVE AS SVG)
# ============================================================
def plot_comparison(histories, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(next(iter(histories.values()))["train_acc"]) + 1)

    plt.figure(figsize=(12, 5))

    # Loss Curves
    plt.subplot(1, 2, 1)
    for model_name, history in histories.items():
        plt.plot(epochs, history["train_loss"], label=f"{model_name} Train Loss", marker="o")
        plt.plot(epochs, history["val_loss"], label=f"{model_name} Val Loss", marker="s")
    plt.title("Loss Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    # Accuracy Curves
    plt.subplot(1, 2, 2)
    for model_name, history in histories.items():
        plt.plot(epochs, history["train_acc"], label=f"{model_name} Train Acc", marker="o")
        plt.plot(epochs, history["val_acc"], label=f"{model_name} Val Acc", marker="s")
    plt.title("Accuracy Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()

    save_path = os.path.join(save_dir, "training_curves_comparison.svg")
    plt.savefig(save_path, format="svg")
    plt.close()
    print(f"Saved combined training curves to {save_path}")

# ============================================================
#  MAIN
# ============================================================
def main():
    df = preprocess_csv(CONFIG["image_label_csv"], CONFIG["translated_csv"])
    train_loader, val_loader, _, _ = make_loaders(
        df, CONFIG["image_folder"], CONFIG["batch_size"], CONFIG["image_size"]
    )

    models_to_train = {
        "Classical": ClassicalResNet(CONFIG["num_classes"]),
        "Hybrid": HybridResNet(CONFIG["num_classes"])
    }

    histories = {}

    for name, model in models_to_train.items():
        print(f"\n=== Training {name} ===")
        model = model.to(CONFIG["device"])
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(CONFIG["epochs"]):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, CONFIG["device"])
            val_loss, val_acc = validate(model, val_loader, criterion, CONFIG["device"])

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"Epoch {epoch+1}/{CONFIG['epochs']} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        histories[name] = history

    # plot combined curves for all models
    plot_comparison(histories)

if __name__ == "__main__":
    main()
