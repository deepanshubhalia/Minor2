"""
Training Script — Convolutional Autoencoder
Train on real face images (FaceForensics++, Celeb-DF)
High reconstruction error → deepfake detected

Usage:
  python scripts/train_autoencoder.py --data_dir /data/real_faces --epochs 50
"""

import argparse
import os
import numpy as np

# ── PyTorch Autoencoder Architecture ──
AUTOENCODER_CODE = '''
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import glob, os, argparse


class FaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.paths = glob.glob(os.path.join(root_dir, "**/*.jpg"), recursive=True) + \
                     glob.glob(os.path.join(root_dir, "**/*.png"), recursive=True)
        self.transform = transform

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, img  # input = target for autoencoder


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 112x112
            nn.ReLU(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 56x56
            nn.ReLU(), nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 28x28
            nn.ReLU(), nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),# 14x14
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(), nn.BatchNorm2d(128),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(), nn.BatchNorm2d(64),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(), nn.BatchNorm2d(32),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x): return self.decoder(self.encoder(x))

    def reconstruction_error(self, x):
        with torch.no_grad():
            recon = self.forward(x)
            return torch.mean((x - recon) ** 2, dim=[1, 2, 3])


def train(data_dir, epochs=50, batch_size=32, lr=1e-3, save_path="autoencoder.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    dataset = FaceDataset(data_dir, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    model = ConvAutoencoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for imgs, targets in loader:
            imgs = imgs.to(device)
            recon = model(imgs)
            loss = criterion(recon, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        scheduler.step()
        print(f"Epoch {epoch:03d}/{epochs} | Loss: {avg:.6f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        if avg < best_loss:
            best_loss = avg
            torch.save({"model_state": model.state_dict(), "loss": avg, "epoch": epoch}, save_path)
            print(f"  ✓ Saved checkpoint (best loss: {best_loss:.6f})")

    print(f"Training complete. Best loss: {best_loss:.6f}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save", default="model_weights/autoencoder.pth")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.save)
'''

print("Autoencoder training script written.")
print("Run with PyTorch installed:")
print("  python scripts/train_autoencoder.py --data_dir /data/real_faces --epochs 50")

with open(__file__.replace("train_autoencoder.py", "_autoencoder_model.py"), "w") as f:
    f.write(AUTOENCODER_CODE)
