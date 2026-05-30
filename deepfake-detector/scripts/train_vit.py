"""
Training Script — Vision Transformer (ViT) Fine-tuning
Fine-tune google/vit-base-patch16-224 on FaceForensics++ / Celeb-DF

Usage:
  python scripts/train_vit.py --real_dir /data/real --fake_dir /data/fake --epochs 10
"""

VIT_CODE = '''
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import ViTForImageClassification, ViTFeatureExtractor
from PIL import Image
import glob, os, argparse


class DeepfakeDataset(Dataset):
    def __init__(self, real_dir, fake_dir, feature_extractor):
        self.real = [(p, 0) for p in glob.glob(os.path.join(real_dir, "**/*.jpg"), recursive=True)]
        self.fake = [(p, 1) for p in glob.glob(os.path.join(fake_dir, "**/*.jpg"), recursive=True)]
        self.data = self.real + self.fake
        self.fe = feature_extractor

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        img = Image.open(path).convert("RGB")
        inputs = self.fe(images=img, return_tensors="pt")
        return {k: v.squeeze(0) for k, v in inputs.items()}, label


def train_vit(real_dir, fake_dir, epochs=10, lr=2e-5, save_path="model_weights/vit_deepfake.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning ViT on {device}")

    fe = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224")
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=2,
        ignore_mismatched_sizes=True
    ).to(device)

    dataset = DeepfakeDataset(real_dir, fake_dir, fe)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, correct = 0, 0
        for inputs, labels in train_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            outputs = model(**inputs).logits
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = labels.to(device)
                preds = model(**inputs).logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total

        print(f"Epoch {epoch:02d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({"model_state": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, save_path)
            print(f"  ✓ Saved checkpoint (val_acc: {best_val_acc:.4f})")

    print(f"Training complete. Best Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_dir", required=True)
    parser.add_argument("--fake_dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--save", default="model_weights/vit_deepfake.pth")
    args = parser.parse_args()
    train_vit(args.real_dir, args.fake_dir, args.epochs, args.lr, args.save)
'''

print("ViT fine-tuning script generated.")
print("Requirements: transformers>=4.40, torch>=2.0")
print("Run: python scripts/train_vit.py --real_dir /data/real --fake_dir /data/fake")
