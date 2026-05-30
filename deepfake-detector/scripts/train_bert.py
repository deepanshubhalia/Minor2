"""
Training Script — BERT Fine-tuning for Text Fake News Detection
Fine-tune bert-base-uncased on LIAR / FakeNewsNet datasets

Usage:
  python scripts/train_bert.py --data_csv /data/liar_dataset.csv --epochs 5
"""

BERT_CODE = '''
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
import pandas as pd
import argparse, os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


class FakeNewsDataset(Dataset):
    """Expects CSV with columns: text, label (0=real, 1=fake)"""
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.encodings = tokenizer(list(texts), truncation=True, padding=True,
                                   max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}, self.labels[idx]


def train_bert(data_csv, epochs=5, batch_size=16, lr=2e-5, save_path="model_weights/bert_fakenews.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning BERT on {device}")

    df = pd.read_csv(data_csv)
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"].values, df["label"].values, test_size=0.1, random_state=42, stratify=df["label"]
    )

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to(device)

    train_ds = FakeNewsDataset(X_train, y_train, tokenizer)
    val_ds   = FakeNewsDataset(X_val, y_val, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps // 10,
                                                 num_training_steps=total_steps)

    best_f1 = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for inputs, labels in train_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                preds = model(**inputs).logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1  = f1_score(all_labels, all_preds, average="weighted")
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({"model_state": model.state_dict(), "f1": f1, "epoch": epoch}, save_path)
            print(f"  ✓ Saved (F1: {best_f1:.4f})")

    print(f"Done. Best F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", required=True, help="CSV with text,label columns")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--save", default="model_weights/bert_fakenews.pth")
    args = parser.parse_args()
    train_bert(args.data_csv, args.epochs, args.batch_size, args.lr, args.save)
'''

print("BERT training script generated.")
print("Requirements: transformers>=4.40, torch>=2.0, scikit-learn, pandas")
print("Run: python scripts/train_bert.py --data_csv /data/liar_dataset.csv --epochs 5")

import os
out_path = os.path.join(os.path.dirname(__file__), "_bert_model.py")
with open(out_path, "w") as f:
    f.write(BERT_CODE)
print(f"Model code written to {out_path}")
