from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split, Subset
from .data import HandXrayDataset
from .model import BoneAgeRegressor

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV with image,bone_age columns")
    p.add_argument("--image-dir", required=True)
    p.add_argument("--output", default="artifacts/bone_age_resnet18.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    torch.manual_seed(42)
    base = HandXrayDataset(args.csv, args.image_dir, augment=False)
    if len(base) < 5:
        raise ValueError("At least five labeled images are required for a train/validation split.")
    n_val = max(1, int(0.2 * len(base)))
    train_idx, val_idx = random_split(range(len(base)), [len(base)-n_val, n_val],
                                      generator=torch.Generator().manual_seed(42))
    train_data = HandXrayDataset(args.csv, args.image_dir, augment=True)
    train_ds = Subset(train_data, list(train_idx))
    val_ds = Subset(base, list(val_idx))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoneAgeRegressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()
    best = float("inf")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.float().to(device)
            optimizer.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
            total += loss.item() * len(y)
        model.eval(); errors = []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).cpu()
                errors.extend((pred - y).abs().tolist())
        mae = sum(errors) / max(1, len(errors))
        print(f"Epoch {epoch:03d}/{args.epochs} train_loss={total/len(train_ds):.4f} val_MAE={mae:.3f} years")
        if mae < best:
            best = mae
            torch.save({"model_state_dict": model.state_dict(), "val_mae_years": best, "epoch": epoch}, out)
    (out.parent / "training_summary.json").write_text(json.dumps({"best_val_mae_years": best, "device": device}, indent=2))
    print(f"Saved best checkpoint to {out}; validation MAE={best:.3f} years")

if __name__ == "__main__":
    main()
