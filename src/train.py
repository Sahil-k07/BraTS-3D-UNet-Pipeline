import os
import csv
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from src.dataset import load_config, get_dataloaders
from src.model import get_model
from src.losses import BraTSCombinedLoss
from src.evaluate import calculate_brats_regions


class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train():
    config = load_config("configs/config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and config["training"].get("mixed_precision", True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"🚀 Training initiated on device: {device} (AMP={use_amp})")

    train_loader, val_loader = get_dataloaders(config)

    model = get_model(config).to(device)
    criterion = BraTSCombinedLoss(config=config)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    checkpoint_dir = config["paths"]["checkpoint_dir"]
    log_dir = config["paths"].get("log_dir", "outputs/logs")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    num_epochs = config["training"]["max_epochs"]
    csv_path = os.path.join(log_dir, "metrics.csv")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_metric"])

    early_stopper = EarlyStopping(patience=5)
    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        # --- TRAINING PHASE ---
        model.train()
        train_loss_accum = 0.0
        train_batches = 0

        train_loop = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [TRAIN]")
        for batch in train_loop:
            images = batch["image"].to(device)
            masks = batch["seg"].to(device)

            if images.shape[1] != 4:
                continue

            if masks.dim() == 5:
                masks = masks.squeeze(1)
            masks[masks == 4] = 3

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_accum += loss.item()
            train_batches += 1
            train_loop.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss_accum / max(train_batches, 1)

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss_accum = 0.0
        val_batches = 0
        wt_scores = []

        val_loop = tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [VAL]")
        with torch.no_grad():
            for batch in val_loop:
                try:
                    images = batch["image"].to(device)
                    masks = batch["seg"].to(device)

                    if images.shape[1] != 4:
                        continue

                    if masks.dim() == 5:
                        masks = masks.squeeze(1)
                    masks[masks == 4] = 3

                    with autocast("cuda", enabled=use_amp):
                        outputs = model(images)
                        loss = criterion(outputs, masks)

                    preds = torch.argmax(outputs, dim=1)
                    wt = calculate_brats_regions(preds, masks)["WT"]
                    if wt == wt:  # filter NaN
                        wt_scores.append(wt)

                    val_loss_accum += loss.item()
                    val_batches += 1
                    val_loop.set_postfix(val_loss=f"{loss.item():.4f}")

                except Exception as e:
                    print(f"\n⚠️ Skipping validation patient due to error: {e}")
                    continue

        avg_val_loss = val_loss_accum / max(val_batches, 1)
        mean_wt_dice = sum(wt_scores) / max(len(wt_scores), 1)

        print(
            f"\n✅ Epoch {epoch} Summary | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val WT Dice: {mean_wt_dice:.4f}"
        )

        with open(csv_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, avg_train_loss, avg_val_loss, mean_wt_dice])

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(checkpoint_dir, "unet_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"🏆 Best model updated: {best_path}")

        save_path = os.path.join(checkpoint_dir, f"unet_epoch_{epoch}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"💾 Checkpoint saved: {save_path}\n")

        early_stopper(avg_val_loss)
        if early_stopper.early_stop:
            print("🛑 Early stopping triggered. Finishing training.")
            break


if __name__ == "__main__":
    train()