import torch
import numpy as np
from tqdm import tqdm

from src.dataset import load_config, get_dataloaders
from src.model import get_model
from torch.amp import autocast

def _binary_dice(pred_bool: torch.Tensor, target_bool: torch.Tensor) -> float:
    intersection = (pred_bool & target_bool).sum().item()
    total_voxels = pred_bool.sum().item() + target_bool.sum().item()
    if total_voxels == 0:
        return np.nan
    return (2.0 * intersection) / total_voxels


def calculate_dice(preds, targets, num_classes=4):
    """Backward-compatible per-class Dice score [NCR, ED, ET]."""
    dice_scores = []
    for cls in range(1, num_classes):
        score = _binary_dice(preds == cls, targets == cls)
        dice_scores.append(1.0 if np.isnan(score) else score)
    return dice_scores


def calculate_brats_regions(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """
    Computes both individual sub-region Dice (NCR, ED, ET) and
    official BraTS hierarchical composite regions (WT, TC, ET).
    """
    ncr = _binary_dice(preds == 1, targets == 1)
    ed = _binary_dice(preds == 2, targets == 2)
    et = _binary_dice(preds == 3, targets == 3)

    wt = _binary_dice(preds > 0, targets > 0)
    tc = _binary_dice((preds == 1) | (preds == 3), (targets == 1) | (targets == 3))

    return {"WT": wt, "TC": tc, "ET": et, "NCR": ncr, "ED": ed}


def evaluate():
    config = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"🔬 Starting Evaluation on device: {device} (AMP={use_amp})")

    _, val_loader = get_dataloaders(config)
    model = get_model(config).to(device)

    weight_path = f"{config['paths']['checkpoint_dir']}/unet_epoch_32.pth"
    print(f"Loading weights from: {weight_path}")
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model.eval()

    region_records = {k: [] for k in ["WT", "TC", "ET", "NCR", "ED"]}
    skipped = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            try:
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["seg"].to(device, non_blocking=True)

                if images.shape[1] != 4:
                    skipped += 1
                    continue

                if masks.dim() == 5:
                    masks = masks.squeeze(1)
                masks[masks == 4] = 3

                with autocast("cuda", enabled=use_amp):
                    outputs = model(images)

                preds = torch.argmax(outputs, dim=1)

                metrics = calculate_brats_regions(preds, masks)
                for k, val in metrics.items():
                    if not np.isnan(val):
                        region_records[k].append(val)

            except Exception as e:
                skipped += 1
                print(f"\n⚠️ Skipping validation patient due to error: {e}")
                continue

    if skipped > 0:
        print(f"\n🛡️ Data Shield bypassed {skipped} corrupted validation volume(s).")

    print("\n" + "=" * 48)
    print("🏆 FINAL VALIDATION DICE SCORES (BraTS) 🏆")
    print("=" * 48)
    print(f"Whole Tumor (WT = NCR+ED+ET): {np.mean(region_records['WT']):.4f}")
    print(f"Tumor Core  (TC = NCR+ET):    {np.mean(region_records['TC']):.4f}")
    print(f"Enhancing   (ET):             {np.mean(region_records['ET']):.4f}")
    print("-" * 48)
    print(f"Necrotic Core (NCR):          {np.mean(region_records['NCR']):.4f}")
    print(f"Peritumoral Edema (ED):       {np.mean(region_records['ED']):.4f}")
    print("=" * 48)


if __name__ == "__main__":
    evaluate()