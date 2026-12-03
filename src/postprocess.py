import torch
from torch.amp import autocast
import numpy as np
from scipy.ndimage import label
from tqdm import tqdm

from src.dataset import load_config, get_dataloaders
from src.model import get_model
from src.evaluate import calculate_brats_regions


def remove_small_islands(pred_numpy: np.ndarray) -> np.ndarray:
    """Keeps only the largest 3D connected component using tight bounding-box cropping."""
    nonzero_coords = np.argwhere(pred_numpy > 0)
    if nonzero_coords.shape[0] == 0:
        return pred_numpy

    # Crop to tight 3D bounding box so scipy.ndimage.label scans ~5% of the volume
    z0, y0, x0 = nonzero_coords.min(axis=0)
    z1, y1, x1 = nonzero_coords.max(axis=0) + 1
    sub_vol = pred_numpy[z0:z1, y0:y1, x0:x1]

    binary_tumor = (sub_vol > 0).astype(np.uint8)
    labeled_islands, num_islands = label(binary_tumor)

    if num_islands <= 1:
        return pred_numpy

    island_sizes = np.bincount(labeled_islands.ravel())
    island_sizes[0] = 0
    largest_island_label = island_sizes.argmax()

    clean_pred = np.zeros_like(pred_numpy)
    clean_pred[z0:z1, y0:y1, x0:x1] = sub_vol * (labeled_islands == largest_island_label)
    return clean_pred


def run_postprocessing():
    config = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"🧹 Starting Post-Processing on device: {device} (AMP={use_amp})")

    _, val_loader = get_dataloaders(config)
    model = get_model(config).to(device)

    weight_path = f"{config['paths']['checkpoint_dir']}/unet_epoch_32.pth"
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model.eval()

    raw_records = {k: [] for k in ["WT", "TC", "ET", "NCR", "ED"]}
    clean_records = {k: [] for k in ["WT", "TC", "ET", "NCR", "ED"]}
    skipped = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Cleaning Predictions"):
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

                raw_preds = torch.argmax(outputs, dim=1)

                raw_metrics = calculate_brats_regions(raw_preds, masks)
                for k, v in raw_metrics.items():
                    if not np.isnan(v):
                        raw_records[k].append(v)

                pred_np = raw_preds[0].cpu().numpy()
                clean_pred_np = remove_small_islands(pred_np)
                clean_preds = torch.from_numpy(clean_pred_np).to(device, non_blocking=True).unsqueeze(0)

                clean_metrics = calculate_brats_regions(clean_preds, masks)
                for k, v in clean_metrics.items():
                    if not np.isnan(v):
                        clean_records[k].append(v)

            except Exception as e:
                skipped += 1
                print(f"\n⚠️ Skipping validation patient due to error: {e}")
                continue

    if skipped > 0:
        print(f"\n🛡️ Data Shield bypassed {skipped} corrupted validation volume(s).")

    print("\n" + "=" * 54)
    print("✨ POST-PROCESSING RESULTS (RAW vs CLEAN DICE) ✨")
    print("=" * 54)
    for region, label_name in [
        ("WT", "Whole Tumor (WT)"),
        ("TC", "Tumor Core  (TC)"),
        ("ET", "Enhancing   (ET)"),
        ("NCR", "Necrotic Core (NCR)"),
        ("ED", "Edema         (ED)"),
    ]:
        print(f"{label_name:22s} {np.mean(raw_records[region]):.4f}  --->  {np.mean(clean_records[region]):.4f}")
    print("=" * 54)


if __name__ == "__main__":
    run_postprocessing()