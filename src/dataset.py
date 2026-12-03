import os
import glob
import random
import yaml
import nibabel as nib
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    RandSpatialCropd,
)


def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def _is_valid_patient_folder(folder):
    required_suffixes = ["t1n.nii.gz", "t1c.nii.gz", "t2w.nii.gz", "t2f.nii.gz", "seg.nii.gz"]
    for suffix in required_suffixes:
        matches = glob.glob(os.path.join(folder, f"*{suffix}"))
        if not matches:
            return False
        try:
            # Lightweight header check to shield training from corrupted NIfTI files
            nib.load(matches[0])
        except Exception:
            return False
    return True


def get_dataloaders(config):
    data_dir = config["data"]["data_dir"]
    if not os.path.exists(data_dir) and "fallback_dir" in config["data"]:
        data_dir = config["data"]["fallback_dir"]

    train_ratio = config["data"]["train_ratio"]
    seed = config["data"].get("seed", 42)
    patch_size = config["training"].get("patch_size", [128, 128, 128])

    all_folders = sorted([p for p in glob.glob(os.path.join(data_dir, "*")) if os.path.isdir(p)])
    patient_folders = [f for f in all_folders if _is_valid_patient_folder(f)]
    skipped = len(all_folders) - len(patient_folders)
    if skipped > 0:
        print(f"🛡️ Data Shield: Bypassed {skipped} incomplete/corrupted patient folder(s).")

    # Deterministic patient-level shuffle (prevents subject data leakage)
    rng = random.Random(seed)
    rng.shuffle(patient_folders)

    split_idx = int(len(patient_folders) * train_ratio)
    train_folders = patient_folders[:split_idx]
    val_folders = patient_folders[split_idx:]

    # Fallback when running on a tiny local validation folder (e.g., 1-2 patients)
    if len(train_folders) == 0 and len(val_folders) > 0:
        train_folders = val_folders

    def find_file(folder, suffix):
        match = glob.glob(os.path.join(folder, f"*{suffix}"))
        if not match:
            raise FileNotFoundError(f"Could not find a file ending in {suffix} inside {folder}")
        return match[0]

    train_files = [
        {
            "image": [
                find_file(f, "t1n.nii.gz"),
                find_file(f, "t1c.nii.gz"),
                find_file(f, "t2w.nii.gz"),
                find_file(f, "t2f.nii.gz"),
            ],
            "seg": find_file(f, "seg.nii.gz"),
        }
        for f in train_folders
    ]

    val_files = [
        {
            "image": [
                find_file(f, "t1n.nii.gz"),
                find_file(f, "t1c.nii.gz"),
                find_file(f, "t2w.nii.gz"),
                find_file(f, "t2f.nii.gz"),
            ],
            "seg": find_file(f, "seg.nii.gz"),
        }
        for f in val_folders
    ]

    train_transforms = Compose([
        LoadImaged(keys=["image", "seg"]),
        EnsureChannelFirstd(keys=["image", "seg"]),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        RandSpatialCropd(keys=["image", "seg"], roi_size=patch_size, random_size=False),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "seg"]),
        EnsureChannelFirstd(keys=["image", "seg"]),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])

    print("⏳ Starting Safe Memory Caching... (Optimized for system RAM)")

    train_ds = CacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_rate=0.05,
        num_workers=4,
    )

    val_ds = CacheDataset(
        data=val_files,
        transform=val_transforms,
        cache_rate=0.10,
        num_workers=2,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    return train_loader, val_loader