import os
import pytest
from src.dataset import load_config, get_dataloaders


def test_dataloader_shapes():
    config = load_config("configs/config.yaml")
    has_data = os.path.exists(config["data"]["data_dir"]) or os.path.exists(
        config["data"].get("fallback_dir", "")
    )
    if not has_data:
        pytest.skip("Local MRI dataset not present in CI environment.")

    train_loader, _ = get_dataloaders(config)
    batch = next(iter(train_loader))

    assert batch["image"].shape[1] == 4
    assert batch["seg"].ndim in (4, 5)


if __name__ == "__main__":
    test_dataloader_shapes()
    print("✅ DataLoader verification successful!")