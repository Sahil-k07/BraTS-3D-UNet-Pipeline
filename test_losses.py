import torch
from src.losses import BraTSCombinedLoss


def test_combined_loss_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dummy_logits = torch.randn(1, 4, 64, 64, 64, device=device, requires_grad=True)
    dummy_targets = torch.randint(0, 4, (1, 64, 64, 64), device=device)

    criterion = BraTSCombinedLoss(dice_weight=0.5, focal_weight=0.5)
    loss = criterion(dummy_logits, dummy_targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert dummy_logits.grad is not None


if __name__ == "__main__":
    test_combined_loss_backward()
    print("✅ Loss forward & backward pass successful!")