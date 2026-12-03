import torch
from src.model import get_model, count_parameters
from src.dataset import load_config


def test_model_forward_pass():
    config = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(config).to(device)
    trainable_params = count_parameters(model)
    assert trainable_params > 0

    dummy_input = torch.randn(1, 4, 128, 128, 128, device=device)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, 4, 128, 128, 128)


if __name__ == "__main__":
    test_model_forward_pass()
    print("✅ Model forward pass successful!")