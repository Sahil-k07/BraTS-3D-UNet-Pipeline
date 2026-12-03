import os
import time
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from src.dataset import load_config
from src.model import get_model


def quantize_model():
    config = load_config("configs/config.yaml")
    ckpt_dir = config["paths"]["checkpoint_dir"]
    weight_path = os.path.join(ckpt_dir, "unet_epoch_32.pth")

    print("🧠 Loading original FP32 model...")
    model_fp32 = get_model(config).to("cpu")
    model_fp32.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model_fp32.eval()

    original_size = os.path.getsize(weight_path) / (1024 * 1024)
    print(f"📦 Original Model Size (FP32): {original_size:.2f} MB")

    # 1. Save FP16 Compressed Checkpoint (2x disk/RAM reduction, natively supported in PyTorch)
    fp16_path = os.path.join(ckpt_dir, "unet_epoch_32_FP16.pth")
    torch.save({k: v.half() for k, v in model_fp32.state_dict().items()}, fp16_path)
    fp16_size = os.path.getsize(fp16_path) / (1024 * 1024)
    print(f"📦 Half-Precision Size (FP16): {fp16_size:.2f} MB ({original_size / fp16_size:.1f}x smaller)")

    # 2. Export to ONNX & Apply Genuine INT8 Conv3d Quantization
    onnx_fp32_path = os.path.join(ckpt_dir, "unet_epoch_32.onnx")
    onnx_int8_path = os.path.join(ckpt_dir, "unet_epoch_32_INT8.onnx")
    dummy_input = torch.randn(1, 4, 128, 128, 128)

    print("\n🗜️ Exporting ONNX graph and quantizing 3D convolutions to INT8...")
    torch.onnx.export(
        model_fp32,
        dummy_input,
        onnx_fp32_path,
        input_names=["mri_volume"],
        output_names=["logits"],
        opset_version=17,
    )
    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QUInt8,
    )

    quantized_size = os.path.getsize(onnx_int8_path) / (1024 * 1024)
    print(f"📦 Quantized ONNX Size (INT8): {quantized_size:.2f} MB ({original_size / quantized_size:.1f}x smaller)")

    # 3. Warmed-up CPU Speed Test
    print("\n⏱️ Running warmed-up CPU Speed Test...")
    dummy_np = dummy_input.numpy()
    ort_session = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        _ = model_fp32(dummy_input)
        start = time.perf_counter()
        _ = model_fp32(dummy_input)
        fp32_time = time.perf_counter() - start

    _ = ort_session.run(None, {"mri_volume": dummy_np})
    start = time.perf_counter()
    _ = ort_session.run(None, {"mri_volume": dummy_np})
    int8_time = time.perf_counter() - start

    print("-" * 44)
    print(f"🐢 PyTorch FP32 CPU Inference: {fp32_time:.3f} seconds")
    print(f"🐇 ONNX INT8    CPU Inference: {int8_time:.3f} seconds")
    print("-" * 44)


if __name__ == "__main__":
    quantize_model()