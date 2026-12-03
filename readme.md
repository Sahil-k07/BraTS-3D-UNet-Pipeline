# 🧠 3D Brain Tumor Segmentation (BraTS)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-Medical_AI-00A4E4.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8-005CED.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

An end-to-end deep learning pipeline for 3D volumetric medical image segmentation on multi-modal MRI scans ($T1$, $T1c$, $T2$, $FLAIR$) from the **BraTS** dataset, built with **PyTorch**, **MONAI**, **ONNX Runtime**, and **Streamlit**.

## 🌟 Engineering Highlights

* **Custom 3D U-Net + MONAI Volumetric Pipeline:** Custom PyTorch 3D U-Net (`[32, 64, 128, 256]` feature hierarchy with automatic odd-dimension skip-connection padding) paired with MONAI `CacheDataset` and channel-wise non-zero z-score normalization (`NormalizeIntensityd`).
* **Combined Foreground Dice + Focal Loss:** Tackles extreme voxel-level class imbalance—especially the microscopic Necrotic Core (NCR)—by combining background-excluded volumetric Dice Loss with Focal Loss ($\gamma = 2.0$).
* **Data Shield & Leakage-Free Splits:** Deterministic patient-level train/val splitting (`85% / 15%`, fixed seed) with NIfTI header integrity checks to bypass corrupted patient volumes during training.
* **Hardware Optimization & Edge Quantization:**
  * PyTorch Automatic Mixed Precision (`torch.amp`), reducing VRAM consumption and epoch training time by >30%.
  * Post-training model compression via FP16 checkpoint export and ONNX Runtime INT8 dynamic quantization for CPU inference.
  * Connected-component 3D morphological post-processing (`scipy.ndimage.label`) to suppress isolated false-positive islands.
* **Memory-Safe Clinical UI:** Interactive Streamlit web app with axial slice scrubbing, tumor volume ($\text{cm}^3$) estimation from NIfTI voxel spacing, and explicit garbage collection (`gc.collect()` + `plt.close()`) for `<1 GB` RAM containers.

## 📊 Model Performance & Benchmarks (Epoch 32)

Evaluated across **203 unseen validation patients** at optimal Early Stopping convergence (**Epoch 32**):

| Evaluation Region | Mean Dice (DSC) | Validation ROC-AUC | Precision-Recall AUC |
| :--- | :---: | :---: | :---: |
| **Whole Tumor (`WT = NCR+ED+ET`)** | **0.8898** | — | — |
| **Tumor Core (`TC = NCR+ET`)** | **0.7805** | — | — |
| **Enhancing Tumor (`ET`)** | **0.7676** | **0.996** | **0.807** |
| **Peritumoral Edema (`ED`)** | **0.8524** | **0.999** | **0.957** |
| **Necrotic Core (`NCR`)** | **0.3394** | **0.981** | **0.437** |

![Metrics Dashboard](metrics_dashboard.png)

### Deployment & Quantization Footprint (`128 × 128 × 128` 3D Patch)
*(Run `python -m src.quantize` to populate exact hardware numbers)*

| Format | Artifact | Disk Size (MB) | CPU Inference Latency |
| :--- | :--- | :---: | :---: |
| **PyTorch FP32** | `unet_epoch_32.pth` | — | — |
| **PyTorch FP16** | `unet_epoch_32_FP16.pth` | — | — |
| **ONNX INT8** | `unet_epoch_32_INT8.onnx` | — | — |

## 🔍 Explainable AI & Error Analysis

### Tumor Detection Saliency Map
![XAI Map](Explainable%20AI%20(XAI)%20Saliency%20Map.png)

### Deep-Dive Voxel Error Analysis (Depth Slice 58)
![Error Analysis](Advanced%20Error%20Analysis%20(Depth%20Slice%2058).png)

## 🖥️ Streamlit Frontend

![Streamlit UI](ui_screenshot.png)
*(Legend: 🔴 Necrotic Core | 🟢 Peritumoral Edema | 🟡 Enhancing Tumor)*

## 🚀 Quick Start

```bash
git clone [https://github.com/Sahil-k07/BraTS-3D-UNet-Pipeline.git](https://github.com/Sahil-k07/BraTS-3D-UNet-Pipeline.git)
cd BraTS-3D-UNet-Pipeline
pip install -r requirements.txt

# 1. Verify environment & unit tests
python verify.py
pytest

# 2. Evaluate validation Dice (WT, TC, ET, NCR, ED)
python -m src.evaluate

# 3. Export FP16 & ONNX INT8 models and benchmark CPU speed
python -m src.quantize

# 4. Launch Streamlit UI
streamlit run app.py