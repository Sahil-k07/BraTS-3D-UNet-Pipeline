import os
import glob
import gc
import tempfile
import streamlit as st
import torch
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.dataset import load_config
from src.model import get_model
from src.postprocess import remove_small_islands

st.set_page_config(page_title="BraTS AI Segmentation", page_icon="🧠", layout="wide")
st.title("🧠 3D Brain Tumor Segmentation (BraTS)")
st.markdown(
    "Upload a patient's 4 MRI modalities (**T1, T1c, T2, FLAIR**) or select a local sample case "
    "to generate an AI-powered 3D tumor boundary map and volumetric estimate."
)


@st.cache_resource
def load_ai_model():
    config = load_config("configs/config.yaml")
    device = torch.device("cpu")
    model = get_model(config).to(device)
    ckpt_dir = config["paths"]["checkpoint_dir"]

    fp16_path = os.path.join(ckpt_dir, "unet_epoch_32_FP16.pth")
    int8_legacy_path = os.path.join(ckpt_dir, "unet_epoch_32_INT8.pth")
    fp32_path = os.path.join(ckpt_dir, "unet_epoch_32.pth")

    try:
        if os.path.exists(fp16_path):
            state_dict = torch.load(fp16_path, map_location=device)
            model.load_state_dict({k: v.float() for k, v in state_dict.items()})
            st.sidebar.success("Loaded Compressed FP16 Model")
        elif os.path.exists(int8_legacy_path):
            model.load_state_dict(torch.load(int8_legacy_path, map_location=device), strict=False)
            st.sidebar.success("Loaded Lightweight Checkpoint")
        elif os.path.exists(fp32_path):
            model.load_state_dict(torch.load(fp32_path, map_location=device), strict=False)
            st.sidebar.success("Loaded FP32 Model")
        else:
            st.sidebar.error("Model weights not found in outputs/checkpoints/.")
    except Exception as e:
        st.sidebar.error(f"Critical Error loading models: {e}")

    model.eval()
    return model, device


model, device = load_ai_model()


def normalize_nonzero(vol: np.ndarray) -> np.ndarray:
    """Matches MONAI NormalizeIntensityd(nonzero=True, channel_wise=True)."""
    nonzero_mask = vol != 0
    if np.any(nonzero_mask):
        mean = vol[nonzero_mask].mean()
        std = vol[nonzero_mask].std()
        vol = np.where(nonzero_mask, (vol - mean) / (std + 1e-8), 0.0)
    return vol.astype(np.float32)


def load_nifti_from_bytes(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".nii.gz") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        img = nib.load(tmp_path)
        voxel_vol_cm3 = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
        data = normalize_nonzero(img.get_fdata())
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return data, voxel_vol_cm3


def load_nifti_from_path(path: str):
    img = nib.load(path)
    voxel_vol_cm3 = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    data = normalize_nonzero(img.get_fdata())
    return data, voxel_vol_cm3


def find_sample_cases(base_dir="local_val_data"):
    if not os.path.exists(base_dir):
        return []
    return sorted([d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d)])


# --- UI: FILE UPLOADS OR SAMPLE CASE ---
st.sidebar.header("📂 Patient MRI Upload")
sample_cases = find_sample_cases("local_val_data")
use_sample = False
selected_sample = None

if sample_cases:
    use_sample = st.sidebar.checkbox("🧪 Load Local Validation Sample", value=False)
    if use_sample:
        selected_sample = st.sidebar.selectbox(
            "Select Sample Patient",
            sample_cases,
            format_func=lambda p: os.path.basename(p),
        )

t1_file = st.sidebar.file_uploader("Upload T1 (t1n.nii.gz)", type=["nii.gz", "nii"], disabled=use_sample)
t1c_file = st.sidebar.file_uploader("Upload T1-Contrast (t1c.nii.gz)", type=["nii.gz", "nii"], disabled=use_sample)
t2_file = st.sidebar.file_uploader("Upload T2 (t2w.nii.gz)", type=["nii.gz", "nii"], disabled=use_sample)
flair_file = st.sidebar.file_uploader("Upload FLAIR (t2f.nii.gz)", type=["nii.gz", "nii"], disabled=use_sample)

apply_cleanup = st.sidebar.checkbox("🧹 Remove Small False-Positive Islands", value=True)
mask_opacity = st.sidebar.slider("Overlay Opacity", 0.1, 0.9, 0.45, 0.05)

# --- MAIN EXECUTION ---
if st.sidebar.button("🚀 Run AI Segmentation", type="primary"):
    if not use_sample and not all([t1_file, t1c_file, t2_file, flair_file]):
        st.warning("⚠️ Please upload all 4 modalities (or select a local sample case) to run the AI.")
    else:
        with st.spinner("Processing 3D Volumes & Running AI... This may take a few seconds."):
            if use_sample and selected_sample:
                t1_vol, voxel_cm3 = load_nifti_from_path(glob.glob(os.path.join(selected_sample, "*t1n.nii.gz"))[0])
                t1c_vol, _ = load_nifti_from_path(glob.glob(os.path.join(selected_sample, "*t1c.nii.gz"))[0])
                t2_vol, _ = load_nifti_from_path(glob.glob(os.path.join(selected_sample, "*t2w.nii.gz"))[0])
                flair_vol, _ = load_nifti_from_path(glob.glob(os.path.join(selected_sample, "*t2f.nii.gz"))[0])
            else:
                t1_vol, voxel_cm3 = load_nifti_from_bytes(t1_file)
                t1c_vol, _ = load_nifti_from_bytes(t1c_file)
                t2_vol, _ = load_nifti_from_bytes(t2_file)
                flair_vol, _ = load_nifti_from_bytes(flair_file)

            stacked_volume = np.stack([t1_vol, t1c_vol, t2_vol, flair_vol], axis=0)
            del t1_vol, t2_vol, flair_vol
            gc.collect()

            input_tensor = torch.from_numpy(stacked_volume).unsqueeze(0).to(device)
            del stacked_volume
            gc.collect()

            with torch.no_grad():
                output = model(input_tensor)
                pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            del input_tensor, output
            gc.collect()

            if apply_cleanup:
                pred_mask = remove_small_islands(pred_mask).astype(np.uint8)

            st.session_state["t1c_vol"] = t1c_vol
            st.session_state["pred_mask"] = pred_mask
            st.session_state["voxel_cm3"] = voxel_cm3
            st.session_state["default_slice"] = int(np.argmax(np.sum(pred_mask > 0, axis=(1, 2))))

# --- VISUALIZATION DASHBOARD ---
if "pred_mask" in st.session_state:
    t1c_vol = st.session_state["t1c_vol"]
    pred_mask = st.session_state["pred_mask"]
    voxel_cm3 = st.session_state["voxel_cm3"]

    ncr_cm3 = float(np.sum(pred_mask == 1)) * voxel_cm3
    ed_cm3 = float(np.sum(pred_mask == 2)) * voxel_cm3
    et_cm3 = float(np.sum(pred_mask == 3)) * voxel_cm3
    wt_cm3 = ncr_cm3 + ed_cm3 + et_cm3

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Whole Tumor (WT)", f"{wt_cm3:.2f} cm³")
    m2.metric("🔴 Necrotic Core (NCR)", f"{ncr_cm3:.2f} cm³")
    m3.metric("🟢 Peritumoral Edema (ED)", f"{ed_cm3:.2f} cm³")
    m4.metric("🟡 Enhancing Tumor (ET)", f"{et_cm3:.2f} cm³")

    slice_idx = st.slider(
        "Axial Cross-Section Depth (Z)",
        min_value=0,
        max_value=pred_mask.shape[0] - 1,
        value=st.session_state["default_slice"],
    )

    t1c_slice = t1c_vol[slice_idx, :, :]
    pred_slice = pred_mask[slice_idx, :, :]

    col1, col2 = st.columns(2)
    class_cmap = ListedColormap(["black", "red", "green", "yellow"])

    with col1:
        st.subheader("Original T1-Contrast")
        fig1, ax1 = plt.subplots()
        ax1.imshow(t1c_slice, cmap="gray")
        ax1.axis("off")
        st.pyplot(fig1)
        plt.close(fig1)

    with col2:
        st.subheader("AI Tumor Map")
        fig2, ax2 = plt.subplots()
        ax2.imshow(t1c_slice, cmap="gray")
        masked_pred = np.ma.masked_where(pred_slice == 0, pred_slice)
        ax2.imshow(masked_pred, cmap=class_cmap, alpha=mask_opacity, interpolation="none", vmin=0, vmax=3)
        ax2.axis("off")
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("""
    **Legend:**
    * 🔴 **Red:** Necrotic Core (Dead Tissue)
    * 🟢 **Green:** Peritumoral Edema (Swelling)
    * 🟡 **Yellow:** Enhancing Tumor (Active Edge)
    """)