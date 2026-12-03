import os
import glob
import matplotlib.pyplot as plt
import nibabel as nib

# Point to your main dataset folder
base_dir = "E:/Codes/CV project/training_data1_v2/"

# Automatically grab the first patient folder it finds
try:
    patient_folder = next(os.walk(base_dir))[1][0]
    patient_path = os.path.join(base_dir, patient_folder)
except StopIteration:
    print(f"Error: Could not find any folders inside {base_dir}")
    exit()

# Automatically grab all .nii.gz files in that patient's folder
nii_files = glob.glob(os.path.join(patient_path, "*.nii.gz"))

# Filter out the segmentation mask so we only plot the 4 MRI modalities
mri_files = [f for f in nii_files if 'seg' not in f.lower()][:4]

if len(mri_files) < 4:
    print(f"Error: Found less than 4 modalities in {patient_path}")
    exit()

# Plot them
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
slice_num = 70  # Adjust this if the tumor isn't clearly visible on this slice

for i, file_path in enumerate(mri_files):
    img_data = nib.load(file_path).get_fdata()
    
    # Extract just the modality name from the file (e.g., "T1N", "T1C")
    mod_name = file_path.split('-')[-1].replace('.nii.gz', '').upper()
    
    axes[i].imshow(img_data[:, :, slice_num], cmap='gray')
    axes[i].set_title(mod_name)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig("figure2_modalities.png", dpi=300)
print(f"Success! Saved figure2_modalities.png using data from {patient_folder}")