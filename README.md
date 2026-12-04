# 3D CBCT Inferior Alveolar Nerve & Dental Segmentation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/Framework-MONAI-green.svg)](https://monai.io/)

## Overview
Accurate localization of the **Inferior Alveolar Nerve (IAN)** canal and surrounding anatomical structures in 3D Cone-Beam Computed Tomography (**CBCT**) is critical for preoperative dental implant planning and avoiding irreversible nerve damage.

This repository provides an end-to-end 3D deep learning pipeline for automated volumetric segmentation of the mandibular canal and teeth directly from medical imaging formats (`DICOM` / `NIfTI`), optimized for local clinical workstation deployment.

## Key Engineering Highlights
- **Native Volumetric Medical I/O:** Preserves physical spatial metadata (voxel spacing, origin, orientation) using `SimpleITK` and `pydicom`.
- **Extreme Class Imbalance Handling:** Combines **Dice Loss + Focal Loss** and foreground-centered patch sampling to segment the thin, tubular IAN structure accurately.
- **Model Architectures:** Benchmarks `3D U-Net` (nnU-Net style) against `Swin-UNETR` via **MONAI**.
- **Edge Inference Optimization:** Exports trained volumetric models to **ONNX Runtime / TensorRT** for low-latency execution on standard clinic hardware.

## Dataset
- **Primary Dataset:** [ToothFairy / ToothFairy2](https://ditto.ing.unimore.it/toothfairy/) (3D CBCT volumes with sparse and dense IAN annotations).
- **Preprocessing Pipeline:**
  1. Isotropic resampling (e.g., `0.3 mm × 0.3 mm × 0.3 mm`).
  2. Hounsfield Unit (HU) / intensity windowing and Z-score normalization.
  3. Sliding-window 3D patch extraction with overlap blending.

## Evaluation Metrics
- **Volumetric Overlap:** 3D Dice Similarity Coefficient (DSC)
- **Boundary Precision:** 95th Percentile Hausdorff Distance (**HD95** in mm)
- **Clinical Safety:** False Negative Rate along the nerve trajectory & Inference Time per volume (seconds)

## Repository Structure
```text
├── configs/            # YAML configurations for training & inference
├── data/               # DICOM/NIfTI loaders and MONAI transforms
├── models/             # 3D U-Net & Swin-UNETR definitions
├── losses/             # Custom Dice-Focal and topology-aware losses
├── scripts/            # Training, evaluation, and ONNX export scripts
└── notebooks/          # 3D visualization and error analysis
Roadmap
[ ] Implement DICOM-to-NIfTI preprocessing and isotropic resampling pipeline

[ ] Train baseline 3D U-Net on ToothFairy dataset

[ ] Integrate Swin-UNETR and compare Dice / HD95 metrics

[ ] Export best checkpoint to ONNX and benchmark CPU/GPU inference latency

[ ] Add 3D mesh export (STL) of segmented nerve canal for CAD/CAM viewers
