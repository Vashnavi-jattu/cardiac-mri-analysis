# Cardiac MRI Analysis

**End-to-end deep learning pipeline that turns a cardiac cine-MRI scan into the numbers a cardiologist uses:** it segments the heart's chambers, measures their volumes, computes the **ejection fraction** and **myocardial mass**, and suggests a **diagnosis**. Includes an interactive web demo with per-pixel uncertainty maps.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

```
ED + ES short-axis MRI ──► U-Net segmentation ──► 3-D masks at native resolution ──► EDV, ESV, EF, myocardial mass
   (NIfTI volumes)          (RV, myocardium, LV)      (+ uncertainty map)                  │
                                                                                          ▼
                                                              Random-forest diagnosis: NOR / DCM / HCM / MINF / RV
```

<!-- RESULTS -->

## Why this matters

Left-ventricular **ejection fraction (EF)**, the share of blood pumped out with each beat, is the single most used measure of heart function: it drives the diagnosis and treatment of heart failure. Measuring it by hand means outlining the ventricles on every MRI slice at two phases of the heartbeat, which takes a trained reader 10-20 minutes per patient. This project automates the full chain and checks every step against expert annotations, not just pixel overlap.

## What's inside

| Stage | What it does | Where |
|---|---|---|
| Data | Parses ACDC patient folders, resamples every scan to 1.25 mm pixels, robust intensity normalisation, patient-level split stratified by pathology (no slice leakage) | `src/cardiac_mri/data.py` |
| Models | U-Net, residual U-Net with dilated bottleneck, and a U-Net on an ImageNet-pretrained ResNet-34 encoder | `models.py` |
| Training | Dice + cross-entropy loss, AdamW + one-cycle LR, on-the-fly augmentation (rotation, scale, flips, gamma), early stopping on validation Dice | `train.py` |
| Inference | Whole-volume segmentation with flip test-time augmentation, mapped back to native resolution; predictive-entropy uncertainty | `inference.py` |
| Clinical indices | EDV, ESV, stroke volume, EF for both ventricles, myocardial mass, body-surface-area indexing | `function.py` |
| Evaluation | 3-D Dice and HD95 (mm) per structure; MAE, Pearson r and Bland-Altman agreement for every clinical index | `evaluate.py` |
| Diagnosis | Random forest on volumetric features; trained on expert masks, tested on the network's masks | `diagnosis.py` |
| Serving | Gradio app, ONNX export, Docker image, GitHub Actions CI | `app/`, `Dockerfile` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"

# Data: register (free) at https://humanheart-project.creatis.insa-lyon.fr/database/ and download ACDC,
# then place it as data/acdc/training/patient001 ... and data/acdc/testing/patient101 ...

# Train, evaluate on the 50 official test patients, and fit the diagnosis model (one command)
cardiac experiment --data data/acdc/training --test-data data/acdc/testing --out runs/unet --model unet

# Analyse one patient
cardiac predict --checkpoint runs/unet/best.pt --patient data/acdc/testing/patient101

# Launch the demo
python app/app.py --checkpoint runs/unet/best.pt --classifier runs/unet/diagnosis.joblib --examples data/acdc/testing

# Tests
pytest

# Deploy the demo to a Hugging Face Space (code, model and classifier only; no patient data)
hf auth login
python scripts/deploy_space.py --run runs/unet --space-id <your-username>/cardiac-mri-analysis --public
```

Training uses CUDA, Apple-silicon (MPS) or CPU automatically.

## Design decisions

- **Resample to a fixed physical pixel size (1.25 mm)** instead of resizing images: the network always sees the heart at the same scale, whatever the scanner. Predictions are mapped back to native resolution before measuring volumes, so voxel sizes stay exact. A unit test checks this round trip.
- **Patient-level, pathology-stratified splits.** Slices from one heart are highly correlated, so splitting by slice leaks information and inflates scores.
- **Dice + cross-entropy.** Dice handles the class imbalance (the myocardium is a thin ring); cross-entropy gives stable per-pixel gradients early in training.
- **Clinical metrics, not just Dice.** A model can score high Dice and still get EF wrong if it consistently misses the basal slice. Bland-Altman plots show whether errors are biased.
- **Diagnosis trained on expert masks, tested on predicted masks**, so the reported accuracy includes segmentation errors.

## Limitations

- 2-D slice-wise model: no explicit 3-D or temporal context between slices.
- ACDC comes from a single centre (Dijon) and two scanner models; performance on other hospitals is untested.
- The demo is a research prototype and **not a medical device**.

## Data and citation

This project uses the ACDC dataset. Any use of the data must cite:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?" *IEEE Transactions on Medical Imaging*, 37(11):2514-2525, 2018. doi:10.1109/TMI.2018.2837502

Patient data is never committed to this repository.
