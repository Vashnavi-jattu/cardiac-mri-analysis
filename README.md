# Cardiac MRI Analysis

**End-to-end deep learning pipeline that turns a cardiac cine-MRI scan into the numbers a cardiologist uses:** it segments the heart's chambers, measures their volumes, computes the **ejection fraction** and **myocardial mass**, and suggests a **diagnosis**. Includes an interactive web demo with per-pixel uncertainty maps.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![ONNX](https://img.shields.io/badge/ONNX-Runtime%20Web-005ced) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

### [▶ Try the live demo](https://huggingface.co/spaces/vash-jattu/cardiac-mri-analysis)

The network runs **entirely in your browser** (ONNX Runtime Web on WebGPU, or WebAssembly as a fallback): scans never leave your computer and there is no server to pay for. A full study takes about 2 seconds on WebGPU. The browser pipeline is a line-by-line port of the Python one and reproduces its volumes and ejection fraction to two decimal places.

```
ED + ES short-axis MRI ──► U-Net segmentation ──► 3-D masks at native resolution ──► EDV, ESV, EF, myocardial mass
   (NIfTI volumes)          (RV, myocardium, LV)      (+ uncertainty map)                  │
                                                                                          ▼
                                                              Random-forest diagnosis: NOR / DCM / HCM / MINF / RV
```

## Results

Development results on the 50 ACDC patients available locally: 40 for training and validation, and **10 held-out test patients** (2 per diagnosis) never seen during training. Dice is overlap with the expert outline (1 = perfect); clinical errors are mean absolute differences from the values measured on the expert outlines.

| Model | Params | Dice LV | Dice MYO | Dice RV | HD95 RV (mm) | LV EF error | RV EF error | Myocardial mass error | Diagnosis |
|---|---|---|---|---|---|---|---|---|---|
| U-Net | 7.8 M | 0.946 | 0.911 | 0.885 | 6.4 | 2.96 pts | 7.42 pts | 3.4 g | 9/10 |
| **Residual U-Net, dilated bottleneck** (deployed) | 8.0 M | **0.954** | 0.910 | 0.899 | 5.7 | **1.64 pts** | **5.74 pts** | 3.5 g | 9/10 |
| U-Net on ImageNet-pretrained ResNet-34 | 25.9 M | 0.952 | **0.913** | **0.901** | **5.1** | 2.09 pts | 6.24 pts | 4.8 g | **10/10** |

The pretrained ResNet-34 encoder helps most on the right ventricle, but with 3x the parameters it is less accurate on the clinical measurements, so the residual U-Net is deployed. It roughly halves the plain U-Net's left-ventricular ejection-fraction error (1.6 points, r = 0.996), well inside the 3-5 point variability usually reported between expert readers. The right ventricle is the hardest structure, as in the ACDC challenge, because its thin wall is hard to delineate at the base of the heart. The diagnosis model reaches 87.5 % in 5-fold cross-validation on expert-derived features and 9/10 on the test patients using the network's own masks.

![Predicted vs expert-derived clinical measurements and Bland-Altman plots](assets/clinical_agreement.png)

*Top: predicted vs expert-derived values for the 10 test patients, coloured by diagnosis. Bottom: Bland-Altman plots (bias and 95 % limits of agreement).*

> These are development numbers on 10 test patients. Training on the full 100-patient ACDC training set and evaluating on its official 50-patient test set is the next step.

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
| Serving | In-browser demo (ONNX Runtime Web, WebGPU/WASM) on Hugging Face Spaces; Gradio app; Docker image; GitHub Actions CI | `web/`, `scripts/`, `app/`, `Dockerfile` |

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

# Launch the Gradio demo (server-side, PyTorch)
python app/app.py --checkpoint runs/unet/best.pt --classifier runs/unet/diagnosis.joblib --examples data/acdc/testing

# Tests
pytest

# In-browser demo: export the network to ONNX and the diagnosis forest to JSON (both checked
# against PyTorch / scikit-learn), preview locally, then deploy as a free static Hugging Face Space
python scripts/build_web.py --run runs/unet
python scripts/make_examples.py --run runs/unet --data data/acdc/testing \
    --patients patient101 patient111 patient121 patient131 patient141   # example figures (no scans)
python -m http.server 8000      # then open http://localhost:8000/web/
hf auth login
python scripts/deploy_space.py --space-id <your-username>/cardiac-mri-analysis --public
```

Training uses CUDA, Apple-silicon (MPS) or CPU automatically.

## Design decisions

- **Resample to a fixed physical pixel size (1.25 mm)** instead of resizing images: the network always sees the heart at the same scale, whatever the scanner. Predictions are mapped back to native resolution before measuring volumes, so voxel sizes stay exact. A unit test checks this round trip.
- **Patient-level, pathology-stratified splits.** Slices from one heart are highly correlated, so splitting by slice leaks information and inflates scores.
- **Dice + cross-entropy.** Dice handles the class imbalance (the myocardium is a thin ring); cross-entropy gives stable per-pixel gradients early in training.
- **Clinical metrics, not just Dice.** A model can score high Dice and still get EF wrong if it consistently misses the basal slice. Bland-Altman plots show whether errors are biased.
- **Diagnosis trained on expert masks, tested on predicted masks**, so the reported accuracy includes segmentation errors.
- **Inference in the browser, not on a server.** Medical images are sensitive, so the demo never uploads them; it also costs nothing to host. The JavaScript port reproduces PyTorch's bilinear resampling, NumPy's percentiles, Python's rounding and scikit-learn's float32 tree splits, and is checked against the Python pipeline.

## Limitations

- 2-D slice-wise model: no explicit 3-D or temporal context between slices.
- ACDC comes from a single centre (Dijon) and two scanner models; performance on other hospitals is untested.
- The demo is a research prototype and **not a medical device**.

## Data and citation

This project uses the ACDC dataset. Any use of the data must cite:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?" *IEEE Transactions on Medical Imaging*, 37(11):2514-2525, 2018. doi:10.1109/TMI.2018.2837502

Patient data is never committed to this repository.

## License

Code: [MIT](LICENSE). The ACDC data and models trained on it are subject to the dataset's own terms of use.
