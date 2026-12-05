---
title: Cardiac MRI Analysis
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Heart segmentation, ejection fraction and diagnosis from MRI
---

# Cardiac MRI Analysis

Upload end-diastolic and end-systolic short-axis cine-MRI volumes (NIfTI). A U-Net segments the
right ventricle, myocardium and left ventricle; the app then reports ejection fraction, volumes,
myocardial mass, a per-pixel uncertainty map and a suggested diagnosis.

Source code, training pipeline and evaluation: https://github.com/Vashnavi-jattu/cardiac-mri-analysis

Research demo, **not a medical device**.
