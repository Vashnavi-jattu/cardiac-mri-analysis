"""Interactive demo: upload end-diastolic and end-systolic short-axis MRI (NIfTI) and get the
segmentation, an uncertainty map, ejection fraction, volumes, myocardial mass and a suggested
diagnosis.

    python app/app.py --checkpoint runs/unet/best.pt \
        [--classifier runs/unet/diagnosis.joblib] [--examples data/acdc/testing]
"""

from __future__ import annotations

import argparse

import gradio as gr
import numpy as np

from cardiac_mri.data import list_patients
from cardiac_mri.diagnosis import features_from_masks, predict_diagnosis
from cardiac_mri.function import interpret_lvef
from cardiac_mri.inference import analyse_patient, load_model

COLORS = np.array([[0, 0, 0], [230, 75, 53], [77, 187, 213], [0, 160, 135]], dtype=np.float32) / 255
GROUP_NAMES = {"NOR": "Normal", "DCM": "Dilated cardiomyopathy", "HCM": "Hypertrophic cardiomyopathy",
               "MINF": "Previous myocardial infarction", "RV": "Abnormal right ventricle"}


def overlay(image: np.ndarray, labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    lo, hi = np.percentile(image, (1, 99))
    gray = np.clip((image - lo) / (hi - lo + 1e-6), 0, 1)
    rgb = np.repeat(gray[..., None], 3, -1)
    color = COLORS[labels]
    mask = (labels > 0)[..., None]
    return (np.where(mask, (1 - alpha) * rgb + alpha * color, rgb) * 255).astype(np.uint8)


def heatmap(u: np.ndarray) -> np.ndarray:
    import matplotlib.cm as cm

    return (cm.magma(np.clip(u / 0.6, 0, 1))[..., :3] * 255).astype(np.uint8)


def build_app(checkpoint: str, classifier: str | None, examples_root: str | None) -> gr.Blocks:
    model = load_model(checkpoint)
    examples = {p.pid: p for p in list_patients(examples_root)} if examples_root else {}
    state: dict = {}

    def run(example_id, ed_file, es_file, height, weight):
        if ed_file and es_file:
            ed_path, es_path = ed_file, es_file
            bsa = float(np.sqrt(height * weight / 3600)) if height and weight else None
            truth = None
        elif example_id:
            p = examples[example_id]
            ed_path, es_path, bsa, truth = p.image_path("ED"), p.image_path("ES"), p.bsa, p.group
        else:
            raise gr.Error("Pick an example patient or upload both ED and ES NIfTI files.")
        res = analyse_patient(model, ed_path, es_path, bsa)
        state["res"] = res
        idx = res["indices"]
        table = [
            ["LV ejection fraction", f"{idx['LV_EF']:.1f} %", interpret_lvef(idx["LV_EF"])],
            ["LV end-diastolic volume", f"{idx['LV_EDV']:.0f} ml", ""],
            ["LV end-systolic volume", f"{idx['LV_ESV']:.0f} ml", ""],
            ["LV stroke volume", f"{idx['LV_SV']:.0f} ml", ""],
            ["RV ejection fraction", f"{idx['RV_EF']:.1f} %", ""],
            ["RV end-diastolic volume", f"{idx['RV_EDV']:.0f} ml", ""],
            ["Myocardial mass", f"{idx['MYO_mass']:.0f} g", ""],
        ]
        diag = {}
        if classifier:
            f = features_from_masks(res["ED"].labels, res["ES"].labels, res["ED"].spacing, res["ES"].spacing, bsa)
            diag = {GROUP_NAMES.get(k, k): v for k, v in predict_diagnosis(classifier, f).items()}
        note = f"Reference diagnosis for this ACDC patient: **{GROUP_NAMES.get(truth, truth)}**" if truth else ""
        n = res["ED"].labels.shape[2]
        return (table, diag, note, gr.update(maximum=n - 1, value=n // 2), *render(n // 2, "ED"))

    def render(z, phase):
        res = state.get("res")
        if res is None:
            return None, None
        z = int(min(z, res[phase].labels.shape[2] - 1))
        img = res[f"{phase}_image"][:, :, z]
        return overlay(img, res[phase].labels[:, :, z]), heatmap(res[phase].uncertainty[:, :, z])

    with gr.Blocks(title="Cardiac MRI Analysis") as demo:
        gr.Markdown(
            "# Cardiac MRI analysis\nSegments the **right ventricle** (red), **myocardium** (blue) and "
            "**left ventricle** (green) on short-axis cine MRI, then measures heart function. "
            "_Research demo, not for clinical use._"
        )
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(sorted(examples), label="Example patient (ACDC)", value=None)
                gr.Markdown("**or upload your own**")
                ed = gr.File(label="End-diastole (.nii / .nii.gz)", type="filepath")
                es = gr.File(label="End-systole (.nii / .nii.gz)", type="filepath")
                with gr.Row():
                    height = gr.Number(label="Height (cm)", value=None)
                    weight = gr.Number(label="Weight (kg)", value=None)
                go = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    seg_img = gr.Image(label="Segmentation", height=320)
                    unc_img = gr.Image(label="Model uncertainty (entropy)", height=320)
                with gr.Row():
                    phase = gr.Radio(["ED", "ES"], value="ED", label="Cardiac phase")
                    slice_ = gr.Slider(0, 1, step=1, value=0, label="Slice (base to apex)")
                metrics = gr.Dataframe(headers=["Measurement", "Value", "Interpretation"], label="Cardiac function")
                diagnosis = gr.Label(label="Suggested diagnosis", num_top_classes=5)
                truth = gr.Markdown()
        go.click(run, [example, ed, es, height, weight], [metrics, diagnosis, truth, slice_, seg_img, unc_img])
        slice_.change(render, [slice_, phase], [seg_img, unc_img])
        phase.change(render, [slice_, phase], [seg_img, unc_img])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--classifier")
    ap.add_argument("--examples")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_app(a.checkpoint, a.classifier, a.examples).launch(server_port=a.port)
