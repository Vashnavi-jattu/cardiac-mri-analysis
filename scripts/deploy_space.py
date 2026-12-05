"""Deploy the in-browser demo (``web/``) to a free static Hugging Face Space.

    hf auth login                                          # once
    python scripts/build_web.py --run runs/res_unet       # export model.onnx, forest.json, results.json
    python scripts/deploy_space.py --space-id <user>/cardiac-mri-analysis [--public]

Only the web page, the exported network and the diagnosis forest are uploaded; no patient images.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
title: Cardiac MRI Analysis
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Heart segmentation, ejection fraction and diagnosis from MRI
---

# Cardiac MRI Analysis

Upload end-diastolic and end-systolic short-axis cine-MRI volumes (NIfTI). A residual U-Net segments the
right ventricle, myocardium and left ventricle **in your browser** (ONNX Runtime Web, WebGPU or WebAssembly);
the page then reports ejection fraction, volumes, myocardial mass, a per-pixel uncertainty map and a
suggested diagnosis. Scans never leave your computer.

Source code, training pipeline and evaluation: https://github.com/Vashnavi-jattu/cardiac-mri-analysis

Research demo, **not a medical device**.
"""


def stage(dest: Path) -> Path:
    web = ROOT / "web"
    for name in ("model.onnx", "forest.json", "results.json"):
        if not (web / "model" / name).exists():
            raise SystemExit(f"web/model/{name} is missing: run scripts/build_web.py first")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(web, dest, ignore=shutil.ignore_patterns(".DS_Store"))
    (dest / "README.md").write_text(CARD)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-id", help="<user>/<space-name>")
    ap.add_argument("--public", action="store_true", help="make the Space public (default: private)")
    ap.add_argument("--stage-only", help="write the Space folder here and stop")
    a = ap.parse_args()

    if a.stage_only:
        print(f"Staged Space in {stage(Path(a.stage_only))}")
        return
    if not a.space_id:
        raise SystemExit("--space-id is required unless --stage-only is given")

    from huggingface_hub import HfApi

    api = HfApi()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "space")
        api.create_repo(a.space_id, repo_type="space", space_sdk="static", private=not a.public, exist_ok=True)
        api.upload_folder(
            folder_path=folder, repo_id=a.space_id, repo_type="space", commit_message="Deploy in-browser demo"
        )
    print(f"Deployed: https://huggingface.co/spaces/{a.space_id}")


if __name__ == "__main__":
    main()
