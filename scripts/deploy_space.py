"""Stage and upload the demo to a Hugging Face Space.

    hf auth login                       # once
    python scripts/deploy_space.py --space-id <user>/cardiac-mri-analysis --run runs/unet_dev [--public]
    python scripts/deploy_space.py --run runs/unet_dev --stage-only build/space   # inspect without uploading

The Space gets the app, the ``cardiac_mri`` package, the checkpoint, the diagnosis classifier and the
evaluation report. No patient images are uploaded.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(run: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(ROOT / "space", dest)
    shutil.copytree(
        ROOT / "src" / "cardiac_mri", dest / "src" / "cardiac_mri", ignore=shutil.ignore_patterns("__pycache__")
    )
    (dest / "model").mkdir()
    for name in ("best.pt", "diagnosis.joblib", "report.json"):
        if (run / name).exists():
            shutil.copy2(run / name, dest / "model" / name)
    if not (dest / "model" / "best.pt").exists():
        raise SystemExit(f"No best.pt in {run}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training output folder with best.pt")
    ap.add_argument("--space-id", help="<user>/<space-name>")
    ap.add_argument("--public", action="store_true", help="make the Space public (default: private)")
    ap.add_argument("--stage-only", help="write the Space folder here and stop")
    a = ap.parse_args()

    if a.stage_only:
        print(f"Staged Space in {stage(Path(a.run), Path(a.stage_only))}")
        return
    if not a.space_id:
        raise SystemExit("--space-id is required unless --stage-only is given")

    from huggingface_hub import HfApi

    api = HfApi()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(a.run), Path(tmp) / "space")
        api.create_repo(a.space_id, repo_type="space", space_sdk="gradio", private=not a.public, exist_ok=True)
        api.upload_folder(
            folder_path=folder, repo_id=a.space_id, repo_type="space", commit_message="Deploy cardiac MRI demo"
        )
    print(f"Deployed: https://huggingface.co/spaces/{a.space_id}")


if __name__ == "__main__":
    main()
