"""Run the demo locally.

    python app/app.py --checkpoint runs/unet/best.pt \
        [--classifier runs/unet/diagnosis.joblib] [--examples data/acdc/testing]
"""

import argparse

from cardiac_mri.demo import build_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--classifier")
    ap.add_argument("--examples")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_app(a.checkpoint, a.classifier, a.examples).launch(server_port=a.port)
