"""Cut the face out of a few photos of a phone screen, for ml/anti_spoofing/train.py --extra-train.

    python ml/anti_spoofing/make_own_spoof.py photo1.jpg photo2.jpg --out own_data/train/spoof

Use photos where the face you want is the one on the screen (the largest face in the photo). The crop uses the same YuNet
detector and 25 % margin as the app, so it looks like the crops the model sees at run time. Two or three crops are
enough: LCC-FASD stays the main data, and the own spoofs are only there to show the model a phone held up to the camera.
Own photos contain people's faces: keep the output folder out of git.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from app.core.ml_models import crop_face  # noqa: E402
from app.pipeline.detector import detect_faces  # noqa: E402
from app.services.gallery import _read_photo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", default="own_data/train/spoof")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in map(Path, args.photos):
        img = _read_photo(p)
        faces = detect_faces(img, conf=0.8, min_size=24) or detect_faces(img, conf=0.5, min_size=24)
        if not faces:
            print(f"{p.name}: no face found, skipped")
            continue
        crop = crop_face(img, faces[0], "anti_spoofing")
        Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1])).save(out / f"spoof_{p.stem}.jpg", quality=95)
        print(f"{p.name}: saved {out / ('spoof_' + p.stem + '.jpg')}")


if __name__ == "__main__":
    main()
