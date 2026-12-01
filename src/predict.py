"""Caption images from the command line with the exported system (same code path as the app).

    python src/export_bundle.py --out bundle            # once, after training
    python src/predict.py path/to/image1.jpg path/to/image2.png [--bundle bundle] [--mode auto]

--mode auto routes every image to the radiology system or to the general-domain captioner;
--mode radiology / general forces one of them. Add --json for the full result (candidates,
reranker scores, nearest training images).
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from captioner import Captioner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--bundle", default="bundle")
    ap.add_argument("--mode", default="auto", choices=["auto", "radiology", "general"])
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    cap = Captioner(args.bundle, device=args.device)
    for path in args.images:
        res = cap.caption(Image.open(path), mode=args.mode)
        if args.json:
            print(json.dumps({"image": path, **res}, indent=1))
        else:
            print(f"{path}\t[{res['domain']}, {res['source']}]\t{res['display']}")


if __name__ == "__main__":
    main()
