"""Download the ROCO radiology split from the HuggingFace mirror and store it compactly.

The mirror (eltorio/ROCO-radiology) contains the same train / validation / test split of
ROCO radiology images used by the original notebooks (65k / 8k / 8k). The raw parquet
shards are ~13 GB, so every shard is downloaded, its images are resized (longer side
256 px, JPEG q90) and written to data/roco/images/<split>/, and the shard is deleted
before the next one is fetched. The script is resumable: finished shards are skipped.

Output:
    data/roco/{train,validation,test}.csv   columns: image_id, file, caption
    data/roco/images/<split>/<image_id>.jpg
"""
import argparse
import csv
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import subprocess
import time

import pyarrow.parquet as pq
from PIL import Image

HF_REPO = "eltorio/ROCO-radiology"
HF_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
SHARDS = {
    "validation": ["data/validation-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
    "train": [f"data/train-{i:05d}-of-00026.parquet" for i in range(26)],
}
MAX_SIDE = 256


def _process(args):
    image_bytes, out_path = args
    try:
        im = Image.open(io.BytesIO(image_bytes))
        im = im.convert("RGB")
        w, h = im.size
        scale = MAX_SIDE / max(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        im.save(out_path, "JPEG", quality=90)
        return True
    except Exception as exc:  # corrupt image -> drop the sample
        print(f"  ! failed {out_path}: {exc}")
        return False


def download(url, dest, attempts=30):
    """curl with resume + stall detection (the hub client can hang on slow links)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for a in range(attempts):
        r = subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "--speed-limit", "50000",
                            "--speed-time", "30", "--connect-timeout", "30", "-o", str(tmp), url])
        if r.returncode == 0:
            tmp.replace(dest)
            return dest
        print(f"  curl exit {r.returncode}, retry {a + 1}/{attempts}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"download failed: {url}")


def process_shard(parquet_path, split, out_dir, pool):
    img_dir = out_dir / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=512, columns=["image", "image_id", "caption"]):
        d = batch.to_pydict()
        jobs, meta = [], []
        for img, iid, cap in zip(d["image"], d["image_id"], d["caption"]):
            if img is None or not img.get("bytes"):
                continue
            out_path = img_dir / f"{iid}.jpg"
            jobs.append((img["bytes"], str(out_path)))
            meta.append((iid, f"images/{split}/{iid}.jpg", (cap or "").strip()))
        for ok, m in zip(pool.map(_process, jobs, chunksize=16), meta):
            if ok:
                rows.append(m)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/roco")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--splits", nargs="+", default=["validation", "test", "train"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_dir, raw_dir = Path(args.out), Path(args.raw)
    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            for shard in SHARDS[split]:
                part_csv = out_dir / "parts" / (Path(shard).stem + ".csv")
                if part_csv.exists():
                    print(f"skip {shard} (done)")
                    continue
                local = raw_dir / shard
                if not local.exists():
                    print(f"download {shard} ...", flush=True)
                    download(HF_URL + shard, local)
                rows = process_shard(local, split, out_dir, pool)
                with open(part_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["image_id", "file", "caption"])
                    w.writerows(rows)
                os.remove(local)
                print(f"done {shard}: {len(rows)} images", flush=True)

            parts = [out_dir / "parts" / (Path(s).stem + ".csv") for s in SHARDS[split]]
            if all(p.exists() for p in parts):
                with open(out_dir / f"{split}.csv", "w", newline="", encoding="utf-8") as fo:
                    w = csv.writer(fo)
                    w.writerow(["image_id", "file", "caption"])
                    n = 0
                    for p in parts:
                        with open(p, encoding="utf-8") as fi:
                            r = csv.reader(fi)
                            next(r)
                            for row in r:
                                w.writerow(row)
                                n += 1
                print(f"== {split}: {n} samples -> {out_dir / (split + '.csv')}", flush=True)


if __name__ == "__main__":
    main()
