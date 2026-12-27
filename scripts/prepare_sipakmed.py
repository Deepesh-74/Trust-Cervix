"""Download the public SIPaKMeD dataset and lay it out for training.

Source: https://huggingface.co/datasets/Norol12/sipakmed-dataset (966 single-cell
BMP images). Images are resized to at most --max-side pixels and saved as JPEG
in data/images/, and data/labels.csv is written with three clinically grouped
labels:

    Superficial-Intermediate, Parabasal, Metaplastic -> Normal
    Koilocytotic                                     -> LSIL
    Dyskeratotic                                     -> HSIL

Usage:
    python scripts/prepare_sipakmed.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

REPO = "Norol12/sipakmed-dataset"
API = f"https://huggingface.co/api/datasets/{REPO}"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
CLASS_MAP = {
    "Superficial-Intermediate": "Normal",
    "Parabasal": "Normal",
    "Metaplastic": "Normal",
    "Koilocytotic": "LSIL",
    "Dyskeratotic": "HSIL",
}


def list_images() -> list[str]:
    with urllib.request.urlopen(f"{API}?blobs=true", timeout=60) as response:
        payload = json.load(response)
    return sorted(
        item["rfilename"] for item in payload["siblings"] if item["rfilename"].endswith(".bmp")
    )


def fetch(remote: str, images_dir: Path, max_side: int) -> str:
    name = Path(remote).name
    local = name[:-4] + ".jpg"
    dst = images_dir / local
    if dst.exists():
        return local
    last_error: Exception | None = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(BASE + remote, timeout=180) as response:
                raw = response.read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            image.thumbnail((max_side, max_side), Image.LANCZOS)
            image.save(dst, "JPEG", quality=92)
            return local
        except Exception as exc:  # retry transient network errors
            last_error = exc
    raise RuntimeError(f"Failed to download {remote}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", default="data/images")
    parser.add_argument("--labels-csv", default="data/labels.csv")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    remotes = list_images()
    if not remotes:
        raise SystemExit("No .bmp images found in the remote dataset.")
    print(f"Found {len(remotes)} images; downloading to {images_dir} ...")

    rows: list[tuple[str, str]] = []
    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, remote, images_dir, args.max_side): remote for remote in remotes}
        for future in as_completed(futures):
            remote = futures[future]
            local = future.result()
            category = Path(remote).name.rsplit("_", 1)[0].removeprefix("im_")
            if category not in CLASS_MAP:
                raise SystemExit(f"Unknown SIPaKMeD category '{category}' in {remote}")
            rows.append((local, CLASS_MAP[category]))
            finished += 1
            if finished % 100 == 0 or finished == len(remotes):
                print(f"{finished}/{len(remotes)}")

    rows.sort()
    with Path(args.labels_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)
    counts = {label: sum(1 for _, item in rows if item == label) for label in sorted(CLASS_MAP.values())}
    print(f"Wrote {len(rows)} rows to {args.labels_csv}: {counts}")


if __name__ == "__main__":
    main()
