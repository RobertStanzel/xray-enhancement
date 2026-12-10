"""Download the dataset from Wikimedia Commons.

Grabs a small set of chest X-rays that are all freely licensed (public domain,
CC0, CC BY, CC BY-SA), saves them as small grayscale PNGs in data/input/, and
writes data/manifest.csv with the license/author for each one. Uses only the
standard library plus OpenCV/NumPy.

Run from the project root:

    python data/fetch_dataset.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "XrayEnhanceStudentProject/1.0 (educational; contact: student)"}
MAX_SIDE = 512  # keep the files small

# (Commons file title, local filename, category, why I picked it).
# A mix of normal and abnormal cases, plus some low-contrast / old films where
# the enhancement shows up the most.
CURATED: list[tuple[str, str, str, str]] = [
    # --- Normal / near-normal chests ---
    ("File:ChestNL.jpg", "normal_01.png", "normal", "clean normal PA chest, reference case"),
    ("File:Chest Xray 1.png", "normal_02.png", "normal", "normal chest, moderate contrast"),
    ("File:Human chest x-ray, adult male, with central venous catheter.jpg",
     "normal_03.png", "normal", "adult male chest, high resolution film"),
    ("File:Cardiothoracic ratio.jpg", "normal_04.png", "normal", "normal heart/chest, CC0"),
    ("File:Boy chest x-ray pic.jpg", "normal_05.png", "normal", "pediatric chest, softer detail"),
    # --- Abnormal: pneumonia / effusion / pneumothorax ---
    ("File:Pneumonia x ray.jpg", "pneumonia_01.png", "abnormal", "lobar pneumonia, small PD image"),
    ("File:X-ray of lobar pneumonia.jpg", "pneumonia_02.png", "abnormal", "lobar pneumonia consolidation, CC0"),
    ("File:LLL pneumonia with effusionM.jpg", "pneumonia_03.png", "abnormal", "left lower lobe pneumonia + effusion"),
    ("File:Lobaerpneumonie.jpg", "pneumonia_04.png", "abnormal", "lobar pneumonia, wide film"),
    ("File:Chest X-ray in influenza and Haemophilus influenzae.jpg",
     "pneumonia_05.png", "abnormal", "influenza pneumonia, CC0"),
    ("File:Chest X-ray of pneumothorax.png", "pneumothorax_01.png", "abnormal", "pneumothorax, subtle lung edge"),
    ("File:Air crescent sign.jpg", "abnormal_01.png", "abnormal", "air-crescent sign, low-contrast lesion"),
    # --- Low-contrast / dark / historical films (best show enhancement) ---
    ("File:ChestRadiographInverted.png", "lowcontrast_01.png", "low_contrast", "inverted film, unusual tone range"),
    ("File:BLACK LUNG X-RAYS FROM PATIENTS OF DR. A.H. RUSSAKOFF PULMONARY DISEASE SPECIALIST AND PIONEER AIR POLLUTION FIGHTER... - NARA - 545474.jpg",
     "lowcontrast_02.png", "low_contrast", "black-lung (pneumoconiosis) archival scan, low contrast"),
    ("File:Albany medical annals (1912) (14778768804).jpg",
     "lowcontrast_03.png", "low_contrast", "1912 historical film, very low contrast"),
]


def polite_open(req: urllib.request.Request, timeout: int):
    """Open a request, backing off and retrying on HTTP 429 (rate limit)."""
    for attempt in range(5):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 4:
                time.sleep(5 * (attempt + 1))  # 5s, 10s, 15s, 20s
                continue
            raise
    raise RuntimeError("unreachable")


def api_get(params: dict) -> dict:
    """GET the Commons API and return parsed JSON."""
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers=HEADERS)
    with polite_open(req, timeout=60) as resp:
        return json.load(resp)


def strip_html(text: str) -> str:
    """Remove HTML tags/entities that Commons stores in the Artist field."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch_imageinfo(title: str) -> dict:
    """Return the first imageinfo record (url + license metadata) for a file."""
    data = api_get({
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    })
    page = next(iter(data["query"]["pages"].values()))
    return page["imageinfo"][0]


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with polite_open(req, timeout=120) as resp:
        return resp.read()


def to_small_gray_png(raw: bytes) -> np.ndarray:
    """Decode bytes, convert to grayscale, and downscale so the long side <= MAX_SIDE."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("could not decode image")
    h, w = img.shape
    scale = MAX_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def main() -> None:
    root = Path(__file__).resolve().parent
    input_dir = root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for title, outname, category, why in CURATED:
        try:
            info = fetch_imageinfo(title)
            img = to_small_gray_png(download_bytes(info["url"]))
            cv2.imwrite(str(input_dir / outname), img)
            em = info.get("extmetadata", {})
            page_title = title.replace(" ", "_")
            rows.append({
                "filename": outname,
                "category": category,
                "reason": why,
                "source_page": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(page_title)}",
                "license": em.get("LicenseShortName", {}).get("value", "?"),
                "license_url": em.get("LicenseUrl", {}).get("value", ""),
                "author": strip_html(em.get("Artist", {}).get("value", "")) or "Wikimedia Commons contributor",
                "size": f"{img.shape[1]}x{img.shape[0]}",
            })
            print(f"OK  {outname:<18} {rows[-1]['license']:<16} <- {title}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"FAIL {outname}: {exc}")
        time.sleep(2)  # be polite to the Commons servers

    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDownloaded {len(rows)} images -> {input_dir}")
    print(f"Manifest  -> {manifest}")


if __name__ == "__main__":
    main()
