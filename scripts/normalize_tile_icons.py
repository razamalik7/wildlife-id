"""Tight-crop and center all 100 AniDex thumb/ and sil/ WebP assets on 256x256 canvases.

Removes inconsistent artist whitespace so log-scale CSS percentages on AniDex grid
cards reflect real-world size differences without clipping or touching frame borders.
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "frontend" / "public" / "species_config.json"
WEB_DIR = ROOT / "frontend" / "public" / "icons" / "web"
THUMB_DIR = ROOT / "frontend" / "public" / "icons" / "thumb"
SIL_DIR = ROOT / "frontend" / "public" / "icons" / "sil"

CANVAS_PX = 256
TARGET_MAX_PX = 240


def _tight_center(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing icon asset: {src}")
    im = Image.open(src).convert("RGBA")
    alpha = im.split()[3]
    mask = alpha.point(lambda a: 255 if a > 12 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        raise RuntimeError(f"Empty transparent icon: {src}")

    cropped = im.crop(bbox)
    cw, ch = cropped.size
    scale = TARGET_MAX_PX / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (CANVAS_PX, CANVAS_PX), (0, 0, 0, 0))
    ox = (CANVAS_PX - nw) // 2
    oy = (CANVAS_PX - nh) // 2
    canvas.paste(resized, (ox, oy), resized)
    canvas.save(dst, "WEBP", quality=88, method=6)


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    count = 0
    for sp in cfg:
        slug = sp["name"].lower().replace(" ", "_")
        _tight_center(WEB_DIR / f"{slug}.webp", THUMB_DIR / f"{slug}.webp")
        _tight_center(SIL_DIR / f"{slug}.webp", SIL_DIR / f"{slug}.webp")
        count += 1
    print(f"Normalized thumb/ and sil/ icons for {count} species ({TARGET_MAX_PX}px in {CANVAS_PX}px).")


if __name__ == "__main__":
    main()
