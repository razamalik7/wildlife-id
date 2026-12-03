"""Generate fast 256px WebP grid thumbnails and pre-baked C1 woodcut silhouettes.

Outputs:
  frontend/public/icons/thumb/<slug>.webp  (256x256 full-color WebP for AniDex grid & map pins)
  frontend/public/icons/sil/<slug>.webp    (256x256 pre-baked 2-tone Spruce + Gold woodcut silhouette)
"""

from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "frontend" / "public" / "icons" / "web"
THUMB_DIR = ROOT / "frontend" / "public" / "icons" / "thumb"
SIL_DIR = ROOT / "frontend" / "public" / "icons" / "sil"

SPRUCE_RGB = (22, 42, 32)    # #162A20
GOLD_RGB = (232, 184, 75)    # #E8B84B


def make_woodcut_silhouette(img: Image.Image) -> Image.Image:
    """Bake the 2-tone Ranger Spruce + Sunlit Gold offset woodcut silhouette into a static RGBA image."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]

    # Soften/clean alpha mask
    mask = (alpha > 24).astype(np.uint8)
    h, w = mask.shape

    out = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Offset sunlit gold drop-plate (+3px, +3px)
    gold_mask = np.zeros_like(mask)
    gold_mask[3:, 3:] = mask[:-3, :-3]
    out[gold_mask == 1, 0] = GOLD_RGB[0]
    out[gold_mask == 1, 1] = GOLD_RGB[1]
    out[gold_mask == 1, 2] = GOLD_RGB[2]
    out[gold_mask == 1, 3] = 215

    # 2. Main deep spruce woodblock silhouette
    fg = alpha > 24
    out[fg, 0] = SPRUCE_RGB[0]
    out[fg, 1] = SPRUCE_RGB[1]
    out[fg, 2] = SPRUCE_RGB[2]
    out[fg, 3] = (alpha[fg].astype(np.float32) * 0.84).astype(np.uint8)

    return Image.fromarray(out, mode="RGBA")


def main():
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    SIL_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(SRC_DIR.glob("*.webp"))
    total_src = 0
    total_thumb = 0
    total_sil = 0

    for fp in files:
        total_src += fp.stat().st_size
        with Image.open(fp) as im:
            im = im.convert("RGBA")
            im.thumbnail((256, 256), Image.Resampling.LANCZOS)

            thumb_path = THUMB_DIR / fp.name
            im.save(thumb_path, format="WEBP", quality=82, method=4)
            total_thumb += thumb_path.stat().st_size

            sil = make_woodcut_silhouette(im)
            sil_path = SIL_DIR / fp.name
            sil.save(sil_path, format="WEBP", quality=82, method=4)
            total_sil += sil_path.stat().st_size

    print(
        f"Processed {len(files)} icons: "
        f"web={total_src/1024/1024:.2f}MB -> "
        f"thumb={total_thumb/1024/1024:.2f}MB, "
        f"sil={total_sil/1024/1024:.2f}MB"
    )


if __name__ == "__main__":
    main()
