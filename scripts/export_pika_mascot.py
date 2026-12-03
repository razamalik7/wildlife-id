"""Export all 14 Pika mascot poses as transparent PNGs plus favicon and PWA icons."""

from collections import deque
import os
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

ARTIFACT_DIR = r"C:\Users\nars7\.gemini\antigravity\brain\a6af96f2-5354-4728-ad05-af1136014a65"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MASCOT_DIR = os.path.join(REPO_ROOT, "frontend", "public", "mascot")
ICONS_DIR = os.path.join(REPO_ROOT, "frontend", "public", "icons")
FAVICON_PATH = os.path.join(REPO_ROOT, "frontend", "app", "favicon.ico")
ANIML_LOGO_PATH = os.path.join(REPO_ROOT, "frontend", "public", "animl-logo.png")

POSES = [
    ("pika-hero.png", "REF · HERO", os.path.join(ARTIFACT_DIR, ".user_uploaded", "media_1796262052576_e25447bd.jpg")),
    ("pika-front.png", "C1 · FRONT", os.path.join(ARTIFACT_DIR, "pika_c1_front_1796262208644.jpg")),
    ("pika-side.png", "C2 · SIDE", os.path.join(ARTIFACT_DIR, "pika_c2_side_profile_v3_1796262240559.jpg")),
    ("pika-all-fours.png", "C3 · ALL FOURS", os.path.join(ARTIFACT_DIR, "pika_c3_all_fours_curious_v2_1796262227590.jpg")),
    ("pika-bouquet.png", "C4 · BOUQUET", os.path.join(ARTIFACT_DIR, "pika_c4_front34_wildflower_1796262215392.jpg")),
    ("pika-hopping.png", "D4 · HOPPING", os.path.join(ARTIFACT_DIR, "pika_d4_hopping_bounding_v2_1796286833044.jpg")),
    ("pika-scouting.png", "D5 · SCOUTING", os.path.join(ARTIFACT_DIR, "pika_d5_trail_spotter_1796286817147.jpg")),
    ("pika-calling.png", "D6 · CALLING", os.path.join(ARTIFACT_DIR, "pika_d6_alpine_call_1796286820537.jpg")),
    ("pika-celebrating.png", "D7 · CELEBRATING", os.path.join(ARTIFACT_DIR, "pika_d7_celebrating_waving_1796286878062.jpg")),
    ("pika-nap.png", "D8 · COZY NAP", os.path.join(ARTIFACT_DIR, "pika_d8_curled_nap_v2_1796286889830.jpg")),
    ("pika-face-friendly.png", "F1 · FACE FRIENDLY", os.path.join(ARTIFACT_DIR, "pika_f1_head_logo_1796286961438.jpg")),
    ("pika-face-excited.png", "F2 · FACE EXCITED", os.path.join(ARTIFACT_DIR, "pika_f2_delighted_head_1796286959564.jpg")),
    ("pika-face-curious.png", "F3 · FACE CURIOUS", os.path.join(ARTIFACT_DIR, "pika_f3_curious_head_1796286958169.jpg")),
    ("pika-face-side.png", "F4 · FACE SIDE", os.path.join(ARTIFACT_DIR, "pika_f4_head_only_logo_1796286879927.jpg")),
]


def cutout_pika(src_path: str, pad_ratio: float = 1.06) -> Image.Image:
    """Flood-fill outer cream backdrop and de-contaminate anti-aliased spruce outlines."""
    img = Image.open(src_path).convert("RGBA")
    arr = np.array(img, dtype=np.int32)
    h, w, _ = arr.shape

    bg = arr[5, 5, :3]
    diff = np.sqrt(np.sum((arr[:, :, :3] - bg) ** 2, axis=2))
    bg_mask = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    thresh = 68.0
    for x in range(w):
        if diff[0, x] < thresh:
            bg_mask[0, x] = True
            queue.append((0, x))
        if diff[h - 1, x] < thresh:
            bg_mask[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if diff[y, 0] < thresh and not bg_mask[y, 0]:
            bg_mask[y, 0] = True
            queue.append((y, 0))
        if diff[y, w - 1] < thresh and not bg_mask[y, w - 1]:
            bg_mask[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg_mask[ny, nx] and diff[ny, nx] < thresh:
                bg_mask[ny, nx] = True
                queue.append((ny, nx))

    out = arr.copy()
    out[bg_mask, 3] = 0

    # Trim 2px light/neutral JPEG compression halo while preserving saturated yellow flowers & rust fur
    sat = arr[:, :, :3].max(axis=2) - arr[:, :, :3].min(axis=2)
    outer_halo = binary_dilation(bg_mask, iterations=2) & (~bg_mask) & (diff < 185.0) & (sat < 60)
    bg_mask = bg_mask | outer_halo
    out[bg_mask, 3] = 0

    fringe = binary_dilation(bg_mask, iterations=1) & (~bg_mask)
    fringe_soft = fringe & (diff < 210.0)
    alpha_vals = np.clip((diff[fringe_soft] - 110.0) / (210.0 - 110.0) * 255.0, 20, 255).astype(np.int32)
    out[fringe_soft, 3] = alpha_vals

    semi = (out[:, :, 3] > 0) & (out[:, :, 3] < 245)
    if np.any(semi):
        alpha_norm = out[semi, 3:4] / 255.0
        decontam = np.clip((out[semi, :3] - (1.0 - alpha_norm) * bg) / np.maximum(alpha_norm, 0.25), 0, 255).astype(np.int32)
        out[semi, :3] = decontam

    alpha = out[:, :, 3]
    ys, xs = np.where(alpha > 15)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cropped = Image.fromarray(out[y0:y1 + 1, x0:x1 + 1].astype(np.uint8), "RGBA")

    cw, ch = cropped.size
    side = int(max(cw, ch) * pad_ratio)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(cropped, ((side - cw) // 2, (side - ch) // 2), cropped)
    return canvas


def save_rgba(img: Image.Image, target_path: str, **save_kwargs) -> None:
    """Write image via temp file and atomic replace to avoid partial writes."""
    tmp_path = f"{target_path}.tmp"
    if "format" not in save_kwargs:
        save_kwargs["format"] = "PNG"
    img.save(tmp_path, **save_kwargs)
    os.replace(tmp_path, target_path)


def main() -> None:
    os.makedirs(MASCOT_DIR, exist_ok=True)
    os.makedirs(ICONS_DIR, exist_ok=True)

    exported: list[tuple[str, Image.Image]] = []
    for filename, label, src in POSES:
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing source image: {src}")
        canvas = cutout_pika(src, pad_ratio=1.06)
        resized = canvas.resize((512, 512), Image.Resampling.LANCZOS)
        out_path = os.path.join(MASCOT_DIR, filename)
        save_rgba(resized, out_path)
        exported.append((label, resized))
        if filename == "pika-hero.png":
            try:
                shutil.copyfile(out_path, ANIML_LOGO_PATH)
            except OSError as exc:
                print(f"Note: skipped legacy animl-logo.png copy ({exc})")
        print(f"Exported {filename} ({resized.size})")

    # Build tight-padded F1 face for browser tab favicon & PWA icons
    f1_src = os.path.join(ARTIFACT_DIR, "pika_f1_head_logo_1796286961438.jpg")
    f1_tight = cutout_pika(f1_src, pad_ratio=1.03)
    save_rgba(f1_tight.resize((512, 512), Image.Resampling.LANCZOS), os.path.join(ICONS_DIR, "icon-512.png"))
    save_rgba(f1_tight.resize((192, 192), Image.Resampling.LANCZOS), os.path.join(ICONS_DIR, "icon-192.png"))
    save_rgba(f1_tight, FAVICON_PATH, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    print("Updated favicon.ico, icon-192.png, icon-512.png from F1")

    # Build dark-spruce verification sheet for all 14 cutouts
    font = ImageFont.load_default()
    for fp in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 18)
            break

    cols, rows = 4, 4
    tile, pad, label_h = 360, 18, 38
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * (tile + label_h) + (rows + 1) * pad), "#0F1D16")
    draw = ImageDraw.Draw(sheet)

    for idx, (label, rgba) in enumerate(exported):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + label_h + pad)
        draw.rounded_rectangle([x, y, x + tile, y + tile + label_h], radius=12, fill="#162A20")
        thumb = rgba.resize((tile - 24, tile - 24), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x + 12, y + 12), thumb)
        draw.rectangle([x, y + tile, x + tile, y + tile + label_h], fill="#0B1610")
        draw.text((x + 12, y + tile + 9), label, fill="#FBF8F1", font=font)

    check_path = os.path.join(ARTIFACT_DIR, "pika_14_cutouts_check.png")
    sheet.save(check_path, quality=95)
    print("Saved dark-spruce verification sheet:", check_path)


if __name__ == "__main__":
    main()
