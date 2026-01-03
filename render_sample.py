#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a DDAD tuple by ID: original image, depth map, and overlay."
        )
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Folder containing <id>.png and <id>.npz from preprocessing.",
    )
    parser.add_argument(
        "-i",
        "--id",
        required=True,
        help="Sample ID / stem to render (e.g. 15638049521302662).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Overlay alpha for depth on the RGB image (default: 0.5).",
    )
    return parser.parse_args()


def find_unique(path: Path, pattern: str):
    matches = list(path.glob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        return None
    raise RuntimeError(f"Multiple matches for pattern {pattern} in {path}.")


def load_depth(npz_path: Path):
    with np.load(npz_path) as data:
        if "depth" in data:
            depth = data["depth"]
        else:
            depth = data[data.files[0]]
        return depth


def ensure_size(depth, target_size):
    target_w, target_h = target_size
    if depth.shape[0] == target_h and depth.shape[1] == target_w:
        return depth
    depth_img = Image.fromarray(depth.astype(np.float32), mode="F")
    depth_img = depth_img.resize((target_w, target_h), resample=Image.NEAREST)
    return np.array(depth_img, dtype=np.float32)


def depth_to_color(depth):
    valid = depth > 0
    if not np.any(valid):
        color = np.zeros((*depth.shape, 3), dtype=np.uint8)
        return color, valid
    d_min = float(depth[valid].min())
    d_max = float(depth[valid].max())
    if d_max <= d_min:
        d_max = d_min + 1.0
    t = (depth - d_min) / (d_max - d_min)
    t = np.clip(t, 0.0, 1.0)
    r = (t * 255).astype(np.uint8)
    b = ((1.0 - t) * 255).astype(np.uint8)
    g = np.zeros_like(r, dtype=np.uint8)
    color = np.stack([r, g, b], axis=-1)
    color[~valid] = 0
    return color, valid


def overlay_color(image_rgb, depth_color, mask, alpha):
    alpha = max(0.0, min(1.0, alpha))
    mask_f = mask.astype(np.float32)[..., None]
    image_f = image_rgb.astype(np.float32)
    color_f = depth_color.astype(np.float32)
    blended = image_f * (1.0 - alpha * mask_f) + color_f * (alpha * mask_f)
    return blended.astype(np.uint8)


def concat_panels(panels, pad=8, bg=(0, 0, 0)):
    heights = [p.shape[0] for p in panels]
    widths = [p.shape[1] for p in panels]
    height = max(heights)
    width = sum(widths) + pad * (len(panels) - 1)
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    x = 0
    for panel in panels:
        h, w = panel.shape[:2]
        canvas[:h, x : x + w] = panel
        x += w + pad
    return canvas


def main():
    args = parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_dir():
        raise RuntimeError(f"Output directory not found: {output_dir}")

    stem = Path(args.id).stem
    image_path = output_dir / f"{stem}.png"
    depth_path = output_dir / f"{stem}.npz"

    if not image_path.exists():
        image_path = find_unique(output_dir, f"*{stem}*.png")
    if not depth_path.exists():
        depth_path = find_unique(output_dir, f"*{stem}*.npz")

    if image_path is None or depth_path is None:
        raise RuntimeError(
            f"Could not find image/depth for id '{stem}' in {output_dir}."
        )

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    depth = load_depth(depth_path)
    depth = ensure_size(depth, image.size)

    depth_color, mask = depth_to_color(depth)
    overlay = overlay_color(image_np, depth_color, mask, args.alpha)

    panel = concat_panels([image_np, depth_color, overlay])
    out_path = output_dir / f"render_{stem}.png"
    Image.fromarray(panel).save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
