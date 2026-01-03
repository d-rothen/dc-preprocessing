#!/usr/bin/env python3
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Project MUSES LiDAR into camera frames and write tuples."
    )
    parser.add_argument(
        "-r",
        "--root",
        required=True,
        help="Root folder containing meta.json and calib.json.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output folder for flat (image, depth) tuples.",
    )
    parser.add_argument(
        "-s",
        "--split",
        choices=["train", "val", "test"],
        help="Optional split filter.",
    )
    parser.add_argument(
        "-w",
        "--weather",
        choices=["clear", "fog", "rain", "snow"],
        help="Optional weather/precipitation filter.",
    )
    parser.add_argument(
        "-t",
        "--time",
        choices=["day", "night"],
        help="Optional time-of-day filter.",
    )
    parser.add_argument(
        "--calib",
        help="Optional calib.json path override (defaults to <root>/calib.json).",
    )
    return parser.parse_args()


def quat_to_rot_matrix(qw, qx, qy, qz):
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0.0:
        raise ValueError("Quaternion has zero norm.")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [
                1 - 2 * (qy * qy + qz * qz),
                2 * (qx * qy - qz * qw),
                2 * (qx * qz + qy * qw),
            ],
            [
                2 * (qx * qy + qz * qw),
                1 - 2 * (qx * qx + qz * qz),
                2 * (qy * qz - qx * qw),
            ],
            [
                2 * (qx * qz - qy * qw),
                2 * (qy * qz + qx * qw),
                1 - 2 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def extrinsics_to_matrix(extrinsics):
    if isinstance(extrinsics, dict) and "rotation" in extrinsics:
        rot = extrinsics["rotation"]
        trans = extrinsics["translation"]
        if isinstance(rot, dict) and {"qw", "qx", "qy", "qz"} <= set(rot.keys()):
            rot_m = quat_to_rot_matrix(rot["qw"], rot["qx"], rot["qy"], rot["qz"])
        else:
            rot_m = ensure_matrix(rot, (3, 3))
        t = np.array([trans["x"], trans["y"], trans["z"]], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot_m
        mat[:3, 3] = t
        return mat
    if isinstance(extrinsics, dict) and "matrix" in extrinsics:
        return ensure_matrix(extrinsics["matrix"], (4, 4))
    if isinstance(extrinsics, dict):
        return None
    return ensure_matrix(extrinsics, (4, 4))


def invert_transform(mat):
    rot = mat[:3, :3]
    t = mat[:3, 3]
    rot_inv = rot.T
    t_inv = -rot_inv @ t
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_inv
    inv[:3, 3] = t_inv
    return inv


def ensure_matrix(value, shape):
    if value is None:
        return None
    try:
        arr = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape == shape:
        return arr
    if arr.ndim == 1 and arr.size == shape[0] * shape[1]:
        return arr.reshape(shape)
    return None


def build_intrinsic_from_dict(dct):
    if not isinstance(dct, dict):
        return None
    if {"fx", "fy", "cx", "cy"} <= set(dct.keys()):
        fx = dct["fx"]
        fy = dct["fy"]
        cx = dct["cx"]
        cy = dct["cy"]
        skew = dct.get("skew", 0.0)
        return np.array([[fx, skew, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return None


def choose_camera_index(names):
    for i, name in enumerate(names):
        name_l = name.lower()
        if "frame_camera" in name_l or "camera" in name_l:
            return i
    return 0


def choose_lidar_index(names):
    for i, name in enumerate(names):
        if "lidar" in name.lower():
            return i
    return None


def find_nested_value(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                return v
            nested = find_nested_value(v, keys)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = find_nested_value(item, keys)
            if nested is not None:
                return nested
    return None


def extract_intrinsics(calib):
    for key in ("K", "camera_matrix", "intrinsic_matrix", "camera_intrinsics"):
        if key in calib:
            mat = ensure_matrix(calib[key], (3, 3))
            if mat is not None:
                return mat
    if "intrinsics" in calib:
        intr = calib["intrinsics"]
        if isinstance(intr, dict):
            if "rgb" in intr and isinstance(intr["rgb"], dict):
                mat = ensure_matrix(intr["rgb"].get("K"), (3, 3))
                if mat is not None:
                    return mat
            for value in intr.values():
                if isinstance(value, dict) and "K" in value:
                    mat = ensure_matrix(value.get("K"), (3, 3))
                    if mat is not None:
                        return mat
            mat = build_intrinsic_from_dict(intr)
            if mat is not None:
                return mat
        if isinstance(intr, list) and "names" in calib:
            idx = choose_camera_index(calib["names"])
            mat = build_intrinsic_from_dict(intr[idx]) or ensure_matrix(intr[idx], (3, 3))
            if mat is not None:
                return mat
    nested = find_nested_value(
        calib, {"K", "camera_matrix", "intrinsic_matrix", "camera_intrinsics"}
    )
    if nested is not None:
        mat = ensure_matrix(nested, (3, 3))
        if mat is None:
            mat =  build_intrinsic_from_dict(nested)
        if mat is not None:
            return mat
    raise ValueError("Could not locate camera intrinsics in calib.json.")


def extract_extrinsics(calib):
    for key in (
        "T",
        "lidar_to_camera",
        "lidar_to_cam",
        "T_lidar_to_camera",
        "extrinsics",
        "extrinsic",
    ):
        if key not in calib:
            continue
        val = calib[key]
        if key == "extrinsics" and isinstance(val, dict):
            for name in (
                "lidar2rgb",
                "lidar_to_rgb",
                "lidar2camera",
                "lidar2cam",
                "lidar_to_camera",
                "lidar_to_cam",
            ):
                if name in val:
                    mat = ensure_matrix(val[name], (4, 4))
                    if mat is not None:
                        return mat
            if "lidar2event" in val and "event2rgb" in val:
                lidar2event = ensure_matrix(val["lidar2event"], (4, 4))
                event2rgb = ensure_matrix(val["event2rgb"], (4, 4))
                if lidar2event is not None and event2rgb is not None:
                    return event2rgb @ lidar2event
        if key == "extrinsics" and isinstance(val, list) and "names" in calib:
            cam_idx = choose_camera_index(calib["names"])
            lidar_idx = choose_lidar_index(calib["names"])
            if lidar_idx is not None:
                t_vehicle_cam = extrinsics_to_matrix(val[cam_idx])
                t_vehicle_lidar = extrinsics_to_matrix(val[lidar_idx])
                return invert_transform(t_vehicle_cam) @ t_vehicle_lidar
        mat = extrinsics_to_matrix(val)
        if mat is not None:
            return mat
    nested = find_nested_value(
        calib,
        {
            "T",
            "lidar_to_camera",
            "lidar_to_cam",
            "T_lidar_to_camera",
            "extrinsics",
            "extrinsic",
        },
    )
    if nested is not None:
        mat = extrinsics_to_matrix(nested)
        if mat is not None:
            return mat
    raise ValueError("Could not locate LiDAR-to-camera extrinsics in calib.json.")


def load_calibration(calib_path: Path):
    with calib_path.open() as f:
        calib = json.load(f)
    k = extract_intrinsics(calib)
    t = extract_extrinsics(calib)
    return k, t


def load_meta(meta_path: Path):
    with meta_path.open() as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError("meta.json must be a dictionary of frame entries.")
    return meta


def passes_filters(entry, split=None, weather=None, time_of_day=None):
    if split and entry.get("split") != split:
        return False
    if weather:
        weather_val = entry.get("weather")
        precip_val = entry.get("precipitation_tag")
        if weather_val != weather and precip_val != weather:
            return False
    if time_of_day and entry.get("time_of_day") != time_of_day:
        return False
    return True


def project_lidar_to_depth(bin_path, img_path, k_mat, t_mat):
    if not bin_path.exists() or not img_path.exists():
        return None
    with Image.open(img_path) as img:
        width, height = img.size

    raw = np.fromfile(bin_path, dtype=np.float64)
    if raw.size % 6 != 0:
        return None
    points = raw.reshape(-1, 6)
    points_xyz = points[:, :3]

    ones = np.ones((points_xyz.shape[0], 1), dtype=points_xyz.dtype)
    points_h = np.hstack((points_xyz, ones))
    points_cam = (t_mat @ points_h.T).T

    mask_front = points_cam[:, 2] > 0.1
    points_cam = points_cam[mask_front]
    if points_cam.shape[0] == 0:
        return None

    points_img_h = (k_mat @ points_cam[:, :3].T).T
    u = points_img_h[:, 0] / points_img_h[:, 2]
    v = points_img_h[:, 1] / points_img_h[:, 2]
    z = points_img_h[:, 2]

    depth_map = np.zeros((height, width), dtype=np.float32)
    u_idx = np.floor(u).astype(int)
    v_idx = np.floor(v).astype(int)
    mask_valid = (u_idx >= 0) & (u_idx < width) & (v_idx >= 0) & (v_idx < height)

    u_valid = u_idx[mask_valid]
    v_valid = v_idx[mask_valid]
    z_valid = z[mask_valid]
    if z_valid.size == 0:
        return None

    sort_indices = np.argsort(z_valid)[::-1]
    depth_map[v_valid[sort_indices], u_valid[sort_indices]] = z_valid[sort_indices]
    return depth_map


def main():
    args = parse_args()
    root = Path(args.root)
    if not root.is_dir():
        raise RuntimeError(f"Root path not found: {root}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_path = root / "meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"meta.json not found at {meta_path}")

    calib_path = Path(args.calib) if args.calib else root / "calib.json"
    if not calib_path.exists():
        raise RuntimeError(f"calib.json not found at {calib_path}")

    k_mat, t_mat = load_calibration(calib_path)
    meta = load_meta(meta_path)

    entries = [
        (key, entry)
        for key, entry in meta.items()
        if passes_filters(entry, args.split, args.weather, args.time)
    ]
    entries.sort(key=lambda x: x[0])

    total = len(entries)
    if total == 0:
        print("No entries matched the given filters.")
        return

    written = 0
    for idx, (frame_id, entry) in enumerate(entries, start=1):
        lidar_rel = entry.get("path_to_lidar")
        img_rel = entry.get("path_to_frame_camera")
        if not lidar_rel or not img_rel:
            continue
        lidar_path = root / lidar_rel
        img_path = root / img_rel

        depth = project_lidar_to_depth(lidar_path, img_path, k_mat, t_mat)
        if depth is None:
            continue

        stem = Path(img_rel).stem
        out_image = output_dir / f"{stem}.png"
        out_depth = output_dir / f"{stem}.npz"

        shutil.copy2(img_path, out_image)
        np.savez_compressed(out_depth, depth=depth)
        written += 1

        print(f"[{idx}/{total}] {frame_id} -> {out_image.name}, {out_depth.name}")

    print(f"Done. Wrote {written} tuples to {output_dir}")


if __name__ == "__main__":
    main()
