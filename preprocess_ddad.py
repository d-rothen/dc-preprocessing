#!/usr/bin/env python3
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

DEFAULT_CAMERA = "CAMERA_01"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Project DDAD LiDAR point clouds into a camera image plane and "
            "write (image, depth) tuples into an output folder."
        )
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output folder for tuples (no hierarchy).",
    )
    parser.add_argument(
        "-p",
        "--partition",
        required=True,
        type=float,
        help=(
            "Partition factor in [0, 1]. "
            "0 = all images, 1 = first image only, "
            "otherwise selects ~1/p evenly spaced samples."
        ),
    )
    return parser.parse_args()


def find_scene_dirs(root: Path, output_dir: Path):
    scene_dirs = []
    if any(root.glob("scene_*.json")) and (root / "calibration").is_dir():
        if root.resolve() != output_dir.resolve():
            scene_dirs.append(root)
    for path in root.iterdir():
        if not path.is_dir():
            continue
        if output_dir.resolve() == path.resolve():
            continue
        if any(path.glob("scene_*.json")) and (path / "calibration").is_dir():
            scene_dirs.append(path)
    return sorted(scene_dirs)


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
    rot = extrinsics["rotation"]
    trans = extrinsics["translation"]
    rot_m = quat_to_rot_matrix(rot["qw"], rot["qx"], rot["qy"], rot["qz"])
    t = np.array([trans["x"], trans["y"], trans["z"]], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_m
    mat[:3, 3] = t
    return mat


def invert_transform(mat):
    rot = mat[:3, :3]
    t = mat[:3, 3]
    rot_inv = rot.T
    t_inv = -rot_inv @ t
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_inv
    inv[:3, 3] = t_inv
    return inv


def build_calibration(cal_path: Path):
    with cal_path.open() as f:
        calib = json.load(f)
    name_to_idx = {name: i for i, name in enumerate(calib["names"])}
    return calib, name_to_idx


def load_point_cloud(npz_path: Path):
    with np.load(npz_path) as data:
        if "data" in data:
            points = data["data"]
        else:
            points = data[data.files[0]]
        return points


def project_to_depth(points, t_cam_from_lidar, intrinsics, width, height):
    points = points[:, :3]
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    points_h = np.concatenate([points, ones], axis=1)
    points_cam = (t_cam_from_lidar @ points_h.T).T
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    in_front = z > 0
    if not np.any(in_front):
        return np.zeros((height, width), dtype=np.float32)

    x = x[in_front]
    y = y[in_front]
    z = z[in_front]

    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]
    skew = intrinsics.get("skew", 0.0)

    u = (fx * x + skew * y) / z + cx
    v = (fy * y) / z + cy

    u = np.round(u).astype(np.int32)
    v = np.round(v).astype(np.int32)

    in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(in_bounds):
        return np.zeros((height, width), dtype=np.float32)

    u = u[in_bounds]
    v = v[in_bounds]
    z = z[in_bounds].astype(np.float32)

    depth = np.full((height, width), np.inf, dtype=np.float32)
    # Keep nearest depth for each pixel.
    np.minimum.at(depth, (v, u), z)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def sample_index(sample):
    idx = sample.get("id", {}).get("index", 0)
    try:
        return int(idx)
    except ValueError:
        return 0


def select_sample_indices(total, partition):
    if total == 0:
        return []
    if partition <= 0:
        return list(range(total))
    n = int(round(1.0 / partition))
    if n < 1:
        n = 1
    if n >= total:
        return list(range(total))
    if n == 1:
        return [0]
    lin = np.linspace(0, total - 1, n)
    indices = sorted({int(round(x)) for x in lin})
    if len(indices) < n:
        for i in range(total):
            if i not in indices:
                indices.append(i)
            if len(indices) == n:
                break
        indices.sort()
    return indices


def find_datum_entry(sample, key_to_entry, sensor_name):
    for key in sample["datum_keys"]:
        entry = key_to_entry.get(key)
        if entry and entry["id"].get("name") == sensor_name:
            return entry
    return None


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not 0.0 <= args.partition <= 1.0:
        raise ValueError("Partition must be within [0, 1].")

    root = Path.cwd()
    scene_dirs = find_scene_dirs(root, output_dir)
    if not scene_dirs:
        raise RuntimeError("No scene directories found.")

    for scene_dir in scene_dirs:
        scene_json = next(scene_dir.glob("scene_*.json"))
        with scene_json.open() as f:
            scene_data = json.load(f)

        samples = sorted(scene_data.get("samples", []), key=sample_index)
        key_to_entry = {entry["key"]: entry for entry in scene_data.get("data", [])}
        indices = select_sample_indices(len(samples), args.partition)

        calib_cache = {}
        for count, idx in enumerate(indices, start=1):
            sample = samples[idx]
            cal_key = sample.get("calibration_key")
            if cal_key not in calib_cache:
                cal_path = scene_dir / "calibration" / f"{cal_key}.json"
                if not cal_path.exists():
                    cal_path = next((scene_dir / "calibration").glob("*.json"))
                calib_cache[cal_key] = build_calibration(cal_path)
            calib, name_to_idx = calib_cache[cal_key]

            lidar_entry = find_datum_entry(sample, key_to_entry, "LIDAR")
            if lidar_entry is None:
                print(f"[{scene_dir.name}] Missing LIDAR for sample {idx}, skipping.")
                continue

            cam_entry = find_datum_entry(sample, key_to_entry, DEFAULT_CAMERA)
            if cam_entry is None:
                cam_entry = next(
                    (
                        key_to_entry[k]
                        for k in sample["datum_keys"]
                        if "image" in key_to_entry.get(k, {}).get("datum", {})
                    ),
                    None,
                )
            if cam_entry is None:
                print(f"[{scene_dir.name}] Missing camera for sample {idx}, skipping.")
                continue

            cam_name = cam_entry["id"]["name"]
            if cam_name not in name_to_idx or "LIDAR" not in name_to_idx:
                print(
                    f"[{scene_dir.name}] Missing calibration for {cam_name} or LIDAR, skipping."
                )
                continue

            lidar_path = scene_dir / lidar_entry["datum"]["point_cloud"]["filename"]
            image_path = scene_dir / cam_entry["datum"]["image"]["filename"]
            if not lidar_path.exists() or not image_path.exists():
                print(f"[{scene_dir.name}] Missing files for sample {idx}, skipping.")
                continue

            cam_idx = name_to_idx[cam_name]
            lidar_idx = name_to_idx["LIDAR"]
            t_vehicle_from_cam = extrinsics_to_matrix(calib["extrinsics"][cam_idx])
            t_vehicle_from_lidar = extrinsics_to_matrix(calib["extrinsics"][lidar_idx])
            t_cam_from_lidar = invert_transform(t_vehicle_from_cam) @ t_vehicle_from_lidar

            intrinsics = calib["intrinsics"][cam_idx]
            width = cam_entry["datum"]["image"]["width"]
            height = cam_entry["datum"]["image"]["height"]

            points = load_point_cloud(lidar_path)
            depth = project_to_depth(points, t_cam_from_lidar, intrinsics, width, height)

            stem = image_path.stem
            out_image = output_dir / f"{stem}.png"
            out_depth = output_dir / f"{stem}.npz"

            shutil.copy2(image_path, out_image)
            np.savez_compressed(out_depth, depth=depth)

            print(
                f"[{scene_dir.name}] {count}/{len(indices)} "
                f"{cam_name} -> {out_image.name}, {out_depth.name}"
            )


if __name__ == "__main__":
    main()
