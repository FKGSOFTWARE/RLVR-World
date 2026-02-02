#!/usr/bin/env python3
"""Convert LeRobot V2 format data (Parquet + MP4) to RLVR-World NPZ format.

LeRobot V2 layout expected:
    <input-dir>/
        meta/
            episodes.jsonl
        data/
            chunk-000/
                episode_NNNNNN.parquet
        videos/
            chunk-000/
                observation.images.<camera>/
                    episode_NNNNNN.mp4

Output layout:
    <output-dir>/
        episode_000000.npz   # keys: 'frames' [T,256,320,3] uint8,
                             #        'actions' [T-1,7] float32
        ...
        action_ranges.npy    # shape [7, 2]  (min, max per dimension)
"""

import argparse
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from tqdm import tqdm


def extract_frames(
    video_path: str,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Read all frames from video, resize, and return as uint8 RGB array.

    Returns
    -------
    frames : np.ndarray, shape [T, target_height, target_width, 3], dtype uint8
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")

    return np.stack(frames, axis=0).astype(np.uint8)


def convert_actions(parquet_path: str) -> np.ndarray:
    """Load actions from a LeRobot V2 parquet file and convert to 7-D.

    LeRobot V2 stores an 8-D action per timestep:
        [ee_x, ee_y, ee_z, qx, qy, qz, qw, gripper]

    We convert the quaternion (scipy [x,y,z,w] convention) to axis-angle and return:
        [ee_x, ee_y, ee_z, rot_x, rot_y, rot_z, gripper]

    Returns
    -------
    actions : np.ndarray, shape [N, 7], dtype float32
    """
    df = pd.read_parquet(parquet_path)

    raw = np.array(df["action"].tolist(), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 8:
        raise ValueError(
            f"Expected action dimension 8, got shape {raw.shape} in {parquet_path}"
        )

    position = raw[:, :3]           # [N, 3]
    quat_xyzw = raw[:, 3:7]        # [N, 4]  (x, y, z, w)
    gripper = raw[:, 7:8]           # [N, 1]

    rot = Rotation.from_quat(quat_xyzw)
    axis_angle = rot.as_rotvec().astype(np.float64)  # [N, 3]

    actions = np.concatenate([position, axis_angle, gripper], axis=1)  # [N, 7]
    return actions.astype(np.float32)


def process_episode(
    input_dir: Path,
    episode_index: int,
    camera: str,
    target_height: int,
    target_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process a single episode and return (frames, actions)."""
    ep_tag = f"episode_{episode_index:06d}"

    video_path = (
        input_dir / "videos" / "chunk-000"
        / f"observation.images.{camera}" / f"{ep_tag}.mp4"
    )
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    frames = extract_frames(str(video_path), target_height, target_width)

    parquet_path = input_dir / "data" / "chunk-000" / f"{ep_tag}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")
    actions = convert_actions(str(parquet_path))

    # Alignment: T frames --> T-1 actions
    T = frames.shape[0]
    if actions.shape[0] < T - 1:
        raise ValueError(
            f"Episode {episode_index}: not enough actions ({actions.shape[0]}) "
            f"for {T} frames (need at least {T - 1})"
        )
    actions = actions[: T - 1]

    return frames, actions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert LeRobot V2 data to RLVR-World NPZ format."
    )
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--camera", type=str, default="scene_camera")
    parser.add_argument("--target-height", type=int, default=256)
    parser.add_argument("--target-width", type=int, default=320)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    episodes_jsonl = input_dir / "meta" / "episodes.jsonl"
    if not episodes_jsonl.exists():
        raise FileNotFoundError(f"Episode list not found: {episodes_jsonl}")

    episode_indices = []
    with open(episodes_jsonl, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            episode_indices.append(int(entry["episode_index"]))

    episode_indices.sort()
    if args.max_episodes is not None:
        episode_indices = episode_indices[: args.max_episodes]

    print(f"Converting {len(episode_indices)} episode(s)...")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Camera: {args.camera}")
    print(f"  Resolution: {args.target_height}x{args.target_width}")

    global_min = np.full(7, np.inf, dtype=np.float64)
    global_max = np.full(7, -np.inf, dtype=np.float64)
    converted = 0

    for ep_idx in tqdm(episode_indices, desc="Converting episodes"):
        try:
            frames, actions = process_episode(
                input_dir, ep_idx, args.camera,
                args.target_height, args.target_width,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"\n[WARN] Skipping episode {ep_idx}: {exc}")
            continue

        ep_min = actions.min(axis=0).astype(np.float64)
        ep_max = actions.max(axis=0).astype(np.float64)
        global_min = np.minimum(global_min, ep_min)
        global_max = np.maximum(global_max, ep_max)

        out_path = output_dir / f"episode_{ep_idx:06d}.npz"
        np.savez_compressed(str(out_path), frames=frames, actions=actions)
        converted += 1

    if converted == 0:
        print("[ERROR] No episodes were converted; action_ranges.npy not saved.")
        return

    action_ranges = np.stack([global_min, global_max], axis=1).astype(np.float32)  # [7, 2]
    ranges_path = output_dir / "action_ranges.npy"
    np.save(str(ranges_path), action_ranges)

    print(f"\nDone. Converted {converted} episode(s).")
    print(f"  action_ranges shape: {action_ranges.shape}")
    dim_names = ['ee_x', 'ee_y', 'ee_z', 'rot_x', 'rot_y', 'rot_z', 'gripper']
    for i, name in enumerate(dim_names):
        print(f"  {name}: [{action_ranges[i, 0]:.6f}, {action_ranges[i, 1]:.6f}]")


if __name__ == "__main__":
    main()
