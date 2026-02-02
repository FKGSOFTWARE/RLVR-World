#!/usr/bin/env python3
"""Validate RLVR-World NPZ episode files produced by convert_lerobot_to_npz.py."""

import argparse
import sys
from pathlib import Path

import numpy as np


def validate_episode(npz_path: Path) -> list:
    """Return a list of error strings (empty means valid)."""
    errors = []

    try:
        data = np.load(str(npz_path))
    except Exception as exc:
        return [f"Cannot load file: {exc}"]

    if "frames" not in data:
        errors.append("Missing key 'frames'")
    if "actions" not in data:
        errors.append("Missing key 'actions'")
    if errors:
        return errors

    frames = data["frames"]
    actions = data["actions"]

    # frames checks
    if frames.ndim != 4:
        errors.append(f"frames ndim={frames.ndim}, expected 4")
    else:
        T, H, W, C = frames.shape
        if H != 256:
            errors.append(f"frames height={H}, expected 256")
        if W != 320:
            errors.append(f"frames width={W}, expected 320")
        if C != 3:
            errors.append(f"frames channels={C}, expected 3")

    if frames.dtype != np.uint8:
        errors.append(f"frames dtype={frames.dtype}, expected uint8")

    if frames.min() < 0 or frames.max() > 255:
        errors.append(f"frames values out of [0, 255]: min={frames.min()}, max={frames.max()}")

    # actions checks
    if actions.ndim != 2:
        errors.append(f"actions ndim={actions.ndim}, expected 2")
    else:
        Ta, D = actions.shape
        if D != 7:
            errors.append(f"actions dim={D}, expected 7")

    if actions.dtype != np.float32:
        errors.append(f"actions dtype={actions.dtype}, expected float32")

    if np.any(np.isnan(actions)):
        errors.append(f"actions contain {int(np.isnan(actions).sum())} NaN value(s)")

    if np.any(np.isinf(actions)):
        errors.append(f"actions contain {int(np.isinf(actions).sum())} Inf value(s)")

    # alignment check
    if frames.ndim == 4 and actions.ndim == 2:
        T_frames = frames.shape[0]
        T_actions = actions.shape[0]
        if T_actions != T_frames - 1:
            errors.append(
                f"Alignment mismatch: T_frames={T_frames}, T_actions={T_actions} "
                f"(expected T_actions == {T_frames - 1})"
            )

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate RLVR-World NPZ episode files.")
    parser.add_argument("--data-dir", type=str, required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_dir():
        print(f"[ERROR] Not a directory: {data_dir}")
        sys.exit(1)

    npz_files = sorted(data_dir.glob("episode_*.npz"))
    if not npz_files:
        print(f"[WARN] No episode_*.npz files found in {data_dir}")

    total = len(npz_files)
    passed = 0
    failed = 0

    for npz_path in npz_files:
        errors = validate_episode(npz_path)
        if errors:
            failed += 1
            print(f"[FAIL] {npz_path.name}")
            for err in errors:
                print(f"       - {err}")
        else:
            passed += 1
            data = np.load(str(npz_path))
            T = data["frames"].shape[0]
            print(f"[OK]   {npz_path.name}  (T={T}, actions={T - 1})")

    # Validate action_ranges.npy
    ranges_path = data_dir / "action_ranges.npy"
    ranges_ok = False
    if not ranges_path.exists():
        print(f"\n[FAIL] action_ranges.npy not found in {data_dir}")
    else:
        action_ranges = np.load(str(ranges_path))
        if action_ranges.shape != (7, 2):
            print(f"\n[FAIL] action_ranges.npy shape={action_ranges.shape}, expected (7, 2)")
        else:
            ranges_ok = True
            print(f"\n[OK]   action_ranges.npy  shape={action_ranges.shape}")

    print(f"\n{'=' * 50}")
    print(f"Results: {passed}/{total} valid, {failed} failed")
    print(f"action_ranges: {'OK' if ranges_ok else 'FAIL'}")

    if failed > 0 or not ranges_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
