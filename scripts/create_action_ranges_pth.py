#!/usr/bin/env python3
"""Convert action_ranges.npy to PyTorch .pth format for RLVR-World.

The output .pth file contains a float tensor of shape [action_dim, 2] where:
  - [:, 0] = min values per dimension
  - [:, 1] = max values per dimension

Usage:
    python create_action_ranges_pth.py --input action_ranges.npy --output action_ranges.pth
"""

import argparse
import numpy as np
import torch


DIM_NAMES = ["ee_x", "ee_y", "ee_z", "rot_x", "rot_y", "rot_z", "gripper"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert action_ranges.npy to a PyTorch .pth tensor."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to action_ranges.npy")
    parser.add_argument("--output", type=str, required=True, help="Output path for .pth file")
    parser.add_argument("--margin", type=float, default=0.05,
                        help="Margin to add to ranges as a fraction of range width (default: 0.05)")
    args = parser.parse_args()

    ranges = np.load(args.input)  # [7, 2]
    assert ranges.shape == (len(DIM_NAMES), 2), (
        f"Expected shape ({len(DIM_NAMES)}, 2), got {ranges.shape}"
    )

    if args.margin > 0:
        widths = ranges[:, 1] - ranges[:, 0]
        expansion = widths * args.margin
        ranges[:, 0] -= expansion
        ranges[:, 1] += expansion

    tensor = torch.tensor(ranges, dtype=torch.float32)
    torch.save(tensor, args.output)

    print(f"Saved action ranges to: {args.output}")
    print(f"Shape: {list(tensor.shape)}")
    print(f"Margin: {args.margin:.2%}")
    print()
    print(f"{'dim':<10} {'min':>12} {'max':>12} {'width':>12}")
    print("-" * 48)
    for i, name in enumerate(DIM_NAMES):
        lo = tensor[i, 0].item()
        hi = tensor[i, 1].item()
        print(f"{name:<10} {lo:>12.6f} {hi:>12.6f} {hi - lo:>12.6f}")


if __name__ == "__main__":
    main()
