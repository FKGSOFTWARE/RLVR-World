#!/usr/bin/env python3
"""RLVR-World inference for SO-100 Track robot.

Usage:
    python scripts/inference_so100.py \
        --checkpoint /path/to/checkpoint \
        --action-ranges /path/to/action_ranges.pth \
        --test-image /path/to/test_frame.png
"""

import argparse
from typing import List, Optional

import cv2
import numpy as np
import torch


class RLVRWorldInference:
    """Wraps a trained RLVR-World VideoGPT model for SO-100 action prediction."""

    def __init__(
        self,
        checkpoint_path: str,
        action_ranges_path: str,
        device: str = "cuda",
        action_dim: int = 7,
        image_height: int = 256,
        image_width: int = 320,
    ) -> None:
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.image_height = image_height
        self.image_width = image_width
        self.context_length = 4

        # Load action ranges [action_dim, 2]
        action_ranges = torch.load(action_ranges_path, map_location="cpu")
        assert action_ranges.shape == (action_dim, 2), (
            f"Expected action_ranges shape ({action_dim}, 2), got {action_ranges.shape}"
        )
        self.action_min = action_ranges[:, 0].to(self.device)
        self.action_max = action_ranges[:, 1].to(self.device)

        # Load model
        # NOTE: Adjust import path based on actual RLVR-World model API
        from vid_wm.ivideogpt.model import VideoGPT

        self.model = VideoGPT.from_pretrained(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

        # Rolling history buffers
        self.frame_history: List[torch.Tensor] = []
        self.action_history: List[torch.Tensor] = []

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Resize, normalise, reorder an RGB uint8 image to model input tensor."""
        image_resized = cv2.resize(
            image, (self.image_width, self.image_height), interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(image_resized).float() / 255.0
        tensor = tensor.permute(2, 0, 1)  # (H,W,C) -> (C,H,W)
        tensor = tensor.unsqueeze(0)       # -> (1,C,H,W)
        return tensor.to(self.device)

    def de_discretize_action(self, action_tokens: torch.Tensor) -> np.ndarray:
        """Convert discretized action tokens [0..255] to continuous values."""
        normalized = action_tokens.float() / 256.0
        continuous = normalized * (self.action_max - self.action_min) + self.action_min
        return continuous.cpu().numpy()

    def predict_action(self, current_frame: np.ndarray) -> np.ndarray:
        """Run single-step inference. Returns action [7]."""
        frame_tensor = self.preprocess_image(current_frame)
        self.frame_history.append(frame_tensor)

        if len(self.frame_history) > self.context_length:
            self.frame_history = self.frame_history[-self.context_length:]
        if len(self.action_history) > self.context_length - 1:
            self.action_history = self.action_history[-(self.context_length - 1):]

        frames_ctx = torch.cat(self.frame_history, dim=0).unsqueeze(0)  # (1,T,C,H,W)

        if self.action_history:
            actions_ctx = torch.stack(self.action_history, dim=0).unsqueeze(0)
        else:
            actions_ctx = None

        with torch.no_grad():
            # NOTE: Adjust generate call based on actual RLVR-World API
            action_tokens = self.model.generate_actions(
                frames=frames_ctx,
                past_actions=actions_ctx,
                num_actions=1,
            )  # expected (1, 1, action_dim)

        action_tokens = action_tokens.squeeze(0).squeeze(0)
        self.action_history.append(action_tokens)

        return self.de_discretize_action(action_tokens)

    def reset(self) -> None:
        """Clear history for a new episode."""
        self.frame_history.clear()
        self.action_history.clear()


class ROS2InferenceNode:
    """Template ROS2 node for real-time SO-100 inference.

    Uncomment the ROS2 imports and fill in topic names for deployment.
    """

    def __init__(self) -> None:
        # import rclpy
        # from rclpy.node import Node
        # from sensor_msgs.msg import Image
        # from std_msgs.msg import Float64MultiArray
        # from cv_bridge import CvBridge
        #
        # rclpy.init()
        # self.node = Node("rlvr_world_inference")
        # self.bridge = CvBridge()
        # self.image_sub = self.node.create_subscription(
        #     Image, "/camera/color/image_raw", self.image_callback, 10)
        # self.action_pub = self.node.create_publisher(
        #     Float64MultiArray, "/so100/joint_commands", 10)
        # self.inference = RLVRWorldInference(
        #     checkpoint_path="<CHECKPOINT>",
        #     action_ranges_path="<ACTION_RANGES>",
        # )
        pass

    def image_callback(self, msg) -> None:
        # rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        # action = self.inference.predict_action(rgb_image)
        # action_msg = Float64MultiArray(data=action.tolist())
        # self.action_pub.publish(action_msg)
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="RLVR-World inference for SO-100")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--action-ranges", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--test-image", type=str, default=None)
    args = parser.parse_args()

    inference = RLVRWorldInference(
        checkpoint_path=args.checkpoint,
        action_ranges_path=args.action_ranges,
        device=args.device,
    )
    print(f"Model loaded on {args.device}")

    if args.test_image is not None:
        bgr_image = cv2.imread(args.test_image)
        if bgr_image is None:
            raise FileNotFoundError(f"Could not read image: {args.test_image}")
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        action = inference.predict_action(rgb_image)

        print("\nPredicted action:")
        print(f"  ee_pos  (x,y,z): [{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}]")
        print(f"  ee_rot  (r,p,y): [{action[3]:.4f}, {action[4]:.4f}, {action[5]:.4f}]")
        print(f"  gripper:         {action[6]:.4f}")
    else:
        print("No --test-image provided. Use --test-image for a quick inference test.")


if __name__ == "__main__":
    main()
