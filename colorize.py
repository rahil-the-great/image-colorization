"""Colorize one image using the trained checkpoint."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from model import ResNet18UNet


def main():
    parser = argparse.ArgumentParser(description="Colorize an image with the trained model")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--model", required=True, help="Path to the .pth checkpoint")
    parser.add_argument("--output", default="colorized.png", help="Output image path")
    args = parser.parse_args()

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error(f"Could not read image: {args.image}")
    if not Path(args.model).is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    height, width = gray.shape
    resized = cv2.resize(gray, (512, 384), interpolation=cv2.INTER_AREA)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18UNet().to(device)
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        ab = model(image)[0].cpu().numpy()
    lab = np.empty((384, 512, 3), dtype=np.uint8)
    lab[:, :, 0] = resized
    lab[:, :, 1] = np.clip(ab[0] * 128.0 + 128.0, 0, 255).astype(np.uint8)
    lab[:, :, 2] = np.clip(ab[1] * 128.0 + 128.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_CUBIC)
    if not cv2.imwrite(args.output, bgr):
        raise RuntimeError(f"Could not write output: {args.output}")
    print(f"Saved colorized image to {args.output}")


if __name__ == "__main__":
    main()
