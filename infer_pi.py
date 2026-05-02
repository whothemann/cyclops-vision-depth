"""Inference on Raspberry Pi 5 using ONNX Runtime.

No PyTorch required — only: pip install onnxruntime numpy pillow

Usage
-----
  python3 infer_pi.py --image photo.jpg
  python3 infer_pi.py --image photos/
  python3 infer_pi.py --image photo.jpg --model depth_model_pi_int8.onnx
"""

import argparse
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

HEIGHT, WIDTH = 192, 640


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((WIDTH, HEIGHT), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0   # [0, 1]
    return arr.transpose(2, 0, 1)[np.newaxis]        # (1, 3, H, W)


def save_vis(depth: np.ndarray, path: str):
    """Save a colourised depth visualisation (magma colourmap, no matplotlib)."""
    # Simple magma-like mapping via a lookup table
    d_norm = np.clip((depth - depth.min()) / (np.percentile(depth, 99) - depth.min() + 1e-6), 0, 1)
    # Approximate magma with a 3-stop RGB gradient: black→purple→orange→yellow
    r = np.clip(d_norm * 2.5 - 0.2, 0, 1)
    g = np.clip(d_norm * 1.5 - 0.5, 0, 1)
    b = np.clip(1.0 - d_norm * 1.5,  0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",      required=True,
                        help="Path to an image or a folder of images")
    parser.add_argument("--model",      default="depth_model_pi.onnx",
                        help="Path to the ONNX model file")
    parser.add_argument("--output_dir", default="./output_pi",
                        help="Where to save depth .npy and visualisation .jpg")
    args = parser.parse_args()

    # --- Load ONNX model ----------------------------------------------------
    print(f"Loading model: {args.model}")
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("Model ready.")

    # --- Collect image paths ------------------------------------------------
    if os.path.isfile(args.image):
        paths = [args.image]
    else:
        paths = sorted(
            os.path.join(args.image, f)
            for f in os.listdir(args.image)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )

    os.makedirs(args.output_dir, exist_ok=True)
    total_time = 0.0

    for p in paths:
        img  = load_image(p)
        t0   = time.perf_counter()
        depth = sess.run(["depth"], {"image": img})[0].squeeze()  # (H, W)
        elapsed = time.perf_counter() - t0
        total_time += elapsed

        stem = os.path.splitext(os.path.basename(p))[0]
        np.save(os.path.join(args.output_dir, stem + "_depth.npy"), depth)
        save_vis(depth, os.path.join(args.output_dir, stem + "_depth_vis.jpg"))

        print(f"  {stem}: [{depth.min():.2f}, {depth.max():.2f}] m  "
              f"({elapsed * 1000:.0f} ms)")

    if paths:
        avg_ms = total_time / len(paths) * 1000
        print(f"\nDone. {len(paths)} image(s), avg {avg_ms:.0f} ms/image")
        print(f"Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
