"""Run inference with the frozen RTMonoDepth_s backbone + trained refinement head.

Usage
-----
  # Single image
  python infer_indoor_refined.py --image_path ground_truth/image_orig/IMG_1634.jpg

  # Folder of images
  python infer_indoor_refined.py --image_path ground_truth/image_orig/

  # Custom weight locations
  python infer_indoor_refined.py \\
      --image_path ground_truth/image_orig/ \\
      --backbone_dir ./weights \\
      --head_path ./weights_finetuned/refinement_head_best.pth \\
      --output_dir ./output_refined
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.cm as cm
import numpy as np
import PIL.Image as pil
import torch
import torch.nn.functional as F

from layers import disp_to_depth
from networks.refinement_head import DepthRefinementHead
from networks.RTMonoDepth.RTMonoDepth_s import DepthDecoder, DepthEncoder
from torchvision import transforms

MIN_DEPTH = 0.1
MAX_DEPTH = 10.0
HEIGHT, WIDTH = 192, 640  # must match training resolution


def load_models(backbone_dir: str, head_path: str, device: torch.device,
                mid_channels: int = 32, decoder_path: str = None, encoder_path: str = None):
    encoder = DepthEncoder()
    if encoder_path:
        encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    else:
        enc_ckpt = torch.load(os.path.join(backbone_dir, "encoder.pth"), map_location=device)
        filtered = {k: v for k, v in enc_ckpt.items() if k in encoder.state_dict()}
        encoder.load_state_dict(filtered)
    encoder.to(device).eval()

    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc)
    dec_weights = decoder_path if decoder_path else os.path.join(backbone_dir, "depth.pth")
    decoder.load_state_dict(torch.load(dec_weights, map_location=device))
    decoder.to(device).eval()

    head = DepthRefinementHead(mid_channels=mid_channels)
    head.load_state_dict(torch.load(head_path, map_location=device))
    head.to(device).eval()

    return encoder, decoder, head


def predict(image_path: str, encoder, decoder, head, device: torch.device):
    image = pil.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    to_tensor = transforms.ToTensor()
    resize = transforms.Resize((HEIGHT, WIDTH), interpolation=transforms.InterpolationMode.LANCZOS)

    input_tensor = to_tensor(resize(image)).unsqueeze(0).to(device)  # (1,3,H,W)

    with torch.no_grad():
        features = encoder(input_tensor)
        outputs = decoder(features)
        coarse_disp = outputs[("disp", 0)]
        refined_disp = head(coarse_disp, input_tensor)
        _, pred_depth = disp_to_depth(refined_disp, MIN_DEPTH, MAX_DEPTH)

    # Upsample depth back to original image resolution
    pred_depth_orig = F.interpolate(
        pred_depth, (orig_h, orig_w), mode="bilinear", align_corners=False
    )
    return pred_depth_orig.squeeze().cpu().numpy()  # (orig_h, orig_w)


def save_outputs(depth_np: np.ndarray, stem: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, stem + "_depth_refined.npy"), depth_np)

    # Colourised visualisation
    vmax = np.percentile(depth_np, 95)
    normaliser = mpl.colors.Normalize(vmin=depth_np.min(), vmax=vmax)
    mapper = cm.ScalarMappable(norm=normaliser, cmap="magma")
    colour = (mapper.to_rgba(depth_np)[:, :, :3] * 255).astype(np.uint8)
    pil.fromarray(colour).save(os.path.join(out_dir, stem + "_depth_refined_vis.jpg"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True,
                        help="Path to an image file or a folder of images")
    parser.add_argument("--backbone_dir", default="./weights")
    parser.add_argument("--head_path", default="./weights_finetuned/refinement_head_best.pth")
    parser.add_argument("--output_dir", default="./output_refined")
    parser.add_argument("--ext", default="jpg",
                        help="Image extension when image_path is a folder")
    parser.add_argument("--mid_channels", type=int, default=32,
                        help="Refinement head hidden channels (must match training)")
    parser.add_argument("--decoder_path", type=str, default=None,
                        help="Optional finetuned decoder weights (e.g. weights_finetuned_v3/decoder_best.pth)")
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="Optional finetuned encoder weights (e.g. weights_finetuned_v4/encoder_best.pth)")
    parser.add_argument("--no_cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")

    encoder, decoder, head = load_models(args.backbone_dir, args.head_path, device,
                                          args.mid_channels, args.decoder_path, args.encoder_path)

    # Collect image paths
    if os.path.isfile(args.image_path):
        image_paths = [args.image_path]
    else:
        image_paths = sorted(
            p for p in (
                os.path.join(args.image_path, f)
                for f in os.listdir(args.image_path)
            )
            if p.lower().endswith(f".{args.ext.lower()}")
        )

    print(f"Processing {len(image_paths)} image(s) → {args.output_dir}")
    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        depth = predict(img_path, encoder, decoder, head, device)
        save_outputs(depth, stem, args.output_dir)
        print(f"  {stem}: depth range [{depth.min():.2f}, {depth.max():.2f}] m")

    print("Done.")


if __name__ == "__main__":
    main()
