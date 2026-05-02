"""Export the full depth pipeline (encoder + decoder + refinement head) to ONNX.

The resulting .onnx file runs on Raspberry Pi 5 with onnxruntime — no PyTorch needed.

Usage
-----
  myvenv/bin/python3 export_for_pi.py                  # FP32 export
  myvenv/bin/python3 export_for_pi.py --quantize       # + INT8 quantization (~2x faster)
  myvenv/bin/python3 export_for_pi.py --output my.onnx
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from layers import disp_to_depth
from networks.refinement_head import DepthRefinementHead
from networks.RTMonoDepth.RTMonoDepth_s import DepthDecoder, DepthEncoder

WEIGHTS_DIR  = "./weights"
HEAD_WEIGHTS = "./weights_finetuned/refinement_head_best.pth"
HEIGHT       = 192
WIDTH        = 640
MIN_DEPTH    = 0.1
MAX_DEPTH    = 10.0


# ---------------------------------------------------------------------------
# Combined model — single ONNX-exportable nn.Module
# ---------------------------------------------------------------------------

class FullDepthModel(nn.Module):
    """Wraps encoder + decoder + refinement head into one forward pass.

    Input:  (1, 3, H, W) RGB image, pixel values in [0, 1]
    Output: (1, 1, H, W) metric depth in metres
    """

    def __init__(self, encoder, decoder, head):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.head    = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features    = self.encoder(x)
        dec_out     = self.decoder(features)
        coarse_disp = dec_out[("disp", 0)]
        refined_disp = self.head(coarse_disp, x)

        # disp → metric depth (inline to avoid any export issues)
        min_disp     = 1.0 / MAX_DEPTH
        max_disp     = 1.0 / MIN_DEPTH
        scaled_disp  = min_disp + (max_disp - min_disp) * refined_disp
        depth        = 1.0 / scaled_disp
        return depth


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",   default="./depth_model_pi.onnx",
                        help="Path for the exported ONNX file")
    parser.add_argument("--quantize", action="store_true",
                        help="Apply dynamic INT8 quantization (smaller + faster on Pi)")
    args = parser.parse_args()

    device = torch.device("cpu")

    # --- Load weights -------------------------------------------------------
    print("Loading weights …")
    encoder = DepthEncoder()
    enc_ckpt = torch.load(os.path.join(WEIGHTS_DIR, "encoder.pth"), map_location=device)
    encoder.load_state_dict({k: v for k, v in enc_ckpt.items() if k in encoder.state_dict()})
    encoder.eval()

    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc)
    dec_ckpt = torch.load(os.path.join(WEIGHTS_DIR, "depth.pth"), map_location=device)
    decoder.load_state_dict(dec_ckpt)
    decoder.eval()

    head = DepthRefinementHead()
    head.load_state_dict(torch.load(HEAD_WEIGHTS, map_location=device))
    head.eval()

    model = FullDepthModel(encoder, decoder, head).eval()

    # --- Export to ONNX -----------------------------------------------------
    dummy = torch.zeros(1, 3, HEIGHT, WIDTH)

    print(f"Exporting to {args.output} …")
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["image"],
        output_names=["depth"],
        dynamic_axes={"image": {0: "batch"}, "depth": {0: "batch"}},
        opset_version=12,
        do_constant_folding=True,
    )
    size_mb = os.path.getsize(args.output) / 1e6
    print(f"  Saved: {args.output}  ({size_mb:.1f} MB)")

    # --- Optional INT8 quantization -----------------------------------------
    q_path = None
    if args.quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            q_path = args.output.replace(".onnx", "_int8.onnx")
            quantize_dynamic(args.output, q_path, weight_type=QuantType.QInt8)
            q_size = os.path.getsize(q_path) / 1e6
            print(f"  Quantized: {q_path}  ({q_size:.1f} MB)")
        except ImportError:
            print("  onnxruntime not installed — skipping quantization")
            print("  Install with: myvenv/bin/pip install onnxruntime")

    # --- Verify with ONNX Runtime -------------------------------------------
    verify_path = q_path if q_path and os.path.exists(q_path) else args.output
    try:
        import onnxruntime as ort
        sess     = ort.InferenceSession(verify_path, providers=["CPUExecutionProvider"])
        dummy_np = np.zeros((1, 3, HEIGHT, WIDTH), dtype=np.float32)
        out      = sess.run(["depth"], {"image": dummy_np})[0]
        print(f"  ONNX verify OK — output shape: {out.shape}, "
              f"range: [{out.min():.2f}, {out.max():.2f}] m")
    except ImportError:
        print("  onnxruntime not installed here — verify skipped")
        print("  (It will be verified automatically on the Pi after install)")

    # --- Instructions -------------------------------------------------------
    export_file = q_path if q_path else args.output
    print(f"""
╔══════════════════════════════════════════════════════╗
║  Deployment on Raspberry Pi 5                        ║
╠══════════════════════════════════════════════════════╣
║  1. Copy to Pi:                                      ║
║     scp {os.path.basename(export_file)} pi@raspberrypi.local:~/
║     scp infer_pi.py pi@raspberrypi.local:~/          ║
║                                                      ║
║  2. Install on Pi (once):                            ║
║     pip install onnxruntime numpy pillow             ║
║                                                      ║
║  3. Run inference:                                   ║
║     python3 infer_pi.py --image photo.jpg            ║
║     python3 infer_pi.py --image photos/              ║
╚══════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
