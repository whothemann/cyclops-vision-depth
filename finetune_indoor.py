"""Finetune RTMonoDepth_s on indoor data.

Architecture
------------
  [Mostly frozen encoder, last block trainable]  →  features   (lr_encoder)
  [Trainable RTMonoDepth_s decoder]              →  coarse disparity  (lr_decoder)
  [Trainable DepthRefinementHead]                →  refined disparity  (lr_head)
  disp_to_depth()                                →  metric depth
  SILog loss vs ground-truth metric depth

v4: encoder.convs[2] (last block, 128→192ch) unfrozen at lr=5e-8.
    Decoder and head warm-started from v3 best weights.

Usage
-----
  python finetune_indoor.py
  python finetune_indoor.py --epochs 50 --lr_head 1e-3 --lr_decoder 1e-6 --lr_encoder 5e-8
"""

import argparse
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets.indoor_dataset import IndoorDataset
from layers import disp_to_depth
from networks.refinement_head import DepthRefinementHead
from networks.RTMonoDepth.RTMonoDepth_s import DepthDecoder, DepthEncoder

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
IMG_DIR    = "./ground_truth/image_gt"
DEPTH_DIR  = "./ground_truth/depth"
WEIGHTS_DIR = "./weights"
HEAD_V3    = "./weights_finetuned_v3/refinement_head_best.pth"   # warm-start
DEC_V3     = "./weights_finetuned_v3/decoder_best.pth"           # warm-start
SAVE_DIR   = "./weights_finetuned_v4"

HEIGHT, WIDTH = 192, 640
MIN_DEPTH, MAX_DEPTH = 0.1, 10.0

ALL_IDS   = list(range(1634, 1658)) + list(range(1662, 1767))
VAL_IDS   = [1637, 1644, 1651, 1657,
             1668, 1678, 1688, 1698, 1708, 1718, 1728, 1738, 1748, 1758]
TRAIN_IDS = [i for i in ALL_IDS if i not in VAL_IDS]


# ---------------------------------------------------------------------------
# Loss  (original unweighted SILog)
# ---------------------------------------------------------------------------

def silog_loss(pred: torch.Tensor, target: torch.Tensor,
               variance_focus: float = 0.85) -> torch.Tensor:
    mask = target > 0
    d = torch.log(pred[mask]) - torch.log(target[mask])
    return torch.sqrt((d ** 2).mean() - variance_focus * (d.mean() ** 2)) * 10.0


# ---------------------------------------------------------------------------
# Train / val
# ---------------------------------------------------------------------------

def train_one_epoch(encoder, decoder, head, loader, optimizer, device):
    encoder.convs[2].train()   # only last block is trainable
    decoder.train()
    head.train()
    total_loss = 0.0
    for images, depth_gt in loader:
        images, depth_gt = images.to(device), depth_gt.to(device)

        features = encoder(images)              # last block participates in grad

        outputs      = decoder(features)        # decoder is now trainable
        coarse_disp  = outputs[("disp", 0)]
        refined_disp = head(coarse_disp, images)
        _, pred_depth = disp_to_depth(refined_disp, MIN_DEPTH, MAX_DEPTH)

        loss = silog_loss(pred_depth, depth_gt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(encoder, decoder, head, loader, device):
    decoder.eval()
    head.eval()
    total_loss = 0.0
    for images, depth_gt in loader:
        images, depth_gt = images.to(device), depth_gt.to(device)
        features     = encoder(images)
        outputs      = decoder(features)
        coarse_disp  = outputs[("disp", 0)]
        refined_disp = head(coarse_disp, images)
        _, pred_depth = disp_to_depth(refined_disp, MIN_DEPTH, MAX_DEPTH)
        total_loss  += silog_loss(pred_depth, depth_gt).item()
    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument("--lr_head",      type=float, default=1e-3,
                        help="LR for the refinement head")
    parser.add_argument("--lr_decoder",   type=float, default=1e-6,
                        help="LR for the decoder (very small to avoid forgetting)")
    parser.add_argument("--lr_encoder",   type=float, default=5e-8,
                        help="LR for encoder last block (convs[2])")
    parser.add_argument("--scheduler_step", type=int, default=20)
    parser.add_argument("--mid_channels", type=int,   default=32)
    parser.add_argument("--no_cuda",      action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    print(f"Device      : {device}")
    print(f"Train / Val : {len(TRAIN_IDS)} / {len(VAL_IDS)}")
    print(f"LR head     : {args.lr_head}   LR decoder: {args.lr_decoder}   LR encoder: {args.lr_encoder}")

    os.makedirs(SAVE_DIR, exist_ok=True)

    # --- Encoder: all frozen except last block --------------------------------
    encoder = DepthEncoder()
    enc_ckpt = torch.load(os.path.join(WEIGHTS_DIR, "encoder.pth"), map_location=device)
    encoder.load_state_dict({k: v for k, v in enc_ckpt.items() if k in encoder.state_dict()})
    encoder.to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in encoder.convs[2].parameters():   # last block: 128→192ch
        p.requires_grad_(True)
    n_enc = sum(p.numel() for p in encoder.convs[2].parameters())
    print(f"Encoder last-block params (trainable): {n_enc:,}")

    # --- Decoder: unfrozen, very low LR, warm-start from v3 ------------------
    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc)
    decoder.load_state_dict(torch.load(DEC_V3, map_location=device))
    decoder.to(device)
    for p in decoder.parameters():
        p.requires_grad_(True)
    n_dec = sum(p.numel() for p in decoder.parameters())
    print(f"Decoder parameters (trainable): {n_dec:,}  (warm-started from v3)")

    # --- Refinement head: warm-start from v3 ----------------------------------
    head = DepthRefinementHead(mid_channels=args.mid_channels).to(device)
    if os.path.exists(HEAD_V3):
        head.load_state_dict(torch.load(HEAD_V3, map_location=device))
        print(f"Head warm-started from {HEAD_V3}")
    else:
        print("Head initialised from scratch (v3 weights not found)")
    n_head = sum(p.numel() for p in head.parameters())
    print(f"Head parameters (trainable)   : {n_head:,}")

    # --- Data -----------------------------------------------------------------
    train_ds = IndoorDataset(IMG_DIR, DEPTH_DIR, TRAIN_IDS, HEIGHT, WIDTH, is_train=True)
    val_ds   = IndoorDataset(IMG_DIR, DEPTH_DIR, VAL_IDS,   HEIGHT, WIDTH, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    # --- Optimiser: three parameter groups with different LRs -----------------
    optimizer = optim.Adam([
        {"params": encoder.convs[2].parameters(), "lr": args.lr_encoder},
        {"params": decoder.parameters(),           "lr": args.lr_decoder},
        {"params": head.parameters(),              "lr": args.lr_head},
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step, gamma=0.1)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(encoder, decoder, head, train_loader, optimizer, device)
        val_loss   = validate(encoder, decoder, head, val_loader, device)
        scheduler.step()

        lr_e = optimizer.param_groups[0]["lr"]
        lr_d = optimizer.param_groups[1]["lr"]
        lr_h = optimizer.param_groups[2]["lr"]
        print(f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.4f} | val={val_loss:.4f} "
              f"| lr_enc={lr_e:.1e} lr_dec={lr_d:.1e} lr_head={lr_h:.1e}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(encoder.state_dict(), os.path.join(SAVE_DIR, "encoder_best.pth"))
            torch.save(head.state_dict(),    os.path.join(SAVE_DIR, "refinement_head_best.pth"))
            torch.save(decoder.state_dict(), os.path.join(SAVE_DIR, "decoder_best.pth"))
            print(f"  → saved best (val={best_val:.4f})")

    torch.save(encoder.state_dict(), os.path.join(SAVE_DIR, "encoder_last.pth"))
    torch.save(head.state_dict(),    os.path.join(SAVE_DIR, "refinement_head_last.pth"))
    torch.save(decoder.state_dict(), os.path.join(SAVE_DIR, "decoder_last.pth"))
    print("Done. Best val loss:", best_val)


if __name__ == "__main__":
    main()
