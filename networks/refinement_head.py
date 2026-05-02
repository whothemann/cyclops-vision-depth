import torch
import torch.nn as nn


class DepthRefinementHead(nn.Module):
    """Lightweight refinement network trained on top of a frozen RTMonoDepth_s backbone.

    Takes the coarse disparity from the frozen decoder plus the RGB image and
    predicts a residual correction, so the output starts as the coarse prediction
    and gradually learns to fix domain-shift errors.

    Input:  coarse disparity (1 ch) concatenated with RGB (3 ch) → 4 channels
    Output: refined disparity in [1e-3, 1.0]
    """

    def __init__(self, mid_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 2, 1, 3, padding=1),
        )
        # Zero-init the last conv so the head starts as a pure identity:
        # refined = coarse + 0  →  stable gradients from the first step.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, coarse_disp: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coarse_disp, rgb], dim=1)
        delta = self.net(x)
        return torch.clamp(coarse_disp + delta, min=1e-3, max=1.0)
