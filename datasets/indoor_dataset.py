import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class IndoorDataset(Dataset):
    """Supervised dataset for indoor finetuning.

    Loads an iPhone RGB image and its corresponding metric depth ground truth
    (dense float32 .npy, values in metres).

    Args:
        img_dir:    folder containing IMG_XXXX.jpg originals
        depth_dir:  folder containing depth_IMG_XXXX_metric.npy files
        image_ids:  list of integers, e.g. [1634, 1635, ...]
        height:     training height (must be multiple of 32)
        width:      training width  (must be multiple of 32)
        is_train:   enables flip + colour-jitter augmentation
    """

    def __init__(
        self,
        img_dir: str,
        depth_dir: str,
        image_ids: list,
        height: int,
        width: int,
        is_train: bool = False,
    ):
        self.img_dir = img_dir
        self.depth_dir = depth_dir
        self.image_ids = image_ids
        self.height = height
        self.width = width
        self.is_train = is_train

        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(
            (height, width), interpolation=transforms.InterpolationMode.LANCZOS
        )
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
        )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        img_id = self.image_ids[idx]

        # --- RGB image ---
        img_path = os.path.join(self.img_dir, f"IMG_{img_id}.jpg")
        image = Image.open(img_path).convert("RGB")

        # --- GT depth (metric metres) ---
        depth_path = os.path.join(self.depth_dir, f"depth_IMG_{img_id}_metric.npy")
        depth_gt = np.load(depth_path)  # (H_orig, W_orig) float32

        # --- Augmentation (training only) ---
        if self.is_train and torch.rand(1).item() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            depth_gt = np.fliplr(depth_gt).copy()

        if self.is_train:
            image = self.color_jitter(image)

        # --- Resize to training resolution ---
        image = self.resize(image)
        image = self.to_tensor(image)  # (3, H, W) float [0, 1]

        depth_gt = cv2.resize(
            depth_gt,
            (self.width, self.height),
            interpolation=cv2.INTER_LINEAR,
        )
        depth_gt = torch.from_numpy(depth_gt).unsqueeze(0)  # (1, H, W) float32

        return image, depth_gt
