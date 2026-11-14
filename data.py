"""Load images and labels, and data preprocessing

mode = how an image is loaded:
  "resize"  whole image shrunk to 512x512      ; optic disc, fovea, cotton-wool spots
  "crop"    random 512x512 piece of the 1024   ; haemorrhages (training)
  "full"    whole image at 1024x1024           ; haemorrhages (testing)

Each sample is a dict:
  image    3 x H x W tensor
  masks    4 x H x W tensor
  od, fovea  (x, y, radius), or (-1, -1, 0) if missing (can be cut off in "crop" mode)
  has_cws  1.0 if the whole image has any cotton-wool spot
  name     file name without extension
"""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config

S = config.IMG_SIZE

def make_masks(label):
    return {name: (label == code).astype(np.uint8) for name, code in config.CODES.items()}

def center_radius(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return -1.0, -1.0, 0.0 
    return xs.mean(), ys.mean(), np.sqrt(len(xs) / np.pi)

def mask_channels(*names):
    return [config.MASK_NAMES.index(n) for n in names]

def load_image(path, mode="resize"):
    """Read the image, boost contrast on the green channel, shrink it in "resize" mode."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if config.USE_CLAHE:
        img[..., 1] = cv2.createCLAHE(2.0, (8, 8)).apply(img[..., 1])
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA) if mode == "resize" else img

def to_tensor(img):
    x = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x - mean) / std

def augment(image, masks):
    """Random rotation, zoom and brightness. Image and masks change together"""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-30, 30), random.uniform(0.9, 1.1))
    image = cv2.warpAffine(image, m, (w, h))
    masks = {k: cv2.warpAffine(v, m, (w, h), flags=cv2.INTER_NEAREST) for k, v in masks.items()}
    image = cv2.convertScaleAbs(image, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))
    return image, masks

class RetinaDataset(Dataset):
    def __init__(self, split="train", mode="resize", augment=False, indices=None):
        self.split_dir = config.DATA_DIR / config.SPLITS[split]
        self.paths = sorted(p for p in (self.split_dir / "Images").iterdir()
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self.paths:
            raise FileNotFoundError(f"no images found in {self.split_dir / 'Images'}")
        if indices is not None:
            self.paths = [self.paths[i] for i in indices]
        self.mode = mode
        self.augment = augment and split == "train"   # never augment the test set

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        label_path = self.split_dir / "Labels" / (path.stem + "_vessel.png")   
        if not label_path.exists():
            label_path = label_path.with_name(path.stem + ".png")             
        label = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f"cannot read label: {label_path}")
        masks = make_masks(label)
        has_cws = float(masks["CWS"].any())          
        image = load_image(path, self.mode)

        if self.mode == "resize":
            masks = {k: cv2.resize(v, (S, S), interpolation=cv2.INTER_NEAREST) for k, v in masks.items()}
        if self.augment:
            image, masks = augment(image, masks)
        if self.mode == "crop":
            y, x = random.randint(0, image.shape[0] - S), random.randint(0, image.shape[1] - S)
            image = image[y:y + S, x:x + S]
            masks = {k: v[y:y + S, x:x + S] for k, v in masks.items()}

        return {
            "image": to_tensor(image),
            "masks": torch.from_numpy(np.stack([masks[k] for k in config.MASK_NAMES])).float(),
            "od": torch.tensor(center_radius(masks["OD"])).float(),
            "fovea": torch.tensor(center_radius(masks["FOVEA"])).float(),
            "has_cws": torch.tensor(has_cws),
            "name": path.stem,
        }

if __name__ == "__main__":
    for split in ("train", "test"):
        data = RetinaDataset(split)
        samples = [data[i] for i in range(len(data))]
        n_cws = int(sum(s["has_cws"].item() for s in samples))
        no_fovea = [s["name"] for s in samples if s["fovea"][0] < 0]
        print(f"{split}: {len(data)} images | with cotton-wool spots: {n_cws} | no fovea label: {no_fovea}")
    for mode in ("resize", "crop", "full"):
        s = RetinaDataset("train", mode=mode, augment=True)[0]
        print(f"mode={mode:6s} image {tuple(s['image'].shape)}  masks {tuple(s['masks'].shape)}")