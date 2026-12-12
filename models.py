import csv
import os
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from custom_activation import DualSlopedReLU


class BoneAgeNpyDataset(Dataset):
    def __init__(self, csv_path: str, dataset_root: str, selected_group: str, augment: bool = False):
        self.selected_group = selected_group
        self.augment = augment
        self.samples: List[Tuple[str, float]] = []

        with open(csv_path, newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                sample_id = str(row.get("id") or row.get("Case ID") or "").strip()
                if not sample_id:
                    continue

                male_value = str(row.get("male") or row.get("Sex") or row.get("sex") or "").strip().lower()
                if male_value in {"true", "1", "male", "m"}:
                    is_male = True
                elif male_value in {"false", "0", "female", "f"}:
                    is_male = False
                else:
                    is_male = False

                if selected_group == "gender":
                    keep = True
                    target = 1.0 if is_male else 0.0
                elif selected_group == "female_boneage":
                    keep = not is_male
                    target = float(row.get("boneage", 0.0))
                elif selected_group == "male_boneage":
                    keep = is_male
                    target = float(row.get("boneage", 0.0))
                else:
                    raise ValueError(f"Unsupported group: {selected_group}")

                if not keep:
                    continue

                folder_name = "boneage-training-dataset-male-npy" if is_male else "boneage-training-dataset-female-npy"
                if "test" in str(dataset_root).lower():
                    folder_name = "boneage-test-dataset-male-npy" if is_male else "boneage-test-dataset-female-npy"

                image_path = os.path.join(dataset_root, folder_name, f"{sample_id}.npy")
                if os.path.exists(image_path):
                    self.samples.append((image_path, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, target = self.samples[idx]
        array = np.load(image_path).astype(np.float32)

        if array.ndim == 2:
            array = np.expand_dims(array, axis=0)
        elif array.ndim == 3:
            if array.shape[0] == 3 and array.shape[2] != 3:
                array = np.transpose(array, (1, 2, 0))
            if array.shape[-1] in (3, 4):
                array = np.transpose(array, (2, 0, 1))
            elif array.shape[0] in (3, 4):
                array = array[:1]

        image = torch.from_numpy(array)
        if image.dtype != torch.float32:
            image = image.float()

        if image.ndim == 2:
            image = image.unsqueeze(0)
        if image.shape[0] != 1:
            image = image[:1]

        if image.max() > 1.0:
            image = image / 255.0

        image = F.interpolate(image.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])
            if torch.rand(1).item() < 0.25:
                shift = int(torch.randint(-8, 9, (1,)).item())
                image = torch.roll(image, shifts=shift, dims=2)
            if torch.rand(1).item() < 0.25:
                brightness = float(torch.empty(1).uniform_(0.9, 1.1).item())
                image = (image * brightness).clamp_(0.0, 1.0)

        if self.selected_group == "gender":
            label = int(target)
            return image, torch.tensor(label, dtype=torch.long)

        return image, torch.tensor(float(target), dtype=torch.float32)


class BaselineCNN(nn.Module):
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            DualSlopedReLU(1.0, 0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            DualSlopedReLU(1.0, 0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            DualSlopedReLU(1.0, 0.1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.features(x)


class GenderClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = BaselineCNN(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            DualSlopedReLU(1.0, 0.1),
            nn.Dropout(0.3),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


class BoneAgeRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = BaselineCNN(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            DualSlopedReLU(1.0, 0.1),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x).squeeze(1)


class LegacyGenderCNN(nn.Module):
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            DualSlopedReLU(1.0, 0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            DualSlopedReLU(1.0, 0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            DualSlopedReLU(1.0, 0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            DualSlopedReLU(1.0, 0.1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.features(x)


class LegacyGenderClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = LegacyGenderCNN(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            DualSlopedReLU(1.0, 0.1),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.activation(x + residual)


class ImprovedBoneBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ResidualConvBlock(1, 32),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
            ResidualConvBlock(32, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),
            ResidualConvBlock(64, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
            ResidualConvBlock(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.features(x)


class ImprovedGenderClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ImprovedBoneBackbone()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.35),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


class ImprovedBoneAgeRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ImprovedBoneBackbone()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def build_model(model_name: str) -> nn.Module:
    model_name = model_name.lower().strip()
    if model_name == "gender":
        return ImprovedGenderClassifier()
    if model_name in {"female_boneage", "male_boneage"}:
        return ImprovedBoneAgeRegressor()
    raise ValueError(f"Unsupported model: {model_name}")


def build_model_for_checkpoint(model_name: str, state_dict: dict) -> nn.Module:
    model_name = model_name.lower().strip()
    if model_name == "gender":
        if "backbone.features.0.conv1.weight" in state_dict:
            return ImprovedGenderClassifier()
        if "backbone.features.12.weight" in state_dict:
            return LegacyGenderClassifier()
        return GenderClassifier()
    if model_name in {"female_boneage", "male_boneage"}:
        if "backbone.features.0.conv1.weight" in state_dict:
            return ImprovedBoneAgeRegressor()
        return BoneAgeRegressor()
    raise ValueError(f"Unsupported model: {model_name}")


def build_dataset(csv_path: str, dataset_root: str, model_name: str, augment: bool = False):
    if model_name == "gender":
        group = "gender"
    elif model_name == "female_boneage":
        group = "female_boneage"
    elif model_name == "male_boneage":
        group = "male_boneage"
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return BoneAgeNpyDataset(csv_path=csv_path, dataset_root=dataset_root, selected_group=group, augment=augment)
