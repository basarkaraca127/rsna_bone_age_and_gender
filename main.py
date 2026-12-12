#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Optional
import sys

import numpy as np
import torch
from PIL import Image

from models import build_model_for_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_GENDER_CHECKPOINT_DIRS = [
    PROJECT_ROOT / "runs-new-improved",
    PROJECT_ROOT / "runs",
    PROJECT_ROOT / "runs-reset",
    PROJECT_ROOT / "runs-clean",
    PROJECT_ROOT / "runs-fix",
    PROJECT_ROOT / "runs-progress",
    PROJECT_ROOT / "runs-long",
    PROJECT_ROOT / "runs-time",
    PROJECT_ROOT / "runs-smoke",
]
DEFAULT_BONEAGE_CHECKPOINT_DIRS = [
    PROJECT_ROOT / "runs-new-improved",
    PROJECT_ROOT / "runs-female",
    PROJECT_ROOT / "runs-female-short",
    PROJECT_ROOT / "runs-male",
    PROJECT_ROOT / "runs-male-short",
    PROJECT_ROOT / "runs",
]


def find_latest_model(model_name: str, candidate_dirs: list[Path]) -> Path:
    matches = []
    for directory in candidate_dirs:
        if not directory.exists():
            continue
        matches.extend(directory.rglob(f"{model_name}_final.pt"))
    if not matches:
        raise FileNotFoundError(
            f"No saved model found for '{model_name}'. Expected a file named '{model_name}_final.pt' in the project run folders."
        )
    return max(matches, key=lambda path: path.stat().st_mtime)


def resolve_model_path(model_name: str, explicit_dir: Optional[str] = None) -> Path:
    if explicit_dir:
        directory = Path(explicit_dir).expanduser()
        if not directory.is_absolute():
            directory = (PROJECT_ROOT / directory).resolve()
        model_path = directory / f"{model_name}_final.pt"
        if model_path.exists():
            return model_path

    candidates = []
    if explicit_dir:
        candidates.extend([Path(explicit_dir).expanduser()])
    for directory in DEFAULT_GENDER_CHECKPOINT_DIRS if model_name == "gender" else DEFAULT_BONEAGE_CHECKPOINT_DIRS:
        candidates.append(directory)

    matches = []
    for directory in candidates:
        if not directory.exists():
            continue
        matches.extend(directory.rglob(f"{model_name}_final.pt"))
    if not matches:
        raise FileNotFoundError(f"Saved model not found for '{model_name}'.")
    return max(matches, key=lambda path: path.stat().st_mtime)


def preprocess_image(image_path: Path, target_size: int = 224) -> torch.Tensor:
    image = Image.open(image_path).convert("L")
    array = np.asarray(image, dtype=np.float32)

    if array.max() <= 1.0:
        array = array * 255.0

    h, w = array.shape
    if h == 0 or w == 0:
        raise ValueError(f"Image is empty: {image_path}")

    pad = abs(h - w)
    if h > w:
        pad_left = pad // 2
        pad_right = pad - pad_left
        padded = np.pad(array, ((0, 0), (pad_left, pad_right)), mode="constant", constant_values=0.0)
    else:
        pad_top = pad // 2
        pad_bottom = pad - pad_top
        padded = np.pad(array, ((pad_top, pad_bottom), (0, 0)), mode="constant", constant_values=0.0)

    resized = Image.fromarray(padded.astype(np.uint8)).resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return tensor


def load_model(model_name: str, model_path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint format for {model_name}: {type(checkpoint)}")

    compat_state = {}
    for key, value in state_dict.items():
        new_key = key.replace("classifier.", "head.")
        new_key = new_key.replace("backbone.net.", "backbone.features.")
        compat_state[new_key] = value

    model = build_model_for_checkpoint(model_name, compat_state).to(device)
    model.load_state_dict(compat_state, strict=False)
    model.eval()
    return model


def predict_gender(image_tensor: torch.Tensor, model_path: Path, device: torch.device) -> tuple[str, float, float]:
    model = load_model("gender", model_path, device)
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]
        pred_index = int(torch.argmax(probs).item())
        pred_probability = float(probs[pred_index].item())
        sex = "male" if pred_index == 1 else "female"
    return sex, pred_probability, float(logits[0, pred_index].item())


def predict_bone_age(image_tensor: torch.Tensor, model_name: str, model_path: Path, device: torch.device) -> float:
    model = load_model(model_name, model_path, device)
    with torch.no_grad():
        output = model(image_tensor.to(device))
        value = float(output.item())
    return value


def resolve_image_path(image_value: str) -> Path:
    image_path = Path(image_value).expanduser()
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    return image_path.resolve()


def predict_single_gender(image_path: Path, model_path: Optional[Path] = None, device: Optional[torch.device] = None) -> dict:
    """Run gender prediction for one image and print the result to the terminal."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    selected_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = model_path or resolve_model_path("gender")
    tensor = preprocess_image(image_path)
    sex, probability, _ = predict_gender(tensor, checkpoint, selected_device)
    print(f"Model: gender")
    print(f"Image: {image_path}")
    print(f"Predicted sex: {sex} (confidence={probability:.4f})")
    return {"model": "gender", "image": str(image_path), "sex": sex, "confidence": probability}


def predict_single_bone_age(image_path: Path, model_name: str, model_path: Optional[Path] = None, device: Optional[torch.device] = None) -> dict:
    """Run female or male bone-age prediction for one image and print it to the terminal."""
    if model_name not in {"female_boneage", "male_boneage"}:
        raise ValueError("model_name must be 'female_boneage' or 'male_boneage'")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    selected_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = model_path or resolve_model_path(model_name)
    tensor = preprocess_image(image_path)
    months = predict_bone_age(tensor, model_name, checkpoint, selected_device)
    years = months / 12.0
    print(f"Model: {model_name}")
    print(f"Image: {image_path}")
    print(f"Predicted bone age: {months:.1f} months")
    print(f"Predicted bone age: {years:.2f} years")
    return {"model": model_name, "image": str(image_path), "bone_age_months": months, "bone_age_years": years}


def predict_single_image(model_name: str, image_path: Path, model_path: Optional[Path] = None, device: Optional[torch.device] = None) -> dict:
    """Run one-image prediction using the normalized model name."""
    aliases = {
        "gender": "gender",
        "female-boneage": "female_boneage",
        "female_boneage": "female_boneage",
        "female": "female_boneage",
        "male-boneage": "male_boneage",
        "male_boneage": "male_boneage",
        "male": "male_boneage",
    }
    normalized_name = aliases.get(model_name.strip().lower())
    if normalized_name is None:
        raise ValueError("Model must be 'gender', 'female-boneage', or 'male-boneage'")

    image_path = resolve_image_path(str(image_path))
    if normalized_name == "gender":
        return predict_single_gender(image_path, model_path, device)
    return predict_single_bone_age(image_path, normalized_name, model_path, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bone age backend: sex classification + bone age regression")
    parser.add_argument("image", type=str, help="Input X-ray PNG path")
    parser.add_argument("--sex", choices=["auto", "male", "female"], default="auto", help="Override sex prediction. Use 'auto' to let the model decide.")
    parser.add_argument("--boneage-model", choices=["auto", "female_boneage", "male_boneage"], default="auto",
                        help="Force a specific regressor. Use 'auto' to match the detected or overridden sex.")
    parser.add_argument("--gender-checkpoint-dir", type=str, default=None, help="Optional directory containing gender_final.pt")
    parser.add_argument("--boneage-checkpoint-dir", type=str, default=None, help="Optional directory containing female_boneage_final.pt or male_boneage_final.pt")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run the model on.")
    return parser.parse_args()


def run_single_model_command() -> bool:
    if len(sys.argv) < 3 or sys.argv[1] not in {"gender", "female-boneage", "female_boneage", "female", "male-boneage", "male_boneage", "male"}:
        return False

    model_alias = sys.argv[1]
    parser = argparse.ArgumentParser(description="Single-image prediction")
    parser.add_argument("image", type=str, help="Image located in the project directory or at an absolute path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    args = parser.parse_args(sys.argv[2:])

    image_path = resolve_image_path(args.image)
    device = torch.device(args.device)

    aliases = {"female": "female-boneage", "male": "male-boneage", "female_boneage": "female-boneage", "male_boneage": "male-boneage"}
    normalized_alias = aliases.get(model_alias, model_alias)
    checkpoint = resolve_model_path(
        "gender" if normalized_alias == "gender" else
        "female_boneage" if normalized_alias == "female-boneage" else
        "male_boneage",
        args.checkpoint_dir,
    )
    predict_single_image(normalized_alias, image_path, checkpoint, device)
    return True


def main() -> None:
    if run_single_model_command():
        return

    args = parse_args()
    image_path = resolve_image_path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = torch.device(args.device)

    if args.sex == "auto":
        gender_model_path = resolve_model_path("gender", args.gender_checkpoint_dir)
        tensor = preprocess_image(image_path)
        predicted_sex, prob, _ = predict_gender(tensor, gender_model_path, device)
        print(f"Predicted sex: {predicted_sex} (confidence={prob:.4f})")
        sex_value = predicted_sex
    else:
        sex_value = args.sex
        print(f"Sex override: {sex_value}")

    if args.boneage_model == "auto":
        boneage_model_name = "female_boneage" if sex_value == "female" else "male_boneage"
    else:
        boneage_model_name = args.boneage_model

    model_dir = args.boneage_checkpoint_dir
    boneage_model_path = resolve_model_path(boneage_model_name, model_dir)
    tensor = preprocess_image(image_path)
    bone_age_months = predict_bone_age(tensor, boneage_model_name, boneage_model_path, device)
    years = bone_age_months / 12.0

    print(f"Selected bone-age model: {boneage_model_name}")
    print(f"Predicted bone age: {bone_age_months:.1f} months")
    print(f"Predicted bone age: {years:.2f} years")


if __name__ == "__main__":
    main()
