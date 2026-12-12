import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from models import build_dataset, build_model, build_model_for_checkpoint
from training_engine import TrainingController, run_training

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "boneage-training-dataset.csv"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "boneage-training-dataset"
DEFAULT_TEST_CSV_PATH = PROJECT_ROOT / "boneage-test-dataset.csv"
DEFAULT_TEST_DATASET_ROOT = PROJECT_ROOT / "boneage-test-dataset"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "runs"


def resolve_path(path_value: str, *, default: Path) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path if path.exists() or path.parent.exists() else default.resolve()


def parse_model_name(value: str) -> str:
    value = value.strip().lower()
    valid = {"gender", "female", "male", "female_boneage", "male_boneage"}
    if value not in valid:
        raise ValueError("Model must be one of: gender, female_boneage, male_boneage")
    return {"female": "female_boneage", "male": "male_boneage"}.get(value, value)


def get_criterion(model_name: str):
    if model_name == "gender":
        return nn.CrossEntropyLoss()
    return nn.L1Loss()


def build_run_id(model_name: str) -> str:
    return f"{model_name}-{time.strftime('%Y%m%d-%H%M%S')}"


def print_status(run_dir: str):
    state_path = Path(run_dir) / "state.json"
    if not state_path.exists():
        print(f"No state file found: {state_path}")
        return
    with open(state_path, "r", encoding="utf-8") as handle:
        print(handle.read())


def main():
    parser = argparse.ArgumentParser(description="Bone age training CLI")
    parser.add_argument("--model", type=parse_model_name, required=True, choices=["gender", "female_boneage", "male_boneage"])
    parser.add_argument("--csv-path", default=str(DEFAULT_CSV_PATH))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--control", choices=["pause", "cancel"], default=None)
    parser.add_argument("--evaluate", "--test", dest="evaluate", action="store_true", help="Evaluate a saved model on the test dataset.")
    parser.add_argument("--model-path", default=None, help="Explicit model file to evaluate. Defaults to <checkpoint-dir>/<run-id>/<model>_final.pt.")
    args = parser.parse_args()

    if args.status:
        run_id = args.run_id or "latest"
        print_status(str(Path(args.checkpoint_dir).expanduser() / run_id))
        return

    if args.evaluate:
        checkpoint_dir = Path(args.checkpoint_dir).expanduser()
        if not checkpoint_dir.is_absolute():
            checkpoint_dir = (PROJECT_ROOT / checkpoint_dir).resolve()

        if args.model_path:
            model_path = Path(args.model_path).expanduser()
            if not model_path.is_absolute():
                model_path = (PROJECT_ROOT / model_path).resolve()
        else:
            if not args.run_id:
                candidates = sorted(checkpoint_dir.glob("*"), key=lambda p: p.stat().st_mtime if p.is_dir() else 0)
                if not candidates:
                    raise ValueError("No checkpoints found. Provide --run-id or --model-path.")
                selected = candidates[-1]
                run_id = selected.name
            else:
                run_id = args.run_id
            model_path = checkpoint_dir / run_id / f"{args.model}_final.pt"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if args.model == "gender":
            csv_path = resolve_path(args.csv_path, default=DEFAULT_TEST_CSV_PATH)
            dataset_root = resolve_path(args.dataset_root, default=DEFAULT_TEST_DATASET_ROOT)
            if args.csv_path == str(DEFAULT_CSV_PATH):
                csv_path = DEFAULT_TEST_CSV_PATH.resolve()
            if args.dataset_root == str(DEFAULT_DATASET_ROOT):
                dataset_root = DEFAULT_TEST_DATASET_ROOT.resolve()
        else:
            csv_path = resolve_path(args.csv_path, default=DEFAULT_CSV_PATH)
            dataset_root = resolve_path(args.dataset_root, default=DEFAULT_DATASET_ROOT)
            if args.csv_path == str(DEFAULT_CSV_PATH):
                csv_path = DEFAULT_CSV_PATH.resolve()
            if args.dataset_root == str(DEFAULT_DATASET_ROOT):
                dataset_root = DEFAULT_DATASET_ROOT.resolve()

        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model = build_model_for_checkpoint(args.model, state_dict).to(device)
        compat_state = {}
        for key, value in state_dict.items():
            new_key = key.replace("classifier.", "head.")
            new_key = new_key.replace("backbone.net.", "backbone.features.")
            compat_state[new_key] = value

        missing, unexpected = model.load_state_dict(compat_state, strict=False)
        if missing or unexpected:
            print(f"Warning: matched state with compatibility remapping; missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.eval()

        criterion = get_criterion(args.model)
        dataset = build_dataset(str(csv_path), str(dataset_root), args.model)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        total_loss = 0.0
        total = 0
        correct = 0
        squared_error_sum = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_loss += float(loss.item()) * targets.size(0)
                total += targets.size(0)

                if args.model == "gender":
                    preds = outputs.argmax(dim=1)
                    correct += (preds == targets).sum().item()
                    all_preds.extend(preds.cpu().tolist())
                    all_labels.extend(targets.cpu().tolist())
                else:
                    diff = outputs - targets
                    squared_error_sum += float((diff ** 2).sum().item())
                    all_preds.extend(outputs.cpu().tolist())
                    all_labels.extend(targets.cpu().tolist())

        avg_loss = total_loss / max(1, total)
        accuracy = correct / max(1, total) if args.model == "gender" else None
        rmse = (squared_error_sum / max(1, total)) ** 0.5 if args.model != "gender" else None

        print(f"Evaluation: model={args.model}, file={model_path}")
        print(f"Test rows: {total}")
        print(f"MAE: {avg_loss:.4f}")
        if rmse is not None:
            print(f"RMSE: {rmse:.4f}")
        if accuracy is not None:
            print(f"Accuracy: {accuracy:.4f}")
        return

    if args.control is not None:
        if not args.run_id:
            raise ValueError("--run-id is required when using --control.")
        checkpoint_dir = Path(args.checkpoint_dir).expanduser()
        if not checkpoint_dir.is_absolute():
            checkpoint_dir = (PROJECT_ROOT / checkpoint_dir).resolve()
        run_dir = checkpoint_dir / args.run_id
        controller = TrainingController(str(run_dir))
        controller.set_action(args.control)
        print(f"Control signal sent: {args.control} -> {run_dir}")
        return

    if args.epochs is not None and args.seconds is not None:
        raise ValueError("Use either --epochs OR --seconds, not both.")
    if args.epochs is None and args.seconds is None:
        raise ValueError("You must provide either --epochs or --seconds.")

    if not args.run_id:
        args.run_id = build_run_id(args.model)

    csv_path = resolve_path(args.csv_path, default=DEFAULT_CSV_PATH)
    dataset_root = resolve_path(args.dataset_root, default=DEFAULT_DATASET_ROOT)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser()
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = (PROJECT_ROOT / checkpoint_dir).resolve()
    run_dir = checkpoint_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model).to(device)
    criterion = get_criterion(args.model)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    dataset = build_dataset(str(csv_path), str(dataset_root), args.model, augment=True)
    if len(dataset) == 0:
        raise ValueError(f"No samples found for model '{args.model}' in '{dataset_root}'")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    controller = TrainingController(str(run_dir))

    print(f"Starting: model={args.model}, run_id={args.run_id}, device={device}, epochs={args.epochs}, seconds={args.seconds}")
    state = run_training(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=args.epochs,
        seconds=args.seconds,
        controller=controller,
        checkpoint_every=args.checkpoint_every,
        resume_from_checkpoint=args.resume,
    )

    final_model_path = run_dir / f"{args.model}_final.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_name": args.model,
        "status": state.status,
    }, final_model_path)
    print(f"\nSaved model: {final_model_path}")


if __name__ == "__main__":
    main()
