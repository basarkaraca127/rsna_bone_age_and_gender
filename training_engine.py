import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


@dataclass
class RunState:
    run_id: str
    model_name: str
    started_at: str
    last_epoch: int = 0
    best_loss: float = float("inf")
    status: str = "created"
    elapsed_seconds: float = 0.0
    target_epochs: Optional[int] = None
    target_seconds: Optional[float] = None
    progress_percent: float = 0.0
    last_checkpoint: str = ""


class TrainingController:
    def __init__(self, run_dir: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.control_file = self.run_dir / "control.json"
        self.state_file = self.run_dir / "state.json"
        self.log_file = self.run_dir / "training_log.jsonl"

    def set_action(self, action: str):
        payload = {"action": action.lower(), "updated_at": time.time()}
        with open(self.control_file, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def clear_action(self):
        if self.control_file.exists():
            self.control_file.unlink()

    def action(self) -> str:
        if not self.control_file.exists():
            return "idle"
        try:
            with open(self.control_file, "r", encoding="utf-8") as handle:
                return str(json.load(handle).get("action", "idle")).lower()
        except Exception:
            return "idle"

    def save_state(self, state: RunState):
        with open(self.state_file, "w", encoding="utf-8") as handle:
            json.dump(asdict(state), handle, indent=2)

    def load_state(self) -> Optional[RunState]:
        if not self.state_file.exists():
            return None
        with open(self.state_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return RunState(**data)

    def log_event(self, message: str, **extra):
        payload = {"time": time.time(), "message": message, **extra}
        with open(self.log_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")

    def save_checkpoint(self, model: nn.Module, optimizer: Optimizer, epoch: int, loss: float):
        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "saved_at": time.time(),
        }
        path = self.run_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, path)
        self.log_event("checkpoint_saved", epoch=epoch, loss=loss, path=str(path))
        return path

    def load_checkpoint(self, model: nn.Module, optimizer: Optimizer, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt.get("epoch", 0), ckpt.get("loss", float("inf"))

    @staticmethod
    def format_progress(percent: float, epoch: Optional[int], total_epochs: Optional[int], elapsed: float, target_seconds: Optional[float], loss: float) -> str:
        total = 30
        fill = int(percent / 100.0 * total)
        bar = "#" * fill + "-" * (total - fill)

        if target_seconds is not None:
            label = f"{elapsed:5.1f}s / {target_seconds:5.1f}s"
        else:
            label = f"epoch {epoch}/{total_epochs}"

        return f"[{bar}] {percent:5.1f}% | {label} | loss={loss:.4f}"

    def should_pause_or_cancel(self, epoch: int) -> bool:
        action = self.action()
        if action == "pause":
            self.log_event("pause_requested", epoch=epoch)
            self.clear_action()
            return True
        if action == "cancel":
            self.log_event("cancel_requested", epoch=epoch)
            self.clear_action()
            raise RuntimeError("Training cancelled by user.")
        return False


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    criterion,
    device: torch.device,
    epochs: Optional[int],
    seconds: Optional[int],
    controller: TrainingController,
    checkpoint_every: int = 1,
    resume_from_checkpoint: bool = False,
):
    start_time = time.monotonic()

    state = controller.load_state()
    if state is None:
        state = RunState(
            run_id=controller.run_dir.name,
            model_name=model.__class__.__name__,
            started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            target_epochs=epochs,
            target_seconds=float(seconds) if seconds is not None else None,
        )
    else:
        if epochs is not None:
            state.target_epochs = epochs
        if seconds is not None:
            state.target_seconds = float(seconds)

    if resume_from_checkpoint:
        checkpoints = sorted(controller.run_dir.glob("checkpoint_epoch_*.pt"))
        if checkpoints:
            last_ckpt = checkpoints[-1]
            resume_epoch, resume_loss = controller.load_checkpoint(model, optimizer, str(last_ckpt))
            state.last_epoch = resume_epoch
            state.best_loss = resume_loss
            controller.log_event("resume", epoch=resume_epoch, checkpoint=str(last_ckpt))

    model.to(device)
    model.train()

    total_epochs = epochs if epochs is not None else 1_000_000
    target_seconds = float(seconds) if seconds is not None else None

    for epoch in range(state.last_epoch + 1, total_epochs + 1):
        epoch_loss = 0.0
        steps = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * inputs.size(0)
            steps += inputs.size(0)

        avg_loss = epoch_loss / max(1, steps)
        state.best_loss = min(state.best_loss, avg_loss)

        elapsed = time.monotonic() - start_time
        state.last_epoch = epoch
        state.elapsed_seconds = elapsed
        state.status = "training"
        state.progress_percent = 100.0 if target_seconds is None else min(100.0, (elapsed / target_seconds) * 100.0)
        controller.save_state(state)

        if epoch % checkpoint_every == 0:
            controller.save_checkpoint(model, optimizer, epoch, avg_loss)

        if target_seconds is not None:
            percent = min(100.0, (elapsed / target_seconds) * 100.0)
        else:
            percent = (epoch / total_epochs) * 100.0 if epochs is not None else 100.0

        total = 30
        filled = int(percent / 100.0 * total)
        bar = "#" * filled + "-" * (total - filled)
        if target_seconds is not None:
            label = f"{elapsed:5.1f}s / {target_seconds:5.1f}s"
        else:
            label = f"epoch {epoch}/{total_epochs if epochs is not None else epoch}"
        sys.stdout.write(f"\r[{bar}] {percent:5.1f}% | {label} | loss={avg_loss:.4f}")
        sys.stdout.flush()

        if controller.should_pause_or_cancel(epoch):
            state.status = "paused"
            controller.save_state(state)
            print("\nPaused.")
            return state

        if target_seconds is not None and elapsed >= target_seconds:
            state.status = "completed"
            state.progress_percent = 100.0
            controller.save_state(state)
            print("\nCompleted by time limit.")
            return state

        if epochs is not None and epoch >= epochs:
            state.status = "completed"
            state.progress_percent = 100.0
            controller.save_state(state)
            print("\nCompleted.")
            return state

    state.status = "completed"
    state.progress_percent = 100.0
    controller.save_state(state)
    print("\nCompleted.")
    return state
