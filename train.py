"""
CerebroVision - Training script (CPU-friendly, resumable)

Rebuilt from torch_brain_tumor_classifier.ipynb to run as a standalone script
on a CPU-only machine, with checkpointing after every epoch so training
progress is never lost — if the process is killed, the machine sleeps, or you
press Ctrl+C, you can re-run this exact command and it resumes from the last
completed epoch instead of starting over.

Usage:
    python train.py
    python train.py --epochs 20 --batch-size 8
    python train.py --resume   (explicit; resuming also happens automatically
                                 if a checkpoint is found)
"""

import argparse
import hashlib
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models
import matplotlib
matplotlib.use("Agg")  # headless-safe: save plots to file instead of popping up a window
import matplotlib.pyplot as plt

# --- Paths ---------------------------------------------------------------
DATA_PICKLE = os.path.join("dataset", "patient_grouped_training_data.pickle")
MODELS_DIR = "models"
RESULTS_DIR = "results"
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "checkpoint.pth.tar")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "cerebrovision_resnet50_model.pt")
SPLIT_STRATEGY = "patient-group-v1"
CLASS_IDS = (1, 2, 3)

LABELS = ["", "Meningioma", "Glioma", "Pituitary"]


class TrainingTimeUp(Exception):
    """Raised to cleanly break out of training once --minutes has elapsed,
    so the current progress gets checkpointed the same way a Ctrl+C would."""
    pass


# --- Dataset ---------------------------------------------------------------
class BrainTumorDataset(Dataset):
    """Lightweight on-the-fly augmentation: one randomly-rotated view per
    __getitem__ call, rather than the original notebook's approach of
    materializing 8 rotated copies of every image per batch. That 8x blow-up
    is fine on a GPU but makes CPU training impractically slow; with shuffling
    and many epochs, a single random rotation per call still gives the model
    rotation diversity over the course of training.
    """

    def __init__(self, images, labels, augment=True):
        self.X = images
        self.y = labels
        self.augment_enabled = augment
        self.to_tensor = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor()])
        self.augment = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(45),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        image = self.X[idx]
        # Randomly decide whether to augment this sample this time around.
        tensor = (
            self.augment(image)
            if self.augment_enabled and np.random.rand() < 0.5
            else self.to_tensor(image)
        )
        label = torch.zeros(4, dtype=torch.float32)
        label[int(self.y[idx])] = 1.0
        return label, tensor


# --- Model -------------------------------------------------------------
def build_model():
    model = models.resnet50(weights="IMAGENET1K_V2")

    for param in model.parameters():
        param.requires_grad = True

    n_inputs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(n_inputs, 2048),
        nn.SELU(),
        nn.Dropout(p=0.4),
        nn.Linear(2048, 2048),
        nn.SELU(),
        nn.Dropout(p=0.4),
        nn.Linear(2048, 4),
        nn.LogSigmoid(),
    )
    return model


# --- Checkpointing -------------------------------------------------------
def save_checkpoint(state, path):
    """Write atomically: save to a temp file first, then rename over the
    real checkpoint. This means a crash or power loss *during* the save
    can't corrupt the checkpoint you already had."""
    tmp_path = path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def dataset_fingerprint(patient_ids, labels):
    digest = hashlib.sha256()
    for patient_id, label in zip(patient_ids, labels):
        digest.update(f"{patient_id}\0{int(label)}\n".encode("utf-8"))
    return digest.hexdigest()


def load_checkpoint(path, model, optimizer, device, expected_fingerprint):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("split_strategy") != SPLIT_STRATEGY:
        raise RuntimeError(
            "The existing checkpoint predates patient-level data splitting. "
            "Move it aside before starting a fresh patient-grouped training run."
        )
    if checkpoint.get("dataset_fingerprint") != expected_fingerprint:
        raise RuntimeError(
            "The existing checkpoint was created from a different dataset. "
            "Move it aside before starting or resuming training."
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def split_patient_indices(patient_ids, labels, seed=42):
    patient_ids = np.asarray(patient_ids)
    labels = np.asarray(labels)
    if len(patient_ids) != len(labels) or not len(labels):
        raise ValueError("Patient IDs and labels must have the same non-zero length.")
    if set(np.unique(labels)) != set(CLASS_IDS):
        raise ValueError("Training data must contain exactly the three tumor labels 1, 2, and 3.")
    if len(np.unique(patient_ids)) < 3:
        raise ValueError("At least three unique patients are required for grouped data splits.")

    outer_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_val_indices, test_indices = next(
        outer_split.split(np.zeros(len(labels)), labels, groups=patient_ids)
    )

    train_val_groups = patient_ids[train_val_indices]
    inner_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=seed + 1,
    )
    train_relative, val_relative = next(
        inner_split.split(
            np.zeros(len(train_val_indices)),
            labels[train_val_indices],
            groups=train_val_groups,
        )
    )
    train_indices = train_val_indices[train_relative]
    val_indices = train_val_indices[val_relative]

    expected_groups = set(np.unique(patient_ids))
    split_groups = [
        set(np.unique(patient_ids[indices]))
        for indices in (train_indices, val_indices, test_indices)
    ]
    if any(split_groups[i] & split_groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Patient leakage detected between dataset splits.")
    if set().union(*split_groups) != expected_groups:
        raise RuntimeError("Patient-group split omitted one or more patients.")

    for split_name, indices in (
        ("training", train_indices),
        ("validation", val_indices),
        ("test", test_indices),
    ):
        if set(np.unique(labels[indices])) != set(CLASS_IDS):
            raise ValueError(
                f"The {split_name} split does not contain every tumor class. "
                "The dataset needs more patients or a different split seed."
            )

    return train_indices, val_indices, test_indices


# --- Plotting -------------------------------------------------------------
def save_history_plots(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    plt.plot(history["train_loss"], label="Training loss")
    plt.plot(history["val_loss"], label="Validation loss")
    plt.title("Loss Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "loss_metrics.png"))
    plt.close()

    plt.figure()
    plt.plot(history["train_acc"], label="Training accuracy")
    plt.plot(history["val_acc"], label="Validation accuracy")
    plt.title("Accuracy Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "accuracy_metrics.png"))
    plt.close()


# --- Main training loop -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the CerebroVision brain tumor classifier on CPU")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8,
                         help="Kept small by default since this runs on CPU.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=0,
                         help="DataLoader worker processes. 0 is safest/simplest on CPU-only machines.")
    parser.add_argument("--resume", action="store_true",
                         help="Resume is automatic if a checkpoint exists; this flag just makes it explicit.")
    parser.add_argument("--minutes", type=float, default=None,
                         help="Stop after about this many minutes (checkpointing cleanly) instead of "
                              "waiting for full epochs — handy for fitting training into short sessions. "
                              "Just re-run the same command afterward to keep going.")
    parser.add_argument("--threads", type=int, default=None,
                         help="CPU threads to use. Defaults to all cores available on this machine.")
    parser.add_argument("--progress-every", type=int, default=20,
                         help="Print a progress line every N training batches (0 to disable).")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("cpu")
    num_threads = args.threads or os.cpu_count() or 1
    torch.set_num_threads(num_threads)
    print(f"Training on: {device} using {num_threads} CPU thread(s) "
          f"(this will be considerably slower than a GPU — "
          f"expect roughly a few minutes per epoch depending on dataset size and image resolution)")
    if args.minutes:
        print(f"Time budget: will stop after about {args.minutes:.0f} minute(s) and checkpoint "
              f"automatically — just re-run the same command to continue from there.")

    # --- Load data -------------------------------------------------------------
    if not os.path.exists(DATA_PICKLE):
        raise FileNotFoundError(
            f"{DATA_PICKLE} not found. Run prepare_dataset.py first to build it from your .mat files."
        )

    with open(DATA_PICKLE, "rb") as f:
        training_data = pickle.load(f)

    if any(len(item) != 3 for item in training_data):
        raise ValueError(
            "The prepared dataset does not include patient IDs. "
            "Run prepare_dataset.py again to create patient-grouped training data."
        )

    images = [item[0] for item in training_data]
    labels = [item[1] for item in training_data]
    patient_ids = [item[2] for item in training_data]
    data_fingerprint = dataset_fingerprint(patient_ids, labels)
    print(f"Loaded {len(images)} samples.")

    train_indices, val_indices, test_indices = split_patient_indices(patient_ids, labels)
    train_set = Subset(BrainTumorDataset(images, labels, augment=True), train_indices)
    val_set = Subset(BrainTumorDataset(images, labels, augment=False), val_indices)
    test_set = Subset(BrainTumorDataset(images, labels, augment=False), test_indices)
    print(
        f"Patient-grouped samples — Train: {len(train_indices)} "
        f"({len(set(np.asarray(patient_ids)[train_indices]))} patients) | "
        f"Validation: {len(val_indices)} "
        f"({len(set(np.asarray(patient_ids)[val_indices]))} patients) | "
        f"Test: {len(test_indices)} "
        f"({len(set(np.asarray(patient_ids)[test_indices]))} patients)"
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers)

    # --- Build model/optimizer -------------------------------------------------------------
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), momentum=0.9, lr=args.lr)

    start_epoch = 0
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # --- Resume if a checkpoint already exists -------------------------------------------------------------
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Found existing checkpoint at {CHECKPOINT_PATH} — resuming training from there.")
        checkpoint = load_checkpoint(
            CHECKPOINT_PATH, model, optimizer, device, data_fingerprint
        )
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]
        print(f"Resuming at epoch {start_epoch + 1} (best validation loss so far: {best_val_loss:.4f})")
    elif args.resume:
        print("No checkpoint found to resume from — starting fresh.")

    def run_epoch(loader, train_mode, deadline=None, epoch_label=None):
        model.train() if train_mode else model.eval()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        num_batches = len(loader)

        context = torch.enable_grad() if train_mode else torch.no_grad()
        with context:
            for batch_idx, (y, X) in enumerate(loader, start=1):
                X = X.to(device)
                y_idx = torch.argmax(y, dim=1).to(device)

                if train_mode:
                    optimizer.zero_grad()

                y_pred = model(X)
                loss = criterion(y_pred.float(), y_idx.long())

                if train_mode:
                    loss.backward()
                    optimizer.step()

                predicted = torch.argmax(y_pred[:, 1:4], dim=1) + 1
                total_correct += (predicted == y_idx).sum().item()
                total_samples += y_idx.size(0)
                total_loss += loss.item() * y_idx.size(0)

                if train_mode and args.progress_every and batch_idx % args.progress_every == 0:
                    running_loss = total_loss / total_samples
                    running_acc = total_correct / total_samples
                    prefix = f"  {epoch_label} - " if epoch_label else "  "
                    print(f"{prefix}batch {batch_idx}/{num_batches} - "
                          f"loss so far: {running_loss:.4f} - acc so far: {running_acc:.4f}")

                if train_mode and deadline is not None and time.time() >= deadline:
                    raise TrainingTimeUp()

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)
        return avg_loss, accuracy

    def report_test_metrics(loader):
        true_labels = []
        predicted_labels = []
        model.eval()
        with torch.inference_mode():
            for y, X in loader:
                scores = model(X.to(device))
                predictions = torch.argmax(scores[:, 1:4], dim=1) + 1
                true_labels.extend(torch.argmax(y, dim=1).tolist())
                predicted_labels.extend(predictions.cpu().tolist())

        print(
            classification_report(
                true_labels,
                predicted_labels,
                labels=CLASS_IDS,
                target_names=LABELS[1:],
                zero_division=0,
            )
        )
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(true_labels, predicted_labels, labels=CLASS_IDS))

    # --- Train, with a checkpoint saved every single epoch -------------------------------------------------------------
    last_completed_epoch = start_epoch - 1
    deadline = (time.time() + args.minutes * 60) if args.minutes else None

    try:
        for epoch in range(start_epoch, args.epochs):
            epoch_start = time.time()
            epoch_label = f"Epoch {epoch + 1}/{args.epochs}"

            train_loss, train_acc = run_epoch(train_loader, train_mode=True,
                                               deadline=deadline, epoch_label=epoch_label)
            val_loss, val_acc = run_epoch(val_loader, train_mode=False)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch + 1}/{args.epochs} - "
                  f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} - "
                  f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} - "
                  f"({epoch_time:.1f}s)")

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                torch.save(model.state_dict(), FINAL_MODEL_PATH)
                print(f"  New best model saved to {FINAL_MODEL_PATH}")

            # Checkpoint EVERY epoch (not just on improvement) so a crash or
            # interruption never loses more than the current epoch's progress.
            save_checkpoint({
                "epoch": epoch,
                "split_strategy": SPLIT_STRATEGY,
                "dataset_fingerprint": data_fingerprint,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "history": history,
            }, CHECKPOINT_PATH)
            last_completed_epoch = epoch

    except (KeyboardInterrupt, TrainingTimeUp) as exc:
        reason = "Time budget reached" if isinstance(exc, TrainingTimeUp) else "Training interrupted by user"
        print(f"\n{reason} — saving checkpoint before exiting...")
        save_checkpoint({
            "epoch": last_completed_epoch,
            "split_strategy": SPLIT_STRATEGY,
            "dataset_fingerprint": data_fingerprint,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
        }, CHECKPOINT_PATH)
        print(f"Checkpoint saved to {CHECKPOINT_PATH}. Re-run `python train.py` any time to resume.")
        return

    # Evaluate the saved best-validation model, not the last in-memory epoch.
    if os.path.exists(FINAL_MODEL_PATH):
        model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location=device, weights_only=True))
        print(f"\nLoaded the best saved model ({FINAL_MODEL_PATH}) for final evaluation "
              f"(this is the one inference.py will use).")
    test_loss, test_acc = run_epoch(test_loader, train_mode=False)
    print(f"Final test accuracy: {test_acc * 100:.2f}% | Test loss: {test_loss:.4f}")
    report_test_metrics(test_loader)

    save_history_plots(history, RESULTS_DIR)
    print(f"Training curves saved to {RESULTS_DIR}/loss_metrics.png and {RESULTS_DIR}/accuracy_metrics.png")
    print(f"\nFinal trained model: {FINAL_MODEL_PATH}")
    print("This is the file inference.py loads for predictions — it is never overwritten "
          "with a worse model, only replaced when validation loss improves.")


if __name__ == "__main__":
    main()
