"""Shared training, checkpoint, and inference helpers for paired classification."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import DualResNetClassifier, SingleResNetClassifier, ordered_cumsum
from paired_data import ABLATION_MODES, GRADE_NAMES, PairedDataset


CHECKPOINT_FORMAT = "paired-cervical-dual-resnet-v1"
ABLATION_FORMAT = "cervical-single-resnet34-v1"
PREDICTION_COLUMNS = (
    "image_path", "predicted_grade", "predicted_label", "p_normal", "p_mild", "p_moderate", "p_severe",
)


def add_runtime_args(parser, batch_size=8):
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--workers", type=int, default=0)


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment")
    return torch.device(name)


def enable_determinism():
    # Configure cuBLAS before creating CUDA tensors. Fail if an operation cannot be deterministic.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def make_loader(samples, settings, batch_size, workers, device, *, training=False, generator=None):
    if batch_size < 1 or workers < 0:
        raise ValueError("--batch-size must be positive and --workers must be nonnegative")
    dataset = PairedDataset(samples, settings["image_size"], settings["roi_margin"], training=training,
                            input_mode=settings.get("input_mode", "dual"))
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=training,
                      pin_memory=device.type == "cuda", generator=generator)


def make_grad_scaler(device):
    enabled = device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _model_inputs(batch, device):
    if "image" in batch:
        return (batch["image"].to(device, non_blocking=True),)
    return (batch["global_image"].to(device, non_blocking=True),
            batch["local_image"].to(device, non_blocking=True))


def _class_probabilities(logits, head_kind):
    if head_kind == "ordinal":
        cumulative = logits.float().sigmoid()
        return torch.cat(
            (1.0 - cumulative[:, :1], cumulative[:, :-1] - cumulative[:, 1:], cumulative[:, -1:]),
            dim=1,
        )
    return logits.softmax(dim=1)


def _predicted_grades(scores, head_kind):
    if head_kind == "ordinal":
        return (scores >= 0).sum(dim=1)
    return scores.argmax(dim=1)


def ranked_probability_score(logits, labels, *, head_kind="softmax"):
    """Return per-image RPS, averaged over the ordered class boundaries."""
    probabilities = _class_probabilities(logits.float(), head_kind)
    targets = F.one_hot(labels, num_classes=probabilities.shape[1])
    predicted_cdf = ordered_cumsum(probabilities)[:, :-1]
    target_cdf = targets.cumsum(dim=1)[:, :-1]
    return (predicted_cdf - target_cdf).square().mean(dim=1)


def summarize(confusion, loss):
    counts = confusion.to(dtype=torch.float64, device="cpu")
    total = counts.sum()
    support, predicted = counts.sum(dim=1), counts.sum(dim=0)
    correct = counts.diag()
    f1 = 2 * correct / (support + predicted).clamp_min(1)
    grades = torch.arange(len(GRADE_NAMES), dtype=torch.float64)
    distance = (grades[:, None] - grades).abs()
    expected = support[:, None] * predicted / total
    expected_error = (expected * distance.square()).sum().item()
    observed_error = (counts * distance.square()).sum().item()
    return {
        "samples": int(total.item()), "loss": loss,
        "accuracy": (correct.sum() / total).item(), "macro_f1": f1.mean().item(),
        "f1_by_grade": f1.tolist(),
        "precision_by_grade": [hit / count if count else None for hit, count in zip(correct.tolist(), predicted.tolist())],
        "recall_by_grade": [hit / count if count else None for hit, count in zip(correct.tolist(), support.tolist())],
        "moderate_to_mild": int(counts[2, 1]),
        "mild_to_moderate": int(counts[1, 2]),
        "mae": ((counts * distance).sum() / total).item(),
        "error_rate_ge_2": (counts[distance >= 2].sum() / total).item(),
        "qwk": 1 - observed_error / expected_error if expected_error else None,
        "confusion_matrix": confusion.cpu().tolist(),
    }


def run_epoch(model, loader, device, *, optimizer=None, scaler=None, grade_weights=None,
              loss_kind="rps", label_smoothing=0.0, freeze_backbone_stats=False):
    if loss_kind not in ("rps", "ce"):
        raise ValueError(f"unsupported loss kind: {loss_kind}")
    head_kind = getattr(model, "head_kind", "softmax")
    if head_kind == "ordinal" and loss_kind != "rps":
        raise ValueError("ordinal head requires RPS loss")
    training = optimizer is not None
    mixed_precision = training and scaler.is_enabled()
    model.train(training)
    if training and freeze_backbone_stats:
        for backbone in model.backbones:
            backbone.eval()
    n_classes = len(GRADE_NAMES)
    confusion = torch.zeros(n_classes * n_classes, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    rps_sum = torch.zeros_like(loss_sum)

    with torch.set_grad_enabled(training):
        for batch in loader:
            labels = batch["grade"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed_precision):
                logits = model(*_model_inputs(batch, device))
            rps = ranked_probability_score(
                logits if loss_kind == "rps" else logits.detach(), labels, head_kind=head_kind,
            )
            if loss_kind == "rps":
                losses = rps
            else:
                # Older cross-entropy checkpoints resume with their original objective.
                losses = F.cross_entropy(logits.float(), labels, reduction="none",
                                         label_smoothing=label_smoothing if training else 0.0)
            if grade_weights is not None:
                losses = losses * grade_weights[labels]
            loss = losses.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite classification loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            predictions = _predicted_grades(logits, head_kind)
            confusion += torch.bincount(n_classes * labels + predictions, minlength=n_classes * n_classes)
            loss_sum += losses.detach().double().sum()
            rps_sum += rps.detach().double().sum()

    matrix = confusion.reshape(n_classes, n_classes).cpu()
    sample_count = len(loader.dataset)
    metrics = summarize(matrix, loss_sum.item() / sample_count)
    metrics.update(loss_kind=loss_kind, rps=rps_sum.item() / sample_count)
    return metrics


@contextmanager
def atomic_output(path, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="wb" if binary else "w", encoding=None if binary else "utf-8",
                                         newline=None if binary else "", dir=path.parent, delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def save_checkpoint(path, state):
    with atomic_output(path, binary=True) as stream:
        torch.save(state, stream)


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or state.get("grades") != list(GRADE_NAMES)
            or not isinstance(state.get("settings"), dict)):
        raise ValueError(f"invalid cervical classifier checkpoint: {path}")
    mode = state["settings"].get("input_mode", "dual")
    expected = CHECKPOINT_FORMAT if mode == "dual" else ABLATION_FORMAT
    if mode not in ("dual", *ABLATION_MODES) or state.get("format") != expected:
        raise ValueError(f"unsupported checkpoint format or input mode: {path}")
    return state


def build_model(settings, *, pretrained=False, global_weights=None, local_weights=None):
    head_kind = settings.get("head_kind", "softmax")
    mode = settings.get("input_mode", "dual")
    if mode in ABLATION_MODES:
        return SingleResNetClassifier(len(GRADE_NAMES), pretrained=pretrained, weights=global_weights,
                                      head_kind=head_kind)
    if mode != "dual":
        raise ValueError(f"unknown input mode: {mode}")
    return DualResNetClassifier(len(GRADE_NAMES), pretrained=pretrained, global_weights=global_weights,
                                local_weights=local_weights, head_kind=head_kind)


def model_from_checkpoint(state, device):
    if state.get("format") == ABLATION_FORMAT:
        enable_determinism()
    model = build_model(state["settings"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def inference_model(checkpoint, device):
    state = read_checkpoint(checkpoint)
    return model_from_checkpoint(state, device), state["settings"]


def prediction_rows(model, loader, device):
    head_kind = getattr(model, "head_kind", "softmax")
    with torch.inference_mode():
        for batch in loader:
            logits = model(*_model_inputs(batch, device))
            probabilities = _class_probabilities(logits, head_kind).cpu()
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError("non-finite class probability")
            decision_scores = logits if head_kind == "ordinal" else probabilities
            predictions = _predicted_grades(decision_scores, head_kind).tolist()
            for path, grade, scores in zip(batch["image_path"], predictions, probabilities.tolist()):
                yield path, grade, GRADE_NAMES[grade], *scores
