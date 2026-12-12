"""Run one isolated, reproducible ResNet34 input ablation."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from filelock import FileLock, Timeout

from paired_data import ABLATION_MODES, load_partitions
from train import DEFAULTS, add_training_args, train_model, validate_args
from workflow import atomic_output, enable_determinism, read_checkpoint, select_device


DEFAULT_EPOCHS = 50


def build_parser():
    parser = argparse.ArgumentParser(description="单路 ResNet34 输入消融，每个实验和种子独立保存")
    parser.add_argument("--experiment", dest="input_mode", choices=ABLATION_MODES, required=True,
                        help="原图、分割前景图、原图 ROI 或分割前景 ROI")
    parser.add_argument("--split-csv", type=Path, help="新实验必填，续训默认读取本次实验保存的 splits.csv")
    parser.add_argument("--output-root", type=Path, default=Path("runs/ablations"),
                        help="保存到 <根目录>/<实验名>/seed_<种子>/")
    parser.add_argument("--replay-from", type=Path, metavar="RUN",
                        help="从已有实验目录的 initial.pt 和清单重新训练，在新目录逐轮核对结果")
    add_training_args(parser, epochs=DEFAULT_EPOCHS)
    parser.set_defaults(seed=DEFAULTS["seed"], local_weights=None, epochs=None)
    return parser


def _input_hashes(samples):
    # Hash the bytes of the sorted effective inputs. Re-segmentation may leave filenames unchanged.
    images = hashlib.sha256()
    masks = hashlib.sha256()
    for sample in samples:
        images.update(hashlib.sha256(sample.image.read_bytes()).digest())
        if sample.mask is not None:
            masks.update(hashlib.sha256(sample.mask.read_bytes()).digest())
    return {"images": images.hexdigest(), "masks": masks.hexdigest() if samples[0].mask else None}


def _training_source(output, resume):
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    training = ("train_ablation.py", "train.py", "dataset_manifest.py", "paired_data.py", "model.py", "workflow.py")
    for name in training:
        content = (root / name).read_text(encoding="utf-8").encode("utf-8")
        digest.update(hashlib.sha256(content).digest())
        if not resume:
            with atomic_output(output / "source" / name, binary=True) as stream:
                stream.write(content)
    if not resume:
        for name in ("evaluate.py", "export_validation.py", "predict.py", "batch_predict.py", "requirements.txt"):
            if (root / name).is_file():
                with atomic_output(output / "source" / name, binary=True) as stream:
                    stream.write((root / name).read_bytes())
    return digest.hexdigest()


def _environment(device):
    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": np.__version__, "pillow": PIL.__version__,
        "device": device.type, "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def _run(args, device):
    output = args.output_dir
    snapshot = output / "splits.csv"
    reference = None
    manifest_path = args.split_csv
    if args.resume:
        if not (output / "last.pt").is_file():
            raise ValueError(f"no last.pt in {output}; omit --resume to start a new experiment")
        manifest_path = snapshot
    else:
        if any((output / name).exists() for name in ("last.pt", "best.pt", "history.json", "epochs")):
            raise ValueError(f"run already exists in {output}; use --resume or a different --output-root")
        if args.replay_from:
            manifest_path = args.replay_from / "splits.csv"
            reference = read_checkpoint(args.replay_from / "initial.pt")
            if reference.get("epoch") != 0 or reference["settings"].get("input_mode") != args.input_mode:
                raise ValueError("--replay-from requires initial.pt for the selected experiment")
            reference["history"] = json.loads((args.replay_from / "history.json").read_text(encoding="utf-8"))
            if args.epochs is None:
                args.epochs = len(reference["history"])
            if args.epochs > len(reference["history"]):
                raise ValueError(f"only {len(reference['history'])} completed epochs available for replay")

    manifest = manifest_path.read_bytes()
    if args.split_csv is not None and args.split_csv != manifest_path and args.split_csv.read_bytes() != manifest:
        raise ValueError(f"expected the saved split CSV from {manifest_path}")
    partitions = load_partitions(args.data_root, ("train", "val"), split_csv=manifest_path,
                                 labeled_eval=True, input_mode=args.input_mode)
    if manifest_path.read_bytes() != manifest:
        raise ValueError(f"split CSV changed while reading {manifest_path}")
    if snapshot.exists() and snapshot.read_bytes() != manifest:
        raise ValueError(f"different split CSV already exists in {output}; choose another --output-root")
    if not snapshot.exists():
        with atomic_output(snapshot, binary=True) as stream:
            stream.write(manifest)
    print(f"experiment={args.input_mode} seed={args.seed} output={output}  checking inputs...", flush=True)
    record = {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "train_sha256": _input_hashes(partitions["train"]),
        "val_sha256": _input_hashes(partitions["val"]),
        "source_sha256": _training_source(output, args.resume),
        "environment": _environment(device),
    }
    train_model(args, partitions, device, reproducibility=record, replay=reference)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs is None and not args.replay_from:
        args.epochs = DEFAULT_EPOCHS
    validate_args(parser, args)
    if args.replay_from and (args.resume or args.pretrained is not None or args.global_weights):
        parser.error("--replay-from uses initial.pt and cannot be combined with resume or initialization options")
    if not args.resume and not args.replay_from and args.split_csv is None:
        parser.error("new ablations require --split-csv")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2^32)")
    args.output_dir = args.output_root / args.input_mode / f"seed_{args.seed}"
    try:
        enable_determinism()
        device = select_device(args.device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output_dir / ".training.lock"), timeout=0):
            _run(args, device)
    except Timeout:
        parser.exit(2, f"error: another training process is using {args.output_dir}\n")
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
