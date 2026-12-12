"""Pair cervical radiographs with segmentation PNGs and build aligned inputs."""

import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from dataset_manifest import GRADE_DIRS, GRADE_NAMES, IMAGE_SUFFIXES, SPLITS, read_manifest

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
ABLATION_MODES = ("original", "segmented", "roi-original", "roi-segmented")


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path | None
    key: str
    grade: int | None = None
    patient_id: str | None = None
    true_grade: int | None = None


def _is_mask(path):
    return path.name.casefold().endswith("_seg.png")


def _is_image(path):
    return path.suffix.casefold() in IMAGE_SUFFIXES and not _is_mask(path)


def _pairs(folder, only_stem=None, *, require_png_pairs=False, require_masks=True):
    images, masks, optional_pngs = {}, {}, {}
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if _is_mask(path):
            if not require_masks:
                continue
            key, indexed = path.stem[:-4].casefold(), masks
        elif path.suffix.casefold() == ".png" and not require_png_pairs:
            key, indexed = path.stem.casefold(), optional_pngs
        elif path.suffix.casefold() in IMAGE_SUFFIXES:
            key, indexed = path.stem.casefold(), images
        else:
            continue
        if only_stem is not None and key != only_stem:
            continue
        if key in indexed:
            raise ValueError(f"duplicate image or mask for the same stem: {indexed[key]} and {path}")
        indexed[key] = path
    # Existing grade folders can contain PNG previews alongside their JPEG pairs.
    for key, path in optional_pngs.items():
        if not require_masks or key in masks:
            images.setdefault(key, path)
    if not require_masks:
        for key in sorted(images):
            yield images[key], None
        return
    for key in sorted(images.keys() | masks.keys()):
        if key not in masks:
            raise ValueError(f"missing <stem>_seg.png for {images[key]}")
        if key not in images:
            raise ValueError(f"segmentation PNG has no matching JPG/JPEG/PNG original: {masks[key]}")
        yield images[key], masks[key]


def _grade_directory(root, directory, *, require_masks):
    if not directory.is_dir():
        raise ValueError(f"missing split directory: {directory}")
    samples = []
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in GRADE_DIRS:
            if any(p.is_file() and (p.suffix.casefold() in {".jpg", ".jpeg"} or _is_mask(p))
                   for p in folder.iterdir()):
                raise ValueError(f"unrecognized grade folder: {folder}")
            continue
        grade = GRADE_DIRS[folder.name]
        for image, mask in _pairs(folder, require_masks=require_masks):
            samples.append(Sample(image, mask, image.relative_to(root).as_posix(), grade, true_grade=grade))
    return samples


def _manifest_splits(root, manifest, *, require_masks):
    partitions = {split: [] for split in SPLITS}
    patient_splits, pair_indexes = {}, {}
    seen_images = set()
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        for row in read_manifest(stream, manifest):
            location = f"{manifest}:{row.line}"
            image = (root / row.image_path).resolve()
            if not image.is_relative_to(root) or not image.is_file() or not _is_image(image):
                raise ValueError(f"{location}: original image not found under data root: {row.image_path}")
            if image in seen_images:
                raise ValueError(f"{location}: duplicate original image: {row.image_path}")
            if row.patient_id in patient_splits and patient_splits[row.patient_id] != row.split:
                raise ValueError(f"{location}: the same patient appears in multiple splits")

            mask = None
            if require_masks:
                folder = image.parent
                if folder not in pair_indexes:
                    pair_indexes[folder] = dict(_pairs(folder))
                mask = pair_indexes[folder].get(image)
                if mask is None:
                    raise ValueError(f"{location}: cannot pair {image.name} with a unique <stem>_seg.png")
            partitions[row.split].append(Sample(
                image, mask, image.relative_to(root).as_posix(),
                row.grade, row.patient_id, row.true_grade,
            ))
            patient_splits[row.patient_id] = row.split
            seen_images.add(image)
    return partitions


def load_partitions(data_root, names, *, split_csv=None, train_only=False, labeled_eval=False,
                    input_mode="dual"):
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise ValueError(f"data root does not exist: {root}")
    require_masks = input_mode != "original"
    if split_csv is not None:
        partitions = _manifest_splits(root, split_csv, require_masks=require_masks)
    else:
        partitions = {
            name: _grade_directory(root, root if train_only else root / name, require_masks=require_masks)
            for name in names
        }

    selected = {}
    seen_images = set()
    for name in names:
        samples = sorted(partitions[name], key=lambda sample: sample.key)
        if not samples:
            raise ValueError(f"split {name!r} has no labeled pairs")
        if labeled_eval and name in ("val", "test"):
            samples = [sample for sample in samples if sample.true_grade is not None]
            if not samples:
                raise ValueError(f"split {name!r} has no samples with a true_grade for evaluation")
        for sample in samples:
            image = sample.image.resolve()
            if image in seen_images:
                raise ValueError(f"duplicate original image across selected samples: {sample.key}")
            seen_images.add(image)
        selected[name] = samples
    return selected


def prediction_samples(source, *, require_png_pairs=False, input_mode="dual"):
    root = Path(source).resolve()
    require_masks = input_mode != "original"
    if root.is_file() and _is_image(root):
        if not require_masks:
            return [Sample(root, None, root.name)]
        pairs = _pairs(root.parent, root.stem.casefold(), require_png_pairs=root.suffix.casefold() == ".png")
        return [Sample(image, mask, image.name) for image, mask in pairs]
    if not root.is_dir():
        raise ValueError(f"prediction input must be a JPG/JPEG/PNG original or a directory of pairs: {root}")
    folders = sorted({path.parent for path in root.rglob("*") if path.is_file()
                      and path.suffix.casefold() in IMAGE_SUFFIXES})
    samples = [
        Sample(image, mask, image.relative_to(root).as_posix())
        for folder in folders
        for image, mask in _pairs(folder, require_png_pairs=require_png_pairs, require_masks=require_masks)
    ]
    if not samples:
        raise ValueError(f"no JPG/JPEG/PNG originals with segmentation PNGs under {root}")
    return samples


def _binary_mask(segmentation):
    if "A" in segmentation.getbands():
        channel = segmentation.getchannel("A")
    elif "transparency" in segmentation.info:
        channel = segmentation.convert("RGBA").getchannel("A")
    elif segmentation.mode in ("1", "L"):
        channel = segmentation.convert("L")
    else:
        raise ValueError("expected a segmentation PNG with alpha or a binary grayscale PNG")
    levels = [value for value, count in enumerate(channel.histogram()) if count]
    if len(levels) != 2 or levels[0] != 0:
        raise ValueError("mask must have zero background and exactly one positive foreground value")
    return channel.point([0] + [255] * 255)


def _letterbox(image, size, resampling):
    width, height = image.size
    scale = min(size / width, size / height)
    fitted = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = Image.new(image.mode, (size, size))
    canvas.paste(image.resize(fitted, resampling), ((size - fitted[0]) // 2, (size - fitted[1]) // 2))
    return canvas


def _aligned_mask(original, segmentation):
    if original.size != segmentation.size:
        raise ValueError(f"original size {original.size} differs from mask size {segmentation.size}")
    return _binary_mask(segmentation)


def _roi_box(mask, roi_margin):
    left, top, right, bottom = mask.getbbox()
    dx = math.ceil((right - left) * roi_margin)
    dy = math.ceil((bottom - top) * roi_margin)
    return (max(0, left - dx), max(0, top - dy), min(mask.width, right + dx), min(mask.height, bottom + dy))


def _augment(image, brightness, contrast):
    return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(brightness)).enhance(contrast)


def _foreground(image, mask):
    return Image.composite(image, Image.new("RGB", image.size), mask)


def prepare_single(original, mask, input_mode, image_size, roi_margin, rng=None):
    """Construct one RGB view, with cropping and background suppression as independent factors."""
    image = original.convert("RGB")
    if input_mode in ("roi-original", "roi-segmented"):
        box = _roi_box(mask, roi_margin)
        image = image.crop(box)
        mask = mask.crop(box)
    segmented = input_mode in ("segmented", "roi-segmented")
    if segmented:
        # Suppress the background before interpolation so it cannot leak into foreground edges.
        image = _foreground(image, mask)
        mask = _letterbox(mask, image_size, Image.Resampling.NEAREST)
        if mask.getbbox() is None:
            raise ValueError("mask disappears at the current input size")
    image = _letterbox(image, image_size, Image.Resampling.BILINEAR)
    if rng is not None:
        image = _augment(image, rng.uniform(0.90, 1.10), rng.uniform(0.90, 1.10))
    if segmented:
        # Contrast adjustment and bilinear resizing can otherwise brighten the black background.
        image = _foreground(image, mask)
    return TF.normalize(TF.to_tensor(image), IMAGE_MEAN, IMAGE_STD)


def prepare_pair(original, segmentation, image_size, roi_margin, training=False):
    mask = _aligned_mask(original, segmentation)
    original = original.convert("RGB")
    box = _roi_box(mask, roi_margin)

    global_rgb = _letterbox(original, image_size, Image.Resampling.BILINEAR)
    roi_rgb = _letterbox(original.crop(box), image_size, Image.Resampling.BILINEAR)
    roi_mask = _letterbox(mask.crop(box), image_size, Image.Resampling.NEAREST)
    if roi_mask.getbbox() is None:
        raise ValueError("mask disappears at the current input size")

    if training:
        brightness, contrast = (random.uniform(0.90, 1.10) for _ in range(2))
        global_rgb = _augment(global_rgb, brightness, contrast)
        roi_rgb = _augment(roi_rgb, brightness, contrast)
    global_image = TF.normalize(TF.to_tensor(global_rgb), IMAGE_MEAN, IMAGE_STD)
    local_rgb = TF.normalize(TF.to_tensor(roi_rgb), IMAGE_MEAN, IMAGE_STD)
    local_image = torch.cat((local_rgb, TF.to_tensor(roi_mask)), dim=0)
    return global_image, local_image


class PairedDataset(Dataset):
    def __init__(self, samples, image_size, roi_margin, training=False, input_mode="dual"):
        if input_mode not in ("dual", *ABLATION_MODES):
            raise ValueError(f"unknown input mode: {input_mode}")
        self.samples = samples
        self.image_size = image_size
        self.roi_margin = roi_margin
        self.training = training
        self.input_mode = input_mode
        self.epoch_seed = 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        item = {"image_path": sample.key}
        try:
            with Image.open(sample.image) as original:
                if self.input_mode == "dual":
                    with Image.open(sample.mask) as segmentation:
                        item["global_image"], item["local_image"] = prepare_pair(
                            original, segmentation, self.image_size, self.roi_margin, self.training,
                        )
                else:
                    mask = None
                    if self.input_mode != "original":
                        with Image.open(sample.mask) as segmentation:
                            mask = _aligned_mask(original, segmentation)
                    # Stable per-image randomness regardless of worker scheduling or restart.
                    rng = random.Random(f"{self.epoch_seed}:{sample.key}") if self.training else None
                    item["image"] = prepare_single(
                        original, mask, self.input_mode, self.image_size, self.roi_margin, rng,
                    )
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid pair {sample.key}: {exc}") from exc
        if sample.grade is not None:
            item["grade"] = sample.grade
        return item
