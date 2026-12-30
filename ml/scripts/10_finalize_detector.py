#!/usr/bin/env python3
"""Evaluate, calibrate unknown rejection, and export the mobile detector."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize a trained FC/USD detector for Android."
    )
    parser.add_argument("--weights", required=True, help="Path to trained best.pt.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="Export without OOD calibration; output is not a final unknown detector.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def box_iou(left: list[float], right: list[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def read_ground_truth(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    ground_truth = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO values")
        class_id = int(values[0])
        center_x, center_y, box_width, box_height = map(float, values[1:])
        x1 = (center_x - box_width / 2) * width
        y1 = (center_y - box_height / 2) * height
        x2 = (center_x + box_width / 2) * width
        y2 = (center_y + box_height / 2) * height
        ground_truth.append((class_id, [x1, y1, x2, y2]))
    if not ground_truth:
        raise ValueError(f"Expected positive validation labels in {label_path}")
    return ground_truth


def collect_known_scores(
    model: Any,
    dataset_root: Path,
    split: str,
    image_size: int,
    match_iou: float,
) -> list[float]:
    images = image_files(dataset_root / split / "images")
    if not images:
        raise FileNotFoundError(f"No images found for {split}: {dataset_root}")

    scores: list[float] = []
    predictions = model.predict(
        source=[str(path) for path in images],
        imgsz=image_size,
        conf=0.001,
        iou=0.45,
        stream=True,
        verbose=False,
    )
    for result in predictions:
        image_path = Path(result.path)
        height, width = result.orig_shape
        label_path = dataset_root / split / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing YOLO label for {image_path}: {label_path}")
        if label_path.stat().st_size == 0:
            continue
        ground_truth = read_ground_truth(label_path, width, height)

        predicted_boxes: list[list[float]] = []
        predicted_classes: list[int] = []
        predicted_confidences: list[float] = []
        if result.boxes is not None and len(result.boxes):
            predicted_boxes = result.boxes.xyxy.cpu().tolist()
            predicted_classes = result.boxes.cls.cpu().int().tolist()
            predicted_confidences = result.boxes.conf.cpu().tolist()

        available_predictions = set(range(len(predicted_boxes)))
        for class_id, target_box in ground_truth:
            candidates = [
                index
                for index in available_predictions
                if predicted_classes[index] == class_id
                and box_iou(predicted_boxes[index], target_box) >= match_iou
            ]
            if not candidates:
                scores.append(0.0)
                continue
            best_index = max(
                candidates,
                key=lambda index: predicted_confidences[index],
            )
            available_predictions.remove(best_index)
            scores.append(float(predicted_confidences[best_index]))
    return scores


def collect_image_scores(
    model: Any,
    images: list[Path],
    image_size: int,
) -> list[float]:
    if not images:
        return []
    scores: list[float] = []
    predictions = model.predict(
        source=[str(path) for path in images],
        imgsz=image_size,
        conf=0.001,
        iou=0.45,
        stream=True,
        verbose=False,
    )
    for result in predictions:
        if result.boxes is None or not len(result.boxes):
            scores.append(0.0)
        else:
            scores.append(float(result.boxes.conf.max().item()))
    return scores


def rejection_rates(
    known_scores: list[float],
    ood_scores: list[float],
    threshold: float,
) -> tuple[float, float]:
    known_rejected = sum(score == 0.0 or score < threshold for score in known_scores)
    ood_accepted = sum(score >= threshold for score in ood_scores)
    return known_rejected / len(known_scores), ood_accepted / len(ood_scores)


def metric_report(metrics: Any) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    aggregate = {
        name: float(value)
        for name, value in metrics.results_dict.items()
        if isinstance(value, (int, float))
    }
    per_class = {}
    names = {int(index): str(name) for index, name in metrics.names.items()}
    for position, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, map50, map5095 = metrics.box.class_result(position)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[names[int(class_id)]] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "map50": float(map50),
            "map50_95": float(map5095),
        }
    return aggregate, per_class


def metric_counts(counts: Counter[str]) -> dict[str, float | int]:
    true_positive = counts["tp"]
    false_positive = counts["fp"]
    false_negative = counts["fn"]
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_test_subgroups(
    model: Any,
    dataset_root: Path,
    manifest_path: Path,
    image_size: int,
    confidence_threshold: float,
    iou_threshold: float,
) -> dict[str, Any]:
    tag_by_image: dict[tuple[str, str], dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["review_status"].strip() != "approved":
                continue
            tag_by_image[(row["split"].strip(), Path(row["clean_path"]).name)] = row

    test_images = image_files(dataset_root / "test" / "images")
    if not test_images:
        raise FileNotFoundError("No known-currency test images for subgroup metrics.")

    group_counts: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    group_image_counts: dict[str, Counter[str]] = defaultdict(Counter)
    predictions = model.predict(
        source=[str(path) for path in test_images],
        imgsz=image_size,
        conf=confidence_threshold,
        iou=0.45,
        stream=True,
        verbose=False,
    )
    for result in predictions:
        image_path = Path(result.path)
        tags = tag_by_image.get(("test", image_path.name))
        if tags is None:
            raise ValueError(f"No manifest row found for test image {image_path.name}")

        height, width = result.orig_shape
        label_path = dataset_root / "test" / "labels" / f"{image_path.stem}.txt"
        ground_truth = read_ground_truth(label_path, width, height) \
            if label_path.stat().st_size else []
        predicted_boxes: list[list[float]] = []
        predicted_classes: list[int] = []
        predicted_scores: list[float] = []
        if result.boxes is not None and len(result.boxes):
            predicted_boxes = result.boxes.xyxy.cpu().tolist()
            predicted_classes = result.boxes.cls.cpu().int().tolist()
            predicted_scores = result.boxes.conf.cpu().tolist()

        per_class = {class_id: Counter() for class_id in (0, 1)}
        unmatched_ground_truth = set(range(len(ground_truth)))
        for prediction_index in sorted(
            range(len(predicted_boxes)),
            key=lambda index: predicted_scores[index],
            reverse=True,
        ):
            class_id = predicted_classes[prediction_index]
            matching = [
                index
                for index in unmatched_ground_truth
                if ground_truth[index][0] == class_id
                and box_iou(
                    predicted_boxes[prediction_index],
                    ground_truth[index][1],
                ) >= iou_threshold
            ]
            if matching:
                best_match = max(
                    matching,
                    key=lambda index: box_iou(
                        predicted_boxes[prediction_index],
                        ground_truth[index][1],
                    ),
                )
                unmatched_ground_truth.remove(best_match)
                per_class[class_id]["tp"] += 1
            else:
                per_class[class_id]["fp"] += 1
        for index in unmatched_ground_truth:
            per_class[ground_truth[index][0]]["fn"] += 1

        groups: list[tuple[str, str]] = []
        category = tags["category"].strip()
        if category:
            groups.append(("category", category))
        series_id = tags["series_id"].strip()
        if series_id:
            groups.append(("series_id", series_id))
        for field in ("is_worn", "is_folded", "is_cut"):
            value = tags[field].strip().lower()
            if value in {"true", "false"}:
                groups.append((field, value))

        for field, value in groups:
            group_image_counts[field][value] += 1
            for class_id in (0, 1):
                for count_name in ("tp", "fp", "fn"):
                    group_counts[field][value][f"{class_id}_{count_name}"] += (
                        per_class[class_id][count_name]
                    )

    report: dict[str, Any] = {}
    for field, values in group_counts.items():
        report[field] = {}
        for value, counts in values.items():
            report[field][value] = {
                "images": group_image_counts[field][value],
                "classes": {
                    class_name: metric_counts(
                        Counter(
                            {
                                "tp": counts[f"{class_id}_tp"],
                                "fp": counts[f"{class_id}_fp"],
                                "fn": counts[f"{class_id}_fn"],
                            }
                        )
                    )
                    for class_id, class_name in ((0, "FC"), (1, "USD"))
                },
            }
    return report


def calibrate_threshold(
    known_scores: list[float],
    ood_scores: list[float],
    max_known_false_reject: float,
) -> dict[str, float]:
    if not known_scores:
        raise ValueError("No known validation objects are available for calibration.")
    if not ood_scores:
        raise ValueError("No OOD development images are available for calibration.")

    candidates = sorted({0.0, 1.000001, *known_scores, *ood_scores})
    valid = []
    for threshold in candidates:
        known_reject, ood_accept = rejection_rates(
            known_scores, ood_scores, threshold
        )
        if known_reject <= max_known_false_reject:
            valid.append((ood_accept, -threshold, threshold, known_reject))
    if not valid:
        raise ValueError(
            "No confidence threshold meets the configured known-currency "
            f"false-reject limit ({max_known_false_reject:.1%})."
        )

    ood_accept, _negative_threshold, threshold, known_reject = min(valid)
    return {
        "threshold": threshold,
        "known_false_reject_rate": known_reject,
        "ood_dev_false_accept_rate": ood_accept,
    }


def letterboxed_input(image_path: Path, image_size: int, input_shape: list[int]) -> Any:
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    scale = min(image_size / width, image_size / height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )
    horizontal_padding = image_size - resized_width
    vertical_padding = image_size - resized_height
    left = round(horizontal_padding / 2 - 0.1)
    top = round(vertical_padding / 2 - 0.1)
    canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    canvas.paste(image, (left, top))
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0

    if len(input_shape) != 4:
        raise ValueError(f"Expected a rank-4 detector input, received {input_shape}")
    if input_shape[-1] == 3:
        return pixels[None, ...]
    if input_shape[1] == 3:
        return pixels.transpose(2, 0, 1)[None, ...]
    raise ValueError(f"Could not identify RGB channel axis in {input_shape}")


def export_tflite_models(
    weights: Path,
    image_size: int,
    representative_images: list[Path],
    mobile_dir: Path,
    work_parent: Path,
) -> tuple[Path, Path]:
    import tensorflow as tf
    from ultralytics import YOLO

    converter_cli = shutil.which("onnx2tf")
    if converter_cli is None:
        raise FileNotFoundError(
            "onnx2tf is not installed. Install the dependencies from "
            "ml/notebooks/colab_training.ipynb."
        )
    if not representative_images:
        raise ValueError("No training images are available for INT8 calibration.")

    exported_onnx = YOLO(str(weights)).export(
        format="onnx",
        imgsz=image_size,
        dynamic=False,
        simplify=False,
        opset=17,
    )
    onnx_path = Path(str(exported_onnx)).resolve()
    if not onnx_path.is_file() or onnx_path.stat().st_size == 0:
        raise FileNotFoundError(f"ONNX export is missing or empty: {onnx_path}")

    work_parent.mkdir(parents=True, exist_ok=True)
    mobile_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="tflite_conversion_",
        dir=work_parent,
    ) as temporary_directory:
        saved_model_dir = Path(temporary_directory) / "saved_model"
        subprocess.run(
            [
                converter_cli,
                "-i",
                str(onnx_path),
                "-o",
                str(saved_model_dir),
                "-tb",
                "tf_converter",
            ],
            check=True,
        )
        if not (saved_model_dir / "saved_model.pb").is_file():
            raise FileNotFoundError(
                f"ONNX conversion did not produce a SavedModel: {saved_model_dir}"
            )

        saved_model = tf.saved_model.load(str(saved_model_dir))
        signature = saved_model.signatures.get("serving_default")
        if signature is None:
            raise ValueError("Converted SavedModel has no serving_default signature.")
        input_specs = signature.structured_input_signature[1]
        if len(input_specs) != 1:
            raise ValueError(f"Expected one model input, found {len(input_specs)}.")
        input_shape = next(iter(input_specs.values())).shape.as_list()
        calibration_images = representative_images[: min(256, len(representative_images))]

        def representative_dataset():
            for image_path in calibration_images:
                yield [letterboxed_input(image_path, image_size, input_shape)]

        fp16_converter = tf.lite.TFLiteConverter.from_saved_model(
            str(saved_model_dir)
        )
        fp16_converter.optimizations = [tf.lite.Optimize.DEFAULT]
        fp16_converter.target_spec.supported_types = [tf.float16]
        fp16_bytes = fp16_converter.convert()

        int8_converter = tf.lite.TFLiteConverter.from_saved_model(
            str(saved_model_dir)
        )
        int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
        int8_converter.representative_dataset = representative_dataset
        int8_converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
        ]
        int8_converter.inference_input_type = tf.uint8
        int8_converter.inference_output_type = tf.uint8
        int8_bytes = int8_converter.convert()

    fp16_path = mobile_dir / "detector.tflite"
    int8_path = mobile_dir / "detector_int8.tflite"
    fp16_path.write_bytes(fp16_bytes)
    int8_path.write_bytes(int8_bytes)
    if fp16_path.stat().st_size == 0 or int8_path.stat().st_size == 0:
        raise ValueError("TFLite conversion produced an empty model.")
    return fp16_path, int8_path


def inspect_tflite(path: Path) -> dict[str, Any]:
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    def describe(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": detail["name"],
                "shape": [int(value) for value in detail["shape"]],
                "dtype": np.dtype(detail["dtype"]).name,
                "quantization": [
                    float(detail["quantization"][0]),
                    int(detail["quantization"][1]),
                ],
                "quantization_scales": [
                    float(value)
                    for value in detail["quantization_parameters"]["scales"]
                ],
                "quantization_zero_points": [
                    int(value)
                    for value in detail["quantization_parameters"]["zero_points"]
                ],
                "quantized_dimension": int(
                    detail["quantization_parameters"]["quantized_dimension"]
                ),
            }
            for detail in details
        ]

    return {
        "inputs": describe(interpreter.get_input_details()),
        "outputs": describe(interpreter.get_output_details()),
    }


def main() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()
    weights = resolve_path(args.weights, project_root)
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(f"Trained weights are missing or empty: {weights}")

    config_path = resolve_path(args.config, project_root)
    config = load_yaml(config_path)
    manifest_path = resolve_path(config["manifest"], project_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 3 manifest not found: {manifest_path}")
    data_yaml_path = resolve_path(config["data_yaml"], project_root)
    data_config = load_yaml(data_yaml_path)
    dataset_path = Path(str(data_config.get("path", "")))
    if not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path).resolve()

    validator_path = Path(__file__).with_name("08_validate_stage3_annotations.py")
    subprocess.run(
        [
            sys.executable,
            str(validator_path),
            "--dataset",
            str(dataset_path),
        ],
        cwd=project_root,
        check=True,
    )

    evaluation = config["evaluation"]
    ood_dev_dir = resolve_path(evaluation["ood_dev_dir"], project_root)
    ood_test_dir = resolve_path(evaluation["ood_test_dir"], project_root)
    ood_dev_images = image_files(ood_dev_dir)
    ood_test_images = image_files(ood_test_dir)
    if not args.provisional and (not ood_dev_images or not ood_test_images):
        raise FileNotFoundError(
            "Final export requires OOD development and test images. Add licensed "
            "or original images to data/ood_dev and data/ood_test. Use "
            "--provisional only for app-pipeline testing without an unknown guarantee."
        )

    dev_currencies = {
        path.relative_to(ood_dev_dir).parts[0]
        for path in ood_dev_images
        if len(path.relative_to(ood_dev_dir).parts) > 1
    }
    test_currencies = {
        path.relative_to(ood_test_dir).parts[0]
        for path in ood_test_images
        if len(path.relative_to(ood_test_dir).parts) > 1
    }
    if ood_dev_images and ood_test_images:
        if not dev_currencies or not test_currencies:
            raise ValueError(
                "Put OOD images in currency-specific subfolders such as "
                "data/ood_dev/ZAR/ and data/ood_test/ZMW/."
            )
        if dev_currencies and test_currencies and not test_currencies - dev_currencies:
            raise ValueError(
                "OOD test must contain at least one currency absent from OOD "
                "development to measure unseen-currency rejection."
            )
        known_hashes = {
            file_hash(path)
            for split in ("train", "val", "test")
            for path in image_files(dataset_path / split / "images")
        }
        dev_hashes = {file_hash(path) for path in ood_dev_images}
        test_hashes = {file_hash(path) for path in ood_test_images}
        if known_hashes & (dev_hashes | test_hashes):
            raise ValueError("OOD images duplicate known train/validation images.")
        if dev_hashes & test_hashes:
            raise ValueError("OOD development and test contain duplicate image files.")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    model_names = {
        int(class_id): str(class_name)
        for class_id, class_name in model.names.items()
    }
    if model_names != {0: "FC", 1: "USD"}:
        raise ValueError(f"Unexpected trained model class map: {model_names}")
    calibrated: dict[str, Any] | None = None
    if ood_dev_images:
        known_scores = collect_known_scores(
            model,
            dataset_path,
            "val",
            args.imgsz,
            float(evaluation["iou_match"]),
        )
        ood_dev_scores = collect_image_scores(model, ood_dev_images, args.imgsz)
        calibrated = calibrate_threshold(
            known_scores,
            ood_dev_scores,
            float(evaluation["max_known_false_reject"]),
        )
        calibrated.update(
            {
                "known_validation_objects": len(known_scores),
                "ood_dev_images": len(ood_dev_scores),
                "ood_dev_currencies": sorted(dev_currencies),
            }
        )

    test_metrics = model.val(
        data=str(data_yaml_path),
        split="test",
        imgsz=args.imgsz,
        plots=True,
        project=str(resolve_path(config.get("project", "outputs/ml"), project_root)),
        name="final_known_test",
    )
    known_test_metrics, known_test_per_class = metric_report(test_metrics)
    test_subgroup_metrics = evaluate_test_subgroups(
        model,
        dataset_path,
        manifest_path,
        args.imgsz,
        float(evaluation["metric_confidence_threshold"]),
        float(evaluation["metric_iou_threshold"]),
    )

    ood_test_result: dict[str, Any] | None = None
    if calibrated and ood_test_images:
        ood_test_scores = collect_image_scores(model, ood_test_images, args.imgsz)
        ood_test_accept = sum(
            score >= float(calibrated["threshold"])
            for score in ood_test_scores
        ) / len(ood_test_scores)
        ood_test_result = {
            "images": len(ood_test_scores),
            "currencies": sorted(test_currencies),
            "false_accept_rate": ood_test_accept,
        }

    mobile_dir = project_root / "mobile_handoff"
    fp16_path, int8_path = export_tflite_models(
        weights,
        args.imgsz,
        image_files(dataset_path / "train" / "images"),
        mobile_dir,
        project_root / "outputs" / "ml",
    )
    fp16_interface = inspect_tflite(fp16_path)
    int8_interface = inspect_tflite(int8_path)

    labels = ["FC", "USD"]
    (mobile_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    rejection_threshold = (
        float(calibrated["threshold"])
        if calibrated
        else float(evaluation["provisional_confidence_threshold"])
    )
    metadata = {
        "model_family": "YOLO11n",
        "task": "multi-object detection",
        "image_size": args.imgsz,
        "training_configuration": {
            "seed": config["seed"],
            "epochs": config["epochs"],
            "batch": config["batch"],
            "patience": config["patience"],
            "workers": config["workers"],
            "augmentation": config.get("augmentation", {}),
            "metric_confidence_threshold": evaluation[
                "metric_confidence_threshold"
            ],
            "metric_iou_threshold": evaluation["metric_iou_threshold"],
        },
        "toolchain_versions": {
            package: importlib.metadata.version(package)
            for package in ("ultralytics", "torch", "tensorflow", "onnx", "onnx2tf")
        },
        "input_preprocessing": {
            "color": "RGB",
            "resize": "letterbox",
            "normalization": "[0,1]",
            "padding_rgb": [114, 114, 114],
        },
        "output_postprocessing": {
            "format": "raw YOLO detector output",
            "nms_required": True,
            "nms_iou_threshold": 0.45,
            "candidate_confidence_floor": 0.001,
        },
        "detector_classes": {"0": "FC", "1": "USD"},
        "application_labels": ["FC", "USD", "INCONNU"],
        "unknown_policy": {
            "method": "confidence rejection",
            "threshold": rejection_threshold,
            "calibrated": calibrated is not None,
            "threshold_source": (
                "ood_development_calibration"
                if calibrated
                else "provisional_heuristic"
            ),
            "validated_on_heldout_ood_test": ood_test_result is not None,
            "decision": (
                "After NMS, map each detected bill to INCONNU when its maximum "
                "class confidence is below threshold; otherwise use the detector "
                "class. Keep the candidate confidence floor below this threshold."
            ),
            "messages": {
                "low_confidence_detection": "Billet non reconnu",
                "no_detection": "Aucun billet détecté",
            },
            "limitation": (
                "Without representative OOD development and held-out test images, "
                "the provisional threshold is only a heuristic and does not "
                "guarantee rejection of unseen currencies."
            ),
            "known_false_reject_limit": evaluation["max_known_false_reject"],
        },
        "authenticity_policy": {
            "available": False,
            "decision": "Authenticity is not assessed by this currency detector.",
            "recommended_message": (
                "Authenticité non vérifiée par cette application."
            ),
            "counterfeit_claim_permitted": False,
            "reason": (
                "No verified genuine/counterfeit training and evaluation examples "
                "or security-feature inspection are available."
            ),
        },
        "tflite": {
            "detector.tflite": {
                "quantization": "float16",
                "size_bytes": fp16_path.stat().st_size,
                "size_mib": fp16_path.stat().st_size / (1024 * 1024),
                "within_15_mib_target": fp16_path.stat().st_size <= 15 * 1024 * 1024,
                **fp16_interface,
            },
            "detector_int8.tflite": {
                "quantization": "int8",
                "size_bytes": int8_path.stat().st_size,
                "size_mib": int8_path.stat().st_size / (1024 * 1024),
                "within_15_mib_target": int8_path.stat().st_size <= 15 * 1024 * 1024,
                **int8_interface,
            },
        },
        "known_test_metrics": known_test_metrics,
        "known_test_per_class_metrics": known_test_per_class,
        "known_test_subgroup_metrics": test_subgroup_metrics,
        "ood_calibration": calibrated,
        "ood_test": ood_test_result,
        "provisional": (
            args.provisional or calibrated is None or ood_test_result is None
        ),
        "weights": str(weights),
    }
    (mobile_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shape_lines = [
        "Float16 detector: detector.tflite",
        f"Input: {fp16_interface['inputs']}",
        f"Outputs: {fp16_interface['outputs']}",
        "Int8 detector: detector_int8.tflite",
        f"Input: {int8_interface['inputs']}",
        f"Outputs: {int8_interface['outputs']}",
        f"Reject threshold: {metadata['unknown_policy']['threshold']}",
    ]
    (mobile_dir / "input_output_shapes.txt").write_text(
        "\n".join(shape_lines) + "\n",
        encoding="utf-8",
    )

    report_dir = project_root / "outputs" / "ml" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "final_evaluation.json"
    report_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Float16 TFLite: {fp16_path} ({fp16_path.stat().st_size / 1048576:.2f} MiB)")
    print(f"Int8 TFLite: {int8_path} ({int8_path.stat().st_size / 1048576:.2f} MiB)")
    print(f"Unknown threshold: {metadata['unknown_policy']['threshold']}")
    print(f"Evaluation report: {report_path}")
    if metadata["provisional"]:
        print(
            "WARNING: provisional export only; unknown-currency rejection has "
            "not been calibrated or validated."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
