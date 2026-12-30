#!/usr/bin/env python3
"""Train comparable YOLO11n FC/USD detectors at configured resolutions."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n models after strict dataset validation."
    )
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument(
        "--imgsz",
        type=int,
        help="Train only one configured resolution instead of all resolutions.",
    )
    parser.add_argument("--device", help="Override configured device (for example 0 or cpu).")
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, list):
        return dict(enumerate(names))
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    raise ValueError("Dataset/model class names must be a list or mapping.")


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


def scene_diversity_warnings(manifest_path: Path) -> list[str]:
    category_train_scenes: dict[str, set[str]] = defaultdict(set)
    train_usd_scenes: set[str] = set()
    usd_categories: set[str] = set()
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["review_status"].strip() != "approved":
                continue
            category = row["category"].strip()
            scene = row["scene_group_id"].strip()
            if category.endswith("USD"):
                usd_categories.add(category)
            if row["split"].strip() == "train":
                category_train_scenes[category].add(scene)
                if category.endswith("USD"):
                    train_usd_scenes.add(scene)

    warnings = []
    if len(train_usd_scenes) < 2:
        warnings.append(
            "USD training examples come from fewer than two scene groups; "
            "results may not generalize to new USD notes."
        )
    for category in sorted(usd_categories):
        if not category_train_scenes[category]:
            warnings.append(f"No {category} scene group is present in training.")
    return warnings


def main() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()
    config_path = resolve_path(args.config, project_root)
    config = read_yaml(config_path)
    model_config_path = resolve_path(config["model_config"], project_root)
    data_yaml_path = resolve_path(config["data_yaml"], project_root)
    model_config = read_yaml(model_config_path)
    data_config = read_yaml(data_yaml_path)

    expected_names = {0: "FC", 1: "USD"}
    if normalize_names(model_config.get("names")) != expected_names:
        raise ValueError("Model class map must be exactly {0: FC, 1: USD}.")
    if normalize_names(data_config.get("names")) != expected_names:
        raise ValueError("Dataset class map must be exactly {0: FC, 1: USD}.")

    dataset_path = Path(str(data_config.get("path", "")))
    if not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"YOLO dataset directory not found: {dataset_path}")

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

    import torch
    from ultralytics import YOLO
    import ultralytics

    configured_sizes = [int(size) for size in config["imgszs"]]
    image_sizes = [args.imgsz] if args.imgsz else configured_sizes
    if not image_sizes or any(size not in configured_sizes for size in image_sizes):
        raise ValueError(f"Requested resolution must be one of {configured_sizes}.")

    device = args.device or str(config.get("device", "auto"))
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    project_dir = resolve_path(config.get("project", "outputs/ml"), project_root)
    augmentation = dict(config.get("augmentation", {}))
    epochs = int(config["epochs"])
    batch = int(config["batch"])
    patience = int(config["patience"])
    workers = int(config["workers"])
    seed = int(config["seed"])
    weights = str(model_config["weights"])
    if model_config.get("task") != "detect":
        raise ValueError("Only object-detection models are supported.")
    manifest_path = resolve_path(config["manifest"], project_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 3 manifest not found: {manifest_path}")
    diversity_warnings = scene_diversity_warnings(manifest_path)
    for warning in diversity_warnings:
        print(f"[WARNING] {warning}")

    run_summaries = []
    for image_size in image_sizes:
        run_name = f"{config['run_name']}_{image_size}"
        model = YOLO(weights, task="detect")
        model.train(
            data=str(data_yaml_path),
            imgsz=image_size,
            epochs=epochs,
            batch=batch,
            patience=patience,
            workers=workers,
            seed=seed,
            deterministic=True,
            device=device,
            project=str(project_dir),
            name=run_name,
            pretrained=True,
            plots=True,
            **augmentation,
        )

        trainer = model.trainer
        best_weights = Path(trainer.save_dir) / "weights" / "best.pt"
        if not best_weights.is_file() or best_weights.stat().st_size == 0:
            raise FileNotFoundError(
                f"Training did not produce non-empty best weights: {best_weights}"
            )

        validation = YOLO(str(best_weights)).val(
            data=str(data_yaml_path),
            split="val",
            imgsz=image_size,
            device=device,
            plots=True,
            project=str(project_dir),
            name=f"{run_name}_validation",
        )
        metrics, per_class_metrics = metric_report(validation)
        run_summaries.append(
            {
                "resolution": image_size,
                "weights": str(best_weights.resolve()),
                "validation_metrics": metrics,
                "validation_per_class_metrics": per_class_metrics,
                "training_dir": str(Path(trainer.save_dir).resolve()),
            }
        )
        print(f"Finished {run_name}: {best_weights}")

    summary = {
        "model": model_config["weights"],
        "task": "detect",
        "classes": expected_names,
        "device": device,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "patience": patience,
        "workers": workers,
        "image_sizes": image_sizes,
        "augmentation": augmentation,
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "data_diversity_warnings": diversity_warnings,
        "runs": run_summaries,
        "test_split_used_for_selection": False,
    }
    project_dir.mkdir(parents=True, exist_ok=True)
    summary_path = project_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Training summary: {summary_path}")
    print("Resolution/model selection must use validation metrics only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
