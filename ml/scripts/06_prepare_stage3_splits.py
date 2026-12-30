#!/usr/bin/env python3
"""
Prepare the Stage 3 annotation and split manifest.

This script assigns approved images to train/val/test only by scene group,
never by individual image. It does not create invented bounding boxes.
Images with no annotation yet are listed as unannotated.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
FEATURES = ("FC", "USD", "SANS_BILLET")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a leak-safe Stage 3 split manifest."
    )
    parser.add_argument("--config", default="configs/stage3.yaml")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def class_feature(category: str) -> str:
    if category.endswith("FC"):
        return "FC"
    if category.endswith("USD"):
        return "USD"
    if category == "SANS_BILLET":
        return "SANS_BILLET"
    raise ValueError(f"Approved category is not trainable: {category!r}")


def assign_scenes(
    scene_rows: dict[str, list[dict[str, str]]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    scene_features: dict[str, Counter[str]] = {}
    for scene, rows in scene_rows.items():
        features: Counter[str] = Counter()
        for row in rows:
            features[class_feature(row["category"].strip())] += 1
        scene_features[scene] = features

    total_features: Counter[str] = Counter()
    for features in scene_features.values():
        total_features.update(features)
    feature_scene_counts = {
        feature: sum(bool(features[feature]) for features in scene_features.values())
        for feature in FEATURES
    }

    def score(assignment: dict[str, str]) -> float:
        split_features = {split: Counter() for split in SPLITS}
        split_images = Counter()
        split_scenes = Counter()
        for scene, split in assignment.items():
            split_features[split].update(scene_features[scene])
            split_images[split] += len(scene_rows[scene])
            split_scenes[split] += 1

        result = 0.0
        for split in SPLITS:
            ratio = ratios[split]
            for feature in FEATURES:
                target = total_features[feature] * ratio
                actual = split_features[split][feature]
                result += (actual - target) ** 2 / (target + 1.0)
                if feature_scene_counts[feature] >= len(SPLITS) and actual == 0:
                    result += 100.0

            image_target = sum(total_features.values()) * ratio
            result += (
                (split_images[split] - image_target) ** 2 / (image_target + 1.0)
            )
            scene_target = len(scene_rows) * ratio
            result += 0.05 * (
                (split_scenes[split] - scene_target) ** 2 / (scene_target + 1.0)
            )
        return result

    best_assignment: dict[str, str] | None = None
    best_score = float("inf")
    usd_scenes = [
        scene for scene, features in scene_features.items() if features["USD"]
    ]

    for attempt in range(128):
        rng = random.Random(seed + attempt)
        assignment: dict[str, str] = {}
        if len(usd_scenes) >= len(SPLITS):
            rare_groups = sorted(
                usd_scenes,
                key=lambda scene: (-scene_features[scene]["USD"], scene),
            )
            for scene, split in zip(rare_groups, SPLITS):
                assignment[scene] = split

        remaining = [scene for scene in scene_rows if scene not in assignment]
        rng.shuffle(remaining)
        remaining.sort(key=lambda scene: -len(scene_rows[scene]))
        for scene in remaining:
            assignment[scene] = min(
                SPLITS,
                key=lambda split: (
                    score(assignment | {scene: split}),
                    SPLITS.index(split),
                ),
            )

        improved = True
        while improved:
            improved = False
            current_score = score(assignment)
            for scene in sorted(assignment):
                current_split = assignment[scene]
                for split in SPLITS:
                    if split == current_split:
                        continue
                    candidate = assignment | {scene: split}
                    candidate_score = score(candidate)
                    if candidate_score + 1e-9 < current_score:
                        assignment = candidate
                        improved = True
                        break
                if improved:
                    break

        assignment_score = score(assignment)
        if assignment_score < best_score:
            best_score = assignment_score
            best_assignment = assignment

    if best_assignment is None:
        raise RuntimeError("Could not assign scene groups to dataset splits.")
    return best_assignment


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))

    seed = int(config["seed"])
    ratios = {
        "train": float(config["train_ratio"]),
        "val": float(config["val_ratio"]),
        "test": float(config["test_ratio"]),
    }
    if any(ratio <= 0 for ratio in ratios.values()):
        raise ValueError("All split ratios must be positive.")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1")

    metadata_path = Path(config["clean_metadata"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    approved = [
        row for row in rows
        if row["review_status"].strip() == "approved"
    ]

    scene_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    scene_by_row: dict[int, str] = {}
    for row in approved:
        scene = row["scene_group_id"].strip()
        if not scene:
            raise ValueError(
                "Approved image is missing scene_group_id: "
                f"{row['source_path']}"
            )
        scene_rows[scene].append(row)
        scene_by_row[id(row)] = scene

    split_by_scene = assign_scenes(scene_rows, ratios, seed)

    manifest_path = output_dir / "annotation_manifest.csv"
    fieldnames = [
        "source_path",
        "clean_path",
        "category",
        "is_multi_bill",
        "is_worn",
        "is_folded",
        "is_cut",
        "series_id",
        "scene_group_id",
        "split",
        "annotation_status",
        "bbox_source",
        "review_status",
        "reviewed_by",
    ]

    split_counts: Counter[str] = Counter()
    category_split_counts: Counter[tuple[str, str]] = Counter()
    annotation_counts: Counter[str] = Counter()
    category_scenes: dict[str, set[str]] = defaultdict(set)

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in approved:
            scene = scene_by_row[id(row)]
            split = split_by_scene[scene]
            category = row["category"].strip()
            category_scenes[category].add(scene)
            if category == "SANS_BILLET":
                annotation_status = "empty_label_required"
            else:
                annotation_status = "bounding_box_pending"

            writer.writerow({
                "source_path": row["source_path"],
                "clean_path": row["clean_path"],
                "category": category,
                "is_multi_bill": row["is_multi_bill"],
                "is_worn": row["is_worn"],
                "is_folded": row["is_folded"],
                "is_cut": row["is_cut"],
                "series_id": row["series_id"],
                "scene_group_id": scene,
                "split": split,
                "annotation_status": annotation_status,
                "bbox_source": "",
                "review_status": row["review_status"],
                "reviewed_by": row["reviewed_by"],
            })
            split_counts[split] += 1
            category_split_counts[(category, split)] += 1
            annotation_counts[annotation_status] += 1

    summary_path = output_dir / "stage3_summary.md"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# Stage 3 - Annotation and split preparation\n\n")
        handle.write("## Scope locked\n\n")
        handle.write("- Only approved images are included.\n")
        handle.write("- Pending and rejected images are excluded.\n")
        handle.write("- Split assignment is by scene_group_id.\n")
        handle.write("- Bounding boxes are not invented by this script.\n\n")
        handle.write("## Split status\n\n")
        handle.write("| Split | Approved images | Scenes |\n")
        handle.write("|---|---:|---:|\n")
        scene_split_counts = Counter(split_by_scene.values())
        for split in SPLITS:
            handle.write(
                f"| {split} | {split_counts[split]} | "
                f"{scene_split_counts[split]} |\n"
            )
        handle.write("\nImages are kept together by scene_group_id. The "
                     "assignment balances currency and negative-image "
                     "coverage where groups permit; exact image ratios are "
                     "approximate because scenes are indivisible.\n")
        handle.write("\n## Annotation status\n\n")
        for status, count in sorted(annotation_counts.items()):
            handle.write(f"- {status}: {count}\n")

        handle.write("\n## Category by split\n\n")
        handle.write("| Category | Train | Val | Test | Scene groups |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        categories = sorted({
            category for category, _split in category_split_counts
        })
        for category in categories:
            handle.write(
                f"| {category} | "
                f"{category_split_counts[(category, 'train')]} | "
                f"{category_split_counts[(category, 'val')]} | "
                f"{category_split_counts[(category, 'test')]} | "
                f"{len(category_scenes[category])} |\n"
            )
        usd_scenes = set().union(
            *(
                scenes_for_category
                for category, scenes_for_category in category_scenes.items()
                if category.endswith("USD")
            )
        ) if any(category.endswith("USD") for category in category_scenes) else set()
        if len(usd_scenes) < 4:
            handle.write(
                "\n**USD diversity limitation:** "
                f"{len(usd_scenes)} USD scene groups are available. At least "
                "four distinct groups are needed to put two in train and one "
                "each in validation and test without scene leakage. Collect "
                "additional physical USD notes before making generalization "
                "claims.\n"
            )

    data_yaml_path = output_dir / "data.yaml"
    with data_yaml_path.open("w", encoding="utf-8") as handle:
        handle.write("path: data/dataset_yolo\n")
        handle.write("train: train/images\n")
        handle.write("val: val/images\n")
        handle.write("test: test/images\n")
        handle.write("names:\n")
        for index, name in enumerate(config["classes"]):
            handle.write(f"  {index}: {name}\n")

    print(f"Annotation manifest: {manifest_path}")
    print(f"Stage 3 summary: {summary_path}")
    print(f"YOLO data template: {data_yaml_path}")
    print(
        "Approved:", len(approved),
        "train:", split_counts["train"],
        "val:", split_counts["val"],
        "test:", split_counts["test"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
