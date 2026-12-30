#!/usr/bin/env python3
"""Validate the Stage 3 YOLO image and annotation layout."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


VALID_SPLITS = ("train", "val", "test")
REQUIRED_FIELDS = {
    "clean_path",
    "category",
    "is_multi_bill",
    "split",
    "annotation_status",
    "review_status",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate YOLO annotations and the Stage 3 dataset layout."
    )
    parser.add_argument("--dataset", default="data/dataset_yolo")
    parser.add_argument("--manifest", default="data/stage3/annotation_manifest.csv")
    parser.add_argument(
        "--allow-unannotated",
        action="store_true",
        help="Check the prepared layout while positive boxes are still pending.",
    )
    return parser.parse_args()


def expected_class(category: str) -> int | None:
    if category.endswith("FC"):
        return 0
    if category.endswith("USD"):
        return 1
    return None


def validate_box(
    line: str,
    label_path: Path,
    allowed_classes: set[int],
) -> list[str]:
    parts = line.split()
    if len(parts) != 5:
        return [f"{label_path}: expected 5 YOLO values"]

    try:
        class_id = int(parts[0])
        center_x, center_y, width, height = map(float, parts[1:])
    except ValueError:
        return [f"{label_path}: non-numeric YOLO values"]

    if class_id not in (0, 1):
        return [f"{label_path}: invalid class id {class_id}"]
    if class_id not in allowed_classes:
        return [
            f"{label_path}: class {class_id} does not match the manifest category"
        ]
    if width <= 0.0 or height <= 0.0:
        return [f"{label_path}: zero or negative box size"]
    if not (
        0.0 <= center_x <= 1.0
        and 0.0 <= center_y <= 1.0
        and center_x - width / 2 >= 0.0
        and center_y - height / 2 >= 0.0
        and center_x + width / 2 <= 1.0
        and center_y + height / 2 <= 1.0
    ):
        return [f"{label_path}: box extends outside normalized image bounds"]
    return []


def main() -> int:
    args = parse_args()
    dataset = Path(args.dataset)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"Manifest is missing fields: {sorted(missing_fields)}")
        manifest_rows = list(reader)

    errors: list[str] = []
    counts = {split: 0 for split in VALID_SPLITS}
    class_box_counts = {
        split: {class_id: 0 for class_id in (0, 1)}
        for split in VALID_SPLITS
    }
    labeled_images = 0
    unannotated_images = 0
    seen_destinations: set[tuple[str, str]] = set()

    for split in VALID_SPLITS:
        for kind in ("images", "labels"):
            directory = dataset / split / kind
            if not directory.is_dir():
                errors.append(f"Missing directory: {directory}")

    nonapproved_count = sum(
        row["review_status"].strip() != "approved"
        for row in manifest_rows
    )
    if nonapproved_count:
        errors.append(
            f"Manifest contains {nonapproved_count} non-approved entries."
        )
    approved = manifest_rows
    for row in approved:
        split = row["split"].strip()
        if split not in VALID_SPLITS:
            errors.append(f"Invalid split {split!r} in manifest.")
            continue

        clean_path = Path(row["clean_path"].strip())
        image_name = clean_path.name
        label_name = f"{clean_path.stem}.txt"
        key = (split, clean_path.stem)
        if key in seen_destinations:
            errors.append(f"Duplicate image/label basename in {split}: {key[1]}")
            continue
        seen_destinations.add(key)

        image_path = dataset / split / "images" / image_name
        label_path = dataset / split / "labels" / label_name
        if not image_path.is_file():
            errors.append(f"Missing copied image: {image_path}")
            continue
        counts[split] += 1

        annotation_status = row["annotation_status"].strip()
        if annotation_status not in {"empty_label_required", "bounding_box_pending"}:
            errors.append(
                f"Unknown annotation status {annotation_status!r} for {image_name}"
            )
            continue

        if not label_path.is_file():
            if annotation_status == "bounding_box_pending" and args.allow_unannotated:
                unannotated_images += 1
            else:
                errors.append(f"Missing label file: {label_path}")
            continue

        content = label_path.read_text(encoding="utf-8").strip()
        if annotation_status == "empty_label_required":
            if content:
                errors.append(f"Negative label must be empty: {label_path}")
            continue
        if not content:
            if args.allow_unannotated:
                unannotated_images += 1
            else:
                errors.append(f"Positive label is empty: {label_path}")
            continue

        labeled_images += 1
        category_class = expected_class(row["category"].strip())
        if category_class is None:
            errors.append(
                f"Unsupported positive category {row['category']!r} for {image_name}"
            )
            continue
        multi_bill_value = row["is_multi_bill"].strip().lower()
        if multi_bill_value not in {"true", "false"}:
            errors.append(
                f"Invalid is_multi_bill value {row['is_multi_bill']!r} "
                f"for {image_name}"
            )
            continue
        allowed_classes = (
            {0, 1}
            if multi_bill_value == "true"
            else {category_class}
        )
        for line in content.splitlines():
            errors.extend(validate_box(line, label_path, allowed_classes))
            parts = line.split()
            if parts and parts[0] in {"0", "1"}:
                class_box_counts[split][int(parts[0])] += 1

    if not args.allow_unannotated:
        for split in VALID_SPLITS:
            for class_id in (0, 1):
                if class_box_counts[split][class_id] == 0:
                    class_name = "FC" if class_id == 0 else "USD"
                    errors.append(
                        f"{split} split has no boxes for class {class_id} "
                        f"({class_name})."
                    )

    if errors:
        print("[ERREUR] Stage 3 validation failed:")
        for error in errors[:100]:
            print(f"- {error}")
        if len(errors) > 100:
            print(f"- ... and {len(errors) - 100} more")
        return 1

    print("Stage 3 YOLO layout is valid.")
    for split in VALID_SPLITS:
        print(f"{split}: {counts[split]} images")
    print(f"Positive images with boxes: {labeled_images}")
    print(f"Positive images still unannotated: {unannotated_images}")
    for split in VALID_SPLITS:
        print(
            f"{split} boxes: FC={class_box_counts[split][0]} "
            f"USD={class_box_counts[split][1]}"
        )
    if unannotated_images:
        print("Annotation is not complete; these images must not be used for training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
