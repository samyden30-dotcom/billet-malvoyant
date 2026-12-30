#!/usr/bin/env python3
"""Build a YOLO folder structure from the approved Stage 3 manifest."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


VALID_SPLITS = {"train", "val", "test"}
REQUIRED_FIELDS = {
    "clean_path",
    "category",
    "split",
    "annotation_status",
    "review_status",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy approved images into train/val/test YOLO folders."
    )
    parser.add_argument("--manifest", default="data/stage3/annotation_manifest.csv")
    parser.add_argument("--output", default="data/dataset_yolo")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove and rebuild the resolved output directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()
    manifest_path = Path(args.manifest).resolve()
    output_dir = Path(args.output).resolve()

    if output_dir == project_root or project_root not in output_dir.parents:
        raise ValueError("Refusing to use an output directory outside the project.")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"Manifest is missing fields: {sorted(missing_fields)}")
        rows = list(reader)

    nonapproved_count = sum(
        row["review_status"].strip() != "approved"
        for row in rows
    )
    if nonapproved_count:
        raise ValueError(
            f"Stage 3 manifest must contain approved rows only; "
            f"found {nonapproved_count} non-approved entries."
        )
    approved_rows = rows
    destinations: set[tuple[str, str]] = set()
    sources: list[tuple[dict[str, str], Path, Path]] = []

    for row in approved_rows:
        split = row["split"].strip()
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r} in manifest.")
        status = row["annotation_status"].strip()
        category = row.get("category", "").strip()
        if status not in {"empty_label_required", "bounding_box_pending"}:
            raise ValueError(
                f"Invalid annotation status {status!r} for {row['clean_path']}"
            )
        if (category == "SANS_BILLET") != (status == "empty_label_required"):
            raise ValueError(
                f"Annotation status does not match category {category!r} "
                f"for {row['clean_path']}"
            )

        source = Path(row["clean_path"].strip())
        if not source.is_absolute():
            source = project_root / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Approved clean image not found: {source}")
        if project_root not in source.parents:
            raise ValueError(f"Image source is outside the project: {source}")

        key = (split, source.stem)
        if key in destinations:
            raise ValueError(
                f"Duplicate image/label basename in {split}: {source.stem}"
            )
        destinations.add(key)
        sources.append((row, source, output_dir / split / "images" / source.name))

    if output_dir.exists():
        if not args.force:
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"{output_dir} is not empty. Use --force to rebuild it."
                )
        else:
            shutil.rmtree(output_dir)

    copied = 0
    negative_labels = 0
    for row, source, destination in sources:
        destination.parent.mkdir(parents=True, exist_ok=True)
        label_dir = output_dir / row["split"].strip() / "labels"
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

        if row["annotation_status"].strip() == "empty_label_required":
            (label_dir / f"{source.stem}.txt").write_text("", encoding="utf-8")
            negative_labels += 1
        copied += 1

    report = output_dir / "build_report.txt"
    report.write_text(
        "\n".join(
            (
                f"manifest={manifest_path}",
                f"approved_images={copied}",
                f"negative_empty_labels={negative_labels}",
                f"positive_annotations_pending={copied - negative_labels}",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"YOLO layout: {output_dir}")
    print(f"Approved images copied: {copied}")
    print(f"Empty labels created for SANS_BILLET: {negative_labels}")
    print(f"Positive images still requiring boxes: {copied - negative_labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
