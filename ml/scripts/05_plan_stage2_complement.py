#!/usr/bin/env python3
"""
Build a reproducible Stage 2 dataset inventory and collection plan.

Only rows explicitly approved in cleaning_metadata.csv are counted. Rows
left pending or rejected are never used as training images.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze approved images and plan Stage 2 data collection."
    )
    parser.add_argument(
        "--config",
        default="configs/stage2.yaml",
        help="Stage 2 YAML configuration.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def as_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)

    metadata_path = Path(config["clean_metadata"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    approved = [row for row in rows if row["review_status"].strip() == "approved"]
    pending = [row for row in rows if row["review_status"].strip() == "pending"]
    rejected = [row for row in rows if row["review_status"].strip() == "rejected"]

    category_counts = Counter(row["category"].strip() for row in approved)
    source_counts = Counter(row["source_dataset"].strip() for row in approved)
    series_counts = Counter(row["series_id"].strip() for row in approved)

    attribute_counts = {
        "multi_bill": sum(as_bool(row["is_multi_bill"]) for row in approved),
        "sans_bill": sum(as_bool(row["is_sans_bill"]) for row in approved),
        "worn": sum(as_bool(row["is_worn"]) for row in approved),
        "folded": sum(as_bool(row["is_folded"]) for row in approved),
        "cut": sum(as_bool(row["is_cut"]) for row in approved),
    }

    inventory_path = output_dir / "approved_inventory.csv"
    fieldnames = [
        "category",
        "approved_count",
        "datasource_count",
        "series_count",
        "multi_bill",
        "worn",
        "folded",
        "cut",
        "status",
    ]

    category_series: dict[str, set[str]] = defaultdict(set)
    category_attributes: dict[str, Counter] = defaultdict(Counter)
    for row in approved:
        category = row["category"].strip()
        category_series[category].add(row["series_id"].strip())
        for attribute in ("is_multi_bill", "is_worn", "is_folded", "is_cut"):
            if as_bool(row[attribute]):
                category_attributes[category][attribute] += 1

    target_categories = list(dict.fromkeys(
        config.get("known_categories", [])
        + sorted(category for category in category_counts if category not in {
            "SANS_BILLET", "UNKNOWN_OR_UNSORTED"
        })
    ))

    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for category in target_categories:
            count = category_counts[category]
            if category == "SANS_BILLET":
                status = "required" if count < 50 else "covered"
            else:
                status = "missing" if count == 0 else ("weak" if count < 20 else "covered")
            writer.writerow({
                "category": category,
                "approved_count": count,
                "datasource_count": len({
                    row["source_dataset"].strip()
                    for row in approved
                    if row["category"].strip() == category
                    and row["source_dataset"].strip()
                }),
                "series_count": len(category_series[category]),
                "multi_bill": category_attributes[category]["is_multi_bill"],
                "worn": category_attributes[category]["is_worn"],
                "folded": category_attributes[category]["is_folded"],
                "cut": category_attributes[category]["is_cut"],
                "status": status,
            })

    summary_path = output_dir / "stage2_summary.md"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# Stage 2 - Dataset complement audit\n\n")
        handle.write("## Current approved dataset\n\n")
        handle.write(f"- Approved entries: {len(approved)}\n")
        handle.write(f"- Pending entries: {len(pending)}\n")
        handle.write(f"- Rejected entries: {len(rejected)}\n")
        handle.write(f"- Exact categories: {len(category_counts)}\n")
        handle.write(f"- Multi-bill images: {attribute_counts['multi_bill']}\n")
        handle.write(f"- Worn images: {attribute_counts['worn']}\n")
        handle.write(f"- Folded images: {attribute_counts['folded']}\n")
        handle.write(f"- Cut-border images: {attribute_counts['cut']}\n\n")
        handle.write("## Collection gaps\n\n")
        handle.write("| Category | Approved | Status |\n")
        handle.write("|---|---:|---|\n")
        for category in target_categories:
            count = category_counts[category]
            if category == "SANS_BILLET":
                status = "required" if count < 50 else "covered"
            else:
                status = "missing" if count == 0 else ("weak" if count < 20 else "covered")
            handle.write(f"| {category} | {count} | {status} |\n")
        handle.write("\n## Sources\n\n")
        for source, count in sorted(source_counts.items()):
            handle.write(f"- {source}: {count}\n")
        handle.write("\n## OOD rule\n\n")
        handle.write(
            "OOD images never enter known-currency training. ZAR and EUR are "
            "planned for threshold development; ZMW is reserved for the "
            "unseen-currency test. Keep physical lots separate between "
            "development and test, and retain the source/license note.\n"
        )

    ood_raw_dir = Path(config["ood_raw_dir"])
    ood_dev_dir = Path(config["ood_dev_dir"])
    ood_test_dir = Path(config["ood_test_dir"])
    ood_raw_dir.mkdir(parents=True, exist_ok=True)
    ood_dev_dir.mkdir(parents=True, exist_ok=True)
    ood_test_dir.mkdir(parents=True, exist_ok=True)

    ood_manifest = output_dir / "ood_manifest.csv"
    with ood_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "currency",
                "path",
                "role",
                "review_status",
                "source_note",
            ],
        )
        writer.writeheader()
        test_only_categories = set(config.get("ood_test_only_categories", []))
        for currency in config.get("ood_categories", []):
            test_only = currency in test_only_categories
            writer.writerow({
                "currency": currency,
                "path": str(
                    (ood_test_dir if test_only else ood_dev_dir) / currency
                ),
                "role": "test_only" if test_only else "threshold_calibration",
                "review_status": "pending",
                "source_note": (
                    "Keep this currency and physical lots out of development."
                    if test_only
                    else "Use licensed/original lots; do not duplicate test lots."
                ),
            })

    print(f"Approved inventory: {inventory_path}")
    print(f"Stage 2 summary: {summary_path}")
    print(f"OOD manifest: {ood_manifest}")
    print(f"Approved: {len(approved)} | pending: {len(pending)} | rejected: {len(rejected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
