from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import yaml
from PIL import Image, ImageFile, UnidentifiedImageError


METADATA_FIELDS = [
    "source_path",
    "clean_path",
    "source_dataset",
    "category",
    "series_id",
    "scene_group_id",
    "quality_status",
    "duplicate_of",
    "is_multi_bill",
    "is_sans_bill",
    "is_worn",
    "is_folded",
    "is_cut",
    "is_blurry",
    "rejection_reason",
    "review_status",
    "reviewed_by",
    "width",
    "height",
    "blur_score",
    "sha256",
]

SUMMARY_FIELDS = [
    "category",
    "before_count",
    "approved",
    "pending",
    "exact_duplicates",
    "unreadable",
    "rejected",
    "usable_after",
]

REVIEW_FIELDS = [
    "category",
    "series_id",
    "scene_group_id",
    "is_multi_bill",
    "is_sans_bill",
    "is_worn",
    "is_folded",
    "is_cut",
    "rejection_reason",
    "review_status",
    "reviewed_by",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and inventory the cleaned dataset without modifying projet_fac."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/cleaning.yaml"))
    parser.add_argument("--fac-dir", type=Path, default=None)
    parser.add_argument("--audit-csv", type=Path, default=None)
    parser.add_argument("--clean-dir", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove only the cleaning output directories before rebuilding.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration absent : {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def laplacian_score(path: Path) -> float | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def image_dimensions(path: Path) -> tuple[int | str, int | str]:
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, UnidentifiedImageError):
        return "", ""


def infer_category(source_dataset: str, source_path: str) -> str:
    path_text = source_path.lower()

    if "sans_billet" in path_text or "sans billet" in path_text:
        return "SANS_BILLET"

    if source_dataset == "DATASET_ETUDIANTS":
        folder_categories = {
            "1$": "1USD",
            "1USD": "1USD",
            "5$": "5USD",
            "5USD": "5USD",
            "10$": "10USD",
            "10USD": "10USD",
            "20$": "20USD",
            "20USD": "20USD",
            "50$": "50USD",
            "50USD": "50USD",
            "100$": "100USD",
            "100USD": "100USD",
            "50FC": "50FC",
            "100FC": "100FC",
            "200FC": "200FC",
            "500FC": "500FC",
            "1000FC": "1000FC",
            "5000FC": "5000FC",
            "10000FC": "10000FC",
            "20000FC": "20000FC",
        }
        for part in reversed(Path(source_path).parts[:-1]):
            category = folder_categories.get(part.strip().upper())
            if category:
                return category
        return "UNKNOWN_OR_UNSORTED"

    return "UNKNOWN_OR_UNSORTED"


def timestamp_from_filename(path: Path) -> datetime | None:
    stem = path.stem
    try:
        return datetime.strptime(stem[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def assign_series(rows: list[dict[str, object]], gap_seconds: int) -> None:
    project_rows: dict[str, list[tuple[int, dict[str, object]]]] = defaultdict(list)

    for index, row in enumerate(rows):
        source_path = Path(str(row["source_path"]))
        timestamp = timestamp_from_filename(source_path)
        if str(row["source_dataset"]) == "projet_de_billet" and timestamp:
            project_rows[str(source_path.parent)].append((index, row))

    series_counter = 0
    for source_rows in project_rows.values():
        source_rows.sort(key=lambda item: timestamp_from_filename(Path(str(item[1]["source_path"]))) or datetime.min)
        previous: datetime | None = None
        current_series = ""
        for _, row in source_rows:
            timestamp = timestamp_from_filename(Path(str(row["source_path"])))
            if timestamp is None:
                current_series = ""
                row["series_id"] = ""
                continue
            if previous is None or (timestamp - previous).total_seconds() > gap_seconds:
                series_counter += 1
                current_series = f"series_{series_counter:03d}"
            row["series_id"] = current_series
            previous = timestamp


def safe_clean_destination(clean_dir: Path, category: str, source_path: Path, audit_output: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", category):
        raise ValueError(f"Nom de catégorie invalide pour un dossier : {category!r}")
    output = Path(audit_output)
    filename = output.name
    return clean_dir / category / filename


def load_audit_rows(audit_csv: Path) -> list[dict[str, str]]:
    if not audit_csv.exists():
        raise FileNotFoundError(f"Rapport d'audit absent : {audit_csv}")
    with audit_csv.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_metadata(config: dict, args: argparse.Namespace) -> int:
    fac_dir = args.fac_dir or Path(config["raw_fac_dir"])
    audit_csv = args.audit_csv or Path(config["audit_csv"])
    clean_dir = args.clean_dir or Path(config["clean_dir"])
    report_dir = args.report_dir or Path(config["report_dir"])
    blur_threshold = float(config["blur_threshold"])
    gap_seconds = int(config["series_window_seconds"])

    if not fac_dir.exists():
        raise FileNotFoundError(f"Dossier source absent : {fac_dir}")

    metadata_csv = report_dir / "cleaning_metadata.csv"
    previous_reviews: dict[str, dict[str, str]] = {}
    if metadata_csv.exists():
        with metadata_csv.open("r", newline="", encoding="utf-8") as f:
            previous_reviews = {
                row["source_path"]: row
                for row in csv.DictReader(f)
                if row.get("source_path")
            }

    clean_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.force:
        if clean_dir.exists():
            shutil.rmtree(clean_dir)
        if report_dir.exists():
            shutil.rmtree(report_dir)
        clean_dir.parent.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = load_audit_rows(audit_csv)
    metadata: list[dict[str, object]] = []
    seen_hashes: dict[str, str] = {}
    before_counts: Counter[str] = Counter()
    duplicate_counts: Counter[str] = Counter()
    unreadable_counts: Counter[str] = Counter()
    review_counts: Counter[str] = Counter()

    for audit_row in audit_rows:
        source_path_text = audit_row["source_path"]
        output_path_text = audit_row["output_path"]
        source_path = Path(source_path_text)
        output_path = Path(output_path_text)

        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path

        source_dataset = str(audit_row["source"])
        category = infer_category(source_dataset, source_path_text)

        row: dict[str, object] = {
            "source_path": str(source_path),
            "clean_path": "",
            "source_dataset": source_dataset,
            "category": category,
            "series_id": "",
            "scene_group_id": "",
            "quality_status": "",
            "duplicate_of": "",
            "is_multi_bill": "",
            "is_sans_bill": "true" if category == "SANS_BILLET" else "false",
            "is_worn": "",
            "is_folded": "",
            "is_cut": "",
            "is_blurry": "false",
            "rejection_reason": "",
            "review_status": "pending",
            "reviewed_by": "",
            "width": "",
            "height": "",
            "blur_score": "",
            "sha256": "",
        }
        previous = previous_reviews.get(str(source_path))
        if previous:
            if previous.get("review_status") == "pending" and not previous.get("reviewed_by"):
                for field in ("is_multi_bill", "is_worn", "is_folded", "is_cut"):
                    if previous.get(field) == "false":
                        previous[field] = ""
            for field in REVIEW_FIELDS:
                value = previous.get(field, "")
                if value:
                    row[field] = value

        category = str(row["category"])
        row["is_sans_bill"] = "true" if category == "SANS_BILLET" else "false"
        before_counts[category] += 1
        if row["review_status"] not in {"pending", "approved", "rejected"}:
            raise ValueError(
                f"Statut de revue invalide pour {source_path}: {row['review_status']!r}"
            )
        if row["review_status"] == "approved" and category == "UNKNOWN_OR_UNSORTED":
            raise ValueError(
                f"Une catégorie doit être confirmée avant approbation : {source_path}"
            )
        if row["review_status"] == "rejected" and row["rejection_reason"] not in {
            "duplicate",
            "unreadable",
            "wrong_category",
            "wrong_object",
        }:
            raise ValueError(
                f"Motif de rejet invalide pour {source_path}: {row['rejection_reason']!r}"
            )
        review_counts[str(row["review_status"])] += 1
        reviewed_status = str(row["review_status"])

        if not output_path.exists():
            row["quality_status"] = "unreadable"
            row["rejection_reason"] = "unreadable"
            row["review_status"] = "rejected"
            unreadable_counts[category] += 1
            review_counts[reviewed_status] -= 1
            review_counts["rejected"] += 1
            metadata.append(row)
            continue

        try:
            full_hash = sha256_file(output_path)
        except OSError:
            row["quality_status"] = "unreadable"
            row["rejection_reason"] = "unreadable"
            row["review_status"] = "rejected"
            unreadable_counts[category] += 1
            review_counts[reviewed_status] -= 1
            review_counts["rejected"] += 1
            metadata.append(row)
            continue

        row["sha256"] = full_hash
        width, height = image_dimensions(output_path)
        row["width"], row["height"] = width, height

        if width == "" or height == "":
            row["quality_status"] = "unreadable"
            row["rejection_reason"] = "unreadable"
            row["review_status"] = "rejected"
            unreadable_counts[category] += 1
            review_counts[reviewed_status] -= 1
            review_counts["rejected"] += 1
            metadata.append(row)
            continue

        blur_score = laplacian_score(output_path)
        if blur_score is not None:
            row["blur_score"] = round(blur_score, 2)
            row["is_blurry"] = "true" if blur_score < blur_threshold else "false"

        duplicate_of = seen_hashes.get(full_hash)
        if duplicate_of:
            row["quality_status"] = "duplicate"
            row["duplicate_of"] = duplicate_of
            row["rejection_reason"] = "duplicate"
            row["review_status"] = "rejected"
            duplicate_counts[category] += 1
            review_counts[reviewed_status] -= 1
            review_counts["rejected"] += 1
            metadata.append(row)
            continue

        seen_hashes[full_hash] = str(output_path)

        if row["review_status"] == "approved":
            clean_destination = safe_clean_destination(
                clean_dir, str(row["category"]), source_path, output_path_text
            )
            clean_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output_path, clean_destination)
            row["clean_path"] = str(clean_destination)
            row["quality_status"] = "approved"
        elif row["review_status"] == "rejected":
            row["quality_status"] = "rejected"
        else:
            row["quality_status"] = "awaiting_review"
        metadata.append(row)

    assign_series(metadata, gap_seconds)

    for row in metadata:
        if row["scene_group_id"] == "" and row["series_id"]:
            row["scene_group_id"] = str(row["series_id"])

    with metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(metadata)

    rejected = [row for row in metadata if row["review_status"] == "rejected"]
    rejected_csv = report_dir / "rejected_images.csv"
    with rejected_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source_path", "category", "rejection_reason", "duplicate_of", "sha256"],
        )
        writer.writeheader()
        for row in rejected:
            writer.writerow(
                {
                    "source_path": row["source_path"],
                    "category": row["category"],
                    "rejection_reason": row["rejection_reason"],
                    "duplicate_of": row["duplicate_of"],
                    "sha256": row["sha256"],
                }
            )

    pending_csv = report_dir / "pending_review.csv"
    with pending_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=[*METADATA_FIELDS, "review_needed"]
        )
        writer.writeheader()
        for row in metadata:
            review_needed: list[str] = []
            if row["review_status"] == "pending":
                review_needed.append("confirm_category_and_review_status")
            if not row["scene_group_id"]:
                review_needed.append("assign_scene_group")
            if not row["reviewed_by"]:
                review_needed.append("record_reviewer")
            for field in ("is_multi_bill", "is_worn", "is_folded", "is_cut"):
                if row[field] not in {"true", "false"}:
                    review_needed.append(field)
            if review_needed:
                writer.writerow(
                    {
                        **row,
                        "review_needed": ";".join(review_needed),
                    }
                )

    summary_rows: list[dict[str, object]] = []
    all_categories = sorted(before_counts)
    for category in all_categories:
        exact_duplicates = duplicate_counts[category]
        unreadable = unreadable_counts[category]
        category_rows = [row for row in metadata if row["category"] == category]
        summary_rows.append(
            {
                "category": category,
                "before_count": before_counts[category],
                "approved": sum(row["review_status"] == "approved" for row in category_rows),
                "pending": sum(row["review_status"] == "pending" for row in category_rows),
                "exact_duplicates": exact_duplicates,
                "unreadable": unreadable,
                "rejected": sum(row["review_status"] == "rejected" for row in category_rows),
                "usable_after": sum(row["review_status"] == "approved" for row in category_rows),
            }
        )

    summary_csv = report_dir / "cleaning_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Metadata : {metadata_csv}")
    print(f"Rejetés : {rejected_csv}")
    print(f"À revoir : {pending_csv}")
    print(f"Résumé : {summary_csv}")
    print(f"Dataset approuvé : {clean_dir}")
    print(f"Entrées analysées : {len(metadata)}")
    print(f"Approuvées : {review_counts['approved']}")
    print(f"En attente : {review_counts['pending']}")
    print(f"Rejetées : {review_counts['rejected']}")
    print(f"Doublons exacts : {sum(duplicate_counts.values())}")
    print(f"Images illisibles : {sum(unreadable_counts.values())}")
    return len(metadata)


def write_processing_log(config: dict, args: argparse.Namespace) -> None:
    report_dir = args.report_dir or Path(config["report_dir"])
    log_path = report_dir / "processing_log.txt"
    report_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write(f"executed_at={datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"command={' '.join(sys.argv)}\n")
        f.write(f"python={sys.version.split()[0]}\n")
        f.write(f"opencv={cv2.__version__}\n")
        f.write(f"pillow={Image.__version__}\n")
        f.write(f"raw_fac_dir={args.fac_dir or Path(config['raw_fac_dir'])}\n")
        f.write(f"audit_csv={args.audit_csv or Path(config['audit_csv'])}\n")
        f.write(f"clean_dir={args.clean_dir or Path(config['clean_dir'])}\n")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    build_metadata(config, args)
    write_processing_log(config, args)


if __name__ == "__main__":
    main()
