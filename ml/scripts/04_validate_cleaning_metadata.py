from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


VALID_STATUSES = {"pending", "approved", "rejected"}
VALID_REASONS = {"duplicate", "unreadable", "wrong_category", "wrong_object"}
BOOLEAN_FIELDS = [
    "is_multi_bill",
    "is_sans_bill",
    "is_worn",
    "is_folded",
    "is_cut",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether the cleaning metadata is ready for the next project stage."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/cleaning/cleaning_metadata.csv"),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error if any row is incomplete or still pending.",
    )
    return parser.parse_args()


def validate(
    metadata_path: Path,
) -> tuple[int, int, Counter[str], list[str]]:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Fichier de métadonnées absent : {metadata_path}")

    with metadata_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {
            "source_path",
            "clean_path",
            "category",
            "scene_group_id",
            "is_multi_bill",
            "is_sans_bill",
            "is_worn",
            "is_folded",
            "is_cut",
            "rejection_reason",
            "review_status",
            "reviewed_by",
        }
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Colonnes absentes dans {metadata_path}: {', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    issues: list[str] = []
    statuses: Counter[str] = Counter()

    for line_number, row in enumerate(rows, start=2):
        source = row["source_path"]
        status = row["review_status"]
        statuses[status] += 1

        if status not in VALID_STATUSES:
            issues.append(f"Ligne {line_number}: statut invalide {status!r} ({source})")
            continue

        if status == "pending":
            continue

        if not row["reviewed_by"].strip():
            issues.append(f"Ligne {line_number}: reviewed_by vide ({source})")
        if not row["scene_group_id"].strip():
            issues.append(f"Ligne {line_number}: scene_group_id vide ({source})")

        if status == "rejected":
            if row["rejection_reason"] not in VALID_REASONS:
                issues.append(
                    f"Ligne {line_number}: motif de rejet invalide "
                    f"{row['rejection_reason']!r} ({source})"
                )
            if row["clean_path"].strip():
                issues.append(f"Ligne {line_number}: un rejet a un clean_path ({source})")
            continue

        if not row["category"].strip() or row["category"] == "UNKNOWN_OR_UNSORTED":
            issues.append(f"Ligne {line_number}: catégorie non confirmée ({source})")
        if row["rejection_reason"].strip():
            issues.append(f"Ligne {line_number}: une ligne approuvée a un motif de rejet ({source})")
        if not row["clean_path"].strip():
            issues.append(f"Ligne {line_number}: clean_path vide pour une ligne approuvée ({source})")

        for field in BOOLEAN_FIELDS:
            if row[field] not in {"true", "false"}:
                issues.append(f"Ligne {line_number}: {field} doit être true ou false ({source})")

        expected_no_bill = "true" if row["category"] == "SANS_BILLET" else "false"
        if row["is_sans_bill"] != expected_no_bill:
            issues.append(
                f"Ligne {line_number}: is_sans_bill ne correspond pas à category ({source})"
            )

        clean_path = Path(row["clean_path"])
        if not clean_path.is_absolute():
            clean_path = Path.cwd() / clean_path
        if not clean_path.is_file():
            issues.append(f"Ligne {line_number}: fichier approuvé introuvable ({clean_path})")

    return len(rows), len(issues), statuses, issues


def main() -> None:
    args = parse_args()
    total, issue_count, statuses, issues = validate(args.metadata)
    pending = statuses["pending"]

    print(f"Entrées : {total}")
    print(f"Statuts : {dict(statuses)}")
    print(f"À compléter : {issue_count}")
    for issue in issues[:20]:
        print(f"[ERREUR] {issue}")
    if len(issues) > 20:
        print(f"... et {len(issues) - 20} autre(s) problème(s)")

    if pending:
        print(f"[EN ATTENTE] {pending} entrée(s) n'ont pas encore été décidées.")

    if args.strict and (issue_count or pending):
        raise SystemExit(1)

    if not issue_count and not pending:
        print("Étape 1 validée : les métadonnées sont prêtes pour la suite.")


if __name__ == "__main__":
    main()
