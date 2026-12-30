from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_ENABLED = True
except ImportError:
    HEIF_ENABLED = False


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HEIC_EXTS = {".heic", ".heif"}
PDF_EXTS = {".pdf"}


def positive_dpi(value: str) -> int:
    dpi = int(value)
    if dpi <= 0:
        raise argparse.ArgumentTypeError("le DPI doit etre strictement positif")
    return dpi


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def blur_score_laplacian(img_path: Path) -> float | None:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def infer_currency_hint(relative_parts: Iterable[str]) -> str:
    joined = " ".join(p.lower() for p in relative_parts)
    if "sans_billet" in joined:
        return "SANS_BILLET"
    if "fc" in joined:
        return "FC"
    if "$" in joined or "usd" in joined:
        return "USD"
    return "UNKNOWN_OR_UNSORTED"


def convert_pdf(pdf_path: Path, out_dir: Path, dpi: int = 200) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / pdf_path.stem
    for stale_page in out_dir.glob(f"{pdf_path.stem}-*.jpg"):
        stale_page.unlink()

    if shutil.which("pdftoppm"):
        cmd = [
            "pdftoppm",
            "-jpeg",
            "-r",
            str(dpi),
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(cmd, check=True)
        return sorted(out_dir.glob(f"{pdf_path.stem}-*.jpg"))

    raise RuntimeError(
        f"pdftoppm introuvable dans le PATH ; impossible de convertir {pdf_path}"
    )


def convert_heic_to_jpg(heic_path: Path, out_jpg: Path) -> Path:
    if not HEIF_ENABLED:
        raise RuntimeError(
            "pillow-heif non installé ; lance : pip install pillow-heif"
        )
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(heic_path) as im:
        rgb = im.convert("RGB")
        rgb.save(out_jpg, format="JPEG", quality=95)
    return out_jpg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit et conversion du dataset brut (lecture seule sur projet_fac)."
    )
    parser.add_argument("--fac-dir", type=Path, default=Path("projet_fac"))
    parser.add_argument(
        "--out-converted", type=Path, default=Path("data/interim/converted")
    )
    parser.add_argument(
        "--report-csv", type=Path, default=Path("data/interim/audit_inventory.csv")
    )
    parser.add_argument("--dpi", type=positive_dpi, default=200)
    args = parser.parse_args()

    sources = [
        ("DATASET_ETUDIANTS", args.fac_dir / "DATASET_ETUDIANTS"),
        ("projet_de_billet", args.fac_dir / "projet de billet"),
    ]

    rows: list[dict[str, object]] = []
    seen_hashes: dict[str, str] = {}
    imported_copies_skipped = 0

    for source_name, root in sources:
        if not root.exists():
            print(f"[WARN] Dossier absent : {root}")
            continue

        for src_path in sorted(root.rglob("*")):
            if not src_path.is_file():
                continue
            if (
                source_name == "DATASET_ETUDIANTS"
                and src_path.name.upper().startswith("PROJET_BILLET_")
            ):
                imported_copies_skipped += 1
                continue

            ext = src_path.suffix.lower()
            rel_parts = src_path.relative_to(root).parts
            currency_hint = infer_currency_hint((source_name, *rel_parts))
            dest_subdir = args.out_converted / source_name / Path(*rel_parts[:-1])

            produced_files: list[Path] = []
            status = "raw_only"

            try:
                if ext in IMAGE_EXTS:
                    dest_subdir.mkdir(parents=True, exist_ok=True)
                    out_img = dest_subdir / src_path.name
                    if not out_img.exists():
                        shutil.copy2(src_path, out_img)
                    produced_files = [out_img]
                    status = "copied"
                elif ext in HEIC_EXTS:
                    out_img = dest_subdir / f"{src_path.stem}.jpg"
                    if not out_img.exists():
                        convert_heic_to_jpg(src_path, out_img)
                    produced_files = [out_img]
                    status = "converted_heic"
                elif ext in PDF_EXTS:
                    pdf_out_dir = dest_subdir / src_path.stem
                    produced_files = convert_pdf(src_path, pdf_out_dir, dpi=args.dpi)
                    status = f"converted_pdf_pages_{len(produced_files)}"
                else:
                    status = f"ignored_ext_{ext}"
            except Exception as exc:
                status = f"error: {exc}"

            for out_file in produced_files or [src_path]:
                file_hash = sha256_file(out_file)
                dup_of = seen_hashes.get(file_hash, "")
                if not dup_of:
                    seen_hashes[file_hash] = str(out_file)

                blur_var = (
                    blur_score_laplacian(out_file)
                    if out_file.suffix.lower() in IMAGE_EXTS
                    else None
                )
                width, height = "", ""
                if out_file.suffix.lower() in IMAGE_EXTS:
                    with Image.open(out_file) as im:
                        width, height = im.size

                rows.append(
                    {
                        "source": source_name,
                        "source_path": str(src_path),
                        "output_path": str(out_file),
                        "currency_hint": currency_hint,
                        "status": status,
                        "width": width,
                        "height": height,
                        "blur_laplacian": round(blur_var, 2) if blur_var is not None else "",
                        "sha256": file_hash[:16],
                        "duplicate_of": dup_of,
                    }
                )

    args.report_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source",
        "source_path",
        "output_path",
        "currency_hint",
        "status",
        "width",
        "height",
        "blur_laplacian",
        "sha256",
        "duplicate_of",
    ]
    with args.report_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    dups = sum(1 for r in rows if r["duplicate_of"])
    errors = sum(1 for r in rows if str(r["status"]).startswith("error:"))
    print(f"Audit terminé : {total} entrées, {dups} doublons exacts, {errors} erreurs.")
    print(
        "Copies PROJET_BILLET_ ignorées (sources déjà auditées dans "
        f"'projet de billet') : {imported_copies_skipped}."
    )
    print(f"Rapport CSV : {args.report_csv}")


if __name__ == "__main__":
    main()