from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageOps, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate visual contact sheets for manual dataset review."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/cleaning.yaml"))
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_metadata(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Metadata absent : {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def text_safe(value: str, limit: int = 42) -> str:
    value = value.replace("_", " ")
    return value if len(value) <= limit else value[: limit - 3] + "..."


def generate_sheet(
    rows: list[dict[str, str]],
    output_path: Path,
    thumb_width: int,
    columns: int,
    thumb_height: int,
) -> None:
    if not rows:
        return

    rows_per_sheet = max(1, columns * 6)
    for sheet_index, start in range_holder(rows, rows_per_sheet):
        sheet_rows = rows[start : start + rows_per_sheet]
        cell_width = thumb_width
        cell_height = thumb_height + 82
        width = columns * cell_width
        height = ((len(sheet_rows) + columns - 1) // columns) * cell_height
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)

        for item_index, row in enumerate(sheet_rows):
            column = item_index % columns
            line = item_index // columns
            x = column * cell_width
            y = line * cell_height
            image_path = Path(row["clean_path"]) if row["clean_path"] else Path(row["source_path"])
            if not image_path.is_absolute():
                image_path = Path.cwd() / image_path

            try:
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((thumb_width - 12, thumb_height - 12))
                    centered_x = x + (thumb_width - image.width) // 2
                    centered_y = y + (thumb_height - image.height) // 2
                    canvas.paste(image, (centered_x, centered_y))
            except Exception as exc:
                draw.text((x + 8, y + 30), f"ERREUR: {type(exc).__name__}", fill="red")

            source_name = text_safe(Path(str(row["source_path"])).name)
            series = text_safe(str(row["series_id"]) or "no-series")
            status = text_safe(str(row["quality_status"]))
            draw.text((x + 6, y + thumb_height + 4), source_name, fill="black")
            draw.text((x + 6, y + thumb_height + 24), series, fill="black")
            draw.text((x + 6, y + thumb_height + 44), status, fill="black")

        sheet_number = sheet_index + 1
        final_path = output_path.with_name(
            f"{output_path.stem}_sheet_{sheet_number:02d}{output_path.suffix}"
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(final_path, quality=90)
        print(f"Planche : {final_path}")


def range_holder(rows: list[dict[str, str]], size: int):
    for start in range(0, len(rows), size):
        yield start // size, start


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    metadata_path = args.metadata or Path(config["report_dir"]) / "cleaning_metadata.csv"
    output_dir = args.output or Path(config["report_dir"]) / "contact_sheets"

    rows = load_metadata(metadata_path)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        series_id = row["series_id"].strip()
        source_dataset = row["source_dataset"].strip()
        if series_id:
            group = (source_dataset, series_id)
        else:
            group = (source_dataset, row["category"])
        grouped[group].append(row)

    thumb_width = int(config["contact_sheet_thumb_width"])
    columns = int(config["contact_sheet_columns"])
    thumb_height = int(config["contact_sheet_thumb_height"])

    for (source_dataset, group_name), group_rows in sorted(grouped.items()):
        safe_source = source_dataset.replace("/", "_").replace("$", "USD")
        safe_group = group_name.replace("/", "_").replace("$", "USD")
        output_path = output_dir / safe_source / safe_group / f"{safe_group}.jpg"
        generate_sheet(group_rows, output_path, thumb_width, columns, thumb_height)

    print(f"Planche(s) créée(s) dans : {output_dir}")


if __name__ == "__main__":
    main()
