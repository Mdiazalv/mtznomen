from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
DEFAULT_HEADERS = [
    "product_index",
    "bulk_type",
    "folios",
    "splits_bulk",
    "quantity",
    "product_number",
]
EXPECTED_COLUMN_RATIOS = [0.11, 0.08, 0.26, 0.11, 0.15, 0.29]


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int

    @property
    def bbox(self) -> list[int]:
        return [self.x, self.y, self.width, self.height]


def lazy_imports() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "Faltan dependencias. Instala primero: "
            "python3 -m pip install -r mtzgnom/requirements.txt"
        ) from exc

    return cv2, np


def easyocr_gpu_setting(mode: str) -> bool | str:
    if mode == "cpu":
        return False
    if mode == "gpu":
        return True

    try:
        import torch
    except ImportError:
        return False

    return bool(torch.cuda.is_available() or torch.backends.mps.is_available())


def paddle_device_setting(mode: str) -> str:
    if mode == "cpu":
        return "cpu"
    if mode == "gpu":
        return "gpu:0"

    try:
        import paddle
    except ImportError:
        return "cpu"

    return "gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu"


def load_ocr_engine(engine: str, lang: str, easyocr_langs: str, ocr_gpu: str) -> dict[str, Any]:
    if engine == "none":
        return {"name": "none", "reader": None, "enabled": False}

    if engine == "easyocr":
        warnings.filterwarnings(
            "ignore",
            message=".*pin_memory.*",
            category=UserWarning,
        )
        try:
            import easyocr
        except ImportError as exc:
            raise SystemExit(
                "EasyOCR no esta instalado. Instala el OCR con modelo asi:\n"
                "python3 -m pip install -r mtzgnom/requirements.txt"
            ) from exc

        langs = [value.strip() for value in easyocr_langs.split(",") if value.strip()]
        return {
            "name": "easyocr",
            "reader": easyocr.Reader(langs or ["en"], gpu=easyocr_gpu_setting(ocr_gpu)),
            "langs": langs or ["en"],
            "enabled": True,
        }

    if engine == "paddleocr":
        warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
        warnings.filterwarnings("ignore", message=".*No ccache found.*")
        cache_dir = Path(__file__).resolve().parent / "paddle_cache"
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir))
        os.environ.setdefault("PADDLEX_HOME", str(cache_dir))

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise SystemExit(
                "PaddleOCR no esta instalado. Instala el OCR avanzado asi:\n"
                "python3 -m pip install paddleocr paddlepaddle"
            ) from exc

        device = paddle_device_setting(ocr_gpu)
        paddle_kwargs = {
            "lang": "en",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": device,
        }
        try:
            reader = PaddleOCR(**paddle_kwargs)
            try:
                import paddle

                actual_device = paddle.device.get_device()
            except Exception:
                actual_device = device
        except Exception:
            if device == "cpu":
                raise
            paddle_kwargs["device"] = "cpu"
            reader = PaddleOCR(**paddle_kwargs)
            actual_device = "cpu (paddle gpu unavailable)"

        return {
            "name": "paddleocr",
            "reader": reader,
            "device": actual_device,
            "enabled": True,
        }

    if engine == "hybrid":
        easyocr_engine = load_ocr_engine("easyocr", lang, easyocr_langs, ocr_gpu)
        paddle_engine = load_ocr_engine("paddleocr", lang, easyocr_langs, ocr_gpu)
        return {
            "name": "hybrid",
            "easyocr": easyocr_engine,
            "paddleocr": paddle_engine,
            "reader": easyocr_engine["reader"],
            "enabled": True,
        }

    raise SystemExit(f"Motor OCR no soportado: {engine}")


def ocr_device_name(ocr_engine: dict[str, Any]) -> str:
    if ocr_engine["name"] == "hybrid":
        return (
            f"easyocr:{ocr_device_name(ocr_engine['easyocr'])}"
            f"+paddleocr:{ocr_device_name(ocr_engine['paddleocr'])}"
        )
    if ocr_engine["name"] == "paddleocr":
        return ocr_engine.get("device", "cpu")
    return getattr(ocr_engine.get("reader"), "device", "none")


def list_input_images(paths: list[str]) -> list[Path]:
    if paths:
        images = [Path(path).expanduser().resolve() for path in paths]
    else:
        base_dir = Path(__file__).resolve().parent
        images = sorted(
            path
            for path in base_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.name.endswith("_table_mask.png")
        )

    missing = [str(path) for path in images if not path.exists()]
    if missing:
        raise SystemExit(f"No existen estas imagenes: {', '.join(missing)}")

    return images


def cluster_positions(indices: Any, max_gap: int = 8) -> list[int]:
    if len(indices) == 0:
        return []

    clusters: list[list[int]] = [[int(indices[0])]]
    for index in indices[1:]:
        index = int(index)
        if index - clusters[-1][-1] <= max_gap:
            clusters[-1].append(index)
        else:
            clusters.append([index])

    return [round(sum(cluster) / len(cluster)) for cluster in clusters]


def merge_positions(positions: list[int], max_gap: int) -> list[int]:
    if not positions:
        return []
    return cluster_positions(sorted(positions), max_gap=max_gap)


def fill_missing_regular_lines(lines: list[int]) -> list[int]:
    if len(lines) < 4:
        return lines

    gaps = [b - a for a, b in zip(lines, lines[1:]) if b > a]
    regular_gaps = sorted(gap for gap in gaps if 25 <= gap <= 90)
    if not regular_gaps:
        return lines

    median_gap = regular_gaps[len(regular_gaps) // 2]

    while len(lines) > 2 and lines[1] - lines[0] > median_gap * 2.2:
        lines = lines[1:]

    filled = [lines[0]]
    for current_line in lines[1:]:
        previous = filled[-1]
        gap = current_line - previous
        if gap > median_gap * 1.55:
            missing_count = round(gap / median_gap) - 1
            for offset in range(1, max(0, missing_count) + 1):
                filled.append(round(previous + median_gap * offset))
        filled.append(current_line)

    return merge_positions(filled, max_gap=max(6, round(median_gap * 0.20)))


def column_layout_score(cols: list[int], image_width: int) -> float:
    gaps = [right - left for left, right in zip(cols, cols[1:])]
    if len(gaps) != len(DEFAULT_HEADERS):
        return float("inf")

    total = max(1, sum(gaps))
    ratios = [gap / total for gap in gaps]
    score = sum(abs(actual - expected) for actual, expected in zip(ratios, EXPECTED_COLUMN_RATIOS))
    min_allowed = max(35, image_width * 0.035)
    score += sum(2.0 for gap in gaps if gap < min_allowed)
    return score


def normalize_table_columns(cols: list[int], image_width: int) -> list[int]:
    expected_lines = len(DEFAULT_HEADERS) + 1
    if len(cols) <= expected_lines:
        return cols

    normalized = cols[:]
    while len(normalized) > expected_lines:
        candidates = []
        for index in range(1, len(normalized) - 1):
            candidate = normalized[:index] + normalized[index + 1 :]
            candidates.append((column_layout_score(candidate, image_width), index, candidate))
        if not candidates:
            break
        _score, _index, normalized = min(candidates, key=lambda item: item[0])

    return normalized


def detect_hough_lines(gray: Any, cv2: Any, np: Any) -> tuple[list[int], list[int]]:
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=max(80, width // 8),
        maxLineGap=25,
    )
    if lines is None:
        return [], []

    rows: list[int] = []
    cols: list[int] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx = int(x2) - int(x1)
        dy = int(y2) - int(y1)
        length = math.hypot(dx, dy)
        angle = abs(math.degrees(math.atan2(dy, dx)))

        if (angle < 5 or angle > 175) and length > width * 0.25:
            rows.append(round((int(y1) + int(y2)) / 2))
        elif abs(angle - 90) < 5 and length > height * 0.20:
            cols.append(round((int(x1) + int(x2)) / 2))

    return rows, cols


def detect_table_lines(image: Any, cv2: Any, np: Any) -> tuple[list[int], list[int], Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )

    height, width = gray.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, width // 50), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, height // 50)))

    horizontal = cv2.dilate(cv2.erode(binary, horizontal_kernel, iterations=1), horizontal_kernel, iterations=2)
    vertical = cv2.dilate(cv2.erode(binary, vertical_kernel, iterations=1), vertical_kernel, iterations=2)
    table_mask = cv2.bitwise_or(horizontal, vertical)

    row_scores = (horizontal > 0).sum(axis=1)
    col_scores = (vertical > 0).sum(axis=0)

    row_indices = np.where(row_scores > width * 0.18)[0]
    col_indices = np.where(col_scores > height * 0.10)[0]

    morph_rows = cluster_positions(row_indices, max_gap=max(6, height // 220))
    morph_cols = cluster_positions(col_indices, max_gap=max(6, width // 220))
    hough_rows, hough_cols = detect_hough_lines(gray, cv2, np)

    vertical_support = (vertical > 0).sum(axis=1)
    vertical_indices = np.where(vertical_support > 20)[0]
    if len(vertical_indices) > 0:
        table_top = int(vertical_indices[0])
        table_bottom = int(vertical_indices[-1])
    else:
        table_top = 0
        table_bottom = height

    rows = merge_positions(morph_rows + hough_rows, max_gap=max(10, height // 150))
    cols = merge_positions(morph_cols + hough_cols, max_gap=max(12, width // 120))
    rows = [row for row in rows if table_top - 45 <= row <= table_bottom + 45]
    rows = fill_missing_regular_lines(rows)
    cols = normalize_table_columns(cols, width)

    return rows, cols, table_mask


def build_cells(rows: list[int], cols: list[int], image_shape: tuple[int, int, int]) -> list[Cell]:
    height, width = image_shape[:2]
    cells: list[Cell] = []

    for row_index in range(len(rows) - 1):
        top, bottom = rows[row_index], rows[row_index + 1]
        if bottom - top < max(18, height // 80):
            continue

        for col_index in range(len(cols) - 1):
            left, right = cols[col_index], cols[col_index + 1]
            if right - left < max(18, width // 90):
                continue

            margin = 4
            x = max(0, left + margin)
            y = max(0, top + margin)
            w = min(width - x, right - left - margin * 2)
            h = min(height - y, bottom - top - margin * 2)
            cells.append(Cell(row=row_index, col=col_index, x=x, y=y, width=w, height=h))

    return cells


def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = text.replace("|", " ")
    text = text.replace("—", " ")
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    if text and not re.search(r"[A-Za-z0-9]", text):
        return ""
    return text


def prepare_cell_for_ocr(image: Any, cell: Cell, cv2: Any) -> Any:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    inverted = 255 - gray
    height, width = gray.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, width // 3), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, height // 3)))
    horizontal = cv2.dilate(cv2.erode(inverted, horizontal_kernel), horizontal_kernel)
    vertical = cv2.dilate(cv2.erode(inverted, vertical_kernel), vertical_kernel)
    grid_mask = cv2.bitwise_or(horizontal, vertical)
    gray[grid_mask > 0] = 255
    return gray


def prepare_cell_for_model_ocr(image: Any, cell: Cell, cv2: Any) -> Any:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    height, width = crop.shape[:2]
    top = min(max(2, height // 22), max(0, height - 4))
    bottom = max(top + 1, height - max(2, height // 22))
    left = min(max(2, width // 28), max(0, width - 4))
    right = max(left + 1, width - max(2, width // 28))
    crop = crop[top:bottom, left:right]
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def model_ocr_variants(image: Any, cell: Cell, cv2: Any) -> list[Any]:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    height, width = crop.shape[:2]
    variants = []
    for fraction in (0, 0.04, 0.08):
        top = int(height * fraction)
        bottom = height - int(height * fraction)
        left = int(width * fraction)
        right = width - int(width * fraction)
        if bottom <= top or right <= left:
            continue
        trimmed = crop[top:bottom, left:right]
        for scale in (3, 4):
            variants.append(cv2.resize(trimmed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    return variants


def easyocr_allowlist(cell: Cell) -> str | None:
    if cell.row == 0:
        return None
    if cell.col in {0, 1, 2, 4}:
        return "0123456789,."
    if cell.col == 3:
        return "0123456789ABCabc"
    if cell.col == 5:
        return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    return None


def read_easyocr_text(reader: Any, image: Any, allowlist: str | None) -> str:
    kwargs = {"detail": 0, "paragraph": False}
    if allowlist:
        kwargs["allowlist"] = allowlist
    return clean_text(" ".join(reader.readtext(image, **kwargs)))


def best_easyocr_variant_text(image: Any, cell: Cell, cv2: Any, ocr_engine: dict[str, Any], current_text: str) -> str:
    if cell.row == 0 or cell.col not in {0, 2, 4}:
        return current_text

    allowlist = easyocr_allowlist(cell)
    candidates = [current_text]
    for variant in model_ocr_variants(image, cell, cv2):
        text = read_easyocr_text(ocr_engine["reader"], variant, allowlist)
        if text:
            candidates.append(text)

    if cell.col == 4:
        return max(candidates, key=lambda text: len(re.sub(r"\D+", "", text)))

    if current_text:
        return current_text

    for candidate in candidates:
        if re.search(r"\d", candidate):
            return candidate
    return current_text


def repair_numeric_text_with_image(text: str, image: Any, cell: Cell, cv2: Any) -> str:
    return text


def is_blank_ocr_image(gray: Any, cv2: Any) -> bool:
    dark_pixels = cv2.countNonZero(255 - gray)
    total_pixels = gray.shape[0] * gray.shape[1]
    dark_ratio = dark_pixels / total_pixels if total_pixels else 0
    return dark_pixels < 20 or dark_ratio < 0.0015


def ocr_cell(image: Any, cell: Cell, cv2: Any, ocr_engine: dict[str, Any]) -> str:
    if not ocr_engine["enabled"]:
        return ""

    if ocr_engine["name"] == "easyocr":
        crop = prepare_cell_for_model_ocr(image, cell, cv2)
        allowlist = easyocr_allowlist(cell)
        model_text = read_easyocr_text(ocr_engine["reader"], crop, allowlist)
        model_text = best_easyocr_variant_text(image, cell, cv2, ocr_engine, model_text)

        return repair_numeric_text_with_image(model_text, image, cell, cv2)

    if ocr_engine["name"] == "paddleocr":
        crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
        result = ocr_engine["reader"].predict(crop)
        texts = []
        for item in result:
            data = getattr(item, "json", {})
            texts.extend(data.get("res", {}).get("rec_texts", []))
        return repair_numeric_text_with_image(clean_text(" ".join(texts)), image, cell, cv2)

    if ocr_engine["name"] == "hybrid":
        if cell.row == 0:
            return ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if cell.col == 0:
            paddle_text = ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])
            if re.search(r"\d", paddle_text):
                return paddle_text
            return ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if cell.col == 4:
            return ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])

        easy_text = ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if re.search(r"[A-Za-z0-9]", easy_text):
            return easy_text
        return ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])

    return ""


def slug_header(text: str, fallback: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or fallback


def normalize_splits_bulk(value: str) -> str:
    fixed = clean_text(value).upper()
    if not fixed:
        return ""

    fixed = fixed.translate(
        str.maketrans(
            {
                "I": "1",
                "L": "1",
                "|": "1",
                "O": "0",
                "Q": "0",
                "S": "5",
            }
        )
    )
    token = re.sub(r"[^A-Z0-9]+", "", fixed)
    if not token:
        return ""

    match = re.search(r"(\d{1,2})([ABC])", token)
    if match:
        number = int(match.group(1))
        if 0 <= number <= 99:
            return f"{number}{match.group(2)}"
        return ""

    if len(token) >= 2 and token[0].isdigit():
        letter_map = {
            "4": "A",
            "0": "A",
            "8": "B",
            "3": "B",
            "5": "B",
            "6": "C",
        }
        number_part = token[:-1]
        letter_part = token[-1]
        if letter_part in letter_map and number_part.isdigit():
            number = int(number_part)
            if 0 <= number <= 99:
                return f"{number}{letter_map[letter_part]}"

    return ""


def normalize_value(header: str, value: str) -> str:
    value = clean_text(value)
    if not value:
        return ""

    if header in {"product_index", "bulk_type", "folios", "quantity"}:
        fixed = value.translate(
            str.maketrans(
                {
                    "O": "0",
                    "o": "0",
                    "C": "0",
                    "c": "0",
                    "S": "5",
                    "s": "5",
                    "I": "1",
                    "i": "1",
                    "l": "1",
                    "|": "1",
                }
            )
        )
        if header == "quantity" and re.search(r"[,.]", fixed):
            parts = re.split(r"[,.]", fixed, maxsplit=1)
            left = re.sub(r"\D+", "", parts[0])
            right = re.sub(r"\D+", "", parts[1]) if len(parts) > 1 else ""
            if left and right:
                return left + right.ljust(3, "0")[:3]
        digits = re.sub(r"\D+", "", fixed)
        if header == "bulk_type" and len(set(digits)) == 1:
            return digits[:1]
        return digits

    if header == "splits_bulk":
        return normalize_splits_bulk(value)

    if header == "product_number":
        code = re.sub(r"[^A-Za-z0-9]+", "", value)
        digits = re.sub(r"\D+", "", code)
        if len(code) < 4 or len(digits) < 4:
            return ""
        return code.upper()

    return value


def has_useful_record_values(values: dict[str, str]) -> bool:
    non_index_headers = {"bulk_type", "folios", "splits_bulk", "quantity"}
    non_index_count = sum(1 for header in non_index_headers if values.get(header, ""))
    identity_count = sum(1 for header in {"bulk_type", "folios", "splits_bulk"} if values.get(header, ""))
    return non_index_count >= 3 or (
        bool(values.get("product_index")) and identity_count >= 1 and non_index_count >= 2
    )


def repair_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        return records

    for record in records:
        values = record["values"]
        if values.get("splits_bulk"):
            match = re.match(r"^(\d{1,2})[ABC]$", values["splits_bulk"])
            if match and values.get("folios") != match.group(1):
                values["folios"] = match.group(1)

    return records


def validate_record_values(values: dict[str, str]) -> list[str]:
    warnings_list = []
    if not values.get("product_index"):
        warnings_list.append("missing_product_index")
    if not values.get("folios"):
        warnings_list.append("missing_folios")
    if not re.fullmatch(r"\d{1,2}[ABC]", values.get("splits_bulk", "")):
        warnings_list.append("invalid_splits_bulk")
    if not values.get("quantity"):
        warnings_list.append("missing_quantity")
    return warnings_list


def attach_validation_warnings(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for record in records:
        record["validation_warnings"] = validate_record_values(record["values"])
    return records


def write_simple_image_json(output_dir: Path, result: dict[str, Any]) -> str:
    image_path = Path(result["image"])
    horizontal_records = [record["values"] for record in result["records"]]
    validation_warnings = [
        {"row": record["row"], "warnings": record["validation_warnings"]}
        for record in result["records"]
        if record.get("validation_warnings")
    ]
    simple_payload = {
        "image": image_path.name,
        "format": "filas_horizontales_por_product_index",
        "source": result["ocr_engine"],
        "device": result["ocr_device"],
        "columns": DEFAULT_HEADERS,
        "total_rows": len(horizontal_records),
        "filas_horizontales": horizontal_records,
        "validation_warnings": validation_warnings,
    }

    simple_dir = output_dir / "json_por_foto"
    simple_dir.mkdir(parents=True, exist_ok=True)
    simple_path = simple_dir / f"{image_path.stem}_simple.json"
    simple_path.write_text(json.dumps(simple_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(simple_path)


def run_yolo_on_cell(image: Any, cell: Cell, model: Any) -> list[dict[str, Any]]:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    results = model.predict(crop, verbose=False)
    detections: list[dict[str, Any]] = []

    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0])
            xyxy = [float(value) for value in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": names.get(class_id, str(class_id)),
                    "confidence": float(box.conf[0]),
                    "bbox_xyxy": xyxy,
                }
            )

    return detections


def load_yolo_model(model_path: str | None) -> Any | None:
    if not model_path:
        return None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Para usar YOLO instala ultralytics: python3 -m pip install ultralytics"
        ) from exc

    return YOLO(model_path)


def save_cell_crop(output_dir: Path, image_stem: str, image: Any, cell: Cell, cv2: Any) -> str:
    crop_dir = output_dir / "crops" / image_stem
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / f"row_{cell.row:02d}_col_{cell.col:02d}.png"
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    cv2.imwrite(str(crop_path), crop)
    return str(crop_path)


def process_image(
    image_path: Path,
    output_dir: Path,
    ocr_engine: dict[str, Any],
    save_crops: bool,
    yolo_model: Any | None,
) -> dict[str, Any]:
    cv2, np = lazy_imports()
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"No pude abrir la imagen: {image_path}")

    rows, cols, table_mask = detect_table_lines(image, cv2, np)
    cells = build_cells(rows, cols, image.shape)

    if len(rows) < 2 or len(cols) < 2 or not cells:
        raise SystemExit(
            f"No pude detectar una tabla clara en {image_path.name}. "
            "Prueba con una foto mas recta, mejor iluminada o con mas contraste."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    debug_path = output_dir / f"{image_path.stem}_table_mask.png"
    cv2.imwrite(str(debug_path), table_mask)

    cell_items: list[dict[str, Any]] = []
    for cell in cells:
        item: dict[str, Any] = {
            "row": cell.row,
            "col": cell.col,
            "bbox": cell.bbox,
            "text": ocr_cell(image, cell, cv2, ocr_engine),
        }

        if yolo_model is not None:
            item["detections"] = run_yolo_on_cell(image, cell, yolo_model)

        if save_crops:
            item["crop_path"] = save_cell_crop(output_dir, image_path.stem, image, cell, cv2)

        cell_items.append(item)

    max_row = max(cell.row for cell in cells)
    max_col = max(cell.col for cell in cells)
    matrix = [["" for _ in range(max_col + 1)] for _ in range(max_row + 1)]
    for item in cell_items:
        matrix[item["row"]][item["col"]] = item["text"]

    headers = DEFAULT_HEADERS
    records = []
    for row_number, row in enumerate(matrix[1:], start=1):
        values = {
            headers[index]: normalize_value(headers[index], row[index] if index < len(row) else "")
            for index in range(len(headers))
        }
        if not has_useful_record_values(values):
            continue
        records.append({"row": row_number, "values": values})
    records = repair_records(records)
    records = attach_validation_warnings(records)

    return {
        "image": str(image_path),
        "debug_table_mask": str(debug_path),
        "table": {
            "rows_detected": len(rows),
            "columns_detected": len(cols),
            "cells_detected": len(cells),
            "line_rows_y": rows,
            "line_columns_x": cols,
        },
        "headers": headers,
        "records": records,
        "cells": cell_items,
        "ocr_engine": ocr_engine["name"],
        "ocr_device": ocr_device_name(ocr_engine),
        "ocr_enabled": ocr_engine["enabled"],
        "yolo_enabled": yolo_model is not None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Secciona tablas en imagenes y exporta el contenido de cada cuadro a JSON."
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="Imagenes a procesar. Si no pasas ninguna, usa las imagenes de esta carpeta.",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "mtz_output.json"),
        help="Ruta del JSON de salida.",
    )
    parser.add_argument(
        "--lang",
        default="eng",
        help="Idioma reservado para compatibilidad con comandos anteriores.",
    )
    parser.add_argument(
        "--easyocr-langs",
        default="en",
        help="Idiomas de EasyOCR separados por coma, por ejemplo: en,es.",
    )
    parser.add_argument(
        "--ocr-gpu",
        choices=["auto", "gpu", "cpu"],
        default="gpu",
        help="Aceleracion OCR. gpu intenta CUDA/MPS donde el motor lo soporte.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Guarda un recorte PNG por cada cuadro detectado.",
    )
    parser.add_argument(
        "--yolo-model",
        default=None,
        help="Modelo YOLO opcional (.pt). Se ejecuta dentro de cada cuadro detectado.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = list_input_images(args.images)
    output_path = Path(args.output).expanduser().resolve()
    output_dir = output_path.parent
    ocr_engine = load_ocr_engine("hybrid", args.lang, args.easyocr_langs, args.ocr_gpu)
    ocr_device = ocr_device_name(ocr_engine)
    print(f"OCR: {ocr_engine['name']} | device: {ocr_device}")
    yolo_model = load_yolo_model(args.yolo_model)

    results = [
        process_image(
            image_path=image_path,
            output_dir=output_dir,
            ocr_engine=ocr_engine,
            save_crops=args.save_crops,
            yolo_model=yolo_model,
        )
        for image_path in images
    ]

    for result in results:
        result["simple_json"] = write_simple_image_json(output_dir, result)

    payload = {
        "source_folder": str(Path(__file__).resolve().parent),
        "images_processed": len(results),
        "simple_json_folder": str(output_dir / "json_por_foto"),
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path}")

    if not all(result["ocr_enabled"] for result in results):
        print(
            "Nota: el OCR no esta activo, asi que el JSON queda con celdas/bboxes "
            "pero sin texto.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
DEFAULT_HEADERS = [
    "product_index",
    "bulk_type",
    "folios",
    "splits_bulk",
    "quantity",
    "product_number",
]
EXPECTED_COLUMN_RATIOS = [0.11, 0.08, 0.26, 0.11, 0.15, 0.29]


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int

    @property
    def bbox(self) -> list[int]:
        return [self.x, self.y, self.width, self.height]


def lazy_imports() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "Faltan dependencias. Instala primero: "
            "python3 -m pip install -r mtzgnom/requirements.txt"
        ) from exc

    return cv2, np


def easyocr_gpu_setting(mode: str) -> bool | str:
    if mode == "cpu":
        return False
    if mode == "gpu":
        return True

    try:
        import torch
    except ImportError:
        return False

    return bool(torch.cuda.is_available() or torch.backends.mps.is_available())


def paddle_device_setting(mode: str) -> str:
    if mode == "cpu":
        return "cpu"
    if mode == "gpu":
        return "gpu:0"

    try:
        import paddle
    except ImportError:
        return "cpu"

    return "gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu"


def load_ocr_engine(engine: str, lang: str, easyocr_langs: str, ocr_gpu: str) -> dict[str, Any]:
    if engine == "none":
        return {"name": "none", "reader": None, "enabled": False}

    if engine == "easyocr":
        warnings.filterwarnings(
            "ignore",
            message=".*pin_memory.*",
            category=UserWarning,
        )
        try:
            import easyocr
        except ImportError as exc:
            raise SystemExit(
                "EasyOCR no esta instalado. Instala el OCR con modelo asi:\n"
                "python3 -m pip install -r mtzgnom/requirements.txt"
            ) from exc

        langs = [value.strip() for value in easyocr_langs.split(",") if value.strip()]
        return {
            "name": "easyocr",
            "reader": easyocr.Reader(langs or ["en"], gpu=easyocr_gpu_setting(ocr_gpu)),
            "langs": langs or ["en"],
            "enabled": True,
        }

    if engine == "paddleocr":
        warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
        warnings.filterwarnings("ignore", message=".*No ccache found.*")
        cache_dir = Path(__file__).resolve().parent / "paddle_cache"
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir))
        os.environ.setdefault("PADDLEX_HOME", str(cache_dir))

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise SystemExit(
                "PaddleOCR no esta instalado. Instala el OCR avanzado asi:\n"
                "python3 -m pip install paddleocr paddlepaddle"
            ) from exc

        device = paddle_device_setting(ocr_gpu)
        paddle_kwargs = {
            "lang": "en",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": device,
        }
        try:
            reader = PaddleOCR(**paddle_kwargs)
            try:
                import paddle

                actual_device = paddle.device.get_device()
            except Exception:
                actual_device = device
        except Exception:
            if device == "cpu":
                raise
            paddle_kwargs["device"] = "cpu"
            reader = PaddleOCR(**paddle_kwargs)
            actual_device = "cpu (paddle gpu unavailable)"

        return {
            "name": "paddleocr",
            "reader": reader,
            "device": actual_device,
            "enabled": True,
        }

    if engine == "hybrid":
        easyocr_engine = load_ocr_engine("easyocr", lang, easyocr_langs, ocr_gpu)
        paddle_engine = load_ocr_engine("paddleocr", lang, easyocr_langs, ocr_gpu)
        return {
            "name": "hybrid",
            "easyocr": easyocr_engine,
            "paddleocr": paddle_engine,
            "reader": easyocr_engine["reader"],
            "enabled": True,
        }

    raise SystemExit(f"Motor OCR no soportado: {engine}")


def ocr_device_name(ocr_engine: dict[str, Any]) -> str:
    if ocr_engine["name"] == "hybrid":
        return (
            f"easyocr:{ocr_device_name(ocr_engine['easyocr'])}"
            f"+paddleocr:{ocr_device_name(ocr_engine['paddleocr'])}"
        )
    if ocr_engine["name"] == "paddleocr":
        return ocr_engine.get("device", "cpu")
    return getattr(ocr_engine.get("reader"), "device", "none")


def list_input_images(paths: list[str]) -> list[Path]:
    if paths:
        images = [Path(path).expanduser().resolve() for path in paths]
    else:
        base_dir = Path(__file__).resolve().parent
        images = sorted(
            path
            for path in base_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.name.endswith("_table_mask.png")
        )

    missing = [str(path) for path in images if not path.exists()]
    if missing:
        raise SystemExit(f"No existen estas imagenes: {', '.join(missing)}")

    return images


def cluster_positions(indices: Any, max_gap: int = 8) -> list[int]:
    if len(indices) == 0:
        return []

    clusters: list[list[int]] = [[int(indices[0])]]
    for index in indices[1:]:
        index = int(index)
        if index - clusters[-1][-1] <= max_gap:
            clusters[-1].append(index)
        else:
            clusters.append([index])

    return [round(sum(cluster) / len(cluster)) for cluster in clusters]


def merge_positions(positions: list[int], max_gap: int) -> list[int]:
    if not positions:
        return []
    return cluster_positions(sorted(positions), max_gap=max_gap)


def fill_missing_regular_lines(lines: list[int]) -> list[int]:
    if len(lines) < 4:
        return lines

    gaps = [b - a for a, b in zip(lines, lines[1:]) if b > a]
    regular_gaps = sorted(gap for gap in gaps if 25 <= gap <= 90)
    if not regular_gaps:
        return lines

    median_gap = regular_gaps[len(regular_gaps) // 2]

    while len(lines) > 2 and lines[1] - lines[0] > median_gap * 2.2:
        lines = lines[1:]

    filled = [lines[0]]
    for current_line in lines[1:]:
        previous = filled[-1]
        gap = current_line - previous
        if gap > median_gap * 1.55:
            missing_count = round(gap / median_gap) - 1
            for offset in range(1, max(0, missing_count) + 1):
                filled.append(round(previous + median_gap * offset))
        filled.append(current_line)

    return merge_positions(filled, max_gap=max(6, round(median_gap * 0.20)))


def column_layout_score(cols: list[int], image_width: int) -> float:
    gaps = [right - left for left, right in zip(cols, cols[1:])]
    if len(gaps) != len(DEFAULT_HEADERS):
        return float("inf")

    total = max(1, sum(gaps))
    ratios = [gap / total for gap in gaps]
    score = sum(abs(actual - expected) for actual, expected in zip(ratios, EXPECTED_COLUMN_RATIOS))
    min_allowed = max(35, image_width * 0.035)
    score += sum(2.0 for gap in gaps if gap < min_allowed)
    return score


def normalize_table_columns(cols: list[int], image_width: int) -> list[int]:
    expected_lines = len(DEFAULT_HEADERS) + 1
    if len(cols) <= expected_lines:
        return cols

    normalized = cols[:]
    while len(normalized) > expected_lines:
        candidates = []
        for index in range(1, len(normalized) - 1):
            candidate = normalized[:index] + normalized[index + 1 :]
            candidates.append((column_layout_score(candidate, image_width), index, candidate))
        if not candidates:
            break
        _score, _index, normalized = min(candidates, key=lambda item: item[0])

    return normalized


def detect_hough_lines(gray: Any, cv2: Any, np: Any) -> tuple[list[int], list[int]]:
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=max(80, width // 8),
        maxLineGap=25,
    )
    if lines is None:
        return [], []

    rows: list[int] = []
    cols: list[int] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx = int(x2) - int(x1)
        dy = int(y2) - int(y1)
        length = math.hypot(dx, dy)
        angle = abs(math.degrees(math.atan2(dy, dx)))

        if (angle < 5 or angle > 175) and length > width * 0.25:
            rows.append(round((int(y1) + int(y2)) / 2))
        elif abs(angle - 90) < 5 and length > height * 0.20:
            cols.append(round((int(x1) + int(x2)) / 2))

    return rows, cols


def detect_table_lines(image: Any, cv2: Any, np: Any) -> tuple[list[int], list[int], Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )

    height, width = gray.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, width // 50), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, height // 50)))

    horizontal = cv2.dilate(cv2.erode(binary, horizontal_kernel, iterations=1), horizontal_kernel, iterations=2)
    vertical = cv2.dilate(cv2.erode(binary, vertical_kernel, iterations=1), vertical_kernel, iterations=2)
    table_mask = cv2.bitwise_or(horizontal, vertical)

    row_scores = (horizontal > 0).sum(axis=1)
    col_scores = (vertical > 0).sum(axis=0)

    row_indices = np.where(row_scores > width * 0.18)[0]
    col_indices = np.where(col_scores > height * 0.10)[0]

    morph_rows = cluster_positions(row_indices, max_gap=max(6, height // 220))
    morph_cols = cluster_positions(col_indices, max_gap=max(6, width // 220))
    hough_rows, hough_cols = detect_hough_lines(gray, cv2, np)

    vertical_support = (vertical > 0).sum(axis=1)
    vertical_indices = np.where(vertical_support > 20)[0]
    if len(vertical_indices) > 0:
        table_top = int(vertical_indices[0])
        table_bottom = int(vertical_indices[-1])
    else:
        table_top = 0
        table_bottom = height

    rows = merge_positions(morph_rows + hough_rows, max_gap=max(10, height // 150))
    cols = merge_positions(morph_cols + hough_cols, max_gap=max(12, width // 120))
    rows = [row for row in rows if table_top - 45 <= row <= table_bottom + 45]
    rows = fill_missing_regular_lines(rows)
    cols = normalize_table_columns(cols, width)

    return rows, cols, table_mask


def build_cells(rows: list[int], cols: list[int], image_shape: tuple[int, int, int]) -> list[Cell]:
    height, width = image_shape[:2]
    cells: list[Cell] = []

    for row_index in range(len(rows) - 1):
        top, bottom = rows[row_index], rows[row_index + 1]
        if bottom - top < max(18, height // 80):
            continue

        for col_index in range(len(cols) - 1):
            left, right = cols[col_index], cols[col_index + 1]
            if right - left < max(18, width // 90):
                continue

            margin = 4
            x = max(0, left + margin)
            y = max(0, top + margin)
            w = min(width - x, right - left - margin * 2)
            h = min(height - y, bottom - top - margin * 2)
            cells.append(Cell(row=row_index, col=col_index, x=x, y=y, width=w, height=h))

    return cells


def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = text.replace("|", " ")
    text = text.replace("—", " ")
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    if text and not re.search(r"[A-Za-z0-9]", text):
        return ""
    return text


def prepare_cell_for_ocr(image: Any, cell: Cell, cv2: Any) -> Any:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    inverted = 255 - gray
    height, width = gray.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, width // 3), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, height // 3)))
    horizontal = cv2.dilate(cv2.erode(inverted, horizontal_kernel), horizontal_kernel)
    vertical = cv2.dilate(cv2.erode(inverted, vertical_kernel), vertical_kernel)
    grid_mask = cv2.bitwise_or(horizontal, vertical)
    gray[grid_mask > 0] = 255
    return gray


def prepare_cell_for_model_ocr(image: Any, cell: Cell, cv2: Any) -> Any:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    height, width = crop.shape[:2]
    top = min(max(2, height // 22), max(0, height - 4))
    bottom = max(top + 1, height - max(2, height // 22))
    left = min(max(2, width // 28), max(0, width - 4))
    right = max(left + 1, width - max(2, width // 28))
    crop = crop[top:bottom, left:right]
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def model_ocr_variants(image: Any, cell: Cell, cv2: Any) -> list[Any]:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    height, width = crop.shape[:2]
    variants = []
    for fraction in (0, 0.04, 0.08):
        top = int(height * fraction)
        bottom = height - int(height * fraction)
        left = int(width * fraction)
        right = width - int(width * fraction)
        if bottom <= top or right <= left:
            continue
        trimmed = crop[top:bottom, left:right]
        for scale in (3, 4):
            variants.append(cv2.resize(trimmed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    return variants


def easyocr_allowlist(cell: Cell) -> str | None:
    if cell.row == 0:
        return None
    if cell.col in {0, 1, 2, 4}:
        return "0123456789,."
    if cell.col == 3:
        return "0123456789ABCabc"
    if cell.col == 5:
        return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    return None


def read_easyocr_text(reader: Any, image: Any, allowlist: str | None) -> str:
    kwargs = {"detail": 0, "paragraph": False}
    if allowlist:
        kwargs["allowlist"] = allowlist
    return clean_text(" ".join(reader.readtext(image, **kwargs)))


def best_easyocr_variant_text(image: Any, cell: Cell, cv2: Any, ocr_engine: dict[str, Any], current_text: str) -> str:
    if cell.row == 0 or cell.col not in {0, 2, 4}:
        return current_text

    allowlist = easyocr_allowlist(cell)
    candidates = [current_text]
    for variant in model_ocr_variants(image, cell, cv2):
        text = read_easyocr_text(ocr_engine["reader"], variant, allowlist)
        if text:
            candidates.append(text)

    if cell.col == 4:
        return max(candidates, key=lambda text: len(re.sub(r"\D+", "", text)))

    if current_text:
        return current_text

    for candidate in candidates:
        if re.search(r"\d", candidate):
            return candidate
    return current_text


def repair_numeric_text_with_image(text: str, image: Any, cell: Cell, cv2: Any) -> str:
    return text


def is_blank_ocr_image(gray: Any, cv2: Any) -> bool:
    dark_pixels = cv2.countNonZero(255 - gray)
    total_pixels = gray.shape[0] * gray.shape[1]
    dark_ratio = dark_pixels / total_pixels if total_pixels else 0
    return dark_pixels < 20 or dark_ratio < 0.0015


def ocr_cell(image: Any, cell: Cell, cv2: Any, ocr_engine: dict[str, Any]) -> str:
    if not ocr_engine["enabled"]:
        return ""

    if ocr_engine["name"] == "easyocr":
        crop = prepare_cell_for_model_ocr(image, cell, cv2)
        allowlist = easyocr_allowlist(cell)
        model_text = read_easyocr_text(ocr_engine["reader"], crop, allowlist)
        model_text = best_easyocr_variant_text(image, cell, cv2, ocr_engine, model_text)

        return repair_numeric_text_with_image(model_text, image, cell, cv2)

    if ocr_engine["name"] == "paddleocr":
        crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
        result = ocr_engine["reader"].predict(crop)
        texts = []
        for item in result:
            data = getattr(item, "json", {})
            texts.extend(data.get("res", {}).get("rec_texts", []))
        return repair_numeric_text_with_image(clean_text(" ".join(texts)), image, cell, cv2)

    if ocr_engine["name"] == "hybrid":
        if cell.row == 0:
            return ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if cell.col == 0:
            paddle_text = ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])
            if re.search(r"\d", paddle_text):
                return paddle_text
            return ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if cell.col == 4:
            return ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])

        easy_text = ocr_cell(image, cell, cv2, ocr_engine["easyocr"])
        if re.search(r"[A-Za-z0-9]", easy_text):
            return easy_text
        return ocr_cell(image, cell, cv2, ocr_engine["paddleocr"])

    return ""


def slug_header(text: str, fallback: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or fallback


def normalize_splits_bulk(value: str) -> str:
    fixed = clean_text(value).upper()
    if not fixed:
        return ""

    fixed = fixed.translate(
        str.maketrans(
            {
                "I": "1",
                "L": "1",
                "|": "1",
                "O": "0",
                "Q": "0",
                "S": "5",
            }
        )
    )
    token = re.sub(r"[^A-Z0-9]+", "", fixed)
    if not token:
        return ""

    match = re.search(r"(\d{1,2})([ABC])", token)
    if match:
        number = int(match.group(1))
        if 0 <= number <= 99:
            return f"{number}{match.group(2)}"
        return ""

    if len(token) >= 2 and token[0].isdigit():
        letter_map = {
            "4": "A",
            "0": "A",
            "8": "B",
            "3": "B",
            "5": "B",
            "6": "C",
        }
        number_part = token[:-1]
        letter_part = token[-1]
        if letter_part in letter_map and number_part.isdigit():
            number = int(number_part)
            if 0 <= number <= 99:
                return f"{number}{letter_map[letter_part]}"

    return ""


def normalize_value(header: str, value: str) -> str:
    value = clean_text(value)
    if not value:
        return ""

    if header in {"product_index", "bulk_type", "folios", "quantity"}:
        fixed = value.translate(
            str.maketrans(
                {
                    "O": "0",
                    "o": "0",
                    "C": "0",
                    "c": "0",
                    "S": "5",
                    "s": "5",
                    "I": "1",
                    "i": "1",
                    "l": "1",
                    "|": "1",
                }
            )
        )
        if header == "quantity" and re.search(r"[,.]", fixed):
            parts = re.split(r"[,.]", fixed, maxsplit=1)
            left = re.sub(r"\D+", "", parts[0])
            right = re.sub(r"\D+", "", parts[1]) if len(parts) > 1 else ""
            if left and right:
                return left + right.ljust(3, "0")[:3]
        digits = re.sub(r"\D+", "", fixed)
        if header == "bulk_type" and len(set(digits)) == 1:
            return digits[:1]
        return digits

    if header == "splits_bulk":
        return normalize_splits_bulk(value)

    if header == "product_number":
        code = re.sub(r"[^A-Za-z0-9]+", "", value)
        digits = re.sub(r"\D+", "", code)
        if len(code) < 4 or len(digits) < 4:
            return ""
        return code.upper()

    return value


def has_useful_record_values(values: dict[str, str]) -> bool:
    non_index_headers = {"bulk_type", "folios", "splits_bulk", "quantity"}
    non_index_count = sum(1 for header in non_index_headers if values.get(header, ""))
    identity_count = sum(1 for header in {"bulk_type", "folios", "splits_bulk"} if values.get(header, ""))
    return non_index_count >= 3 or (
        bool(values.get("product_index")) and identity_count >= 1 and non_index_count >= 2
    )


def repair_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        return records

    for record in records:
        values = record["values"]
        if values.get("splits_bulk"):
            match = re.match(r"^(\d{1,2})[ABC]$", values["splits_bulk"])
            if match and values.get("folios") != match.group(1):
                values["folios"] = match.group(1)

    return records


def validate_record_values(values: dict[str, str]) -> list[str]:
    warnings_list = []
    if not values.get("product_index"):
        warnings_list.append("missing_product_index")
    if not values.get("folios"):
        warnings_list.append("missing_folios")
    if not re.fullmatch(r"\d{1,2}[ABC]", values.get("splits_bulk", "")):
        warnings_list.append("invalid_splits_bulk")
    if not values.get("quantity"):
        warnings_list.append("missing_quantity")
    return warnings_list


def attach_validation_warnings(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for record in records:
        record["validation_warnings"] = validate_record_values(record["values"])
    return records


def write_simple_image_json(output_dir: Path, result: dict[str, Any]) -> str:
    image_path = Path(result["image"])
    horizontal_records = [record["values"] for record in result["records"]]
    validation_warnings = [
        {"row": record["row"], "warnings": record["validation_warnings"]}
        for record in result["records"]
        if record.get("validation_warnings")
    ]
    simple_payload = {
        "image": image_path.name,
        "format": "filas_horizontales_por_product_index",
        "source": result["ocr_engine"],
        "device": result["ocr_device"],
        "columns": DEFAULT_HEADERS,
        "total_rows": len(horizontal_records),
        "filas_horizontales": horizontal_records,
        "validation_warnings": validation_warnings,
    }

    simple_dir = output_dir / "json_por_foto"
    simple_dir.mkdir(parents=True, exist_ok=True)
    simple_path = simple_dir / f"{image_path.stem}_simple.json"
    simple_path.write_text(json.dumps(simple_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(simple_path)


def run_yolo_on_cell(image: Any, cell: Cell, model: Any) -> list[dict[str, Any]]:
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    results = model.predict(crop, verbose=False)
    detections: list[dict[str, Any]] = []

    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0])
            xyxy = [float(value) for value in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": names.get(class_id, str(class_id)),
                    "confidence": float(box.conf[0]),
                    "bbox_xyxy": xyxy,
                }
            )

    return detections


def load_yolo_model(model_path: str | None) -> Any | None:
    if not model_path:
        return None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Para usar YOLO instala ultralytics: python3 -m pip install ultralytics"
        ) from exc

    return YOLO(model_path)


def save_cell_crop(output_dir: Path, image_stem: str, image: Any, cell: Cell, cv2: Any) -> str:
    crop_dir = output_dir / "crops" / image_stem
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / f"row_{cell.row:02d}_col_{cell.col:02d}.png"
    crop = image[cell.y : cell.y + cell.height, cell.x : cell.x + cell.width]
    cv2.imwrite(str(crop_path), crop)
    return str(crop_path)


def process_image(
    image_path: Path,
    output_dir: Path,
    ocr_engine: dict[str, Any],
    save_crops: bool,
    yolo_model: Any | None,
) -> dict[str, Any]:
    cv2, np = lazy_imports()
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"No pude abrir la imagen: {image_path}")

    rows, cols, table_mask = detect_table_lines(image, cv2, np)
    cells = build_cells(rows, cols, image.shape)

    if len(rows) < 2 or len(cols) < 2 or not cells:
        raise SystemExit(
            f"No pude detectar una tabla clara en {image_path.name}. "
            "Prueba con una foto mas recta, mejor iluminada o con mas contraste."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    debug_path = output_dir / f"{image_path.stem}_table_mask.png"
    cv2.imwrite(str(debug_path), table_mask)

    cell_items: list[dict[str, Any]] = []
    for cell in cells:
        item: dict[str, Any] = {
            "row": cell.row,
            "col": cell.col,
            "bbox": cell.bbox,
            "text": ocr_cell(image, cell, cv2, ocr_engine),
        }

        if yolo_model is not None:
            item["detections"] = run_yolo_on_cell(image, cell, yolo_model)

        if save_crops:
            item["crop_path"] = save_cell_crop(output_dir, image_path.stem, image, cell, cv2)

        cell_items.append(item)

    max_row = max(cell.row for cell in cells)
    max_col = max(cell.col for cell in cells)
    matrix = [["" for _ in range(max_col + 1)] for _ in range(max_row + 1)]
    for item in cell_items:
        matrix[item["row"]][item["col"]] = item["text"]

    headers = DEFAULT_HEADERS
    records = []
    for row_number, row in enumerate(matrix[1:], start=1):
        values = {
            headers[index]: normalize_value(headers[index], row[index] if index < len(row) else "")
            for index in range(len(headers))
        }
        if not has_useful_record_values(values):
            continue
        records.append({"row": row_number, "values": values})
    records = repair_records(records)
    records = attach_validation_warnings(records)

    return {
        "image": str(image_path),
        "debug_table_mask": str(debug_path),
        "table": {
            "rows_detected": len(rows),
            "columns_detected": len(cols),
            "cells_detected": len(cells),
            "line_rows_y": rows,
            "line_columns_x": cols,
        },
        "headers": headers,
        "records": records,
        "cells": cell_items,
        "ocr_engine": ocr_engine["name"],
        "ocr_device": ocr_device_name(ocr_engine),
        "ocr_enabled": ocr_engine["enabled"],
        "yolo_enabled": yolo_model is not None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Secciona tablas en imagenes y exporta el contenido de cada cuadro a JSON."
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="Imagenes a procesar. Si no pasas ninguna, usa las imagenes de esta carpeta.",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "mtz_output.json"),
        help="Ruta del JSON de salida.",
    )
    parser.add_argument(
        "--lang",
        default="eng",
        help="Idioma reservado para compatibilidad con comandos anteriores.",
    )
    parser.add_argument(
        "--easyocr-langs",
        default="en",
        help="Idiomas de EasyOCR separados por coma, por ejemplo: en,es.",
    )
    parser.add_argument(
        "--ocr-gpu",
        choices=["auto", "gpu", "cpu"],
        default="gpu",
        help="Aceleracion OCR. gpu intenta CUDA/MPS donde el motor lo soporte.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Guarda un recorte PNG por cada cuadro detectado.",
    )
    parser.add_argument(
        "--yolo-model",
        default=None,
        help="Modelo YOLO opcional (.pt). Se ejecuta dentro de cada cuadro detectado.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = list_input_images(args.images)
    output_path = Path(args.output).expanduser().resolve()
    output_dir = output_path.parent
    ocr_engine = load_ocr_engine("hybrid", args.lang, args.easyocr_langs, args.ocr_gpu)
    ocr_device = ocr_device_name(ocr_engine)
    print(f"OCR: {ocr_engine['name']} | device: {ocr_device}")
    yolo_model = load_yolo_model(args.yolo_model)

    results = [
        process_image(
            image_path=image_path,
            output_dir=output_dir,
            ocr_engine=ocr_engine,
            save_crops=args.save_crops,
            yolo_model=yolo_model,
        )
        for image_path in images
    ]

    for result in results:
        result["simple_json"] = write_simple_image_json(output_dir, result)

    payload = {
        "source_folder": str(Path(__file__).resolve().parent),
        "images_processed": len(results),
        "simple_json_folder": str(output_dir / "json_por_foto"),
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON guardado en: {output_path}")

    if not all(result["ocr_enabled"] for result in results):
        print(
            "Nota: el OCR no esta activo, asi que el JSON queda con celdas/bboxes "
            "pero sin texto.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
