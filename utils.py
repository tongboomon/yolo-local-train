from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않습니다 (dict 필요): {path}")
    return data


def resolve_project_path(raw: str | Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def select_device(device_opt: str | int | None = "auto") -> int | str:
    if device_opt is None:
        return 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device_opt, int):
        return device_opt
    opt = str(device_opt).strip().lower()
    if opt in ("", "auto"):
        return 0 if torch.cuda.is_available() else "cpu"
    if opt.isdigit():
        return int(opt)
    return str(device_opt).strip()


def configure_cpu_threads(threads: int | None, device: int | str) -> int | None:
    if device != "cpu":
        return None
    cpu_total = os.cpu_count() or 4
    if threads is None or int(threads) <= 0:
        num_threads = max(1, cpu_total - 2)
    else:
        num_threads = max(1, min(int(threads), cpu_total))
    torch.set_num_threads(num_threads)
    return num_threads


def _normalize_rel_or_abs(base: Path, entry: str) -> Path:
    p = Path(entry)
    if p.is_absolute():
        return p.resolve()
    return (base / p).resolve()


def _find_split_dir(dataset_root: Path, yaml_dir: Path, raw_entry: str) -> Path | None:
    candidates: list[Path] = []
    # 1) Direct relative to dataset_root / yaml_dir
    for base in (dataset_root, yaml_dir):
        candidates.append(_normalize_rel_or_abs(base, raw_entry))
    # 2) Strip leading ./ or ../ (common in Roboflow exports)
    cleaned = raw_entry.replace("\\", "/").lstrip("./")
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]
    if cleaned:
        candidates.append((dataset_root / cleaned).resolve())
        candidates.append((yaml_dir / cleaned).resolve())
    # 3) Common alternative layouts
    raw_norm = raw_entry.replace("\\", "/").lower()
    if "train" in raw_norm:
        alt_names = ("train/images", "images/train")
    elif "val" in raw_norm:
        alt_names = ("valid/images", "val/images", "images/valid", "images/val")
    elif "test" in raw_norm:
        alt_names = ("test/images", "images/test")
    else:
        alt_names = ()
    for alt in alt_names:
        candidates.append((dataset_root / alt).resolve())
        candidates.append((yaml_dir / alt).resolve())

    for cand in candidates:
        if cand.exists():
            return cand
    return None


def resolve_data_yaml(data_arg: str, runtime_dir: Path | None = None) -> tuple[Path | str, dict[str, Any] | None]:
    """Resolve a local data.yaml into an absolute-path runtime YAML.

    Returns (yaml_path_or_builtin_name, resolved_cfg_dict_or_None).
    """
    raw = str(data_arg).strip()
    candidate = Path(raw)
    if not candidate.is_absolute():
        local_candidate = (PROJECT_ROOT / candidate).resolve()
        if local_candidate.exists():
            candidate = local_candidate
        elif not candidate.exists():
            # Built-in Ultralytics dataset name (e.g. coco8.yaml)
            return raw, None

    yaml_path = candidate.resolve()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"data.yaml 형식이 올바르지 않습니다: {yaml_path}")

    yaml_dir = yaml_path.parent
    raw_path = cfg.get("path")
    if raw_path:
        p = Path(str(raw_path))
        dataset_root = p.resolve() if p.is_absolute() else (yaml_dir / p).resolve()
        if not dataset_root.exists():
            dataset_root = yaml_dir
    else:
        dataset_root = yaml_dir

    resolved_cfg: dict[str, Any] = {"path": str(dataset_root)}
    for split_key in ("train", "val", "test"):
        if split_key not in cfg or not cfg[split_key]:
            continue
        split_dir = _find_split_dir(dataset_root, yaml_dir, str(cfg[split_key]))
        if split_dir is None:
            if split_key == "test":
                continue
            raise FileNotFoundError(
                f"data.yaml의 '{split_key}' 경로({cfg[split_key]})를 찾을 수 없습니다 (기준 폴더: {dataset_root})"
            )
        try:
            rel = split_dir.relative_to(dataset_root)
            resolved_cfg[split_key] = rel.as_posix()
        except ValueError:
            resolved_cfg[split_key] = str(split_dir)

    if "names" in cfg:
        names = cfg["names"]
        if isinstance(names, list):
            resolved_cfg["names"] = names
            resolved_cfg["nc"] = len(names)
        elif isinstance(names, dict):
            resolved_cfg["names"] = {int(k): v for k, v in names.items()}
            resolved_cfg["nc"] = len(resolved_cfg["names"])
    elif "nc" in cfg:
        resolved_cfg["nc"] = int(cfg["nc"])

    out_dir = runtime_dir if runtime_dir is not None else PROJECT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_yaml = out_dir / ".runtime_data.yaml"
    runtime_yaml.write_text(
        yaml.safe_dump(resolved_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return runtime_yaml, resolved_cfg


def parse_yolo_label_line(line: str) -> tuple[int, float, float, float, float, bool] | None:
    """Parse a YOLO box (5 tokens) or polygon (cls x1 y1 x2 y2 ...) line.

    Returns (cls_id, xc, yc, w, h, is_polygon) with normalized coordinates clamped to [0, 1],
    or None if the line is malformed.
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(coords) == 4:
        xc, yc, w, h = coords
        if w < 0 or h < 0:
            return None
        return (
            cls_id,
            max(0.0, min(1.0, xc)),
            max(0.0, min(1.0, yc)),
            max(0.0, min(1.0, w)),
            max(0.0, min(1.0, h)),
            False,
        )

    # Polygon segmentation label: requires at least 3 (x, y) pairs
    if len(coords) >= 6 and len(coords) % 2 == 0:
        xs = [max(0.0, min(1.0, x)) for x in coords[0::2]]
        ys = [max(0.0, min(1.0, y)) for y in coords[1::2]]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        return (cls_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h, True)

    return None


def find_best_weights(project_dir: Path, run_name: str, fallback_model: str | Path) -> Path:
    best_path = project_dir / run_name / "weights" / "best.pt"
    if best_path.exists():
        return best_path
    fallback = Path(fallback_model)
    if not fallback.is_absolute():
        local_fb = PROJECT_ROOT / fallback
        if local_fb.exists():
            return local_fb
    return fallback


def class_name_from_names(names: list[str] | dict[int, str] | None, cls_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    if isinstance(names, list) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def images_dir_to_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"
