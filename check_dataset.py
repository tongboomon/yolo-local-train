from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from utils import (
    IMAGE_EXTS,
    PROJECT_ROOT,
    class_name_from_names,
    images_dir_to_labels_dir,
    load_config,
    parse_yolo_label_line,
    resolve_data_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO 데이터셋 무결성 점검 및 박스 미리보기 생성")
    parser.add_argument("--config", default=None, help="설정 YAML 경로 (기본: config.yaml)")
    parser.add_argument("--data", default=None, help="data.yaml 경로 (기본: config.yaml 값)")
    parser.add_argument("--samples", type=int, default=6, help="미리보기 이미지 수 (기본: 6)")
    parser.add_argument("--seed", type=int, default=42, help="샘플 추출 시드")
    parser.add_argument("--out", default=None, help="미리보기 저장 경로 (기본: runs/dataset_preview.jpg)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_arg = args.data or cfg.get("data", "data/data.yaml")
    runtime_yaml, resolved = resolve_data_yaml(data_arg, runtime_dir=PROJECT_ROOT)

    if resolved is None:
        print(f"내장 데이터셋({data_arg})은 로컬 파일 검사를 건너뜁니다.")
        return

    dataset_root = Path(resolved["path"])
    names = resolved.get("names")
    print(f"데이터셋 루트: {dataset_root}")
    print(f"런타임 YAML  : {runtime_yaml}")
    if names is not None:
        print(f"클래스 수    : {len(names)} -> {names}")

    class_counts: Counter[int] = Counter()
    total_boxes = 0
    total_polys = 0
    total_malformed = 0
    train_images_for_preview: list[tuple[Path, Path]] = []

    print("\n=== Split별 점검 결과 ===")
    for split_key in ("train", "val", "test"):
        if split_key not in resolved:
            continue
        raw_split = Path(resolved[split_key])
        img_dir = raw_split if raw_split.is_absolute() else (dataset_root / raw_split).resolve()
        lbl_dir = images_dir_to_labels_dir(img_dir)

        images = sorted(
            p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        missing_labels = 0
        empty_labels = 0
        malformed_lines = 0
        box_lines = 0
        poly_lines = 0

        for img_path in images:
            try:
                rel = img_path.relative_to(img_dir)
                lbl_path = (lbl_dir / rel).with_suffix(".txt")
            except ValueError:
                lbl_path = lbl_dir / f"{img_path.stem}.txt"

            if not lbl_path.exists():
                missing_labels += 1
                continue

            if split_key == "train":
                train_images_for_preview.append((img_path, lbl_path))

            lines = [ln for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
            if not lines:
                empty_labels += 1
                continue

            for ln in lines:
                parsed = parse_yolo_label_line(ln)
                if parsed is None:
                    malformed_lines += 1
                    continue
                cls_id, _, _, _, _, is_poly = parsed
                class_counts[cls_id] += 1
                if is_poly:
                    poly_lines += 1
                else:
                    box_lines += 1

        total_boxes += box_lines
        total_polys += poly_lines
        total_malformed += malformed_lines

        lbl_count = len(list(lbl_dir.rglob("*.txt"))) if lbl_dir.exists() else 0
        print(
            f"- {split_key:5s}: 이미지={len(images):4d} | 라벨파일={lbl_count:4d} | "
            f"라벨누락={missing_labels} | 빈라벨={empty_labels} | "
            f"박스={box_lines} | 폴리곤={poly_lines} | 형식오류={malformed_lines}"
        )

    print("\n=== 클래스 분포 (전체 객체 수) ===")
    if class_counts:
        for cid, cnt in sorted(class_counts.items()):
            cname = class_name_from_names(names, cid)
            print(f"- [{cid}] {cname}: {cnt}")
    else:
        print("- 탐지된 라벨이 없습니다.")

    if total_polys > 0:
        print(
            f"\n[참고] 폴리곤 라벨 {total_polys}개 / 박스 라벨 {total_boxes}개가 섞여 있습니다. "
            "Ultralytics YOLO 탐지 학습 시 폴리곤은 자동으로 바운딩 박스로 변환됩니다."
        )
    if total_malformed > 0:
        print(f"[주의] 형식 오류 라인이 총 {total_malformed}건 있습니다.")

    # Preview grid
    if not train_images_for_preview or args.samples <= 0:
        return

    rng = random.Random(args.seed)
    chosen = rng.sample(train_images_for_preview, min(args.samples, len(train_images_for_preview)))
    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if rows * cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes.flat)

    for ax, (img_path, lbl_path) in zip(axes_list, chosen):
        with Image.open(img_path) as im:
            img = im.convert("RGB")
            w, h = img.size
            ax.imshow(img)
        if lbl_path.exists():
            for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines():
                if not ln.strip():
                    continue
                parsed = parse_yolo_label_line(ln)
                if parsed is None:
                    continue
                cls_id, xc, yc, bw, bh, is_poly = parsed
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                rect_w = bw * w
                rect_h = bh * h
                color = "#00ff88" if not is_poly else "#ffcc00"
                rect = patches.Rectangle(
                    (x1, y1), rect_w, rect_h, linewidth=1.8, edgecolor=color, facecolor="none"
                )
                ax.add_patch(rect)
                label = class_name_from_names(names, cls_id)
                ax.text(
                    x1,
                    max(10, y1 - 4),
                    label,
                    color="black",
                    fontsize=8,
                    bbox={"facecolor": color, "alpha": 0.75, "pad": 1.5, "edgecolor": "none"},
                )
        ax.set_title(img_path.name[:40], fontsize=8)
        ax.axis("off")

    for ax in axes_list[len(chosen):]:
        ax.axis("off")

    out_path = Path(args.out) if args.out else PROJECT_ROOT / "runs" / "dataset_preview.jpg"
    if not out_path.is_absolute():
        out_path = (PROJECT_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n바운딩 박스 미리보기 저장 완료: {out_path}")
    print("(초록색=박스 라벨, 노란색=폴리곤에서 변환된 박스)")


if __name__ == "__main__":
    main()
