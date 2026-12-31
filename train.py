from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from utils import (
    PROJECT_ROOT,
    configure_cpu_threads,
    load_config,
    resolve_data_yaml,
    resolve_project_path,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO11 로컬 학습 스크립트 (CPU/GPU 자동 감지)")
    parser.add_argument("--config", default=None, help="설정 YAML 경로 (기본: config.yaml)")
    parser.add_argument("--data", default=None, help="data.yaml 경로 또는 내장 데이터셋 이름")
    parser.add_argument("--model", default=None, help="사전학습 가중치 경로 (예: weights/yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=None, help="학습 에포크 수")
    parser.add_argument("--imgsz", type=int, default=None, help="입력 이미지 크기")
    parser.add_argument("--batch", type=int, default=None, help="배치 크기")
    parser.add_argument("--patience", type=int, default=None, help="조기 종료 patience")
    parser.add_argument("--fraction", type=float, default=None, help="학습 데이터 사용 비율 (0~1)")
    parser.add_argument("--device", default=None, help="auto | cpu | 0")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader workers (Windows 권장: 0)")
    parser.add_argument("--threads", type=int, default=None, help="CPU 스레드 수 (0=자동: 전체-2)")
    parser.add_argument("--name", default=None, help="runs/detect/<name> 실험 이름")
    parser.add_argument("--weights", default=None, help="--resume 시 불러올 last.pt 경로")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="빠른 CPU 동작 테스트 프리셋 (epochs=3, imgsz=320, batch=8, fraction=0.2)",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="중단된 학습 이어하기 (경로 생략 시 runs/detect/<name>/weights/last.pt 사용)",
    )
    return parser.parse_args()


def print_env(device: int | str, cpu_threads: int | None) -> None:
    print(f"Python 버전      : {sys.version.split()[0]}")
    print(f"PyTorch 버전     : {torch.__version__}")
    print(f"Ultralytics 버전 : {ultralytics.__version__}")
    print(f"CUDA 사용 가능   : {torch.cuda.is_available()} (선택 디바이스: {device})")
    if cpu_threads is not None:
        print(f"CPU 스레드 수    : {cpu_threads}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = select_device(args.device if args.device is not None else cfg.get("device", "auto"))
    threads_cfg = args.threads if args.threads is not None else cfg.get("threads", 0)
    cpu_threads = configure_cpu_threads(threads_cfg, device)

    project_dir = resolve_project_path(cfg.get("project", "runs/detect"))
    run_name = args.name if args.name is not None else str(cfg.get("name", "yolo11n_ship_cpu"))

    print_env(device, cpu_threads)

    # Resume mode
    if args.resume is not None:
        if args.resume != "__AUTO__":
            last_pt = Path(args.resume)
            if not last_pt.is_absolute():
                last_pt = (PROJECT_ROOT / last_pt).resolve()
        elif args.weights:
            last_pt = Path(args.weights)
            if not last_pt.is_absolute():
                last_pt = (PROJECT_ROOT / last_pt).resolve()
        else:
            last_pt = project_dir / run_name / "weights" / "last.pt"

        if not last_pt.exists():
            print(f"\n[오류] 이어할 체크포인트(last.pt)를 찾을 수 없습니다: {last_pt}")
            print("먼저 학습을 실행해 weights/last.pt가 생성된 뒤 --resume을 사용하세요.")
            sys.exit(1)

        print(f"\n중단된 학습 이어하기: {last_pt}")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
        save_dir = Path(results.save_dir)
        print(f"\n학습 완료! best.pt 경로: {save_dir / 'weights' / 'best.pt'}")
        return

    # Quick CPU test preset (only overrides options not explicitly provided via CLI)
    epochs = int(args.epochs) if args.epochs is not None else (3 if args.quick else int(cfg.get("epochs", 20)))
    imgsz = int(args.imgsz) if args.imgsz is not None else (320 if args.quick else int(cfg.get("imgsz", 320)))
    batch = int(args.batch) if args.batch is not None else (8 if args.quick else int(cfg.get("batch", 8)))
    fraction = (
        float(args.fraction) if args.fraction is not None else (0.2 if args.quick else float(cfg.get("fraction", 1.0)))
    )
    if args.name is None and args.quick:
        run_name = "yolo11n_quick_test"

    patience = int(args.patience) if args.patience is not None else int(cfg.get("patience", 10))
    workers = int(args.workers) if args.workers is not None else int(cfg.get("workers", 0))
    cache = bool(cfg.get("cache", False))

    data_arg = args.data if args.data is not None else str(cfg.get("data", "data/data.yaml"))
    data_yaml, _ = resolve_data_yaml(data_arg, runtime_dir=PROJECT_ROOT)

    model_arg = args.model if args.model is not None else str(cfg.get("model", "weights/yolo11n.pt"))
    model_path = Path(model_arg)
    if not model_path.is_absolute():
        local_model = PROJECT_ROOT / model_path
        if local_model.exists():
            model_path = local_model
    model_str = str(model_path)

    print(f"\n데이터셋 YAML    : {data_yaml}")
    print(f"모델 가중치      : {model_str}")
    print(f"실험 이름        : {run_name} (quick={args.quick})")
    print(f"설정             : epochs={epochs}, imgsz={imgsz}, batch={batch}, fraction={fraction}, workers={workers}")
    print("팁: 학습 도중 Ctrl+C로 멈춘 뒤 'python train.py --resume'으로 이어서 진행할 수 있습니다.\n")

    model = YOLO(model_str)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        fraction=fraction,
        device=device,
        workers=workers,
        cache=cache,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"\n=== 학습 완료 ===")
    print(f"- best.pt 경로   : {best_pt}")
    for plot_name in ("results.png", "results.svg", "confusion_matrix.png", "confusion_matrix.svg"):
        plot_path = save_dir / plot_name
        if plot_path.exists():
            print(f"- 결과 그래프    : {plot_path}")
    print(f"- 다음 평가 명령 : .\\.venv\\Scripts\\python.exe evaluate.py --name {run_name}")


if __name__ == "__main__":
    main()
