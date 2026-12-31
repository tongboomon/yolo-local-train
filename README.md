# YOLO11 로컬 학습 작업공간 (노트북 CPU 최적화)

Colab이나 Google Drive 없이 **내 노트북 CPU**에서 바로 실행할 수 있도록 구성한 독립 YOLO11 학습 작업공간입니다.
집에서 NVIDIA GPU PC로 실행할 때도 코드 수정 없이 자동으로 GPU(`device=0`)를 사용합니다.

## 1. 폴더 구성

```text
yolo-local-train/
├── config.yaml          # 기본 학습/평가/추론 설정 (CPU 최적화)
├── check_dataset.py     # 데이터셋 점검 + 바운딩 박스 미리보기 저장
├── train.py             # 학습 (--quick 빠른 테스트 / --resume 이어하기)
├── evaluate.py          # test(또는 val) 성능 평가 (Precision/Recall/mAP)
├── predict.py           # 이미지/폴더/영상/웹캠 추론
├── utils.py             # 공용 유틸리티 (경로 해석, CPU 스레드, 라벨 파서)
├── data/                # SHIP 데이터셋 (train 768 / valid 30 / test 15, 9 classes)
├── weights/yolo11n.pt   # 오프라인 사전학습 가중치
├── requirements.txt     # Python 패키지 목록
└── .vscode/             # 인터프리터 자동 선택 & F5 실행 설정
```

## 2. VS Code에서 열기

```powershell
code "C:\Users\kjh55\.gemini\antigravity\scratch\yolo-local-train"
```

- VS Code에서 활성 폴더로 열어두면 `.venv\Scripts\python.exe`가 기본 인터프리터로 선택됩니다.
- 왼쪽 `Run and Debug` 패널에서 번호 순서대로 선택하고 `F5`로 실행할 수도 있습니다.

## 3. 한 줄씩 바로 실행하기

```powershell
# 1) 데이터셋 확인 및 미리보기 생성 (runs/dataset_preview.jpg)
.\.venv\Scripts\python.exe check_dataset.py

# 2) 빠른 CPU 동작 테스트 (epochs=3, imgsz=320, 데이터 20%)
.\.venv\Scripts\python.exe train.py --quick

# 3) 본 학습 (config.yaml 기본값: epochs=20, imgsz=320, batch=8)
.\.venv\Scripts\python.exe train.py

# 4) 학습 도중 Ctrl+C로 중단했을 때 이어서 학습
.\.venv\Scripts\python.exe train.py --resume

# 5) 모델 평가 (test 세트)
.\.venv\Scripts\python.exe evaluate.py

# 6) 추론 테스트 (기본: data/test/images)
.\.venv\Scripts\python.exe predict.py
```

다른 대상 추론 예시:
```powershell
.\.venv\Scripts\python.exe predict.py --source path/to/image.jpg
.\.venv\Scripts\python.exe predict.py --source path/to/video.mp4
.\.venv\Scripts\python.exe predict.py --source 0   # 웹캠
```

## 4. 노트북 CPU 팁

- **기본 `imgsz=320`**: `640`보다 CPU에서 약 3~4배 빠릅니다. 시간이 여유로우면 `--imgsz 512`나 `config.yaml`을 수정해 올리세요.
- **CPU 스레드 자동 제한**: `threads: 0`일 때 `전체 코어 - 2`로 자동 설정해 학습 중에도 노트북이 덜 버벅입니다. 직접 지정하려면 `--threads 4`처럼 넘기세요.
- **중단 후 이어하기**: `Ctrl+C`로 멈춘 뒤 `.\.venv\Scripts\python.exe train.py --resume`을 실행하면 `last.pt`에서 바로 이어서 학습합니다.
- **더 빠른 샘플 테스트**: `--quick`은 전체 데이터의 20%로 3 에포크만 실행합니다.

## 5. 다른 커스텀 데이터셋으로 바꾸기

1. `data/` 폴더를 교체하거나 새 폴더에 `data.yaml`과 `images/`·`labels/`를 준비합니다.
2. `config.yaml`의 `data:` 경로를 바꾸거나 실행할 때 `--data` 옵션을 붙입니다.

```powershell
.\.venv\Scripts\python.exe check_dataset.py --data path/to/my_data/data.yaml
.\.venv\Scripts\python.exe train.py --data path/to/my_data/data.yaml --name my_exp
```

## 6. 집에서 NVIDIA GPU PC로 실행할 때

CUDA가 설치된 PyTorch 환경에서는 `device: auto`가 자동으로 GPU(`0`)를 선택합니다.
`config.yaml`에서 아래 값만 올려주면 됩니다.

```yaml
epochs: 50
imgsz: 640
batch: 16
```

(기존 Colab 작업 공간 `yolo11-train`은 그대로 보존되어 있으며 GitHub `tongboomon/yolo11-train`에 저장되어 있습니다.)
