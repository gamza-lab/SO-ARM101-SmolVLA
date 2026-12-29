# SO-ARM101-SmolVLA

**SO-ARM으로 배우는 Physical AI**

MuJoCo 시뮬레이션의 SO-101 6축 로봇팔로 역기구학(IK) 제어부터 Hugging Face LeRobot 기반 SmolVLA 파인튜닝·추론까지 실습하는 프로젝트입니다.

* **로봇 모델:** `TheRobotStudio/SO-ARM100` (`so101_new_calib_camera.xml`)
* **VLA 모델 / 데이터셋:** `lerobot/smolvla_base`, `gamza-lab/so101-mujoco-pickplace`

---

## 추론 데모

![SO-101 SmolVLA Pick & Place Demo](assets/demo.gif)

---

## 설치 및 실행

### 1. 환경 설치 (Python 3.12+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 기본 패키지 (01번 노트북)
pip install -r requirements.txt

# 로컬 CPU 추론용 패키지 (03번 노트북)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "lerobot[dataset,smolvla]"
```

MuJoCo 뷰어 단독 실행:

```powershell
python -m mujoco.viewer --mjcf=assets/robots/so101/scene_pick_place.xml
```

### 2. 노트북 실행 순서

| 순서 | 파일 | 환경 | 내용 |
| :---: | :--- | :--- | :--- |
| 1 | `01_pick_and_place.ipynb` | 로컬 PC (CPU) | 설치 확인, IK 픽앤플레이스, 3단 탑 쌓기 |
| 2 | `02_vla_train_colab.ipynb` | Google Colab (T4 GPU) | 데이터셋 로드, SmolVLA 파인튜닝, Test 평가, 모델 다운로드 |
| 3 | `03_vla_inference.ipynb` | 로컬 PC (CPU) | 학습한 모델로 MuJoCo SO-101 추론 |

---

## 프로젝트 구조

```text
SO-ARM101-SmolVLA/
├── 01_pick_and_place.ipynb        # IK 제어 및 픽앤플레이스 실습
├── 02_vla_train_colab.ipynb       # Colab GPU SmolVLA 학습·평가
├── 03_vla_inference.ipynb         # 로컬 CPU SmolVLA 추론
├── requirements.txt
├── so_arm/                        # 로봇 제어 추상화 (Sim / Real / IK)
│   ├── base.py
│   ├── ik.py
│   ├── sim.py
│   └── real.py
├── vla/                           # VLA 추론 및 데이터셋 유틸리티
│   ├── policy.py
│   └── dataset.py
└── assets/
    └── robots/so101/              # SO-101 MJCF 및 3D 메시
        ├── scene_pick_place.xml
        ├── so101_new_calib_camera.xml
        └── assets/
```
