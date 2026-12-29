# MuJoCo × SO-ARM(SO-101) × VLA 교사 연수 실습 키트

**1) 픽앤플레이스 프로그래밍(로컬)** → **2) VLA 데이터셋·학습·Test(Colab GPU)** → **3) VLA 추론(로컬 CPU)** 순으로 깔끔하게 3개의 노트북으로 구성한 공식 기반 연수 키트입니다.

* **로봇 모델:** 공식 `TheRobotStudio/SO-ARM100` (`Simulation/SO101/so101_new_calib_camera.xml` + STL 메시 원본)
* **VLA 생태계:** 공식 Hugging Face LeRobot (`lerobot/svla_so101_pickplace`, `lerobot/smolvla_base`, `SmolVLAPolicy`, `make_pre_post_processors`)

---

## 1. 실습 노트북 순서 (PPT 1~5장 매칭)

| 순서 | 파일 | 실행 환경 | 담당 내용 |
| :---: | :--- | :--- | :--- |
| **1** | **`01_pick_and_place.ipynb`** | 로컬 PC (CPU) | **2장** 설치 확인 · 공식 MuJoCo UI + **3장** IK 픽앤플레이스 · **빨강-초록-파랑 3단 탑 쌓기 과제** |
| **2** | **`02_vla_train_colab.ipynb`** | Google Colab (T4 GPU) | **4장** 공식 VLA 데이터셋 다운로드·확인 + **5장** SmolVLA 학습 · Loss 곡선 · **Test 평가** · zip 다운로드 |
| **3** | **`03_vla_inference.ipynb`** | 로컬 PC (CPU) | **5장** Colab 모델을 불러와 MuJoCo 공식 SO-101에서 **로컬 CPU 추론 실습** |

---

## 2. 로컬 PC 빠른 설치 (Python 3.10~3.12)

```powershell
# 1) 가상환경 생성 및 활성화 (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 기본 패키지 설치 (01번 노트북 실행용)
pip install -r requirements.txt

# 3) [03번 로컬 CPU 추론용] 가벼운 CPU 전용 PyTorch + 공식 LeRobot 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "lerobot[smolvla]"
```

* **코드 0줄로 MuJoCo 공식 Simulate UI 바로 열기:**
  ```powershell
  python -m mujoco.viewer --mjcf=assets/robots/so101/scene_pick_place.xml
  ```

---

## 3. 폴더 구조
* **`01_pick_and_place.ipynb`** : [로컬 CPU] 설치 확인 · IK 픽앤플레이스 · 3단 탑 쌓기 과제
* **`02_vla_train_colab.ipynb`** : [Colab T4 GPU] VLA 데이터셋 다운로드 · SmolVLA 학습 · Test 평가
* **`03_vla_inference.ipynb`** : [로컬 CPU] MuJoCo 공식 SO-101 VLA 추론 실습
* `so_arm/` : 로봇·IK·MuJoCo 추상화 패키지 (`base.py`, `ik.py`, `sim.py`, `real.py`)
* `vla/` : VLA 데이터셋·로컬 CPU 추론 추상화 패키지 (`dataset.py`, `policy.py`)
* `assets/robots/so101/` : 공식 `TheRobotStudio/SO-ARM100` 원본 MJCF · STL 메시 및 씬(`scene_pick_place.xml`)
* `PPT_OUTLINE.md` : Physical AI 핵심 문제 포함 단일 PPT 구성안
* `AI_GUIDE.md` : ChatGPT/Gemini/Claude에 붙여넣어 코드 생성에 쓰는 1장 명세서
