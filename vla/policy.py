"""VLA(Vision-Language-Action) 및 추후 모방학습(ACT) 정책 추상화 모듈.

수강생은 5줄 코드로 동일한 인터페이스를 사용합니다:
    from so_arm import SOArmSim
    from vla import VLAPolicy

    robot = SOArmSim("scenes/pick_place.xml")
    policy = VLAPolicy("demo")  # 또는 Hugging Face SmolVLA 경로 / 강사 GPU 서버 URL
    policy.run(robot, prompt="Pick up the red cube and put it in the basket")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import mujoco
import numpy as np

from so_arm import GRIPPER_MAX, GRIPPER_MIN, HOME_JOINTS, Observation, SOArmBase, SOArmSim


class PolicyBase(ABC):
    """VLA(SmolVLA)와 추후 모방학습(ACT)이 공유하는 표준 정책 인터페이스."""

    def reset(self) -> None:
        """에피소드 시작 시 내부 상태를 초기화합니다."""

    @abstractmethod
    def select_action(self, obs: Observation, prompt: str = "") -> np.ndarray:
        """현재 관측(이미지+관절각)과 자연어 명령을 받아 6축 목표 액션을 반환합니다."""

    def run(
        self,
        robot: SOArmBase,
        prompt: str = "Pick up the red cube and put it in the basket",
        max_steps: int = 240,
    ) -> None:
        """표준 4줄 제어 루프 (Sim과 Real 모두 동일하게 동작)."""
        self.reset()
        print(f"[VLA 실행] 명령어: \"{prompt}\"")
        for step in range(max_steps):
            obs = robot.get_observation(cameras=("top_cam", "wrist_cam"), width=224, height=224)
            action = self.select_action(obs, prompt=prompt)
            if action is None:
                print(f"[VLA 완료] {step} 스텝에서 작업을 마쳤습니다.")
                break
            robot.apply_action(action)


class _VisionLanguageDemoBackend:
    """GPU나 사전 학습 체크포인트 없이도 '시각(카메라) + 언어 -> 행동' 파이프라인을 체험하는 경량 데모 백엔드.

    중요: 시뮬레이터 정답 좌표(sim_get_object_pos)를 전혀 쓰지 않고,
    오직 top_cam RGB 이미지의 색상 검출 + 카메라 역투영(ray-plane intersection)으로 물체 위치를 추정합니다.
    """

    def __init__(self, robot: Optional[SOArmSim] = None) -> None:
        self._robot = robot
        self._waypoints: list[tuple[np.ndarray, int]] = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_q: Optional[np.ndarray] = None

    @staticmethod
    def _parse_color(prompt: str) -> str:
        p = prompt.lower()
        if any(k in p for k in ("blue", "파랑", "파란")):
            return "blue"
        if any(k in p for k in ("green", "초록", "녹색")):
            return "green"
        return "red"

    @staticmethod
    def _segment_color_centroid(rgb: np.ndarray, color: str) -> Optional[Tuple[float, float]]:
        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)
        if color == "red":
            # 비율 기반 검출: 그림자 진 주황색 그리퍼(R/G≈2.26, G>>B)와 빨간 큐브(R/G≈4.4, G≈B)를 100% 분리
            mask = (r > 120) & (r > 2.8 * np.maximum(g, 1)) & (r > 2.8 * np.maximum(b, 1)) & (np.abs(g - b) < 25)
        elif color == "blue":
            mask = (b > 110) & (b > 2.2 * np.maximum(r, 1)) & (b > 1.4 * np.maximum(g, 1))
        else:
            mask = (g > 100) & (g > 2.2 * np.maximum(r, 1)) & (g > 1.5 * np.maximum(b, 1))

        ys, xs = np.nonzero(mask)
        if len(xs) < 8:
            return None
        return float(np.mean(xs)), float(np.mean(ys))

    @staticmethod
    def _pixel_to_table_xy(
        robot: SOArmSim, u: float, v: float, width: int, height: int, z_plane: float = 0.016
    ) -> Tuple[float, float]:
        """top_cam 픽셀 좌표 (u, v)를 테이블 높이(z_plane)의 3D (x, y)로 역투영합니다."""
        cam_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")
        fovy_rad = np.deg2rad(float(robot.model.cam_fovy[cam_id]))
        fy = 0.5 * height / np.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * width
        cy = 0.5 * height

        # MuJoCo 카메라 좌표계: +X 오른쪽, +Y 위쪽, -Z 전방
        ray_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
        ray_cam /= np.linalg.norm(ray_cam)

        cam_pos = robot.data.cam_xpos[cam_id]
        cam_rot = robot.data.cam_xmat[cam_id].reshape(3, 3)
        ray_world = cam_rot @ ray_cam

        t = (z_plane - cam_pos[2]) / ray_world[2]
        hit = cam_pos + t * ray_world
        return float(hit[0]), float(hit[1])

    def _plan_from_observation(self, obs: Observation, prompt: str) -> None:
        if self._robot is None:
            raise RuntimeError("demo 백엔드는 SOArmSim 인스턴스가 필요합니다.")
        color = self._parse_color(prompt)
        img = obs.images["top_cam"]
        h, w = img.shape[:2]
        uv = self._segment_color_centroid(img, color)
        if uv is None:
            print(f"[VLA-Demo] 카메라에서 '{color}' 블록을 찾지 못했습니다.")
            self._waypoints = []
            return

        x_est, y_est = self._pixel_to_table_xy(self._robot, uv[0], uv[1], w, h, z_plane=0.014)
        print(f"[VLA-Demo] 카메라 인식 완료 -> 대상='{color}', 추정 위치=({x_est:.3f}, {y_est:.3f})")

        # 목표 바구니 위치 (공식 SO-101 씬 기본 바구니 좌표)
        bx, by = 0.19, -0.15

        def solve_pose(x: float, y: float, z: float, grip: float, seed_q: np.ndarray) -> np.ndarray:
            q_arm, _ = self._robot.ik.solve((x, y, z), current_arm_joints=seed_q[:5], top_down=True)
            return np.concatenate([q_arm, [grip]])

        q0 = obs.state.copy()
        q1 = solve_pose(x_est, y_est, 0.095, GRIPPER_MAX, q0)
        q2 = solve_pose(x_est, y_est, 0.015, GRIPPER_MAX, q1)
        q3 = q2.copy()
        q3[5] = GRIPPER_MIN
        q4 = solve_pose(x_est, y_est, 0.105, GRIPPER_MIN, q3)
        q5 = solve_pose(bx, by, 0.105, GRIPPER_MIN, q4)
        q6 = solve_pose(bx, by, 0.050, GRIPPER_MIN, q5)
        q7 = q6.copy()
        q7[5] = GRIPPER_MAX
        q8 = solve_pose(bx, by, 0.115, GRIPPER_MAX, q7)

        self._waypoints = [
            (q1, 22),
            (q2, 18),
            (q3, 14),
            (q4, 20),
            (q5, 24),
            (q6, 16),
            (q7, 12),
            (q8, 16),
            (HOME_JOINTS.copy(), 18),
        ]
        self._wp_idx = 0
        self._wp_step = 0
        self._start_q = obs.state.copy()

    def reset(self) -> None:
        self._waypoints = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_q = None

    def select_action(self, obs: Observation, prompt: str) -> Optional[np.ndarray]:
        if not self._waypoints and self._wp_idx == 0 and self._start_q is None:
            self._plan_from_observation(obs, prompt)
            if not self._waypoints:
                return None

        if self._wp_idx >= len(self._waypoints):
            return None

        target_q, n_steps = self._waypoints[self._wp_idx]
        self._wp_step += 1
        alpha = 0.5 * (1.0 - np.cos(np.pi * min(self._wp_step, n_steps) / n_steps))
        action = (1.0 - alpha) * self._start_q + alpha * target_q

        if self._wp_step >= n_steps:
            self._wp_idx += 1
            self._wp_step = 0
            self._start_q = target_q.copy()

        return action


class VLAPolicy(PolicyBase):
    """로컬 CPU(또는 GPU) 추론을 지원하는 공식 LeRobot SmolVLA / ACT 정책 래퍼.

    Args:
        model_source:
            1) "demo" : torch/lerobot 설치 없이 카메라 시각 인식 + 언어 파싱으로 VLA 흐름 즉시 체험
            2) 로컬 체크포인트 폴더 경로 (예: "weight/my_soarm_smolvla") 또는 Hugging Face 모델 ID
        policy_type: "smolvla" (VLA) 또는 "act" (추후 모방학습 확장용)
        device: 기본값 "cpu" (로컬 CPU 추론). GPU 사용 시 "cuda" 또는 "auto"
    """

    def __init__(
        self,
        model_source: str = "demo",
        policy_type: str = "smolvla",
        device: str = "cpu",
        n_action_steps: Optional[int] = 10,
    ) -> None:
        self.model_source = model_source
        self.policy_type = policy_type.lower()
        self.device = device
        self.n_action_steps = n_action_steps
        self._mode = "demo" if model_source == "demo" else "lerobot"
        self._demo: Optional[_VisionLanguageDemoBackend] = None
        self._hf_policy = None
        self._preprocessor = None
        self._postprocessor = None
        self._torch = None

        if self._mode == "lerobot":
            self._load_lerobot_policy()
        else:
            print("[VLA] 로컬 Vision+Language 데모 모드 (Colab 학습 후 model_source에 체크포인트 경로를 넣으세요)")

    def _load_lerobot_policy(self) -> None:
        try:
            import torch

            self._torch = torch
            if self.policy_type == "act":
                from lerobot.policies.act.modeling_act import ACTPolicy as Cls
            else:
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Cls
        except ImportError as exc:
            raise ImportError(
                "Colab에서 학습한 SmolVLA / ACT 체크포인트를 로컬 CPU에서 실행하려면 CPU용 PyTorch와 LeRobot이 필요합니다.\n"
                "설치:\n"
                "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
                '  pip install "lerobot[smolvla]"'
            ) from exc

        dev = self.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        print(f"[VLA] 공식 LeRobot '{self.policy_type}' 모델 로딩 중: {self.model_source} (device={self.device})")
        if self.device == "cpu":
            print("[안내] CPU 추론 모드입니다. Action Chunk(약 50스텝)마다 수 초의 계산 대기가 발생할 수 있습니다.")
        self._hf_policy = Cls.from_pretrained(self.model_source)
        if self.n_action_steps is not None and hasattr(self._hf_policy.config, "n_action_steps"):
            self._hf_policy.config.n_action_steps = min(
                self.n_action_steps, getattr(self._hf_policy.config, "chunk_size", self.n_action_steps)
            )
        self._hf_policy.to(self.device)
        self._hf_policy.eval()

        # Colab 8단계에서 함께 저장된 공식 전/후처리기가 있으면 자동 로드
        try:
            from lerobot.policies.factory import make_pre_post_processors

            self._preprocessor, self._postprocessor = make_pre_post_processors(
                self._hf_policy.config,
                pretrained_path=self.model_source,
                preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            )
        except Exception:
            self._preprocessor = None
            self._postprocessor = None

    def reset(self) -> None:
        if self._demo is not None:
            self._demo.reset()
        if self._hf_policy is not None and hasattr(self._hf_policy, "reset"):
            self._hf_policy.reset()

    def _select_from_lerobot(self, obs: Observation, prompt: str) -> np.ndarray:
        torch = self._torch
        batch = {
            "observation.state": torch.from_numpy(obs.state).float().unsqueeze(0).to(self.device),
            "task": [prompt],
        }

        # 데이터셋마다 카메라 키 이름이 다를 수 있으므로(예: up/side vs top_cam/wrist_cam)
        # 학습된 정책이 기대하는 image_features 키에 순서대로 자동 매핑
        local_imgs = list(obs.images.values())
        expected_cam_keys = list(getattr(self._hf_policy.config, "image_features", {}).keys())
        if expected_cam_keys:
            for idx, cam_key in enumerate(expected_cam_keys):
                img = local_imgs[idx] if idx < len(local_imgs) else local_imgs[0]
                tensor = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
                batch[cam_key] = tensor
        else:
            for cam_name, img in obs.images.items():
                tensor = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
                batch[f"observation.images.{cam_name}"] = tensor

        if self._preprocessor is not None:
            batch = self._preprocessor(batch)

        with torch.inference_mode():
            action = self._hf_policy.select_action(batch)

        if self._postprocessor is not None:
            action = self._postprocessor(action)

        return action.squeeze(0).detach().cpu().numpy().astype(np.float64)

    def select_action(self, obs: Observation, prompt: str = "") -> Optional[np.ndarray]:
        if self._mode == "demo":
            if self._demo is None:
                raise RuntimeError("demo 모드에서는 policy.run(robot, prompt)를 사용해 주세요.")
            return self._demo.select_action(obs, prompt)
        return self._select_from_lerobot(obs, prompt)

    def run(
        self,
        robot: SOArmBase,
        prompt: str = "Pick up the red cube and put it in the basket",
        max_steps: int = 120,
    ) -> None:
        if self._mode == "demo":
            if not isinstance(robot, SOArmSim):
                raise RuntimeError("demo 모드는 MuJoCo(SOArmSim) 전용입니다.")
            self._demo = _VisionLanguageDemoBackend(robot)
            self.reset()
            print(f"[VLA 실행] 명령어: \"{prompt}\"")
            for step in range(max(max_steps, 200)):
                obs = robot.get_observation(cameras=("top_cam", "wrist_cam"), width=256, height=256)
                action = self.select_action(obs, prompt=prompt)
                if action is None:
                    print(f"[VLA 완료] {step} 스텝에서 작업을 마쳤습니다.")
                    break
                robot.apply_action(action, substeps=16)
            return

        # 공식 LeRobot SmolVLA / ACT 추론 루프 (데이터셋과 동일한 20 FPS = 25 substeps, 256x256)
        self.reset()
        print(f"[VLA 실행] 명령어: \"{prompt}\" (device={self.device}, max_steps={max_steps})")
        for step in range(max_steps):
            obs = robot.get_observation(cameras=("top_cam", "wrist_cam"), width=256, height=256)
            action = self.select_action(obs, prompt=prompt)
            if action is None:
                print(f"[VLA 완료] {step} 스텝에서 작업을 마쳤습니다.")
                break
            robot.apply_action(action, substeps=25)
            if (step + 1) % 25 == 0 or step == max_steps - 1:
                print(f"  - Step {step + 1}/{max_steps} 진행 중...")
