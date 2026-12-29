"""Sim(MuJoCo)과 Real(실물 SO-101)이 공유하는 표준 로봇 인터페이스."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np

# Hugging Face LeRobot / SO-101 공식 6축 관절 이름 및 순서
JOINT_NAMES: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 공식 SO-101 그리퍼 힌지 각도 범위 (rad): -0.10 = 꽉 닫힘, 0.65 = 열림 (간격 약 58mm)
GRIPPER_MIN: float = -0.10
GRIPPER_MAX: float = 0.65

# 공식 SO-101 기본 홈 자세: 작업대 위를 내려다보며 그리퍼가 열린 상태
HOME_JOINTS: np.ndarray = np.array([0.0, -0.35, 0.55, 1.37, 0.0, 0.65], dtype=np.float64)


@dataclass
class Observation:
    """LeRobot / VLA 표준 관측 데이터 구조."""

    state: np.ndarray  # (6,) 현재 6축 관절 값
    images: Dict[str, np.ndarray] = field(default_factory=dict)  # {"top_cam": HxWx3, ...}
    timestamp: float = 0.0


class SOArmBase(ABC):
    """SO-ARM 공통 인터페이스.

    현재는 SOArmSim(MuJoCo)을 사용하고, 추후 실물 로봇 추가 시
    SOArmReal(LeRobot)로 백엔드만 교체해도 실습 코드가 그대로 동작합니다.
    """

    @abstractmethod
    def reset(self) -> Observation:
        """로봇을 기본 홈 자세로 초기화합니다."""

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """현재 6축 관절 값 [pan, lift, elbow, wrist_flex, wrist_roll, gripper]를 반환합니다."""

    @abstractmethod
    def get_camera_image(
        self, camera: str = "top_cam", width: int = 320, height: int = 240
    ) -> np.ndarray:
        """지정된 카메라의 RGB 이미지(H, W, 3, uint8)를 반환합니다."""

    def get_observation(
        self,
        cameras: Sequence[str] = ("top_cam", "wrist_cam"),
        width: int = 320,
        height: int = 240,
    ) -> Observation:
        """VLA / 모방학습(ACT) 정책에 바로 넣을 수 있는 표준 관측값을 반환합니다."""
        images = {cam: self.get_camera_image(cam, width=width, height=height) for cam in cameras}
        return Observation(state=self.get_state(), images=images)

    @abstractmethod
    def apply_action(self, action: Sequence[float]) -> None:
        """정책(VLA / ACT)이 출력한 1스텝 목표 관절값(6축)을 적용합니다."""

    @abstractmethod
    def move_joints(self, angles: Sequence[float], duration: float = 0.8) -> None:
        """목표 관절 각도(5축 또는 6축)로 부드럽게 이동합니다."""

    @abstractmethod
    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        wrist_roll: float | None = None,
        duration: float = 0.8,
    ) -> bool:
        """역기구학(IK)을 사용해 그리퍼 끝점을 (x, y, z) 좌표로 이동합니다."""

    @abstractmethod
    def set_gripper(self, open_ratio: float, duration: float = 0.4) -> None:
        """그리퍼 열림 비율을 설정합니다 (0.0=닫기, 1.0=열기)."""

    def open_gripper(self, duration: float = 0.35) -> None:
        """그리퍼를 활짝 엽니다."""
        self.set_gripper(1.0, duration=duration)

    def close_gripper(self, duration: float = 0.45) -> None:
        """그리퍼를 닫아 물체를 집습니다."""
        self.set_gripper(0.0, duration=duration)

    @abstractmethod
    def wait(self, seconds: float = 0.5) -> None:
        """현재 자세를 유지하며 지정된 시간(초)만큼 대기합니다."""

    def close(self) -> None:
        """리소스를 정리합니다."""

    def __enter__(self) -> "SOArmBase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
