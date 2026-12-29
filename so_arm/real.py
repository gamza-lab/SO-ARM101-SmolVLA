"""[추후 실물 SO-101 도입 시 확장 슬롯] LeRobot 실물 로봇 백엔드 템플릿.

실물 SO-101 로봇팔이 준비되면 실습 코드에서 단 한 줄만 교체하면 됩니다:
    from so_arm import SOArmSim as SOArm   -->   from so_arm import SOArmReal as SOArm

IK(역기구학)는 시뮬레이터와 동일한 so_arm.ik.IKSolver를 그대로 재사용합니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import mujoco
import numpy as np

from .base import HOME_JOINTS, JOINT_NAMES, Observation, SOArmBase
from .ik import IKSolver
from .sim import DEFAULT_SCENE


class SOArmReal(SOArmBase):
    """실물 SO-101 (Feetech STS3215 + LeRobot SO101Follower) 연결용 어댑터 템플릿."""

    def __init__(
        self,
        port: str = "COM3",
        top_cam_index: int = 0,
        wrist_cam_index: int = 1,
        robot_xml: Optional[str | Path] = None,
    ) -> None:
        self.port = port
        self.top_cam_index = top_cam_index
        self.wrist_cam_index = wrist_cam_index

        # 실물 로봇도 시뮬레이터와 동일한 공식 SO-101 IK 솔버를 재사용합니다.
        xml_path = Path(robot_xml) if robot_xml else DEFAULT_SCENE
        self._ik_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.ik = IKSolver(self._ik_model, site_name="gripperframe")

        # 추후 실물 SO-101 도입 시 아래 LeRobot 연결 코드를 활성화하세요:
        # from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        # from lerobot.cameras.opencv import OpenCVCameraConfig
        # config = SO101FollowerConfig(
        #     port=self.port,
        #     cameras={
        #         "top_cam": OpenCVCameraConfig(index_or_path=self.top_cam_index, width=640, height=480, fps=30),
        #         "wrist_cam": OpenCVCameraConfig(index_or_path=self.wrist_cam_index, width=640, height=480, fps=30),
        #     },
        # )
        # self._robot = SO101Follower(config)
        # self._robot.connect()
        raise NotImplementedError(
            "SOArmReal은 추후 실물 SO-101 로봇팔 도입 시 연결하는 확장 백엔드입니다.\n"
            "현재 연수에서는 `from so_arm import SOArmSim`을 사용해 주세요.\n"
            f"(참고: 실물 연결 시 포트={self.port}, 관절 순서={JOINT_NAMES})"
        )

    def reset(self) -> Observation:
        self.move_joints(HOME_JOINTS, duration=1.0)
        return self.get_observation()

    def get_state(self) -> np.ndarray:
        raise NotImplementedError

    def get_camera_image(
        self, camera: str = "top_cam", width: int = 320, height: int = 240
    ) -> np.ndarray:
        raise NotImplementedError

    def apply_action(self, action: Sequence[float]) -> None:
        raise NotImplementedError

    def move_joints(self, angles: Sequence[float], duration: float = 0.8) -> None:
        raise NotImplementedError

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        wrist_roll: float = 0.0,
        duration: float = 0.8,
    ) -> bool:
        q_arm, ok = self.ik.solve((x, y, z), self.get_state()[:5], wrist_roll=wrist_roll)
        self.move_joints(q_arm, duration=duration)
        return ok

    def set_gripper(self, open_ratio: float, duration: float = 0.4) -> None:
        raise NotImplementedError

    def wait(self, seconds: float = 0.5) -> None:
        import time

        time.sleep(seconds)
