"""SO-ARM (SO-101) 교육용 추상화 패키지.

Sim(MuJoCo)과 추후 도입될 Real(실물 LeRobot)이 동일한 인터페이스(SOArmBase)를 공유합니다.
"""

from .base import GRIPPER_MAX, GRIPPER_MIN, HOME_JOINTS, JOINT_NAMES, Observation, SOArmBase
from .ik import IKSolver
from .real import SOArmReal
from .sim import SOArmSim

__all__ = [
    "JOINT_NAMES",
    "HOME_JOINTS",
    "GRIPPER_MIN",
    "GRIPPER_MAX",
    "Observation",
    "SOArmBase",
    "SOArmSim",
    "SOArmReal",
    "IKSolver",
]
