"""MuJoCo Jacobian 기반 역기구학(IK) 솔버.

실시간 시뮬레이터와 독립된 MjData 사본을 사용하므로,
SOArmSim(시뮬레이션)뿐 아니라 추후 SOArmReal(실물 SO-101)에서도
동일한 IK 모듈을 그대로 재사용할 수 있습니다.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import mujoco
import numpy as np

from .base import HOME_JOINTS, JOINT_NAMES


class IKSolver:
    """그리퍼 끝점(gripperframe)을 목표 (x, y, z)에 수직 아래 자세로 맞추는 IK 솔버."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "gripperframe") -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"MuJoCo 모델에서 site '{site_name}'를 찾을 수 없습니다.")

        # 앞 5개 팔 관절(그리퍼 제외)의 qpos / dof 인덱스 매핑
        self.arm_joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in JOINT_NAMES[:5]
        ]
        self.qpos_ids = np.array([model.jnt_qposadr[jid] for jid in self.arm_joint_ids], dtype=int)
        self.dof_ids = np.array([model.jnt_dofadr[jid] for jid in self.arm_joint_ids], dtype=int)
        self.lower = np.array([model.jnt_range[jid, 0] for jid in self.arm_joint_ids], dtype=float)
        self.upper = np.array([model.jnt_range[jid, 1] for jid in self.arm_joint_ids], dtype=float)

    def solve(
        self,
        target_pos: Sequence[float],
        current_arm_joints: Optional[Sequence[float]] = None,
        wrist_roll: Optional[float] = None,
        top_down: bool = True,
        max_iters: int = 120,
        tol: float = 1e-3,
    ) -> Tuple[np.ndarray, bool]:
        """목표 (x, y, z)에 도달하는 5축 관절 각도와 성공 여부를 반환합니다."""
        target = np.asarray(target_pos, dtype=np.float64)

        # 초기 추정값 설정: shoulder_pan을 목표 방향(atan2)으로 먼저 맞춰 수렴 안정화
        if current_arm_joints is not None:
            q_arm = np.asarray(current_arm_joints[:5], dtype=np.float64).copy()
        else:
            q_arm = HOME_JOINTS[:5].copy()

        # 공식 SO-101 shoulder_pan은 +방향이 -Y(시계방향)이므로 부호 반전(-atan2)
        pan_guess = float(-np.arctan2(target[1], max(target[0], 1e-4)))
        # wrist_roll이 None이면 작업대 좌표축과 집게 방향을 자동 정렬해 어느 위치의 큐브도 반듯하게 파지
        roll_target = pan_guess if wrist_roll is None else wrist_roll
        q_arm[0] = np.clip(pan_guess, self.lower[0], self.upper[0])
        q_arm[4] = np.clip(roll_target, self.lower[4], self.upper[4])

        # 앞 4개 관절(pan, lift, elbow, wrist_flex)만 위치+수직 자세에 사용 (wrist_roll은 사용자 지정 유지)
        active_cols = self.dof_ids[:4]
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        desired_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        damping = 1e-3

        self.data.qpos[:] = self.model.qpos0[:]

        for _ in range(max_iters):
            self.data.qpos[self.qpos_ids] = q_arm
            mujoco.mj_forward(self.model, self.data)

            curr_pos = self.data.site_xpos[self.site_id]
            pos_err = target - curr_pos

            if top_down:
                site_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
                # 공식 so101_new_calib.xml에서 site의 +X축(열 0)이 그리퍼 전방 방향!
                curr_forward = site_mat[:, 0]
                rot_err = np.cross(curr_forward, desired_down)
                # 위치 오차 최우선, 수직 자세는 관절 한계 내에서 부드럽게 유도
                err = np.concatenate([pos_err, 0.05 * rot_err])
            else:
                err = pos_err

            if np.linalg.norm(pos_err) < tol:
                return q_arm, True

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            if top_down:
                J = np.vstack([jacp[:, active_cols], 0.05 * jacr[:, active_cols]])
            else:
                J = jacp[:, active_cols]

            # Damped Least Squares (Levenberg-Marquardt)
            jjt = J @ J.T + damping * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(jjt, err)
            dq = np.clip(dq, -0.25, 0.25)

            q_arm[:4] = np.clip(q_arm[:4] + dq, self.lower[:4], self.upper[:4])
            q_arm[4] = np.clip(roll_target, self.lower[4], self.upper[4])

        # 최종 오차 확인 (5mm 이내면 실용적 성공; 수직 자세 제약 때문에 실패했다면 위치 우선으로 1회 재시도)
        self.data.qpos[self.qpos_ids] = q_arm
        mujoco.mj_forward(self.model, self.data)
        final_err = float(np.linalg.norm(target - self.data.site_xpos[self.site_id]))
        if final_err >= 0.008 and top_down:
            return self.solve(
                target_pos=target,
                current_arm_joints=q_arm,
                wrist_roll=wrist_roll,
                top_down=False,
                max_iters=max_iters,
                tol=tol,
            )
        return q_arm, final_err < 0.008
