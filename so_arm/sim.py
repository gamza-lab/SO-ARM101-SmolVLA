"""MuJoCo 기반 SO-101 시뮬레이션 백엔드 (SOArmSim)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .base import GRIPPER_MAX, GRIPPER_MIN, HOME_JOINTS, JOINT_NAMES, Observation, SOArmBase
from .ik import IKSolver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = PROJECT_ROOT / "assets" / "robots" / "so101" / "scene_pick_place.xml"


class SOArmSim(SOArmBase):
    """선생님·학생이 15줄 코드로 SO-101을 제어할 수 있도록 추상화한 MuJoCo 래퍼."""

    def __init__(
        self,
        scene_path: Optional[str | Path] = None,
        viewer: bool = True,
        realtime: bool = True,
    ) -> None:
        self.scene_path = self._resolve_scene(scene_path)
        self.model = self._load_model_with_wrist_camera(self.scene_path)
        self.data = mujoco.MjData(self.model)
        # 두 집게 정중앙(grasp_center)을 IK 기준으로 사용 (없으면 공식 gripperframe 사용)
        ee_site = (
            "grasp_center"
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center") >= 0
            else "gripperframe"
        )
        self.ik = IKSolver(self.model, site_name=ee_site)
        self.realtime = realtime

        # 공식 6축 관절 및 액추에이터 인덱스 매핑
        self._joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in JOINT_NAMES
        ]
        self._qpos_ids = np.array([self.model.jnt_qposadr[j] for j in self._joint_ids], dtype=int)
        self._act_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in JOINT_NAMES
            ],
            dtype=int,
        )
        self._site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site)

        self._viewer = None
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

        # 에피소드 녹화 버퍼 (LeRobot 호환 포맷 저장용)
        self._recording = False
        self._record_task = ""
        self._record_frames: List[dict] = []
        self._record_stride = 15  # 500Hz / 15 ≈ 33Hz
        self._step_count = 0

        self.reset()

        if viewer and os.environ.get("SOARM_HEADLESS") != "1":
            self._launch_passive_viewer()
        if os.environ.get("SOARM_HEADLESS") == "1":
            self.realtime = False

    @staticmethod
    def _load_model_with_wrist_camera(scene_path: Path) -> mujoco.MjModel:
        """공식 so101_new_calib_camera.xml 원본을 수정하지 않고 MjSpec으로 wrist_cam 센서와 마찰을 보강합니다."""
        spec = mujoco.MjSpec.from_file(str(scene_path))
        # 공식 모델에 이미 wrist_cam이 없으면 공식 gripper 바디(손목 카메라 렌즈 위치)에 가상 카메라 부착
        has_wrist_cam = any(c.name == "wrist_cam" for c in spec.cameras)
        if not has_wrist_cam:
            gripper_body = spec.body("gripper")
            if gripper_body is not None:
                # 공식 gripper 바디 기준: 렌즈 위치에서 두 집게 사이 파지 지점을 조준
                cam = gripper_body.add_camera(name="wrist_cam")
                cam.pos = [0.008, 0.055, -0.020]
                cam.quat = [0.9487, -0.3162, 0.0, 0.0]
                cam.fovy = 65.0

                # 고정 집게(x=-0.0079) 기준으로 26mm 큐브를 꽉 집었을 때 정중앙(x≈+0.0055)에 맞춤
                site = gripper_body.add_site(name="grasp_center")
                site.pos = [0.0055, 0.0, -0.092]
                site.quat = [0.707107, 0.0, 0.707107, 0.0]
                site.size = [0.003, 0.003, 0.003]
                site.group = 3

        # 공식 STL 그리퍼의 오목(concave) 형상은 MuJoCo가 단일 볼록 껍질로 감싸 파지가 불안정하므로,
        # 3D 시각 외형(STL, group=2)은 100% 원본 유지하고 충돌(group=3)만 공식 집게 치수에 맞춘 패드 박스로 보강
        gripper_body = spec.body("gripper")
        if gripper_body is not None:
            for g in gripper_body.geoms:
                if g.group == 3:
                    g.contype = 0
                    g.conaffinity = 0
            # 고정 집게 충돌 패드 (공식 STL 고정 집게 내측면 x=-0.0079, 폭 15mm, 길이 55mm)
            pad_f = gripper_body.add_geom(name="fixed_jaw_pad")
            pad_f.type = mujoco.mjtGeom.mjGEOM_BOX
            pad_f.pos = [-0.012, 0.0, -0.078]
            pad_f.size = [0.004, 0.0075, 0.026]
            pad_f.group = 3
            pad_f.condim = 6
            pad_f.friction = [2.2, 0.03, 0.003]
            pad_f.solref = [0.004, 1.0]
            pad_f.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        moving_body = spec.body("moving_jaw_so101_v1")
        if moving_body is not None:
            for g in moving_body.geoms:
                if g.group == 3:
                    g.contype = 0
                    g.conaffinity = 0
            # 가동 집게 충돌 패드 (moving_jaw 로컬 좌표: 닫힘 시 고정 집게와 마주보는 내측면)
            pad_m = moving_body.add_geom(name="moving_jaw_pad")
            pad_m.type = mujoco.mjtGeom.mjGEOM_BOX
            pad_m.pos = [-0.004, -0.056, 0.019]
            pad_m.size = [0.004, 0.026, 0.0075]
            pad_m.group = 3
            pad_m.condim = 6
            pad_m.friction = [2.2, 0.03, 0.003]
            pad_m.solref = [0.004, 1.0]
            pad_m.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        return spec.compile()

    @staticmethod
    def _resolve_scene(scene_path: Optional[str | Path]) -> Path:
        if scene_path is None:
            return DEFAULT_SCENE
        p = Path(scene_path)
        if p.exists():
            return p.resolve()
        candidate = PROJECT_ROOT / "assets" / p
        if candidate.exists():
            return candidate.resolve()
        candidate2 = PROJECT_ROOT / p
        if candidate2.exists():
            return candidate2.resolve()
        raise FileNotFoundError(f"씬 XML 파일을 찾을 수 없습니다: {scene_path}")

    def _launch_passive_viewer(self) -> None:
        import mujoco.viewer

        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.cam.lookat[:] = [0.16, 0.0, 0.08]
        self._viewer.cam.distance = 0.68
        self._viewer.cam.azimuth = 135
        self._viewer.cam.elevation = -28
        self._viewer.sync()

    def launch_interactive_viewer(self) -> None:
        """Control 슬라이더로 관절 6개를 직접 만져보는 기본 MuJoCo 뷰어를 엽니다."""
        if os.environ.get("SOARM_HEADLESS") == "1":
            print("[헤드리스 확인 완료] SO-101 MuJoCo 모델이 정상 로드되었습니다.")
            return
        import mujoco.viewer

        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        mujoco.viewer.launch(self.model, self.data)

    def reset(self) -> Observation:
        """씬과 로봇을 홈 자세로 초기화합니다."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qpos_ids] = HOME_JOINTS
        self.data.ctrl[self._act_ids] = HOME_JOINTS
        mujoco.mj_forward(self.model, self.data)
        # 큐브가 바닥에 안정적으로 안착되도록 짧게 물리 스텝 진행
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
        return Observation(state=self.get_state(), timestamp=float(self.data.time))

    def get_state(self) -> np.ndarray:
        """현재 6축 관절 상태 [pan, lift, elbow, wrist_flex, wrist_roll, gripper]를 반환합니다."""
        return self.data.qpos[self._qpos_ids].copy()

    def get_ee_pos(self) -> Tuple[float, float, float]:
        """현재 그리퍼 끝점(gripperframe)의 (x, y, z) 좌표를 반환합니다."""
        pos = self.data.site_xpos[self._site_id]
        return float(pos[0]), float(pos[1]), float(pos[2])

    def get_camera_image(
        self, camera: str = "top_cam", width: int = 320, height: int = 240
    ) -> np.ndarray:
        """가상 카메라(top_cam / wrist_cam)의 RGB 이미지(H, W, 3, uint8)를 렌더링합니다."""
        key = (height, width)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def show_cameras(
        self,
        title: str = "SO-101 Camera Views",
        width: int = 320,
        height: int = 240,
        save_path: Optional[str | Path] = None,
    ) -> None:
        """주피터 노트북 셀 아래에 top_cam과 wrist_cam 화면을 나란히 출력합니다."""
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        available_fonts = {f.name for f in font_manager.fontManager.ttflist}
        for font_name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
            if font_name in available_fonts:
                plt.rcParams["font.family"] = font_name
                plt.rcParams["axes.unicode_minus"] = False
                break

        top_img = self.get_camera_image("top_cam", width=width, height=height)
        wrist_img = self.get_camera_image("wrist_cam", width=width, height=height)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        fig.suptitle(title, fontsize=12, fontweight="bold")
        axes[0].imshow(top_img)
        axes[0].set_title("top_cam (전체 작업대)")
        axes[0].axis("off")
        axes[1].imshow(wrist_img)
        axes[1].set_title("wrist_cam (손목 시점)")
        axes[1].axis("off")
        plt.tight_layout()

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=110)

        if os.environ.get("SOARM_HEADLESS") == "1":
            plt.close(fig)
        else:
            plt.show()

    def _step_physics(self, n_steps: int = 1) -> None:
        dt = float(self.model.opt.timestep)
        sync_every = max(1, int(round((1.0 / 60.0) / dt)))
        for _ in range(n_steps):
            t0 = time.perf_counter()
            mujoco.mj_step(self.model, self.data)
            self._step_count += 1

            if self._recording and (self._step_count % self._record_stride == 0):
                self._capture_record_frame()

            if self._viewer is not None and self._viewer.is_running():
                if self._step_count % sync_every == 0:
                    self._viewer.sync()
                    if self.realtime:
                        elapsed = time.perf_counter() - t0
                        sleep_time = dt * sync_every - elapsed
                        if sleep_time > 0:
                            time.sleep(sleep_time)

    def apply_action(self, action: Sequence[float], substeps: int = 16) -> None:
        """VLA / ACT 정책이 출력한 1스텝 목표 관절값(6축)을 적용합니다."""
        target = np.asarray(action, dtype=np.float64)
        if target.shape[0] != 6:
            raise ValueError(f"action은 6개 값이어야 합니다. (입력: {target.shape[0]}개)")
        low = self.model.actuator_ctrlrange[self._act_ids, 0]
        high = self.model.actuator_ctrlrange[self._act_ids, 1]
        self.data.ctrl[self._act_ids] = np.clip(target, low, high)
        self._step_physics(substeps)

    def move_joints(self, angles: Sequence[float], duration: float = 0.8) -> None:
        """현재 관절 각도에서 목표 관절 각도(5축 또는 6축)로 부드럽게 보간 이동합니다."""
        start = self.data.ctrl[self._act_ids].copy()
        target = start.copy()
        arr = np.asarray(angles, dtype=np.float64)
        if arr.shape[0] == 5:
            target[:5] = arr
        elif arr.shape[0] == 6:
            target[:] = arr
        else:
            raise ValueError("angles는 5축(팔) 또는 6축(팔+그리퍼) 길이여야 합니다.")

        low = self.model.actuator_ctrlrange[self._act_ids, 0]
        high = self.model.actuator_ctrlrange[self._act_ids, 1]
        target = np.clip(target, low, high)

        total_steps = max(1, int(round(duration / float(self.model.opt.timestep))))
        for i in range(1, total_steps + 1):
            # Cosine ease-in-out 보간으로 부드럽게 가감속
            alpha = 0.5 * (1.0 - np.cos(np.pi * i / total_steps))
            self.data.ctrl[self._act_ids] = (1.0 - alpha) * start + alpha * target
            self._step_physics(1)

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        wrist_roll: Optional[float] = None,
        duration: float = 0.8,
    ) -> bool:
        """역기구학(IK)으로 그리퍼 끝점을 (x, y, z) 좌표로 이동합니다."""
        current = self.get_state()
        q_arm, ok = self.ik.solve(
            target_pos=(x, y, z),
            current_arm_joints=current[:5],
            wrist_roll=wrist_roll,
            top_down=True,
        )
        if not ok:
            print(f"[안내] 목표 좌표 ({x:.3f}, {y:.3f}, {z:.3f})가 작업 영역 밖이거나 IK 오차가 큽니다.")
        self.move_joints(q_arm, duration=duration)
        return ok

    def set_gripper(self, open_ratio: float, duration: float = 0.4) -> None:
        """그리퍼 열림 비율을 설정합니다 (0.0=닫기, 1.0=열기)."""
        ratio = float(np.clip(open_ratio, 0.0, 1.0))
        target_pos = GRIPPER_MIN + ratio * (GRIPPER_MAX - GRIPPER_MIN)
        ctrl = self.data.ctrl[self._act_ids].copy()
        ctrl[5] = target_pos
        self.move_joints(ctrl, duration=duration)

    def wait(self, seconds: float = 0.5) -> None:
        """현재 자세를 유지하며 지정 시간(초)만큼 시뮬레이션을 진행합니다."""
        steps = max(1, int(round(seconds / float(self.model.opt.timestep))))
        self._step_physics(steps)

    # ------------------------------------------------------------------
    # 시뮬레이션 전용 유틸리티 (이름에 sim_ 접두사로 실물과 구분)
    # ------------------------------------------------------------------

    def sim_get_object_pos(self, name: str) -> Tuple[float, float, float]:
        """[시뮬레이션 전용] 물체(예: 'red_cube', 'basket')의 (x, y, z) 중심 좌표를 반환합니다."""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"씬에서 물체 '{name}'를 찾을 수 없습니다.")
        pos = self.data.xpos[body_id]
        return float(pos[0]), float(pos[1]), float(pos[2])

    def sim_set_object_pos(self, name: str, pos: Sequence[float], settle: bool = True) -> None:
        """[시뮬레이션 전용] 자유 물체(큐브 등)를 지정된 (x, y, z) 좌표로 이동합니다.

        여러 물체를 연달아 옮길 때는 settle=False로 모두 옮긴 뒤 마지막에 한 번만 wait()로 안정화하세요.
        (하나씩 물리를 진행하면 아직 옮기지 않은 물체와 겹쳐 튕겨 나갈 수 있습니다.)
        """
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"씬에서 물체 '{name}'를 찾을 수 없습니다.")
        jnt_adr = self.model.body_jntadr[body_id]
        if jnt_adr < 0:
            raise ValueError(f"'{name}'는 고정 물체라 위치를 바꿀 수 없습니다.")
        qpos_adr = self.model.jnt_qposadr[jnt_adr]
        dof_adr = self.model.jnt_dofadr[jnt_adr]
        self.data.qpos[qpos_adr : qpos_adr + 3] = np.asarray(pos, dtype=np.float64)
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        if settle:
            self._step_physics(40)

    def sim_randomize_cubes(
        self,
        seed: "Optional[int | np.random.Generator]" = None,
        shuffle_slots: bool = False,
    ) -> Dict[str, Tuple[float, float, float]]:
        """[시뮬레이션 전용] 빨강(좌)/파랑(중)/초록(우) 큐브를 각 구역에 ±1.5cm 지터로 배치합니다."""
        rng = np.random.default_rng(seed)
        slots = [(0.185, 0.115), (0.215, 0.045), (0.240, -0.025)]
        jitter = 0.015
        order = rng.permutation(len(slots)) if shuffle_slots else np.arange(len(slots))
        result: Dict[str, Tuple[float, float, float]] = {}

        for name, slot_idx in zip(("red_cube", "blue_cube", "green_cube"), order):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                continue
            sx, sy = slots[int(slot_idx)]
            cand = np.array(
                [sx + rng.uniform(-jitter, jitter), sy + rng.uniform(-jitter, jitter), 0.014]
            )
            self.sim_set_object_pos(name, cand, settle=False)
            result[name] = (float(cand[0]), float(cand[1]), float(cand[2]))
        self._step_physics(40)
        return result

    # ------------------------------------------------------------------
    # LeRobot 호환 에피소드 녹화 (강사 데이터 생성 및 추후 확장용)
    # ------------------------------------------------------------------

    def start_recording(self, task: str, fps: int = 30) -> None:
        """현재부터 로봇 동작(이미지 + 상태 + 액션)을 녹화합니다."""
        self._recording = True
        self._record_task = task
        self._record_frames = []
        self._record_stride = max(1, int(round((1.0 / fps) / float(self.model.opt.timestep))))

    def stop_recording(self) -> Dict[str, object]:
        """녹화를 종료하고 수집된 에피소드 딕셔너리를 반환합니다."""
        self._recording = False
        return {
            "task": self._record_task,
            "frames": self._record_frames,
        }

    def _capture_record_frame(self) -> None:
        self._record_frames.append(
            {
                "timestamp": float(self.data.time),
                "state": self.get_state(),
                "action": self.data.ctrl[self._act_ids].copy(),
                "top_cam": self.get_camera_image("top_cam", width=224, height=224),
                "wrist_cam": self.get_camera_image("wrist_cam", width=224, height=224),
            }
        )

    def hold_viewer(self, message: str = "완료되었습니다. 뷰어 창을 닫거나 Enter를 누르면 종료합니다.") -> None:
        """실습이 끝난 뒤 뷰어 창이 바로 닫히지 않도록 유지합니다."""
        if self._viewer is None:
            return
        print(message)
        try:
            while self._viewer.is_running():
                self._viewer.sync()
                time.sleep(0.03)
        except KeyboardInterrupt:
            pass

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
