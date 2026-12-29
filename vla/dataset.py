"""LeRobot 표준 포맷 기반 VLA 데이터셋 다운로드 · 탐색 · 시각화 도우미.

사용법 (연수 4장):
    from vla import download_dataset, inspect_dataset, preview_dataset

    ds_dir = download_dataset("demo")        # 또는 Hugging Face repo_id (예: "lerobot/svla_so100_pickplace")
    inspect_dataset(ds_dir)
    preview_dataset(ds_dir, episode=0)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from so_arm import JOINT_NAMES, SOArmSim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"

CUBE_PROMPTS = [
    ("red_cube", "Pick up the red cube and put it in the basket"),
    ("blue_cube", "Pick up the blue cube and put it in the basket"),
    ("green_cube", "Pick up the green cube and put it in the basket"),
]


def _run_pick_and_place_episode(arm: SOArmSim, cube_name: str, task: str) -> Dict[str, object]:
    """MuJoCo에서 단일 픽앤플레이스 에피소드를 실행하고 녹화합니다."""
    arm.reset()
    arm.sim_randomize_cubes()
    x, y, z = arm.sim_get_object_pos(cube_name)
    bx, by, _ = arm.sim_get_object_pos("basket")

    arm.start_recording(task=task, fps=15)
    arm.open_gripper(duration=0.20)
    arm.move_to(x, y, z + 0.08, duration=0.55)
    arm.move_to(x, y, z + 0.002, duration=0.45)
    arm.close_gripper(duration=0.35)
    arm.wait(0.15)
    arm.move_to(x, y, z + 0.10, duration=0.50)
    arm.move_to(bx, by, 0.10, duration=0.65)
    arm.move_to(bx, by, 0.05, duration=0.35)
    arm.open_gripper(duration=0.25)
    arm.move_to(bx, by, 0.11, duration=0.35)
    return arm.stop_recording()


def generate_mujoco_dataset(
    output_dir: str | Path = DEFAULT_CACHE_DIR / "so101_mujoco_demo",
    num_episodes: int = 3,
    seed: int = 42,
) -> Path:
    """강사 준비용 또는 오프라인 데모용 MuJoCo SO-101 데이터셋(LeRobot 호환 구조)을 생성합니다."""
    out = Path(output_dir)
    meta_dir = out / "meta"
    ep_dir = out / "episodes"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    tasks_seen: List[str] = []
    episodes_meta: List[dict] = []
    total_frames = 0

    print(f"[데이터셋 생성] MuJoCo SO-101 데모 데이터 {num_episodes}개 에피소드 생성 중...")
    with SOArmSim(viewer=False, realtime=False) as arm:
        for idx in range(num_episodes):
            cube_name, task = CUBE_PROMPTS[idx % len(CUBE_PROMPTS)]
            if task not in tasks_seen:
                tasks_seen.append(task)

            ep = _run_pick_and_place_episode(arm, cube_name=cube_name, task=task)
            frames = ep["frames"]
            if not frames:
                continue

            timestamps = np.array([f["timestamp"] for f in frames], dtype=np.float32)
            states = np.stack([f["state"] for f in frames], axis=0).astype(np.float32)
            actions = np.stack([f["action"] for f in frames], axis=0).astype(np.float32)
            top_imgs = np.stack([f["top_cam"] for f in frames], axis=0).astype(np.uint8)
            wrist_imgs = np.stack([f["wrist_cam"] for f in frames], axis=0).astype(np.uint8)

            ep_file = ep_dir / f"episode_{idx:04d}.npz"
            np.savez_compressed(
                ep_file,
                timestamp=timestamps,
                observation_state=states,
                action=actions,
                observation_images_top_cam=top_imgs,
                observation_images_wrist_cam=wrist_imgs,
                task=np.array(task),
            )
            episodes_meta.append(
                {
                    "episode_index": idx,
                    "tasks": [task],
                    "length": len(frames),
                    "file": f"episodes/episode_{idx:04d}.npz",
                }
            )
            total_frames += len(frames)
            print(f"  - Episode {idx}: {len(frames)} frames | task='{task}'")

    info = {
        "codebase_version": "workshop-lerobot-compatible-v1",
        "robot_type": "so101",
        "fps": 15,
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [6], "names": list(JOINT_NAMES)},
            "action": {"dtype": "float32", "shape": [6], "names": list(JOINT_NAMES)},
            "observation.images.top_cam": {"dtype": "image", "shape": [224, 224, 3]},
            "observation.images.wrist_cam": {"dtype": "image", "shape": [224, 224, 3]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for tid, t in enumerate(tasks_seen):
            f.write(json.dumps({"task_index": tid, "task": t}, ensure_ascii=False) + "\n")
    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for row in episodes_meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[완료] 데이터셋 저장 위치: {out}")
    return out


def download_dataset(
    repo_id: str = "lerobot/svla_so101_pickplace",
    local_dir: str | Path = DEFAULT_CACHE_DIR,
    max_episodes: int = 3,
    force_regenerate: bool = False,
    fallback_demo: bool = True,
) -> Path:
    """공식 LeRobot VLA 데이터셋을 다운로드합니다.

    Args:
        repo_id:
            - "lerobot/svla_so101_pickplace": Hugging Face 공식 SO-101 픽앤플레이스 데이터셋
            - "demo": 오프라인 실습용 공식 SO-101 MuJoCo 샘플 데이터셋
        local_dir: 로컬 저장 폴더
        max_episodes: 오프라인 데모 생성 시 에피소드 개수
        fallback_demo: 오프라인/방화벽 환경에서 다운로드 실패 시 로컬 MuJoCo 데모로 자동 전환 여부
    """
    base_dir = Path(local_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    if repo_id == "demo":
        target = base_dir / "so101_mujoco_demo"
        if force_regenerate or not (target / "meta" / "info.json").exists():
            return generate_mujoco_dataset(target, num_episodes=max_episodes)
        print(f"[캐시 사용] 기존 MuJoCo SO-101 데모 데이터셋을 불러옵니다: {target}")
        return target

    # Hugging Face Hub에서 공식 LeRobot 데이터셋 다운로드
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Hugging Face 데이터셋 다운로드에는 `huggingface_hub`가 필요합니다.\n"
            "설치: pip install huggingface_hub"
        ) from exc

    safe_name = repo_id.replace("/", "__")
    target = base_dir / safe_name
    if (target / "meta" / "info.json").exists() and not force_regenerate:
        print(f"[캐시 사용] 기존 다운로드된 공식 데이터셋을 불러옵니다: {target}")
        return target

    print(f"[공식 데이터셋 다운로드] Hugging Face '{repo_id}' 메타데이터 및 샘플 데이터를 받는 중...")
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target),
            allow_patterns=["meta/*", "data/chunk-000/*", "videos/chunk-000/*", "episodes/*", "README.md"],
        )
        print(f"[완료] 다운로드 경로: {target}")
        return target
    except Exception as exc:
        if not fallback_demo:
            raise
        print(f"[오프라인 자동 전환] '{repo_id}' 다운로드 실패({type(exc).__name__}) -> 로컬 MuJoCo SO-101 데모로 전환합니다.")
        return download_dataset("demo", local_dir=local_dir, max_episodes=max_episodes)


def inspect_dataset(dataset_dir: str | Path) -> Dict[str, object]:
    """데이터셋의 메타데이터(로봇, 관절, 카메라, 에피소드 수, 태스크)를 한눈에 출력합니다."""
    root = Path(dataset_dir)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"LeRobot 메타데이터(meta/info.json)가 없습니다: {root}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    tasks: List[str] = []
    tasks_path = root / "meta" / "tasks.jsonl"
    if tasks_path.exists():
        for line in tasks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tasks.append(json.loads(line).get("task", ""))

    features = info.get("features", {})
    cameras = [k for k in features if "images" in k]

    print("=" * 60)
    print(f"데이터셋 경로 : {root}")
    print(f"로봇 타입     : {info.get('robot_type', 'unknown')}")
    print(f"에피소드 수   : {info.get('total_episodes', '?')}개 (총 {info.get('total_frames', '?')} 프레임, {info.get('fps', '?')} FPS)")
    print(f"카메라 입력   : {cameras}")
    if "observation.state" in features:
        print(f"관절 상태     : {features['observation.state'].get('names', features['observation.state'].get('shape'))}")
    if tasks:
        print("자연어 태스크 :")
        for i, t in enumerate(tasks[:5]):
            print(f"  [{i}] {t}")
    print("=" * 60)
    return info


def preview_dataset(
    dataset_dir: str | Path,
    episode: int = 0,
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> Optional[Path]:
    """데이터셋의 특정 에피소드 카메라 스냅샷과 6축 관절 궤적을 그래프로 시각화합니다."""
    import matplotlib.pyplot as plt

    root = Path(dataset_dir)
    npz_file = root / "episodes" / f"episode_{episode:04d}.npz"
    if not npz_file.exists():
        print(
            f"[안내] 로컬 npz 에피소드 파일({npz_file.name})이 없습니다.\n"
            "Hugging Face 원본 LeRobot 데이터셋은 웹 뷰어에서 바로 확인할 수 있습니다:\n"
            "  https://huggingface.co/spaces/lerobot/visualize_dataset"
        )
        return None

    ep = np.load(npz_file, allow_pickle=True)
    states = ep["observation_state"]
    actions = ep["action"]
    top_imgs = ep["observation_images_top_cam"]
    wrist_imgs = ep["observation_images_wrist_cam"]
    task = str(ep["task"])
    n = len(states)
    idxs = [0, n // 3, (2 * n) // 3, n - 1]

    fig = plt.figure(figsize=(12, 7))
    fig.suptitle(f"Episode {episode} | Task: \"{task}\" ({n} frames)", fontsize=13, fontweight="bold")

    # 상단: top_cam 3시점 + wrist_cam 잡는 시점
    labels = ["Start (top_cam)", "Grasp (top_cam)", "Move (top_cam)", "Grasp (wrist_cam)"]
    imgs = [top_imgs[idxs[0]], top_imgs[idxs[1]], top_imgs[idxs[2]], wrist_imgs[idxs[1]]]
    for i in range(4):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(imgs[i])
        ax.set_title(labels[i], fontsize=10)
        ax.axis("off")

    # 하단: 6축 관절 상태 vs 액션 궤적
    ax_plot = fig.add_subplot(2, 1, 2)
    t_axis = np.arange(n)
    for j, name in enumerate(JOINT_NAMES):
        ax_plot.plot(t_axis, states[:, j], label=f"{name}", linewidth=1.8)
    ax_plot.set_title("6-DOF Joint Trajectory (observation.state)", fontsize=11)
    ax_plot.set_xlabel("Frame")
    ax_plot.set_ylabel("Joint Value (rad / m)")
    ax_plot.grid(True, alpha=0.3)
    ax_plot.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    out_path = Path(save_path) if save_path else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
        print(f"[저장] 미리보기 이미지 저장됨: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MuJoCo SO-101 VLA 데이터셋 도구")
    parser.add_argument("--generate", type=int, default=0, help="MuJoCo 데모 에피소드 N개 생성")
    parser.add_argument("--out", type=str, default=str(DEFAULT_CACHE_DIR / "so101_mujoco_demo"))
    args = parser.parse_args()
    if args.generate > 0:
        ds = generate_mujoco_dataset(args.out, num_episodes=args.generate)
        inspect_dataset(ds)
