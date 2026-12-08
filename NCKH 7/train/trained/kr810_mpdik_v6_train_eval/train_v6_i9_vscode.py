from __future__ import annotations

"""
Launcher huấn luyện KR810-MPDIK-V6 trên Windows/VS Code.

Cách dùng:
1. Đặt file này vào thư mục gốc `kr810_mpdik_v6_train_eval`,
   cùng cấp với `train_mpdik.py`.
2. Chọn Python interpreter của `.venv` trong VS Code.
3. Bấm Run Python File hoặc chạy:
       python train_v6_i9_vscode.py

Mặc định:
- chạy preflight trước;
- train production 400000 timesteps yêu cầu
  (Stable-Baselines3 sẽ kết thúc rollout cuối, dự kiến 401408);
- CPU;
- checkpoint mỗi 51200 timesteps;
- tự tìm checkpoint mới nhất để resume nếu lần chạy trước bị gián đoạn.
"""

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
from typing import Optional


# =============================================================================
# CẤU HÌNH NGƯỜI DÙNG
# =============================================================================

MODE = "full"  # "full" hoặc "smoke"

TOTAL_TIMESTEPS = 400_000
CHECKPOINT_INTERVAL_TIMESTEPS = 51_200
DEVICE = "cpu"

# i9-14900HX có 32 logical CPUs. Với các phép toán ma trận nhỏ của bài toán IK,
# dùng quá nhiều BLAS threads có thể làm tăng overhead. 8 là điểm khởi đầu an toàn.
CPU_THREADS = 8

RUN_PREFLIGHT = True
AUTO_RESUME_IF_AVAILABLE = True
FORCE_RESTART = False

PACKAGE_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_ROOT.parent / "KR810_MPDIK_V6_TRAINING_I9_14900HX"


# =============================================================================
# HÀM HỖ TRỢ
# =============================================================================

def fail(message: str) -> None:
    raise RuntimeError(message)


def check_package_layout() -> None:
    required = [
        PACKAGE_ROOT / "train_mpdik.py",
        PACKAGE_ROOT / "requirements.txt",
        PACKAGE_ROOT / "configs" / "mpdik_training_v6.json",
        PACKAGE_ROOT / "configs" / "mpdik_ppo_v6.json",
        PACKAGE_ROOT / "configs" / "mpdik_reward_v6.json",
        PACKAGE_ROOT / "configs" / "dls_locked.json",
        PACKAGE_ROOT / "configs" / "standard.json",
        PACKAGE_ROOT / "scripts" / "preflight_v6.py",
        PACKAGE_ROOT
        / "data_trajectory"
        / "KR810_Frozen630_MPDIK_Dataset_v5.0.0"
        / "frozen_trials_630.npz",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        fail(
            "Thiếu file bắt buộc. Hãy đặt launcher trong thư mục gốc "
            "`kr810_mpdik_v6_train_eval`.\n- " + "\n- ".join(missing)
        )


def check_python_environment() -> None:
    if sys.version_info < (3, 10):
        fail(f"Cần Python >= 3.10, hiện tại là {platform.python_version()}.")

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if not in_venv:
        fail(
            "Chưa chạy trong virtual environment. Hãy activate `.venv` và chọn "
            "đúng interpreter trong VS Code trước khi chạy."
        )

    command = [
        sys.executable,
        "-c",
        (
            "import numpy, mujoco, gymnasium, torch, stable_baselines3; "
            "print('numpy=', numpy.__version__); "
            "print('mujoco=', mujoco.__version__); "
            "print('gymnasium=', gymnasium.__version__); "
            "print('torch=', torch.__version__); "
            "print('stable_baselines3=', stable_baselines3.__version__)"
        ),
    ]
    subprocess.run(command, cwd=PACKAGE_ROOT, check=True)


def configure_cpu_runtime() -> None:
    thread_value = str(CPU_THREADS)
    os.environ.setdefault("OMP_NUM_THREADS", thread_value)
    os.environ.setdefault("MKL_NUM_THREADS", thread_value)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", thread_value)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", thread_value)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", thread_value)
    os.environ.setdefault("PYTHONHASHSEED", "11")


def checkpoint_timestep(path: Path) -> int:
    match = re.search(r"checkpoint_(\d+)_steps\.zip$", path.name)
    return int(match.group(1)) if match else -1


def latest_checkpoint() -> Optional[Path]:
    checkpoint_dir = OUTPUT_DIR / "checkpoints"
    if not checkpoint_dir.is_dir():
        return None

    candidates = [
        path
        for path in checkpoint_dir.glob("checkpoint_*_steps.zip")
        if checkpoint_timestep(path) >= 0
    ]
    if not candidates:
        return None
    return max(candidates, key=checkpoint_timestep)


def completed_training_timesteps() -> Optional[int]:
    summary_path = OUTPUT_DIR / "training_summary.json"
    if not summary_path.is_file():
        return None

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return int(summary.get("actual_total_timesteps", -1))
    except (OSError, ValueError, TypeError):
        return None


def run_command(command: list[str], label: str) -> None:
    print("\n" + "=" * 88)
    print(label)
    print("=" * 88)
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    print()

    subprocess.run(
        command,
        cwd=PACKAGE_ROOT,
        env=os.environ.copy(),
        check=True,
    )


def write_launcher_metadata(resume_path: Optional[Path]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "launcher": Path(__file__).name,
        "started_local": datetime.now().isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "mode": MODE,
        "device": DEVICE,
        "cpu_threads": CPU_THREADS,
        "requested_total_timesteps": TOTAL_TIMESTEPS,
        "checkpoint_interval_timesteps": CHECKPOINT_INTERVAL_TIMESTEPS,
        "package_root": str(PACKAGE_ROOT),
        "output_dir": str(OUTPUT_DIR),
        "resume_checkpoint": str(resume_path) if resume_path else None,
    }
    (OUTPUT_DIR / "local_launcher_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# =============================================================================
# CHƯƠNG TRÌNH CHÍNH
# =============================================================================

def main() -> int:
    check_package_layout()
    configure_cpu_runtime()
    check_python_environment()

    if MODE not in {"full", "smoke"}:
        fail("MODE phải là 'full' hoặc 'smoke'.")

    completed = completed_training_timesteps()
    if (
        MODE == "full"
        and completed is not None
        and completed >= TOTAL_TIMESTEPS
        and not FORCE_RESTART
    ):
        print(
            f"Training đã hoàn thành {completed} timesteps trong:\n{OUTPUT_DIR}\n"
            "Đặt FORCE_RESTART=True hoặc đổi OUTPUT_DIR để chạy lại từ đầu."
        )
        return 0

    resume_path: Optional[Path] = None
    if not FORCE_RESTART and AUTO_RESUME_IF_AVAILABLE:
        resume_path = latest_checkpoint()

    if FORCE_RESTART and OUTPUT_DIR.exists():
        fail(
            f"FORCE_RESTART=True nhưng output đã tồn tại:\n{OUTPUT_DIR}\n"
            "Hãy đổi OUTPUT_DIR hoặc tự sao lưu/xóa thư mục cũ trước."
        )

    write_launcher_metadata(resume_path)

    print("Package root :", PACKAGE_ROOT)
    print("Output       :", OUTPUT_DIR)
    print("Python       :", sys.executable)
    print("Mode         :", MODE)
    print("CPU threads  :", CPU_THREADS)
    print("Resume       :", resume_path or "không")

    if RUN_PREFLIGHT:
        run_command(
            [sys.executable, str(PACKAGE_ROOT / "scripts" / "preflight_v6.py")],
            "BƯỚC 1 — PREFLIGHT V6",
        )

    train_command = [
        sys.executable,
        str(PACKAGE_ROOT / "train_mpdik.py"),
        "--output",
        str(OUTPUT_DIR),
        "--total-timesteps",
        str(TOTAL_TIMESTEPS),
        "--checkpoint-interval-timesteps",
        str(CHECKPOINT_INTERVAL_TIMESTEPS),
        "--device",
        DEVICE,
        "--log-frequency",
        "1",
    ]

    if MODE == "smoke":
        train_command.append("--smoke")

    if resume_path is not None:
        train_command.extend(["--resume", str(resume_path)])

    run_command(train_command, "BƯỚC 2 — TRAIN KR810-MPDIK-V6")

    print("\nTRAINING HOÀN TẤT")
    print("Kết quả:", OUTPUT_DIR)
    print("Final model:", OUTPUT_DIR / "models" / "final_model.zip")
    print("Summary:", OUTPUT_DIR / "training_summary.json")
    print("Training log:", OUTPUT_DIR / "logs" / "training_log.jsonl")
    return 0


if __name__ == "__main__":
    freeze_support()
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "\nĐã dừng bằng bàn phím. Checkpoint định kỳ đã ghi trong thư mục "
            "`checkpoints`; lần chạy sau launcher sẽ tự resume từ checkpoint mới nhất."
        )
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        print(f"\nLệnh thất bại với exit code {exc.returncode}.")
        raise SystemExit(exc.returncode)
