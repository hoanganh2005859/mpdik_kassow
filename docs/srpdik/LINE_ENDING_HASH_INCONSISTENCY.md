# Mâu thuẫn line ending trong hash chốt (dls_locked.json + checksum v1)

Trạng thái: **chưa commit** — ghi chú chẩn đoán, chờ duyệt trước khi sửa verifier.
Ngày: 2026-12-01. Repo ở commit `79654109` (merge `feature/dataset-v2` vào `main`).

## Triệu chứng

`pytest tests/srpdik -q` → **6 failed / 92 passed** trên checkout Windows:

- `tests/srpdik/test_dls_lock.py::test_real_lock_verifies_clean`
- `tests/srpdik/test_dls_lock.py::test_get_locked_candidate_config_matches_resolved_parameters`
- `tests/srpdik/test_dls_lock.py::test_snapshot_timestamp_stable_across_repeated_verification`
- `tests/srpdik/test_dls_lock.py::test_verification_does_not_modify_the_lock_file`
- `tests/srpdik/test_srpdik_audit.py::test_audit_passes_on_the_real_repo`
- `tests/srpdik/test_srpdik_audit.py::test_audit_passes_dataset_v2_root_check_with_a_real_scaffold`

Cả 6 cùng một nguyên nhân gốc: `[FAIL] dls_lock_source_hashes`.

## Nguyên nhân gốc

Các hash chốt được sinh ra ở hai thời điểm với hai setting `core.autocrlf` khác nhau,
nên **không có cấu hình line ending nào làm tất cả cùng khớp** — kể cả trên Linux/CI.

sha256 của từng file tính ở cả hai dạng rồi so với giá trị `expected`:

| File | `expected` khớp với | Nguồn |
|---|---|---|
| `evaluation_v2/candidate_configs.py` | **LF** | `dls_locked.json` |
| `assets/kr810.xml` | CRLF | `dls_locked.json` |
| `configs/robot_config.json` | CRLF | `dls_locked.json` |
| `kinematics/adaptive_damping.py` | CRLF | `dls_locked.json` |
| `kinematics/dls_solver.py` | CRLF | `dls_locked.json` |
| `kinematics/forward_kinematics.py` | CRLF | `dls_locked.json` |
| `kinematics/jacobian.py` | CRLF | `dls_locked.json` |
| `kinematics/joint_limit_utils.py` | CRLF | `dls_locked.json` |
| `kinematics/model_loader.py` | CRLF | `dls_locked.json` |
| `kinematics/pose_error.py` | CRLF | `dls_locked.json` |
| `kinematics/rotation_utils.py` | CRLF | `dls_locked.json` |
| `kinematics/singularity_metrics.py` | CRLF | `dls_locked.json` |
| `benchmarks/point_ik/point_ik_manifest.csv` | CRLF | checksum manifest v1 |
| `benchmarks/point_ik/difficulty_definition.json` | CRLF | checksum manifest v1 |

→ **11 hash CRLF + 1 hash LF** trong `configs/srpdik/dls_locked.json`,
cộng **2 hash CRLF** trong checksum manifest của dataset v1.

Blob trong Git đều là LF. Vì vậy:

| Môi trường | Kết quả |
|---|---|
| Windows, `core.autocrlf=true` (worktree CRLF) | 13 hash khớp, `candidate_configs.py` lệch → 6 failed |
| Linux/CI, hoặc `.gitattributes` có `* text=auto eol=lf` | 1 hash khớp, 13 lệch → 6 failed, mất luôn `dataset_v1_immutability` |

Đã kiểm chứng thực nghiệm cả hai chiều: chuyển toàn bộ worktree sang LF làm số file lệch
tăng từ 1 lên 13 và `dataset_v1_immutability` từ PASS thành FAIL. Repo hiện giữ ở trạng thái
CRLF (1 file lệch) vì đó là trạng thái ít hỏng hơn.

Lỗi này **có sẵn trong lock**, không do merge `feature/dataset-v2`: blob của
`evaluation_v2/candidate_configs.py` giống hệt nhau trên `feature/dataset-v2`, `main` và
`backup-before-redo` (`4d4d25f6`).

## Đề xuất (chờ duyệt, CHƯA thực hiện)

Sửa **verifier**, không sửa giá trị hash đã chốt:

1. `srpdik/dls_lock.py` — hàm kiểm tra source hash: coi là khớp nếu sha256 của **một trong ba**
   dạng trùng `expected`:
   - nội dung raw như đọc từ đĩa,
   - sau khi chuẩn hoá `\r\n` → `\n`,
   - sau khi chuẩn hoá `\n` → `\r\n`.
2. Áp dụng cùng logic cho check `dataset_v1_immutability` (hash manifest v1).
3. Thêm `* text=auto eol=lf` vào `.gitattributes` để từ nay worktree luôn LF trên mọi máy,
   `*.urdf text eol=lf` giữ nguyên. Không có file `.bat`/`.cmd`/`.ps1` nào được track nên
   không cần dòng `eol=crlf`.
4. Khi nào tiện: sinh lại `dls_locked.json` và checksum manifest v1 trên nội dung LF để bỏ
   được lớp fallback ở (1)–(2). Việc này đổi giá trị hash đã chốt nên cần quyết định riêng.

Chỉ (1)+(2) là đủ để `pytest tests/srpdik -q` xanh trên cả Windows và Linux mà không đụng
tới bất kỳ giá trị hash nào.
