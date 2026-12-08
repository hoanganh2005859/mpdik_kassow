# KR810_Frozen630_MPDIK_Dataset_v5.0.0

Dataset tinh gọn làm đầu vào cho chương trình MPDIK bám quỹ đạo của robot
Kassow KR810. Được suy dẫn (derived) từ KR810_Tier0_Tier4_Dataset_v4.0.0 bằng script
`build_dataset_v5.py`, không sinh dữ liệu mới.

## Nội dung

- 630 trial (`trial_index` = 0..629), mỗi trial ứng với một cặp
  (q_initial, quỹ đạo 200 target pose) độc lập.
- Mỗi trial có đúng 200 target pose (position + orientation).
- Robot có 7 khớp (`q_initial` shape (630, 7)).
- Vị trí dùng đơn vị mét (m).
- Góc khớp `q_initial` dùng đơn vị radian (rad).
- Quaternion dùng thứ tự [w, x, y, z] (không phải [x, y, z, w]).
- `trial_index` chạy tuần tự từ 0 đến 629, giữ nguyên thứ tự hàng của
  `trials/frozen_test.npz` trong dataset nguồn V4 (không shuffle, không
  sắp xếp lại).
- Dataset **không còn phân nhóm** theo start_variant (A/B/C), loại đường,
  trajectory_family, core/random_challenge, fixed/variable orientation,
  anchor class hay difficulty. Mỗi trial vẫn giữ q_initial riêng của nó,
  vì đây là yếu tố phân biệt 630 trial (210 quỹ đạo gốc x 3 q_initial
  khác nhau mỗi quỹ đạo).

## File dữ liệu chính

`frozen_trials_630.npz` (tạo bằng `numpy.savez`, đọc bằng
`numpy.load(..., allow_pickle=False)`), gồm đúng 4 array runtime:

| array                    | shape          | dtype   |
|---------------------------|----------------|---------|
| trial_index                | (630,)         | int32   |
| q_initial                  | (630, 7)       | float64 |
| target_position             | (630, 200, 3)  | float64 |
| target_quaternion_wxyz       | (630, 200, 4)  | float64 |

## Cách nạp một trial bằng NumPy

```python
import numpy as np

with np.load("frozen_trials_630.npz", allow_pickle=False) as data:
    trial = 0
    q_seed = data["q_initial"][trial]
    positions = data["target_position"][trial]
    quaternions = data["target_quaternion_wxyz"][trial]
```

## Quy trình chạy quỹ đạo (MPDIK)

- `q_seed` tại waypoint 0 bằng `q_initial[i]`.
- Sau khi giải waypoint k thành công, dùng nghiệm khớp đó làm `q_seed`
  cho waypoint k+1.
- Xử lý tuần tự waypoint 0 đến waypoint 199.

```python
with np.load("frozen_trials_630.npz", allow_pickle=False) as data:
    trial = 0
    q_seed = data["q_initial"][trial]
    positions = data["target_position"][trial]
    quaternions = data["target_quaternion_wxyz"][trial]

    for k in range(200):
        target_position = positions[k]
        target_quaternion_wxyz = quaternions[k]
        # Gọi MPDIK tại đây.
        # Sau khi thành công:
        # q_seed = q_solution
```

## Các file khác trong release

- `MANIFEST.json` - metadata của dataset (nguồn, checksum, shape/dtype).
- `CHECKSUMS.sha256` - checksum SHA-256 của tất cả file trong release
  (trừ chính CHECKSUMS.sha256).
- `audit/source_mapping.csv` - bảng đối chiếu `trial_index` ->
  `source_trial_id` / `source_trajectory_id` trong dataset V4 gốc, chỉ
  dùng để kiểm toán, chương trình MPDIK không cần đọc file này.
