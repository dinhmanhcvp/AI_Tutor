# Handoff: distill-p1

- **Trạng thái**: READY_FOR_REVIEW

- **Đã xong**:
  - `distillation/__init__.py`, `distillation/config.py`, `distillation/state_db.py`, `distillation/pipeline.py`
  - `distillation/schemas/distilled.py`, `raw.py`, `aligned.py`, `__init__.py`
  - `distillation/adapters/ocr/base.py`, `mock_ocr.py`, `__init__.py`, `distillation/adapters/__init__.py`
  - `distillation/stages/base.py`, `s0_ingest.py`, `s1_asr_prosody.py`, `s2_keyframe_ocr.py`, `__init__.py`
  - `distillation/tests/__init__.py`, `conftest.py`, `test_checkpoint_resume.py`, `test_ingest_asr.py`, `test_keyframe_dedup.py` (tổng 32 test, gồm đủ 6 test hồi quy cho 5 lỗi Vòng 1 và lỗi mục 1 Vòng 2)

- **Đang dở**: Không còn.

- **Quyết định và giả định**:
  - **Nguyên nhân gốc lỗi Vòng 2 mục 1 (keyframe đầu trên `clip1fps.mkv` chốt ở `52.0s` thay vì `2.0s`)**: Ở bản vá Vòng 1, điều kiện phát hiện nét nhỏ/con trỏ (`step_strong_px >= 25` hoặc `anchor_strong_px >= 25`, tương ứng `0.003%` khung `1152x720`) bị gộp trực tiếp vào `is_unstable` của đồng hồ ổn định bảng chính (`_stable_start_sec`). Trên clip thật, bảng đã đầy chữ từ `t=0s` nhưng con trỏ chuột/nét tích nhỏ di chuyển liên tục mỗi giây (`50..300` px, nhỏ hơn nhiều `stability_threshold = 0.004`), khiến `_stable_start_sec` bị reset liên tục suốt 50 giây đầu (`2s → 52s`) và làm trễ cả hai lần cuộn trang (`172s → 195s`, `204s → 233s`).
  - **Cách khắc phục trong `s2_keyframe_ocr.py`**: Tách riêng đồng hồ ổn định bảng chính (`_stable_start_sec`, chỉ reset khi `step_delta >= stability_threshold` hoặc `anchor_delta >= stability_threshold`) với đồng hồ ổn định nét viết nhỏ dưới ngưỡng (`_small_stable_start_sec`, chỉ dùng khi `change_delta <= change_threshold` và đánh giá 1 lần mỗi cao nguyên `_small_anchor_evaluated`), đồng thời chỉ xả `_pending_stable_candidate` trước chuyển cảnh khi `>= 12%` mực đang chờ bị cuộn mất/xóa.
  - **Tối ưu tốc độ `1152x720`**: Chuyển `compute_ssim` sang `float32` + `cv2.mean(..., mask=...)`, cache thống kê `_CachedSSIMBase` (`mu1, mu1_sq, sigma1_sq`) cho khung tham chiếu/anchor, bỏ tính trùng khi `anchor is prev_gray`, dùng `cv2.boundingRect` và chỉ tách mực trên patch cục bộ quanh vùng thay đổi nhỏ (`compute_ssim` đạt `< 0.015s/lần` ở `1152x720`).

- **Lệnh test và kết quả thật**:
  - `PYTHONUTF8=1 python distillation/workspace/probe/probe_real.py che 1 0.004 0.006` → **35.1s / 300 mẫu (~0.117s/khung gồm giải mã AV1 + ghi/đọc PNG), 10 keyframe (giảm 96.67%)**: `[(2.0, 0.2044), (72.0, 0.0062), (145.0, 0.0073), (159.0, 0.0018), (172.0, 0.549), (194.0, 0.0073), (204.0, 0.5488), (268.0, 0.0063), (281.0, 0.5522), (288.0, 0.0028)]` — khớp chính xác toàn bộ mốc `2, 72, 145, 172, 194, 204, 268, 281` và giữ được 2 mốc chốt nét nhỏ `159.0, 288.0`.
  - `PYTHONUTF8=1 python distillation/workspace/probe/flush.py` → `cuối video: 2 kf [(2.0), (7.0)]`, `đổi trang: 3 kf [(2.0), (7.0), (12.0)]`, `chỉ con trỏ: 1 kf [(2.0)]`.
  - `PYTHONUTF8=1 python distillation/workspace/probe/probe_distill.py <ca>` → **8/8 PASS** (`doi_roi`, `cat_cut`, `unicode`, `hong`, `cam_tieng`, `ten_that`, `chay_lai`, `cuon`).
  - `python scripts/gate.py` → **GATE: PASS** (exit 0; `test_checkpoint_resume.py`: 5 passed in 3.71s; `test_ingest_asr.py`: 19 passed in 2.09s; `test_keyframe_dedup.py`: 8 passed in 5.81s).

- **Việc tiếp theo**:
  - Người điều phối nghiệm thu `distill-p1` và chuyển sang `distill-p2`.
