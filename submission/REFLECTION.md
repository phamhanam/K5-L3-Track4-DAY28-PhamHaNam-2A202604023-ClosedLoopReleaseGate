# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Gemini (LLM hỗ trợ lập trình và kiểm định kỹ thuật)
- Mục đích sử dụng: Tra cứu chi tiết hợp đồng hàm trong `docs/CONTRACTS.md` và `BENCHMARK.md`, kiểm tra các ca biên toán học/thống kê cho các hàm trong `starter/` (`replay.py`, `open_vs_closed.py`, `scenarios.py`, `diagnosis.py`, `release_gate.py`), thiết kế bộ điều khiển động học cho hàm thử thách mở `safe_policy_action`, và rà soát đối chiếu số liệu từ `results/*.json` vào báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc quy tắc cổng bạn đã tự kiểm chứng bằng số đo / kiểm thử đơn vị (nếu AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. Đã tự chạy toàn bộ kiểm tra từng mốc (`python run.py check CP0..CP5`), chạy đường ống đầy đủ (`python run.py all`) và bộ chấm thử công khai (`python evaluate.py`) đạt **69.58 / 70.0** (đạt toàn bộ `R1`–`R4`, `R5.evaluate_release_gate`, `R5.choose_release_plan`, `R5.tune_safety_shield`, và `R6.B1`–`R6.B4`), đối chiếu trực tiếp từng con số với các tệp `results/cp1_replay.json` đến `results/cp5_release_gate.json` và `results/release_sheet.json`.
  2. Trong quá trình tinh chỉnh `safe_policy_action` cho thử thách mở, phiên bản nháp ban đầu của AI cộng dồn kép thời gian trễ (`est_delay_s`) vào cả `gap_eff` lẫn `time_headway` kèm biên tĩnh lớn khiến tốc độ tiến độ trên bộ kiểm tra `P2` bị tụt (`score = 0.93`, `90 %`). Sau khi tự kiểm chứng bằng `python evaluate.py` và rà lại công thức động học, tôi loại bỏ phần trừ lặp trễ ở `time_headway` và thu gọn `noise_margin`/`gap_min`, giúp điểm `P2` tăng lên `score = 0.95` (`94 %`, `0 %` va chạm, tổng điểm `69.58 / 70.0`).
  3. Phát hiện và ghi nhận trung thực trong mục 6 báo cáo rằng dự đoán ban đầu số 5 (cho rằng `PercMLP_plus` sẽ có L2 vòng hở tệ hơn `PercMLP`) bị lệch trên thực đo: `cp2_open_vs_closed.json` cho thấy `PercMLP_plus` (`0.57683 m`) thực tế có ADE thấp hơn `PercMLP` (`0.877523 m`), chỉ cao hơn `EgoMLP` (`0.030692 m`) và `SafeRule` (`0.294685 m`).