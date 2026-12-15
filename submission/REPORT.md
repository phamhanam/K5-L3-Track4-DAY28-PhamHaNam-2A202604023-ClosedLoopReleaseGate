# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202604023
- **Họ và tên:** Phạm Hà Nam
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | Không bằng 0 %. Trung bình 27 ms không phản ánh phần đuôi phân phối: ở các khung đông người, độ trễ có thể vọt quá 33,3 ms và gây rớt khung theo thời gian thực. |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? | Trên sai số L2 vòng hở, `EgoMLP` xếp hạng rất cao (ADE rất nhỏ) nhờ ngoại suy vận tốc quá khứ; nhưng ở vòng kín, do mù vật cản nên không phanh kịp và gây va chạm nặng. |
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Sẽ xuất hiện nhiều vụ va chạm đuôi giả (false-positive): xe bám đuôi phát lại cứng theo log không giảm tốc phản ứng nên tự đâm vào đuôi robot khi robot phanh sớm. |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? | Không đủ. Với 0/30 lỗi, theo quy tắc 3/N thì cận trên 95 % vẫn tới 3/30 = 10 % (cao hơn nhiều mức 1 %); cần khoảng N >= 300 lượt không lỗi mới kết luận được dưới 1 %. |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? | Sai số L2 vòng hở trên nhật ký người lái có thể tăng nhẹ (kém hơn chút) so với `PercMLP` vì DAgger ưu tiên học hành vi sửa sai ngoài quỹ đạo mẫu để cải thiện an toàn vòng kín. |

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Trường còn thiếu trong thẻ kê khai lỗi (`incomplete_manifest`): `calib_id` — hậu quả nếu thiếu trường này: không xác định được bộ tham số hiệu chuẩn cảm biến tương ứng với nhật ký, dẫn đến nguy cơ dùng sai ma trận hiệu chuẩn khi phát lại, sai lệch toạ độ nhận thức và không thể tái lập kết quả kiểm thử.
- Độ trễ trung bình của `det-v2` = `26.581929` ms (~26,58 ms), nhưng tỷ lệ rớt khung thời gian thực `v2_frame_drop_rate` = `0.126667` (12,67 %, vượt xa ngưỡng `<= 2,0 %`).
- Lát cắt bị suy giảm trên `det-v2`: `day_occluded` (mức thay đổi Recall = `-0.067`, tức giảm 6,7 điểm %, vượt ngưỡng hồi quy cho phép `-2,0 điểm %`, dù `night_rain` tăng `+0.394`).

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

- Hạng 1 vòng hở (L2 thấp nhất): `EgoMLP` (`ADE` = `0.030692` m) · Hạng 1 vòng kín: `PercMLP_plus` (`score` = `0.953`, tỷ lệ va chạm = `0.0`).
- Hệ số tương quan hạng Spearman `spearman_goodness_corr` = `-0.6`. Giải thích cơ chế shortcut của `EgoMLP` và lệch phân phối trạng thái (*covariate shift*) của `PercMLP` (đối chiếu `results/fig_cp2_open_vs_closed.png`): `EgoMLP` không nhìn vật cản mà chỉ ngoại suy lịch sử vận tốc 1,5 s của chính robot nên khớp rất sát quỹ đạo mượt trong nhật ký tĩnh (đạt ADE thấp nhất `0,031 m`), nhưng khi tự lái vòng kín lại mù trước người đi bộ cắt ngang và va chạm tới `98,33 %` (`score = 0,012183`). Trong khi đó, `PercMLP` được huấn luyện bằng Behavior Cloning chỉ trên quỹ đạo êm chuẩn mẫu; khi tự lái vòng kín có nhiễu và độ trễ, sai số nhỏ tích luỹ đẩy robot ra khỏi phân phối huấn luyện (*covariate shift*) dẫn đến va chạm `75,0 %` (`score = 0,203333`). Ngược lại, `PercMLP_plus` (DAgger) học thêm các tình huống phục hồi ngoài quỹ đạo mẫu nên đạt `0 %` va chạm và dẫn đầu vòng kín.

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Số va chạm đuôi giả được loại bỏ khi chuyển từ `replay` sang `reactive`: `60` lượt (`60/60` va chạm đuôi ở chế độ `replay` giảm về `0/60` ở chế độ `reactive`).
- Độ bao phủ miền vận hành của 90 đoạn log tự nhiên: `9` / 20 ô (`coverage_ratio` = `0.45`, tức 45 %; còn trống `11` ô).
- Tỷ lệ ô va chạm trên lưới cắt ngang 30 biến thể: `PercMLP` = `1.0` (100 %, va chạm toàn bộ 30/30 ô với `critical_gaps = inf`) so với `PercMLP_plus` = `0.0` (0 %, `critical_gaps = 1.4 m` ở mọi mức trễ `0–300 ms`) (`results/fig_cp3_cutin_grid.png`).

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

- Khoảng tin cậy Wilson 95 % trên 60 kịch bản ghép cặp: `v1` = `[0.738852, 0.919027]` (85,0 %), `v2_monolith` = `[0.057676, 0.221790]` (11,67 %), `v2_staged_patch` = `[0.911447, 0.997052]` (98,33 %); khoảng **Scene-Cluster Bootstrap 95 %** của `v2_staged_patch` = `[0.95, 1.0]`; số cặp bất đồng (`discordant_pairs`) = `10` (`v2_only = 9`, `v1_only = 1`, `net_gain_rate = +0.133333`).
- Cận trên xác suất va chạm khi 0/30 lượt lỗi (`rule_of_three_upper_bound`) = `0.095034` (~9,50 %).
- Kết quả **Oracle Substitution** trên dữ liệu MSHV của bạn: nút thắt số 1 là khối `planner` (mức tăng thành công +`0.833333`, vượt xa `delay` `+0.116667` và `perception` `+0.016667`).
- Tham số **lá chắn an toàn (`tune_safety_shield`)** bọc `PercMLP`: `shield_ttc_s` = `1.1` s, `shield_brake` = `1.6` m/s² → tỷ lệ va chạm trên 36 kịch bản kiểm tra tách riêng (*held-out*) giảm xuống `0.0` (0 %) (điểm vòng kín = `0.983333`).
- **Quyết định cuối cùng của Cổng phát hành 6 quy tắc (`results/release_sheet.json`):**
  - `v2_monolith`: quyết định = `ROLLBACK`, các quy tắc bị chặn = `R2_realtime_latency`, `R3_slice_non_regression`, `R4_closed_loop_wilson`, `R5_scenario_grid_safety`, `R6_latency_robustness` (kích hoạt chặn khẩn cấp vì `reactive_grid_crash_rate = 1.0 > 0.40`).
  - `v2_dagger_only`: quyết định = `HOLD`, các quy tắc bị chặn = `R2_realtime_latency` (`0.126667 > 0.02`), `R3_slice_non_regression` (`-0.067 < -0.02`).
  - `v2_staged_patch`: quyết định = `PROMOTE`, các quy tắc bị chặn = không có (`[]`, đạt cả 6/6 quy tắc).
  - Phương án được chọn triển khai `selected_candidate` = `v2_staged_patch` (`action` = `PROMOTE`).
- Đường cong `latency_stress_curve` trong `results/cp5_release_gate.json` (thành công của `v1`, `v2` chưa vá và `v2` đã vá ở `0 / 100 / 200 ms`) bạn đo được là: `v1 = [0.85, 0.85, 0.85]`, `v2_unpatched_det = [0.95, 0.95, 0.95]`, `v2_patched = [0.983333, 0.983333, 0.983333]` (`v2_unpatched_drop_0_to_200ms = 0.0`). Đường cong này **phẳng** trong dải `0–200 ms`, vì ở hành lang mô phỏng này độ trễ cộng thêm `200 ms` vẫn nằm trong biên an toàn của các planner (`SafeRule`, `PercMLP_plus`); các ca lỗi quan sát được đến từ độ trễ nhận diện (`det_detect_delay`) hoặc việc bỏ sót vật cản (và `PercMLP` ở `v2_monolith` đã va chạm ngay từ `0 ms`), chứ không phải `200 ms` trễ truyền lệnh. Quy tắc `R6` đạt **không** đủ để kết luận hệ thống chịu được độ trễ lớn hơn, vì `R6` chỉ là cổng an toàn dự phòng ở mức `200 ms` và có thể đạt một cách tầm thường trên đường cong phẳng; chỉ khi độ trễ cộng thêm lớn hơn đáng kể (cỡ `0,3–0,4 s` trở lên) tỷ lệ thành công mới bắt đầu tụt.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã sửa ở đâu và nếu để sót sẽ làm sai lệch phiếu phát hành thế nào?
  - `B1` (`starter/replay.py`, `realtime_drop_rate`): gộp trung bình `np.mean(lat) > budget_ms` trước khi so ngưỡng khiến `det-v2` (`26,58 ms`) báo sai `frame_drop_rate = 0,0` thay vì `12,67 %`, làm quy tắc `R2_realtime_latency` cho lọt mô hình vi phạm thời gian thực.
  - `B2` (`starter/open_vs_closed.py`, `closed_loop_score`): trừ tuyến tính `0.25` khi va chạm thay vì nhân `0.0` khiến các planner gây tai nạn (`EgoMLP`, `PercMLP`) vẫn có điểm cao giả tạo và che lấp sự đảo ngược bảng xếp hạng.
  - `B3` (`starter/diagnosis.py`, `rule_of_three_upper_bound`): trả về `0.0` thay vì `1 - alpha ** (1 / n_runs)`, tạo ảo giác `0/30` va chạm nghĩa là xác suất lỗi `0 %` thay vì cận trên tin cậy 95 % vẫn lên tới `9,50 %`.
  - `B4` (`starter/release_gate.py`, `stress_degradation_drop`): tính `success_200ms - success_0ms` (ngược dấu) khiến mức suy giảm khi tăng độ trễ bị mang dấu âm thay vì dấu dương, gây hiểu nhầm hệ thống tốt lên khi bị trễ.

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`:
  - **Dự đoán 1 (Đúng):** `det-v2` có trung bình `26,58 ms < 33,3 ms` nhưng vẫn rớt `12,67 %` số khung ở cảnh đông người.
  - **Dự đoán 2 (Đúng):** `EgoMLP` đứng hạng 1 vòng hở (`ADE = 0,031 m`) nhưng va chạm `98,33 %` ở vòng kín (`score = 0,012`), đảo ngược bảng xếp hạng (`spearman_goodness_corr = -0.6`).
  - **Dự đoán 3 (Đúng):** Phát lại cứng (`replay`) tạo ra `60/60` va chạm đuôi giả; chuyển sang tác nhân phản ứng (`reactive`) loại bỏ toàn bộ `60` vụ này.
  - **Dự đoán 4 (Đúng):** `0/30` va chạm chỉ cho cận trên 95 % `p_max = 9,50 %`, hoàn toàn chưa đủ chứng minh xác suất lỗi `< 1 %`.
  - **Dự đoán 5 (Lệch về chiều so với `PercMLP`, đúng về ưu thế vòng kín):** Thực đo cho thấy `PercMLP_plus` có `ADE = 0,57683 m` thực ra **thấp hơn** (tốt hơn) `PercMLP` (`0,877523 m`) dù vẫn cao hơn `EgoMLP` (`0,030692 m`) và `SafeRule` (`0,294685 m`); điều này xảy ra vì `PercMLP` bị lệch quỹ đạo mạnh còn DAgger bổ sung dữ liệu phục hồi giúp ổn định quỹ đạo và dẫn đầu vòng kín (`score = 0,953`, `0 %` va chạm).
- Giải thích vì sao phát lại cứng (`replay`) có thể loại nhầm cả planner an toàn, và giới hạn lực phanh của `PercMLP` ảnh hưởng thế nào đến kết quả: Trong phát lại cứng, xe/người bám đuôi lặp lại y nguyên quỹ đạo cũ trong log bất chấp việc robot phía trước phanh sớm để nhường người đi bộ, dẫn đến tự đâm vào đuôi robot và khiến bộ đánh giá quy lỗi cho planner an toàn (`60/60` va chạm đuôi giả). Trong khi đó, `PercMLP` học từ log lái êm nên có trần lực phanh yếu; khi gặp tình huống cắt ngang sát trên lưới CP3, lực phanh không đủ hãm kịp trong giới hạn độ trễ, gây va chạm `100 %` (`30/30` ô) và kéo `v2_monolith` xuống `11,67 %` thành công (`ROLLBACK`).
- Giải thích vì sao 90 đoạn log tự nhiên chỉ phủ chưa tới nửa miền vận hành, và ý nghĩa của số cặp bất đồng (`discordant_pairs`): Dữ liệu vận hành tự nhiên tập trung ở các trạng thái di chuyển an toàn quen thuộc, hiếm khi ghi lại các tổ hợp khoảng hở hẹp và tốc độ cao, nên 90 đoạn log chỉ phủ `9/20` ô (`45 %`) và bỏ sót `11` ô biên nguy hiểm cần phải kiểm tra bằng lưới kịch bản mô phỏng. Còn `discordant_pairs = 10` (trong 60 kịch bản ghép cặp) cho biết chính xác số ca mà `v1` và `v2_staged_patch` cho kết quả khác nhau (`v2_only = 9` ca cải thiện, `v1_only = 1` ca hồi quy mới); đây là các ca giá trị nhất để mở log phân tích nguyên nhân gốc rễ.
- Lộ trình khắc phục đề xuất trước lần phát hành tiếp theo:
  1. **Bổ sung dữ liệu & tối ưu nhận thức:** Thu thập thêm mẫu gán nhãn chất lượng cao cho lát cắt `day_occluded` (từng suy giảm `-6,7 điểm %` trên `det-v2` gốc) và tối ưu tốc độ suy luận mô hình nhận thức (quantization/pruning/batching) để giữ vững mức cải thiện `night_rain` (`+39,4 điểm %`) đồng thời duy trì `frame_drop_rate <= 2,0 %`.
  2. **Chạy chế độ bóng (*Shadow Mode*) và kiểm soát ca hồi quy:** Khi triển khai `v2_staged_patch` trên đội 20 robot, chạy đối chiếu song song với `v1` trên các kịch bản thực địa, ưu tiên theo dõi các ca tương tự ca `v1_only = 1` trong 10 cặp bất đồng và các tình huống cắt ngang sát `gap <= 1,4 m`.
  3. **Ngưỡng quan tâm độ trễ truyền lệnh:** Với đường cong trễ `0–200 ms` đang phẳng và nút thắt #1 đã được giải quyết ở tầng `planner` (`+83,33 %` so với `delay +11,67 %`), độ trễ truyền lệnh chỉ trở thành rủi ro ưu tiên khi độ trễ toàn chuỗi tăng tới ngưỡng `300–400 ms` trở lên hoặc khi nâng tốc độ hành trình vượt biên dừng an toàn hiện tại.
  