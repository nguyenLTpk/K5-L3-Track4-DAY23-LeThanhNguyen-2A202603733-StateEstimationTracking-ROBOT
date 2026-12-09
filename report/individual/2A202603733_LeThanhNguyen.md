# Day 23 · Báo cáo · nhánh ROBOT

* Họ tên: Lê Thành Nguyên

* MSSV: 2A202603733

* Nhánh chính: ROBOT

* Dùng AI thế nào (nếu có): Dùng AI hỗ trợ kiểm tra công thức Kalman (dạng Joseph), chuẩn hóa ma trận vector hóa NumPy, rà soát các edge case và đối chiếu số liệu báo cáo; toàn bộ mã nguồn và kết quả thí nghiệm đã được kiểm chứng lại qua `pytest` và `verify.py --rerun`.

## 1. TODO

Kết quả `python -m pytest -q tests`: `27 passed, 1 warning in 0.35s`

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): `TODO 5 (lifecycle_step)` và `TODO 4 (associate)` cần chú ý nhất về quy ước dữ liệu: lỗi đầu tiên gặp phải ở `TODO 5` là truy cập thuộc tính kiểu object (`track.hits`) thay vì kiểu dictionary (`track["hits"]`), khiến test báo `AttributeError`. Ở `TODO 4`, cần thay các ô `> max_cost` bằng `INF_COST` *trước* khi gọi `linear_sum_assignment` để không làm mất cặp ghép hợp lệ khi có hàng/cột chứa ô vượt ngưỡng.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu**: `Tôi đoán HOTA trên tập normal ở tỉ lệ q và r vừa phải (như q=0.6, r=0.06 hoặc lân cận) sẽ cao hơn các cặp quá nhỏ hoặc quá lớn, vì q quá nhỏ làm bộ lọc tin quá mức vào mô hình CV khi người đổi hướng khiến NIS tăng cao và trượt gate, còn q quá lớn làm box dự đoán phình to và dễ ghép nhầm.`

|  | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval | 
| ----- | ----- | ----- | ----- | ----- | 
| mặc định | `q 0.6 · r 0.06` | 0.305 | 0.306 | 1.964 | 
| chọn | `q 2.4 · r 0.06` | 0.331 | 0.326 | 1.126 | 

* NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): Cấu hình chọn `q 2.4 · r 0.06` cho `NIS_mean` = 1.126 (eval, normal, trung bình 4 seed) và 1.136 (tuning, normal, trung bình 4 seed), nhỏ hơn 4 khá nhiều (`< 0.8 * 4 = 3.2`), tức bộ lọc ở trạng thái **thận trọng quá (underconfident)** do `q` lớn làm hiệp phương sai dự đoán $P$ mở rộng, khiến $S = H P H^T + R$ lớn và $\text{NIS} = y^T S^{-1} y$ giảm. Ngoài ra, do NIS chỉ tính trên các cặp đã qua gate IoU và được ghép, các ca lệch lớn đã bị loại khỏi thống kê.

* So hai ô của lưới A có cùng tỉ lệ q / r: Xét các cặp có cùng tỉ lệ $q / r = 40$ như `q 0.6 · r 0.015`, `q 1.2 · r 0.03`, và `q 2.4 · r 0.06`: cả 3 cấu hình đều đạt HOTA tuning = 0.331 (lần lượt 0.331, 0.331, 0.331) và IDF1 = 0.384–0.385, hầu như không đổi; trong khi `NIS_mean` giảm mạnh theo $1/r^2$ lần lượt từ 16.258 xuống 4.250 và 1.136. Nguyên nhân là Kalman gain $K$ và phân phối vị trí dự đoán chỉ phụ thuộc vào tỉ lệ $Q/R$ (tức $q/r$), nên đường đi của box và phép gán IoU giữ nguyên, còn giá trị tuyệt đối của $S$ tỉ lệ với $r^2$ làm NIS thay đổi.

* Dự đoán đúng hay sai, ở điểm nào, và vì sao? Dự đoán đúng ở cơ chế khi $q$ quá nhỏ (`q 0.3 · r 0.06` chỉ đạt HOTA 0.285 trên tuning) do mô hình CV tự tin quá mức và trượt gate khi người đổi hướng; nhưng chưa lường hết việc tăng $q$ lên tới `2.4` lại giúp HOTA tăng lên 0.331 (do `q/r` lớn giúp tracker bám sát phép đo hơn khi robot quay mà chưa có CMC, giảm trượt gate IoU).

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu**: `Tôi đoán bật ByteTrack, ReID và CMC cùng lúc sẽ cho HOTA và IDF1 cao nhất trên cả normal lẫn dense, trong đó CMC đóng góp mức tăng HOTA lớn nhất vì khi robot quay ảnh trượt ngang làm IoU giảm mạnh, còn ReID giúp giữ ID khi hai người cắt nhau.`

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense | 
| ----- | ----- | ----- | ----- | ----- | 
| IoU · greedy · 1 tầng | 0.314 | 0.361 | 148 | 0.276 | 
| IoU · Hungarian · 1 tầng | 0.312 | 0.361 | 149 | 0.276 | 
| \+ ByteTrack 2 tầng | 0.326 | 0.367 | 146 | 0.291 | 
| \+ ngoại hình (ReID) | 0.333 | 0.376 | 139 | 0.296 | 
| \+ bù chuyển động camera | 0.409 | 0.450 | 74.750 | 0.368 | 
| \+ ReID + CMC | 0.417 | 0.462 | 68.500 | 0.371 | 

* Cặp B chỉ khác một thành phần tăng HOTA nhiều nhất và cơ chế: Cặp `+ ByteTrack 2 tầng` → `+ bù chuyển động camera (CMC)` tăng HOTA eval normal nhiều nhất: từ **0.326** lên **0.409** (+0.083 HOTA), đồng thời giảm gần một nửa số lần đổi ID (146 → 74.750). Cơ chế là khi robot quay, toàn bộ ảnh trượt ngang làm box dự đoán lệch khỏi người thật, khiến IoU tụt xuống dưới ngưỡng 0.2; `cmc_warp` dời tâm box theo homography từ yaw odometry giúp khôi phục độ chồng lấp IoU trước khi ghép.

* Hungarian so với greedy: Trên eval normal, `IoU · Hungarian · 1 tầng` đạt HOTA 0.312 so với `IoU · greedy · 1 tầng` đạt 0.314 (chênh chỉ 0.002; IDF1 bằng nhau 0.361; trên dense cả hai cùng đạt HOTA 0.276). Lý do chênh lệch rất nhỏ là sau khi qua cổng `min_iou = 0.2`, phần lớn các hàng trong ma trận cost chỉ còn 0 hoặc 1 ứng viên hợp lệ, ít xảy ra xung đột dây chuyền để Hungarian phát huy lợi thế tối ưu toàn cục.

* `dense` có đổi kết luận không: Không đổi kết luận. Trên `eval dense`, bậc `+ ReID + CMC` vẫn cao nhất (HOTA 0.371, IDF1 0.420, IDSW 112), và bước nhảy lớn nhất vẫn đến từ CMC (+0.077 HOTA từ 0.291 lên 0.368).

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu**: `Tôi đoán n_init nhỏ (1) làm tăng FP vì nhiễu detector mở track giả ngay, còn max_age quá nhỏ làm tăng IDSW khi người bị che ngắn và xoá track sớm; n_init=3 và max_age=30 hoặc 50 sẽ cân bằng tốt HOTA và giảm IDSW.`

* Cấu hình chọn, FP và IDSW so với mặc định (eval): Cấu hình chọn theo HOTA tuning là `n_init 1 · max_age 60`, đạt HOTA **0.434** (eval, normal) so với mặc định `n_init 3 · max_age 30` đạt **0.417**; tuy nhiên **FP** tăng gấp đôi từ 2.000 lên 4.000 và **IDSW** tăng từ 68.500 lên 78.250 (trên tuning, FP tăng từ 3.500 lên 16.750 và IDSW tăng từ 69.000 lên 88.500).

* Đánh đổi bạn thấy: `n_init = 1` giúp phát hiện và xác nhận người mới ngay khung đầu tiên (DetA eval tăng từ 0.582 lên 0.615, MOTA tăng từ 0.652 lên 0.690), bù lại các detection giả (như ma-nơ-canh/nhiễu) lập tức thành track confirmed làm tăng FP. `max_age = 60` giữ track sống qua các quãng che khuất dài, nhưng nếu track dự đoán lệch vị trí lâu có thể ghép nhầm khi người khác đi ngang qua.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, cấu hình C, normal):

| Tổng `id_changes` | `swap_0gap` | `gap_2_29` | `reentry_30plus` | `while_turning` | `lookalike` | `lost_tracks` | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 373 | 34 | 167 | 172 | 262 | 38 | 898 | 

* Loại đổi ID nhiều nhất và giải thích: Nhóm **`reentry_30plus`** nhiều nhất (172/373 lần, chiếm 46.1%), bám sát là **`gap_2_29`** (167/373 lần, chiếm 44.8%), và 262/373 ca xảy ra khi robot đang quay (`while_turning = True`). Nguyên nhân là khi người đi ra khỏi khung hình (hoặc bị che quá 60 khung khi robot quay), track bị xóa hoàn toàn khỏi bộ nhớ; khi họ quay lại khung hình, tracker không có cơ chế nhớ đặc trưng ngoại hình dài hạn nên bắt buộc cấp một ID mới.

* Một ví dụ cụ thể từ `results/diagnose_tuning_events.csv`: Seed `714371`, tại giây `t_s = 10.0`, người `person = 15` đổi từ `old_id = 1` sang `new_id = 23` sau `gap_frames = 66` khung trong lúc robot đang quay (`turning = True`, `lookalike = False`). Vì `gap_frames = 66 > max_age (60)`, track ID 1 đã bị xóa trước khi người này xuất hiện lại.

* Tracker cần thêm thông tin gì để sửa lỗi này: Cần lưu bộ nhớ đặc trưng ngoại hình (Re-ID gallery) cho các track confirmed đã bị xóa để khôi phục ID khi người đó quay lại khung hình, kết hợp ước lượng vị trí không gian/bản đồ để phân biệt khi có người mặc giống nhau (`lookalike`).

## 6. Thí nghiệm D (mở)

* Giả thuyết (`predictions.D.text`): `Giả thuyết: bật reid_memory=150 (nhớ đặc trưng EMA của track confirmed đã xoá trong 150 khung) trên nền cấu hình C sẽ giảm IDSW (đặc biệt nhóm reentry_30plus) và tăng IDF1/HOTA trên cả normal và dense vì người quay lại khung hình lấy lại được ID cũ, dù có rủi ro ghép nhầm nếu hai người mặc giống nhau.`

* Các lần thử trên tuning và lý do chọn nhãn `--final`: Đã thử cấu hình `reid-150` (`configs/reid_bonus.json`) trên tập tuning, cho kết quả HOTA tăng từ 0.418 lên **0.463** (normal) và từ 0.382 lên **0.433** (dense), IDF1 tăng mạnh gần +0.08–0.10, IDSW giảm từ 88.500 xuống 71.250 (normal) và từ 130 xuống 106 (dense), nên chốt nhãn `reid-150` cho `D --final`.

* Thay đổi (`configs/reid_bonus.json`): `{"reid_memory": 150}` (giữ nguyên `appearance: true` đã bật sẵn từ cấu hình C).

|  | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| C-chosen | 0.418 | 0.382 | 0.434 | 0.383 | 78.250 | 
| `reid-150` (`--final`) | 0.463 | 0.433 | 0.486 | 0.426 | 64.000 | 

* Kết luận và cơ chế: Giả thuyết được xác nhận hoàn toàn trên cả `tuning` và `eval`. Trên `eval normal`, HOTA tăng từ **0.434** lên **0.486** (+0.052), IDF1 tăng từ **0.469** lên **0.568** (+0.099), IDSW giảm từ **78.250** xuống **64.000**; trên `eval dense`, HOTA tăng từ **0.383** lên **0.426** (+0.043), IDF1 tăng từ **0.424** lên **0.507**, IDSW giảm từ **134** xuống **112**. Nhờ lưu vector ngoại hình EMA trong 150 khung (15 giây) sau khi track bị xóa, `reid_lookup` nhận diện lại được người ra khỏi tầm nhìn khi robot quay rồi quay lại mà không làm giảm DetA hay tăng FP.

## 7. Metric

Trong thí nghiệm D (`reid-150` so với `C-chosen` trên `eval normal`): **MOTA** gần như đứng yên (tăng chỉ **0.003**, từ 0.690 lên 0.693), trong khi **IDF1** tăng vọt **+0.099** (từ 0.469 lên 0.568) và **HOTA** tăng **+0.052** (từ 0.434 lên 0.486). Nguyên nhân là MOTA chỉ cộng trừ theo từng khung (`1 - (FN + FP + IDSW) / GT`), nên một lần đổi ID chỉ bị phạt 1 điểm trên tổng hàng nghìn ground-truth box, dù toàn bộ đoạn track sau đó mang sai ID; ngược lại, IDF1 ghép toàn cục theo cả chuỗi nên việc nối lại được ID cũ qua Re-ID dài hạn làm tăng mạnh thời gian giữ đúng ID xuyên suốt.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

Đã cài đặt `reid_lookup` trong `robot_lab/solution.py` (qua toàn bộ unit test `pytest`), bật `reid_memory: 150` trong thí nghiệm D (`configs/reid_bonus.json`) và xác nhận cải thiện rõ rệt cả trên `tuning` lẫn `eval` (IDSW eval normal giảm 78.250 → 64.000, IDF1 tăng 0.469 → 0.568, HOTA tăng 0.434 → 0.486; eval dense: IDSW 134 → 112, IDF1 0.424 → 0.507, HOTA 0.383 → 0.426). Với ngưỡng `max_dist = 0.15` của cosine distance trên vector ngoại hình EMA chuẩn hóa, lợi ích khôi phục ID khi người ra vào khung hình vượt trội so với rủi ro nhầm lẫn giữa những người mặc đồ giống nhau.

# Nhánh phụ · AV

## 1. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu**: `Tôi đoán HOTA trên tập normal đạt cao nhất khi sigma_a và r_scale phản ánh đúng gia tốc xe máy lượn và nhiễu LiDAR (NIS trung bình gần 2), vì sigma_a và r_scale quá nhỏ làm bộ lọc overconfident (NIS > 2.4) khiến gate chi-square loại nhầm phép đo thật khi xe đổi làn.`

|  | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval | 
| ----- | ----- | ----- | ----- | ----- | 
| mặc định | `σa 1 · σR×1` | 0.452 | 0.403 | 2.765 | 
| chọn | `σa 4 · σR×3` | 0.606 | 0.567 | 0.615 | 

* NIS trung bình của cấu hình chọn (`σa 4 · σR×3`) là **0.615** (eval, normal, trung bình 4 seed) và **0.494** (tuning), nhỏ hơn nhiều so với 2 (`< 0.8 * 2 = 1.6`, tức *underconfident*), trong khi cấu hình mặc định `σa 1 · σR×1` có NIS **2.765** (`> 2.4`, *overconfident*). Với cùng tỉ lệ $\sigma_a / \sigma_R$ (ví dụ `σa 1 · σR×1` với NIS 2.635 vs `σa 2 · σR×2` với NIS 1.043 trên tuning), NIS giảm theo $1/\text{r\_scale}^2$ còn HOTA tăng từ 0.452 lên 0.564 vì trong hệ world, $R$ lớn hơn giúp mở rộng cổng Mahalanobis ($\chi^2 \le 9.21$) để không loại nhầm phép đo khi xe máy lượn gấp.

## 2. Liên kết · thí nghiệm B

**Dự đoán ban đầu**: `Tôi đoán ByteTrack (kết hợp Mahalanobis và Hungarian) sẽ đạt HOTA và IDF1 cao nhất trên cả normal lẫn dense vì ghép được detection điểm thấp khi xe bị xe buýt che một phần, còn Mahalanobis sẽ vượt Euclid rõ hơn ở mật độ dense khi hai xe máy chạy sát nhau.`

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense | 
| ----- | ----- | ----- | ----- | ----- | 
| Euclid 2 m · greedy · 1 tầng | 0.516 | 0.573 | 11.750 | 0.499 | 
| Mahalanobis · greedy · 1 tầng | 0.543 | 0.623 | 9.250 | 0.489 | 
| Mahalanobis · Hungarian · 1 tầng | 0.533 | 0.623 | 9.000 | 0.491 | 
| \+ ByteTrack 2 tầng | 0.567 | 0.678 | 9.500 | 0.530 | 
| Euclid 2 m · Hungarian · 2 tầng | 0.555 | 0.631 | 9.750 | 0.537 | 

* Cặp B tăng HOTA nhiều nhất trên eval normal là `Mahalanobis · Hungarian · 1 tầng` → `+ ByteTrack 2 tầng` (**0.533 → 0.567**, +0.034 HOTA, IDF1 tăng 0.623 → 0.678) nhờ tận dụng detection điểm thấp khi xe bị xe buýt che một phần. Trên `eval dense`, `Euclid 2 m · Hungarian · 2 tầng` (0.537) nhỉnh nhẹ hơn `+ ByteTrack 2 tầng` dùng Mahalanobis (0.530) vì ở cấu hình `σR×3`, cổng Mahalanobis nới rộng khiến nhiễu/xe máy gần nhau dễ lọt gate hơn cổng cứng 2 m của Euclid.

## 3. Vòng đời · thí nghiệm C & Lỗi còn lại

* **Thí nghiệm C**: Dự đoán ban đầu: `Tôi đoán n_init=1 làm tăng FP do bóng ma mưa và biển báo tạo track giả, còn max_age nhỏ (5) làm tăng IDSW vì xe buýt dừng đón khách che khuất xe phía sau tới 7 giây khiến track bị xoá trước khi xuất hiện lại; max_age lớn (15-20) giúp giữ ID tốt hơn.` Cấu hình chọn là `n_init 1 · max_age 10` (HOTA eval **0.588**, FP **25.750**, IDSW **11.750**) so với mặc định `n_init 3 · max_age 10` (HOTA eval **0.567**, FP **8.750**, IDSW **9.500**).

* **Diagnose (4 seed tuning, normal)**: Tổng `id_changes` = **62** (`swap_0gap`: 22, `gap_2_10`: 25, `gap_11plus`: 15; `bike`: 53, `car_bus`: 9; `pair_bikes`: 12, `after_occlusion`: 7). Ví dụ từ `results/diagnose_tuning_events.csv`: Seed `587369`, `t_s = 8.6`, `actor = 13` (`bike`) đổi `11 → 10` sau `gap_steps = 65` với `after_occlusion = True`.

## 4. Thí nghiệm D (mở) & Bonus ORU

* **Giả thuyết (`predictions.D.text`)**: `Giả thuyết: bật oru=true (Observation-centric re-update) trên nền cấu hình C sẽ cải thiện hoặc giữ ổn định HOTA và giảm lỗi vận tốc sau khi xe bị che khuất (gap >= 2 bước), vì phép đo ảo nội suy tuyến tính giúp hiệu chỉnh vận tốc đã trôi trong thời gian predict thuần tuý.`

* **Thay đổi (`configs/oru_bonus.json`)**: `{"oru": true}` (label `oru-on`).

|  | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal | RMSE_pos eval normal | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| C-chosen | 0.624 | 0.539 | 0.588 | 0.550 | 11.750 | 0.311 | 
| `oru-on` (`--final`) | 0.628 | 0.538 | 0.580 | 0.547 | 12.000 | 0.306 | 

* **Kết luận trung thực về ORU**: Trên tuning normal, ORU tăng nhẹ HOTA (0.624 → 0.628), nhưng trên eval HOTA giảm nhẹ (0.588 → 0.580 ở normal; 0.550 → 0.547 ở dense), dù `RMSE_pos` cải thiện nhẹ (0.311 → 0.306 ở normal; 0.312 → 0.301 ở dense). Nguyên nhân là với `max_age = 10` (chỉ 1 giây ở 10 Hz), đa số các ca nối lại được chỉ có `gap` ngắn (2–10 bước) nên vận tốc của Kalman chưa trôi nhiều; ngược lại, khi xe máy lượn chuyển làn trong lúc mất dấu, phép đo ảo nội suy đường thẳng của ORU không khớp quỹ đạo cong và làm sai nhẹ ước lượng vận tốc tức thời.

## 5. So sánh hai nhánh (Robot vs AV)

* Ở **nhánh chính Robot**, bước nhảy HOTA lớn nhất trên `eval normal` đến từ **CMC** (`+ ByteTrack 2 tầng` 0.326 → `+ bù chuyển động camera` 0.409, **+0.083**) và **Re-ID dài hạn** ở D (0.434 → 0.486, **+0.052**), vì camera gắn trên robot bị trượt ảnh mạnh khi robot quay và người thường xuyên đi ra khỏi khung hình rồi quay lại.

* Ở **nhánh phụ AV**, bước nhảy HOTA lớn nhất trên `eval normal` đến từ việc hiệu chỉnh nhiễu bộ lọc ở thí nghiệm A (`σa 1 · σR×1` 0.403 → `σa 4 · σR×3` 0.567, **+0.164**) và **ByteTrack 2 tầng** ở B (0.533 → 0.567, **+0.034**), vì LiDAR trong hệ world không bị trượt theo góc quay camera như Robot, mà thách thức chính là gia tốc xe máy lượn và detection điểm thấp khi xe bị xe buýt che khuất.