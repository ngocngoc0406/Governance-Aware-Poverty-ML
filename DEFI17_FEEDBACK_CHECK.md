# Đối chiếu bản nộp DEFI 2026 (paper 17) với feedback

Bản đã nộp DEFI 2026 (paper 17), tiêu đề *Policy-Weighted Loss for Governance-Aware Explainable AI in Digital Poverty Targeting*, 9 trang, 3 tác giả.
Bản viết lại: `Paper.tex` (bản cuối), gói Overleaf là `Paper_Overleaf.zip`. Bảng dưới được lập khi đối chiếu với bản v3; bản cuối giữ toàn bộ các sửa đổi này.

## 1. Từng góp ý của reviewer: bản gốc lỗi ở đâu, bản v3 sửa thế nào

| Góp ý | Chỗ gây lỗi trong bản gốc | Đánh giá | Cách sửa trong v3 |
|---|---|---|---|
| **R1.1** Hình 3 và Bảng V/VIII lệch số | Hình 3 (tr.7) cho ECE 0.1230, FNR 9.8%. Bảng V/VIII cho ECE 0.0251, FNR 11.7%. Caption ghi lưới 5×5, α∈{1..8}, γ∈{0..3}; hình thì khác. Caption còn tuyên bố "convex basin centered at α=4, γ=2" | Đúng. Hai bộ số lấy từ hai thí nghiệm khác nhau | Tất cả số cũ bị bỏ. Hình 3 mới (lưới 4×3) chạy cùng split và cùng giao thức với Bảng I. Ô (4,2) trùng với lần chạy chính seed 42. Caption nói rõ ô này được cố định từ trước và không tốt nhất ở chỉ số nào |
| **R1.2** Calibration có thể đổi exclusion error; ngưỡng; cùng ngân sách | Bảng VII (tr.6): sau Platt/Isotonic, FNR "giữ nguyên 15.3%". Bản gốc lập luận rằng calibration "không thể đổi" phân loại | Đúng. Với ngưỡng cố định 0.5, calibration làm đổi nhãn | Bảng II: dùng ngưỡng 0.5 thì recall thay đổi mạnh; chọn lại ngưỡng thì Platt cho kết quả y hệt bản raw. Bảng III và Hình 2 so sánh cùng ngân sách: chênh recall ≤ 0.021 |
| **R1.3** α triệt tiêu trong g/h | Mục III-C (tr.4): "g_i/h_i scales proportionally with α" | Đúng. Đã kiểm tra số: tỷ số này không đổi theo α | Mục IV-A: α chỉ tác động qua tổng G, H, leaf weight, split gain và min_child_weight |
| **R1.4** Lemma 3 O(2^-D) | Lemma 3 (tr.5) không có chứng minh. Lemma 2 dùng tính hữu hạn của update để suy ra "ổn định" | Đúng | Bỏ Lemma 3 và mọi tuyên bố về hội tụ. Ghi rõ có Hessian floor nên không phải tối ưu bậc hai chính xác |
| **R1.5** Tính mới; ranking ≠ calibration; tài liệu [26] | Bảng I, IV và mục V-B nhận "PWC-Loss" là mới. Thực chất phương trình (2) chính là class-weighted focal loss. Bảng IV ghi focal loss "Overconfidence & Bad ECE [26]", ngược với nội dung [26] | Đúng | Nói thẳng đây là class-weighted focal loss. Ranking, calibration và quyết định được báo cáo riêng. Mukhoti [26] được trích đúng nghĩa. Mục IV-B mới giải thích bằng nghiệm tổng thể |
| **R2.1** So với class-weighted focal trong XGBoost | Không có so sánh này | Đúng | Mô hình chính chính là loss đó, được so với BCE, weighted BCE, focal, LightGBM và PMT |
| **R2.2** Chỉ dùng trọng số có recall 0.919 > 0.883 | Bảng VIII (tr.6) | Đúng; số cũ bị rò rỉ dữ liệu | Theo hộ: weighted BCE 0.755, class-weighted focal 0.758, focal 0.798. Trọng số lớp không phải yếu tố làm tăng recall |
| **R2.3** Lý do chọn 4:1 | III-B dẫn [4], [18], nhưng hai tài liệu này không quy định tỷ lệ nào | Đúng | Ghi rõ 4:1 là giả định. Thử 7 tỷ lệ (Bảng IV), thêm ngưỡng lý thuyết 1/(1+r) |
| **R2.4** Ngưỡng áp dụng thế nào khi có calibration | Bảng VII không nêu ngưỡng | Đúng | Mục V có 3 quy tắc (a), (b), (c). Calibration và chọn ngưỡng làm trên hai nửa validation tách biệt |
| **R2.5** McNemar trên CV lặp | Bảng VI (tr.6): χ² trên 5-fold CV × 5 seed, không nói cách ghép cặp | Đúng | McNemar chỉ làm trên một split (seed 42), có Holm và nói rõ chiều. 30 split dùng corrected resampled t-test (Bảng V) |

## 2. Các lỗi khác reviewer chưa chỉ ra (đã sửa hoặc bỏ trong v3)

| Vấn đề trong bản gốc | Mức độ | Bằng chứng | Xử lý |
|---|---|---|---|
| **Chia dữ liệu theo người, không theo hộ.** Thành viên cùng hộ (cùng đặc trưng hộ, cùng nhãn) rơi vào cả train lẫn test. Accuracy 95.7% và AUC 0.979 vì thế bị thổi phồng | **Nghiêm trọng** | `AUDIT_REPORT.md`. Chạy theo hộ thì AUC chỉ khoảng 0.80–0.82 | Chia theo hộ, có assert kiểm tra |
| **"PWC" trong bảng không phải loss được mô tả.** Bảng chính thực ra là weighted BCE + sigmoid calibration | **Nghiêm trọng** | `AUDIT_REPORT.md` | Mô hình đúng loss, các số tính lại được từ prediction |
| **Tuyên bố ML vượt xa PMT (exclusion 49.5% so với 11.7%)** | **Nghiêm trọng** | Chạy theo hộ với ngưỡng theo chi phí, PMT logistic có chi phí 265.2, thấp hơn mọi mô hình boosting, AUC 0.820 cao nhất | Báo cáo trung thực trong v3 (Bảng I, III, V, VI) |
| "N = 9,557 households" | Lớn | 9,557 là số người; số hộ là 2,988 | Sửa |
| "National census data" | Nhỏ | Đây là dữ liệu khảo sát của cuộc thi Kaggle/IDB | Sửa |
| Tài liệu [9] Kshirsagar, Waldinger & Levin (2021) và [10] Norambuena & Torres (2020) | **Lớn** | Tìm không thấy hai bài này. Nhiều khả năng sai hoặc không tồn tại | Bỏ |
| Bảng II đánh giá các nghiên cứu khác (vd. Aiken et al. "Demographic Parity") | Trung bình | Chưa kiểm chứng | Bỏ |
| UCI Adult dùng làm "cross-dataset robustness" | Trung bình | Bài toán thu nhập, không phải nghèo; cũng chia theo người | Bỏ. Ghi nhận cần thêm một bộ dữ liệu nghèo đói thứ hai |
| Fairness: "Equalized Odds Diff" | Trung bình | Code tính trung bình của \|ΔTPR\| và \|ΔFPR\|, không phải equalized-odds | v3 báo cáo riêng ΔTPR/ΔFPR, EO = max |
| Algorithm 1 ghi khởi tạo bằng log-odds tỷ lệ nghèo | Trung bình | Code hiện tại dùng base_score 0.5 cho objective tự viết | Công khai và chạy kiểm tra riêng (Bảng VI) |
| Phần cứng "42 MB, 0.25 s, 0.021 ms" và "edge deployability" | Nhỏ | Không liên quan câu hỏi nghiên cứu | Bỏ |
| SHAP ρ = 0.9575, waterfall, "recourse" | Nhỏ | Không phải trọng tâm; "recourse" chưa đánh giá thực nghiệm | Bỏ khỏi bài (file SHAP vẫn còn trong repo) |
| Hessian (5), (7) | — | **Đúng**: khớp với code đã kiểm chứng (sai số 0) | Giữ nội dung, viết gọn |

## 3. So sánh nhanh

| | Bản gốc DEFI | v3 |
|---|---|---|
| Đơn vị đánh giá | Người (rò rỉ dữ liệu) | Hộ (2,988), không chồng lấn |
| Tuyên bố chính | PWC-Loss là loss mới, vượt mọi mô hình | Loss có trọng số không hơn BCE + ngưỡng; PMT ngang hoặc hơn |
| Số liệu | Không tái lập được, mâu thuẫn giữa hình và bảng | Tính lại được từ prediction, có validator |
| Thống kê | McNemar trên CV lặp | 30 split + corrected t; McNemar 1 split |
| Lý thuyết | Lemma 1–3, Theorem 1 (một phần sai) | Đạo hàm đã kiểm chứng; lập luận nghiệm tổng thể |
| Độ dài | 9 trang | Khoảng 7 trang (cần biên dịch để xác nhận) |

**Kết luận:** v3 đã xử lý cả 10 góp ý và thêm các lỗi nghiêm trọng mà reviewer chưa thấy.
