# 03 · `src/step2_model_selection/` — B2 · Chọn mô hình

**Mục tiêu:** đánh giá mọi tổ hợp K × covariance đã cấu hình và trình bày các tiêu chí riêng để nhóm review.
**Dữ liệu dùng:** Train. Test và nhãn churn không tham gia chọn mô hình; `Credit_Limit` không thuộc X.
**Slide:** 17, 18, 24, B4.

Thứ tự chạy: grid fit → CV theo fold → ghép bảng tiêu chí/chẩn đoán → tổng hợp người thắng và đề xuất → figures.

## Cấu hình đã duyệt

- Feature: `Total_Trans_Ct`, `Total_Trans_Amt`; StandardScaler đã fit trên Train ở B1.
- `K=1…10`, covariance `full`, `tied`, `diag`, `spherical`; 40 candidate.
- `N_INIT=20`, `reg_covar=1e-5`, `tol=1e-3`, `max_iter=300`; seed 42.
- CV: KFold 5 fold với shuffle/seed đã cấu hình. Với mỗi fold, scaler fit trên fold-train rồi mới transform validation. Candidate dùng cùng cách chia fold.
- Không dùng Silhouette hay quy tắc 1-SE. Không đọc Test để chọn mô hình và không dùng churn/Credit_Limit làm feature hoặc tiêu chí.

Mỗi ô (covariance, K) được fit để lấy likelihood rồi tính tiêu chí in-sample; sau chọn mô hình, B3 sẽ refit trên toàn Train. CV LL là điểm dự báo trên fold-validation, không phải CV BIC.

## `grid.py`

Số tham số với D chiều là `p=(K−1)+KD+pΣ`:

| Covariance | `pΣ` | p khi K=4, D=2 |
|---|---:|---:|
| full | `K·D(D+1)/2` | 23 |
| tied | `D(D+1)/2` | 14 |
| diag | `K·D` | 19 |
| spherical | `K` | 15 |

Grid lưu likelihood, BIC, AIC, ICL-MAP, trạng thái hội tụ, số vòng lặp và lý do nếu candidate không hợp lệ. Trong lượt diagnostic mới, 40/40 candidate hợp lệ và hội tụ, không có cảnh báo.

## `criteria.py`

`criteria_table` ghép grid với CV và certainty diagnostics cho toàn bộ 40 candidate. Bảng CV giữ trung bình và sample standard deviation (`ddof=1`) qua 5 fold; 200/200 fold hợp lệ. Không tính trung bình từ fold lỗi.

Các certainty diagnostics gồm mean uncertainty `mean(1−max γ)`, P10 của `max γ`, tỷ lệ mẫu có `max γ < 0,8`, kích thước cụm MAP nhỏ nhất và tỷ lệ cụm nhỏ nhất. Với K=1, đại lượng không định nghĩa được như P10/border/min cluster được ghi NA; mean uncertainty bằng 0 theo quy ước.

`ΔBIC` được tính giữa các K liên tiếp chỉ trong cùng covariance; chênh lệch so với minimum cũng giữ trong cùng covariance. Giá trị gốc không bị làm tròn trong CSV.

## `pick_k.py` và diễn giải

Hàm tổng hợp báo winner riêng của từng tiêu chí và các xung đột; nó không tự phê duyệt cấu hình. Quyết định trước đó K=4/full vẫn được giữ nguyên. Nếu báo cáo đề xuất cấu hình mới, status vẫn là `pending_review` cho đến khi con người review.

| Tiêu chí | Winner trong lượt diagnostic |
|---|---|
| BIC nhỏ nhất | K=8 / full, 19.266,0499 |
| AIC nhỏ nhất | K=8 / full, 18.937,0620 |
| ICL-MAP nhỏ nhất | K=4 / full, 20.301,1167 |
| CV mean LL lớn nhất | K=10 / full, −1,1701430 |
| Mean uncertainty nhỏ nhất (K≥2) | K=2 / spherical, 0,0001205 |

K=4/full hội tụ sau 6 vòng: BIC 19.956,9278; ICL-MAP 20.301,1167; CV mean LL −1,2216500 (SD 0,0362706); mean uncertainty 0,0181982; P10 0,9717200; border ratio 0,0333292; cụm nhỏ nhất 540/8.101. Proposal trong report là K=4/full với status `pending_review`; đây là kết quả diagnostic, không thay quyết định đã duyệt.

## Figures, outputs và tương thích

Figures hiển thị BIC/AIC, ΔBIC, BIC so với ICL-MAP và certainty/CV theo covariance. Sơ đồ covariance là hình minh họa hình học, không phải fit trên dữ liệu. CSV gồm `criteria_table.csv` (40 dòng), `cv_folds.csv` (200 dòng), winners, summaries và grid.

NumberStore giữ khóa full trước đây `b2.full.k{K}.*` và bổ sung khóa tương ứng cho các covariance còn lại, ví dụ `b2.diag.k4.*`. Bảng `ctx['grid']` tiếp tục có cache model để B3 dùng; `ctx['criteria']` giờ bao gồm mọi covariance. Consumer cần giả định bảng full-only nên lọc covariance tường minh. Các số diagnostic mới không được publish thành `outputs/numbers.json` official.
