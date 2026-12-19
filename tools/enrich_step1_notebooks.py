"""Bổ sung diễn giải kết quả thực tế và metadata cho hai notebook B1."""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ROOT / "notebooks" / "01_Data_Preprocessing.ipynb",
    ROOT / "notebooks" / "01_Data_Preprocessing_Colab.ipynb",
)


def tagged_markdown(source, tag):
    cell = new_markdown_cell(source)
    cell.metadata["tags"] = [tag]
    return cell


def tagged_code(source, tag):
    cell = new_code_cell(source)
    cell.metadata["tags"] = [tag]
    return cell


def insert_at_code_anchor(nb, anchor, cell, *, after):
    tag = cell.metadata["tags"][0]
    if any(tag in existing.metadata.get("tags", []) for existing in nb.cells):
        return
    source_end = next(
        (
            i for i, existing in enumerate(nb.cells)
            if existing.cell_type == "markdown" and "<!-- STEP1_SOURCE_END -->" in existing.source
        ),
        -1,
    )
    index = next(
        (
            i for i, existing in enumerate(nb.cells)
            if i > source_end
            and existing.cell_type in {"code", "markdown"}
            and anchor in existing.source
        ),
        None,
    )
    if index is None:
        raise ValueError(f"Không tìm thấy vị trí notebook cho anchor {anchor!r}")
    nb.cells.insert(index + int(after), cell)


def update_markdown(nb):
    translations = {
        "## 5. Exploratory Data Analysis": "## 5. Phân tích khám phá dữ liệu",
        "## 6. Preprocessing Experiments": "## 6. Thử nghiệm tiền xử lý",
        "## 7. GMM & K-Means Preprocessing Contrast": "## 7. Đối chứng tiền xử lý bằng GMM và K-Means",
        "## 8. Select Final Preprocessing": "## 8. Áp dụng phép tiền xử lý đã duyệt",
        "## 9. Visualization & Artifacts": "## 9. Hình ảnh và artifact",
        "## 10. Step 1 Output & Data Contracts": "## 10. Đầu ra và data contract Bước 1",
        "## 11. Testing & Validation": "## 11. Kiểm tra và xác nhận",
        "## 12. Step 1 Summary": "## 12. Tóm tắt Bước 1",
        "### Adjusted Fisher–Pearson skewness": "### Độ lệch Fisher–Pearson có hiệu chỉnh",
    }
    replacements = (
        (
            "Nhãn MAP là thành phần có responsibility lớn nhất. K-Means tối thiểu hóa tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm được gán.",
            "Nhãn MAP là thành phần có responsibility lớn nhất. K-Means tối thiểu hóa tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm được gán.\n\n"
            "Với Z-score, bình phương khoảng cách Euclid tương đương tổng \\(\\sum_j((x_j-x'_j)/s_j)^2\\); nếu không chuẩn hóa, feature có đơn vị lớn có thể chi phối khoảng cách. GMM dùng covariance để biểu diễn phương sai và tương quan trong từng thành phần; với phép biến đổi affine khả nghịch, covariance đổi theo \\(\\Sigma_z=D^{-1}\\Sigma_xD^{-1}\\). Mô hình full-covariance lý tưởng có thể biểu diễn phân phối tương ứng sau đổi tọa độ, nhưng kết quả fit thực tế không bất biến tuyệt đối: khởi tạo, hội tụ tới cực trị cục bộ, sai số số học và `reg_covar` (đơn vị bình phương theo hệ tọa độ) có thể làm nhãn khác nhau. Log-density đổi bởi Jacobian \\(-\\log|D|\\), nên không so trực tiếp likelihood/BIC thô giữa Raw và Standard.",
        ),
        (
            "N = số dòng Train.\n\n### Pearson và Spearman",
            "N = số dòng Train. Mục tiêu là mô tả phân phối, quan hệ giữa hai feature và mật độ biên trước khi fit mô hình. Các bảng và hình chỉ dùng Train.\n\n### Thống kê mô tả, histogram và scatter\n\n`DataFrame.describe()` báo count, trung bình, độ lệch chuẩn mẫu, min, các tứ phân vị và max; histogram gom quan sát vào các khoảng để xem phân phối biên; scatter đặt từng cặp \\((x_i,y_i)\\) để quan sát cấu trúc hai chiều. Hình dùng bins theo quy tắc Freedman–Diaconis. Các thống kê này mô tả dữ liệu, không loại hay biến đổi quan sát.\n\n### Pearson và Spearman",
        ),
        (
            "Bốn phương án dùng cùng `X_train` và giữ nguyên thứ tự dòng. Mọi tham số của scaler được tính từ Train. Các công thức dưới đây áp dụng riêng cho từng feature.",
            "Bốn phương án dùng cùng `X_train` và giữ nguyên thứ tự dòng. Mọi tham số của scaler được tính từ Train. Các công thức dưới đây áp dụng riêng cho từng feature. `StandardScaler` ước lượng trung bình và phương sai tổng thể (`ddof=0`) trên Train rồi dùng đúng các giá trị đã fit để biến đổi cả Train và Test. Vì vậy Train chuẩn hóa có trung bình xấp xỉ 0 và phương sai tổng thể xấp xỉ 1; Test có phân phối khác nên không được kỳ vọng có trung bình 0 hay phương sai 1.",
        ),
        (
            "Khi phân tầng, tỷ lệ lớp churn được giữ gần tỷ lệ trong dữ liệu đầu vào. Khi chia ngẫu nhiên, tỷ lệ có thể dao động. Churn chỉ phục vụ phân tầng và đối chiếu tỷ lệ trên Train. Việc so sánh dưới đây sử dụng thống kê Train của từng phương án; các mô hình trên hai tập Train khác nhau không được so sánh trực tiếp bằng điểm số.",
            "Khi phân tầng, tỷ lệ lớp churn được giữ gần tỷ lệ trong dữ liệu đầu vào. Khi chia ngẫu nhiên, tỷ lệ có thể dao động. Churn chỉ phục vụ phân tầng và đối chiếu tỷ lệ trên Train. Việc so sánh dưới đây sử dụng thống kê Train của từng phương án; các mô hình trên hai tập Train khác nhau không được so sánh trực tiếp bằng điểm số. Test được giữ riêng để không tham gia khám phá, fit scaler hay chọn mô hình, nhờ vậy còn holdout cho đánh giá cuối.",
        ),
    )
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        for old, new in translations.items():
            cell.source = cell.source.replace(old, new)
        for old, new in replacements:
            cell.source = cell.source.replace(old, new)
        if "### Nội dung review" in cell.source:
            cell.source = (
                "### Ghi chú và giới hạn\n\n"
                "- Split giữ `TEST_SIZE=0.2`, `SEED=42`, `STRATIFY=False` và `shuffle=True`.\n"
                "- StandardScaler fit trên Train; các bảng trước/sau cho thấy Test được biến đổi bằng đúng scaler đó.\n"
                "- KDE là mật độ biên đơn biến; số peak phụ thuộc bandwidth/prominence và không chọn K GMM.\n"
                "- ARI so phân hoạch trên cùng mẫu; không phải điểm chất lượng tuyệt đối.\n"
                "- Artifact gồm bảng, hình, checkpoint Train và `run_metadata.json`; mọi lựa chọn K chính thức thuộc Step 2."
            )


def enrich(nb):
    update_markdown(nb)
    generated_tags = {
        "step1-data-description-intro",
        "step1-data-descriptive-stats",
        "step1-train-descriptive-stats",
        "step1-data-quality-intro",
        "step1-data-quality-interpretation",
        "step1-split-interpretation",
        "step1-correlation-interpretation",
        "step1-hist-scatter-intro",
        "step1-hist-scatter-interpretation",
        "step1-skewness-interpretation",
        "step1-kde-interpretation",
        "step1-scaler-attributes",
        "step1-transform-summary",
        "step1-convergence-interpretation",
        "step1-contrast-interpretation",
        "step1-run-metadata",
        "step1-run-conclusion",
    }
    nb.cells = [
        cell for cell in nb.cells
        if not generated_tags.intersection(cell.metadata.get("tags", []))
    ]
    insertions = [
        (
            'print("Dataset shape:", df.shape)',
            tagged_markdown(
                "### Schema và chất lượng dữ liệu\n\nPandas hiển thị kích thước, dtype và số giá trị thiếu theo cột. Các thống kê mô tả phân phối được tính riêng trên Train ở mục EDA sau khi split.",
                "step1-data-description-intro",
            ),
            False,
        ),
        (
            "validation = {",
            tagged_markdown(
                "### Chất lượng và tính toàn vẹn dữ liệu\n\nCác phép đếm sau phát hiện thiếu/trùng và kiểm tra giá trị số hữu hạn. Không xóa, điền hay sắp xếp lại quan sát; lỗi dữ liệu cần được xử lý theo quyết định riêng thay vì âm thầm thay đổi mẫu.",
                "step1-data-quality-intro",
            ),
            False,
        ),
        (
            'display(pd.Series(validation, name="Kết quả").to_frame())',
            tagged_code(
                '''# Diễn giải kết quả kiểm tra trên chính CSV vừa nạp.
quality_ok = (
    validation["missing_total"] == 0
    and validation["duplicate_rows"] == 0
    and validation["duplicate_CLIENTNUM"] == 0
    and validation["finite_features"]
    and validation["finite_credit_limit"]
)
quality_text = (
    f"CSV có {len(df):,} dòng × {df.shape[1]} cột; thiếu {validation['missing_total']:,} giá trị, "
    f"{validation['duplicate_rows']:,} dòng trùng, {validation['duplicate_CLIENTNUM']:,} CLIENTNUM trùng. "
    f"FEATURES theo thứ tự {config.FEATURES}; CLIENTNUM, {config.TARGET_COL} và {config.POSTHOC_COLS} giữ ngoài X. "
    + ("Các kiểm tra đạt; không cần loại hay điền quan sát."
       if quality_ok else "Có kiểm tra chất lượng chưa đạt; dừng trước phân tích.")
)
display(Markdown(quality_text))''',
                "step1-data-quality-interpretation",
            ),
            True,
        ),
        (
            "X_train, X_test = X[idx_train], X[idx_test]",
            tagged_code(
                '''# Báo kết quả split thực tế và tỷ lệ churn; đây chỉ là kiểm tra partition.
actual_test_fraction = len(idx_test) / len(df)
overlap_count = int(np.intersect1d(idx_train, idx_test).size)
train_churn_rate = float(churn[idx_train].mean())
test_churn_rate = float(churn[idx_test].mean())
display(Markdown(
    f"**Kết quả split:** Train {len(idx_train):,} ({1-actual_test_fraction:.1%}), "
    f"Test {len(idx_test):,} ({actual_test_fraction:.1%}); shuffle=True, seed={config.SEED}, "
    f"stratify={config.STRATIFY}, giao nhau={overlap_count}. "
    f"Tỷ lệ churn Train/Test lần lượt {train_churn_rate:.2%}/{test_churn_rate:.2%}. "
    "Test được giữ riêng cho đánh giá cuối; EDA và fit preprocessing chỉ dùng Train."
))''',
                "step1-split-interpretation",
            ),
            True,
        ),
        (
            "correlations = eda.correlation(X_train)",
            tagged_code(
                '''# Thống kê mô tả Pandas trên feature Train đã split, không đọc Test.
train_descriptive_stats = pd.DataFrame(X_train, columns=config.FEATURES).describe().T
display(train_descriptive_stats)
display(Markdown(
    "Bảng dùng trung bình x̄ = Σxᵢ/N và độ lệch chuẩn mẫu s = √(Σ(xᵢ−x̄)²/(N−1)); "
    "quartile/min/max tóm tắt độ phân tán và phạm vi. Các thống kê này mô tả Train, không chọn hay loại quan sát."
))''',
                "step1-train-descriptive-stats",
            ),
            False,
        ),
        (
            "correlations = eda.correlation(X_train)",
            tagged_code(
                '''# Nêu mức liên hệ theo hai định nghĩa từ ma trận kết quả.
pearson_value = float(correlations["pearson"].iloc[0, 1])
spearman_value = float(correlations["spearman"].iloc[0, 1])
same_direction = np.sign(pearson_value) == np.sign(spearman_value)
display(Markdown(
    f"**Diễn giải tương quan Train:** Pearson={pearson_value:.3f} (liên hệ tuyến tính), "
    f"Spearman={spearman_value:.3f} (liên hệ đơn điệu theo thứ hạng); "
    f"hai hệ số {'cùng' if same_direction else 'khác'} dấu. "
    "Đây là mô tả thống kê, không hàm ý nhân quả."
))''',
                "step1-correlation-interpretation",
            ),
            True,
        ),
        (
            "eda_figure_path = figures.plot_eda(X_train)",
            tagged_markdown(
                "### Hình histogram và scatter\n\nHai histogram cho thấy phân phối biên; scatter thể hiện các cặp quan sát trên đơn vị gốc. Hình hỗ trợ đọc cấu trúc, còn Pearson/Spearman và bảng mô tả cung cấp số liệu định lượng.",
                "step1-hist-scatter-intro",
            ),
            False,
        ),
        (
            'display(Image(filename=str(eda_figure_path)))',
            tagged_code(
                '''display(Markdown(
    f"Hình được tạo từ {len(X_train):,} dòng Train, gồm histogram cho từng feature và scatter "
    f"{config.FEATURES[0]}–{config.FEATURES[1]} ở thang đo gốc. "
    "Đuôi và khoảng trống trên histogram cần được đọc cùng thống kê mô tả và skewness; scatter không tự xác định số cụm."
))''',
                "step1-hist-scatter-interpretation",
            ),
            True,
        ),
        (
            "display(skewness_table)",
            tagged_code(
                '''# Diễn giải dấu và độ lớn skewness đã hiệu chỉnh.
skew_notes = []
for row in skewness_table.itertuples(index=False):
    if row.status != "ok":
        skew_notes.append(f"{row.feature}: không xác định ({row.status}).")
    elif abs(float(row.skewness)) < 0.1:
        skew_notes.append(f"{row.feature}: skewness gần 0 ({row.skewness:.3f}), bất đối xứng mẫu nhỏ.")
    elif row.skewness > 0:
        skew_notes.append(f"{row.feature}: skewness dương ({row.skewness:.3f}), đuôi phải dài hơn.")
    else:
        skew_notes.append(f"{row.feature}: skewness âm ({row.skewness:.3f}), đuôi trái dài hơn.")
display(Markdown("**Diễn giải skewness:** " + " ".join(skew_notes)))''',
                "step1-skewness-interpretation",
            ),
            True,
        ),
        (
            "display(peak_counts)",
            tagged_code(
                '''# Tóm tắt peak ở cấu hình tham chiếu và độ nhạy theo bandwidth/prominence.
baseline_peaks = peak_counts[
    np.isclose(peak_counts["bandwidth_factor"], 1.0)
    & np.isclose(peak_counts["prominence_fraction"], 0.05)
]
baseline_summary = {
    row.feature: int(row.n_peaks) for row in baseline_peaks.itertuples(index=False)
}
sensitivity_summary = {}
for feature in config.FEATURES:
    counts = peak_counts.loc[peak_counts["feature"] == feature, "n_peaks"]
    sensitivity_summary[feature] = (int(counts.min()), int(counts.max()))
baseline_text = ", ".join(
    f"{feature}: {baseline_summary.get(feature, 0)} peak" for feature in config.FEATURES
)
sensitivity_text = ", ".join(
    f"{feature}: {low}–{high}" for feature, (low, high) in sensitivity_summary.items()
)
display(Markdown(
    f"**Diễn giải KDE:** tại Scott × 1 và prominence 5%, {baseline_text}. "
    f"Trên các cấu hình độ nhạy, khoảng số peak là {sensitivity_text}. "
    "Peak đơn biến mô tả mật độ và không ước lượng K tối ưu của GMM."
))''',
                "step1-kde-interpretation",
            ),
            True,
        ),
        (
            "display(pd.DataFrame({\"feature\": config.FEATURES, \"train_mean\": scaler_standard.mean_,",
            tagged_code(
                '''# Ghi các thuộc tính fitted mà StandardScaler dùng để chuẩn hóa.
scaler_attributes = pd.DataFrame([
    {"attribute": "with_mean", "actual_value": scaler_standard.with_mean},
    {"attribute": "with_std", "actual_value": scaler_standard.with_std},
    {"attribute": "mean_", "actual_value": scaler_standard.mean_.tolist()},
    {"attribute": "var_", "actual_value": scaler_standard.var_.tolist()},
    {"attribute": "scale_", "actual_value": scaler_standard.scale_.tolist()},
    {"attribute": "n_features_in_", "actual_value": int(scaler_standard.n_features_in_)},
])
display(scaler_attributes)''',
                "step1-scaler-attributes",
            ),
            True,
        ),
        (
            'print("Z_test:", Z_test.shape, "| finite:", bool(np.isfinite(Z_test).all()))',
            tagged_code(
                '''# So sánh thống kê trước/sau cho cả Train và Test; độ lệch chuẩn dùng ddof=0.
transform_summary = []
for split_name, raw_values, scaled_values in (
    ("Train", X_train, Z_train),
    ("Test", X_test, Z_test),
):
    for j, feature in enumerate(config.FEATURES):
        for stage, matrix in (("Raw", raw_values), ("Standardized", scaled_values)):
            column = matrix[:, j]
            transform_summary.append({
                "split": split_name, "feature": feature, "stage": stage,
                "mean": float(column.mean()),
                "population_std_ddof0": float(column.std(ddof=0)),
                "min": float(column.min()), "max": float(column.max()),
            })
transform_summary = pd.DataFrame(transform_summary)
display(transform_summary)
display(Markdown(
    f"Train sau scale: mean {np.mean(Z_train, axis=0).round(4).tolist()}, "
    f"population std {np.std(Z_train, axis=0, ddof=0).round(4).tolist()}. "
    f"Test sau cùng scaler: mean {np.mean(Z_test, axis=0).round(4).tolist()}, "
    f"population std {np.std(Z_test, axis=0, ddof=0).round(4).tolist()}. "
    "Train gần 0/1 theo thống kê dùng để fit; Test không nhất thiết 0/1 vì dùng mean và scale của Train."
))''',
                "step1-transform-summary",
            ),
            True,
        ),
        (
            "display(kmeans_diagnostics)",
            tagged_code(
                '''# Tóm tắt hội tụ để đặt ARI trong bối cảnh các estimator đã fit.
gmm_all_converged = bool(gmm_diagnostics["converged"].all())
kmeans_hit_limit = bool(kmeans_diagnostics["hit_max_iter"].any())
display(Markdown(
    f"GMM hội tụ ở mọi phép biến đổi: **{gmm_all_converged}**. "
    f"K-Means chạm max_iter ở ít nhất một phép: **{kmeans_hit_limit}**. "
    "ARI mô tả nhãn do các estimator này tạo ra; nếu có giới hạn iteration, cần cân nhắc khi diễn giải."
))''',
                "step1-convergence-interpretation",
            ),
            True,
        ),
        (
            'display(contrast["ari_vs_raw"])',
            tagged_code(
                '''# Diễn giải ARI đối chiếu Standard với Raw bằng giá trị thực tế.
standard_ari_values = contrast["ari_vs_raw"].loc["standard"]
display(Markdown(
    f"Standard so với Raw: ARI GMM={float(standard_ari_values['gmm_ari_vs_raw']):.3f}, "
    f"ARI K-Means={float(standard_ari_values['kmeans_ari_vs_raw']):.3f}. "
    "ARI=1 nghĩa là hai phân hoạch trùng nhau; ARI thấp hơn biểu thị phân hoạch thay đổi, "
    "không phải chất lượng kém hơn."
))''',
                "step1-contrast-interpretation",
            ),
            True,
        ),
        (
            'display(pd.DataFrame([{"file": name, "rows": len(table)} for name, table in tables.items()]))',
            tagged_code(
                '''# Ghi metadata tái lập cùng các artifact của lần chạy hiện tại.
import hashlib
import json
import platform

run_metadata = {
    "run_mode": RUN_MODE,
    "dataset_path": str(DATASET_PATH),
    "output_dir": str(OUTPUT_DIR),
    "features": list(config.FEATURES),
    "dataset_sha256": hashlib.sha256(Path(DATASET_PATH).read_bytes()).hexdigest(),
    "split": {
        "test_size": float(config.TEST_SIZE),
        "random_state": int(config.SEED),
        "shuffle": True,
        "stratify": bool(config.STRATIFY),
        "n_total": len(df),
        "n_train": len(idx_train),
        "n_test": len(idx_test),
        "train_indices_sha256": hashlib.sha256(
            np.asarray(idx_train, dtype="<i8").tobytes()
        ).hexdigest(),
        "test_indices_sha256": hashlib.sha256(
            np.asarray(idx_test, dtype="<i8").tobytes()
        ).hexdigest(),
    },
    "scaler": {
        "class": type(scaler).__name__,
        "method": chosen_method,
        "with_mean": bool(scaler.with_mean),
        "with_std": bool(scaler.with_std),
        "mean_": scaler.mean_.tolist(),
        "var_": scaler.var_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "n_features_in_": int(scaler.n_features_in_),
    },
    "library_versions": {"python": platform.python_version(), **versions},
}
run_metadata_path = OUTPUT_DIR / "run_metadata.json"
run_metadata_path.write_text(
    json.dumps(run_metadata, ensure_ascii=False, indent=2, allow_nan=False),
    encoding="utf-8",
)
print("Run metadata:", run_metadata_path)''',
                "step1-run-metadata",
            ),
            True,
        ),
        (
            "## Kết luận Bước 1",
            tagged_code(
                '''# Kết luận bằng các thống kê và kết quả thực nghiệm của lần chạy này.
feature_skew_text = ", ".join(
    f"{row.feature}: {float(row.skewness):.3f}"
    if row.status == "ok" else f"{row.feature}: NA"
    for row in skewness_table.itertuples(index=False)
)
kde_baseline_text = ", ".join(
    f"{feature}: {count}" for feature, count in baseline_summary.items()
)
display(Markdown(
    f"**Kết quả thực tế:** {len(df):,} dòng, {df.shape[1]} cột; "
    f"Train/Test={len(idx_train):,}/{len(idx_test):,}; "
    f"Pearson/Spearman={pearson_value:.3f}/{spearman_value:.3f}; "
    f"skewness hiệu chỉnh ({feature_skew_text}); peak KDE tham chiếu ({kde_baseline_text}); "
    f"ARI Standard so với Raw GMM/K-Means={gmm_ari:.3f}/{kmeans_ari:.3f}.\\n\\n"
    f"StandardScaler đã fit trên {len(X_train):,} mẫu Train; Test được biến đổi bằng cùng scaler. "
    "Các kiểm tra alignment, split, tái lập, finite values và checkpoint đã chạy; "
    "churn cùng biến hậu kiểm không có trong X. Dữ liệu Train chuẩn hóa phù hợp làm đầu vào cho Step 2, "
    "trong khi Test vẫn được giữ riêng."
))''',
                "step1-run-conclusion",
            ),
            False,
        ),
    ]
    for anchor, cell, after in insertions:
        insert_at_code_anchor(nb, anchor, cell, after=after)

    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        if '"train_eda.csv": pd.DataFrame(feature_rows),' in cell.source:
            cell.source = cell.source.replace(
                '"train_eda.csv": pd.DataFrame(feature_rows),',
                '"train_eda.csv": pd.DataFrame(feature_rows),\n    "train_descriptive_stats.csv": train_descriptive_stats.reset_index().rename(columns={"index": "feature"}),',
            )
        if "artifact_paths = [table_dir / name for name in tables]" in cell.source:
            cell.source = cell.source.replace(
                "artifact_paths = [table_dir / name for name in tables] + list(figure_paths)",
                "artifact_paths = [table_dir / name for name in tables] + list(figure_paths) + [run_metadata_path]",
            )


def main():
    for path in NOTEBOOKS:
        nb = nbformat.read(path, as_version=4)
        enrich(nb)
        nbformat.validate(nb, relax_add_props=True)
        nbformat.write(nb, path)
        print(f"Đã bổ sung diễn giải B1: {path}")


if __name__ == "__main__":
    main()
