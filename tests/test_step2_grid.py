"""Kiểm chứng Step 2/2A trên dữ liệu tổng hợp, không dùng Test của dataset."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import config
from src.step2_model_selection.grid import count_params, grid_bic


def _observations():
    """Tạo hai nhóm có covariance khác nhau để kiểm tra các kiểu GMM."""
    rng = np.random.default_rng(17)
    return np.vstack([
        rng.multivariate_normal([-1.5, -1.0], [[0.5, 0.2], [0.2, 0.7]], size=80),
        rng.multivariate_normal([1.5, 1.0], [[0.8, -0.2], [-0.2, 0.6]], size=80),
    ])


@pytest.mark.parametrize("k", range(1, 11))
@pytest.mark.parametrize("cov_type", ("full", "tied", "diag", "spherical"))
def test_count_params_matches_two_dimensional_formula(k, cov_type):
    """Kiểm tra cả 40 tổ hợp của lưới bằng công thức riêng khi D=2."""
    expected = {"full": 6 * k - 1, "tied": 3 * k + 2,
                "diag": 5 * k - 1, "spherical": 4 * k - 1}
    assert count_params(k, 2, cov_type) == expected[cov_type]


def test_count_params_one_dimension_and_invalid_inputs():
    """D=1 cho thấy full và diag có cùng số tham số; chặn kiểu và miền sai."""
    assert count_params(4, 1, "full") == count_params(4, 1, "diag") == 11
    assert count_params(1, 2, "full") == 5
    assert count_params(4, 2, "full") == 23
    assert count_params(10, 2, "full") == 59
    for k, d, cov in [(0, 2, "full"), (True, 2, "full"), (1, 0, "diag"),
                      (1.5, 2, "full"), (1, 2, "unknown")]:
        with pytest.raises(ValueError):
            count_params(k, d, cov)


def test_grid_scores_and_model_cache(monkeypatch):
    """Lưới nhỏ kiểm chứng LL, BIC/AIC, ICL và rank từ cùng estimator."""
    monkeypatch.setattr(config, "K_RANGE", range(1, 4))
    Z = _observations()
    with threadpool_limits(limits=1):
        result = grid_bic(Z, n_init=1)
    table, models = result["table"], result["models"]
    assert len(table) == len(models) == 12
    assert table["valid"].all()
    assert not table.duplicated(["K", "covariance_type"]).any()
    for row in table.itertuples():
        model = models[(row.covariance_type, row.K)]
        # STEP 1: LL tổng dùng N mẫu, penalty BIC dùng log(N).
        ll = model.score(Z) * len(Z)
        assert row.log_likelihood == pytest.approx(ll)
        assert row.bic_manual == pytest.approx(-2 * ll + row.p_total * np.log(len(Z)))
        assert row.aic_manual == pytest.approx(-2 * ll + 2 * row.p_total)
        assert row.bic_manual == pytest.approx(model.bic(Z), abs=1e-7)
        assert row.aic_manual == pytest.approx(model.aic(Z), abs=1e-7)
        max_gamma = model.predict_proba(Z).max(axis=1)
        assert row.icl_map == pytest.approx(row.bic_manual - 2 * np.log(max_gamma).sum())
        assert row.uncertainty == pytest.approx(np.mean(1 - max_gamma))
    assert table["bic_rank"].min() == table["aic_rank"].min() == table["icl_rank"].min() == 1


def test_grid_records_failed_and_nonconverged_candidates(monkeypatch):
    """Candidate K>N và model chưa hội tụ có lý do, không được xếp hạng."""
    monkeypatch.setattr(config, "K_RANGE", (1, 2, 200))
    monkeypatch.setattr(config, "COV_TYPES", ("full",))
    monkeypatch.setattr(config, "MAX_ITER", 1)
    with threadpool_limits(limits=1):
        result = grid_bic(_observations(), n_init=1)
    table = result["table"].set_index("K")
    assert table.loc[200, "reason"]
    assert not table.loc[200, "valid"]
    assert not table.loc[2, "valid"]
    assert table.loc[2, "warnings"]
    assert table.loc[[2, 200], "bic_rank"].isna().all()
    assert ("full", 2) not in result["models"]


def test_grid_rejects_invalid_inputs():
    """Dữ liệu sai shape, không hữu hạn và n_init sai bị chặn trước fit."""
    for data, n_init in [(np.ones(4), 1), (np.array([[0.0], [np.inf]]), 1),
                         (_observations(), 0)]:
        with pytest.raises(ValueError):
            grid_bic(data, n_init)
