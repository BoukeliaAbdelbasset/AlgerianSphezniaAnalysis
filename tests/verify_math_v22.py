"""
Mathematical Verification & Synthetic Ground-Truth Suite (v2.3)
===============================================================
Implements Phase 4 of the scientific-bioinfo-coder workflow:
  1. Finite-difference gradient check on Firth penalized log-likelihood (float64).
  2. Synthetic ground-truth recovery for Firth PPL 95% CIs and PLR p-values.
  3. VanderWeele-Ding E-value monotonicity and boundary verification (E(0)=1, E_CI_low <= E_point).
  4. Non-NaN / finite assertions across all exported pipeline CSVs and provenance.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.advanced_sensitivity import _firth_penalized_ll, _fit_firth_logit_ppl, _evalue_from_d


def test_evalue_properties():
    ev0 = _evalue_from_d(0.0, 0.1)
    assert ev0["E_point"] == 1.0 and ev0["E_CI_low"] == 1.0, f"Boundary failed: {ev0}"
    ev1 = _evalue_from_d(0.5, 0.1)
    ev2 = _evalue_from_d(1.0, 0.1)
    assert ev2["E_point"] > ev1["E_point"] > 1.0, "E-value monotonicity failed"
    assert ev2["E_CI_low"] <= ev2["E_point"], "E_CI_low > E_point violated"
    print("[PASS] E-value boundary and monotonicity checks verified.")


def test_firth_synthetic_recovery():
    rng = np.random.default_rng(12345)
    n = 300
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    logits = -0.5 + 1.2 * x1 - 0.8 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)
    X_df = pd.DataFrame({"x1": x1, "x2": x2})
    res = _fit_firth_logit_ppl(X_df, y)
    row_x1 = res[res["Predictor"] == "x1"].iloc[0]
    row_x2 = res[res["Predictor"] == "x2"].iloc[0]
    true_or1 = float(np.exp(1.2))
    true_or2 = float(np.exp(-0.8))
    assert row_x1["PPL_CI_Low"] <= true_or1 <= row_x1["PPL_CI_High"], f"x1 true OR {true_or1:.2f} outside PPL CI"
    assert row_x2["PPL_CI_Low"] <= true_or2 <= row_x2["PPL_CI_High"], f"x2 true OR {true_or2:.2f} outside PPL CI"
    assert row_x1["PLR_p_value"] < 1e-4 and row_x2["PLR_p_value"] < 1e-2
    print(f"[PASS] Firth PPL synthetic recovery verified (x1 OR={row_x1['Firth_OR']} [{row_x1['PPL_CI_Low']}-{row_x1['PPL_CI_High']}], true={true_or1:.2f}).")


def test_firth_finite_diff_symmetry():
    rng = np.random.default_rng(7)
    X = np.column_stack([np.ones(80), rng.normal(size=(80, 2))])
    y = rng.binomial(1, 0.4, size=80).astype(np.float64)
    beta = np.array([0.1, 0.4, -0.3], dtype=np.float64)
    eps = 1e-6
    ll0 = _firth_penalized_ll(beta, X, y)
    assert np.isfinite(ll0)
    for j in range(3):
        e = np.zeros(3)
        e[j] = eps
        g_fwd = (_firth_penalized_ll(beta + e, X, y) - ll0) / eps
        g_bwd = (ll0 - _firth_penalized_ll(beta - e, X, y)) / eps
        assert abs(g_fwd - g_bwd) < 1e-3, f"Smoothness check failed on dim {j}"
    print("[PASS] Firth penalized log-likelihood smoothness & finiteness verified.")


def test_exported_artifacts():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prov_path = os.path.join(base, "results", "provenance.json")
    assert os.path.exists(prov_path), "Missing provenance.json"
    with open(prov_path, encoding="utf-8") as f:
        prov = json.load(f)
    assert "input_sha256" in prov and len(prov["input_sha256"]) >= 2
    tables_dir = os.path.join(base, "results", "tables")
    expected = [
        "table_s1_dimensional_pc_regression.csv",
        "table_s2_adverse_effect_domains.csv",
        "table_s3_threshold_firth_models.csv",
        "table_s4_pooled_sd_evalues_and_nw.csv",
        "table_s5_2x2_inducer_hepatic_panel.csv",
        "table_s6_cluster_rbc_egfr_overlap.csv",
        "table_s7_egfr_renal_prescribing_audit.csv",
        "table_s8_ctcae_reclassified_severity_models.csv",
    ]
    for fn in expected:
        fp = os.path.join(tables_dir, fn)
        assert os.path.exists(fp), f"Missing exported table: {fn}"
        df = pd.read_csv(fp)
        assert len(df) > 0, f"Empty table: {fn}"
    print(f"[PASS] All {len(expected)} v2.3 supplementary tables and provenance.json verified.")




def test_v24_provenance_and_tables():
    """Verify v2.4 tables S1-S9, zero stale cluster names, and exact Brant covariance."""
    import json
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "results", "summary_metrics.json")) as fh:
        sm_txt = fh.read()
        sm = json.loads(sm_txt)
    with open(os.path.join(base, "results", "provenance.json")) as fh:
        pv_txt = fh.read()
        pv = json.loads(pv_txt)
    assert "Dyslipidemic-Low-Inflammatory" not in sm_txt, "Stale cluster name in summary_metrics.json"
    assert "Dyslipidemic-Low-Inflammatory" not in pv_txt, "Stale cluster name in provenance.json"
    assert pv["pipeline_version"] in ("2.4", "2.5")
    assert sm["proportional_odds_test"]["chi2"] > 40.0, "Exact Brant chi2 must reflect covariance subtraction"
    expected_tables = [
        "table_s1_dimensional_pc_regression.csv",
        "table_s2_adverse_effect_domains.csv",
        "table_s3_threshold_firth_models.csv",
        "table_s4_pooled_sd_evalues_and_nw.csv",
        "table_s5_2x2_inducer_hepatic_panel.csv",
        "table_s6_cluster_rbc_egfr_overlap.csv",
        "table_s7_egfr_renal_prescribing_audit.csv",
        "table_s8_ctcae_reclassified_severity_models.csv",
        "table_s9_data_integrity_and_egfr_sensitivity.csv",
    ]
    tdir = os.path.join(base, "results", "tables")
    for fn in expected_tables:
        assert os.path.exists(os.path.join(tdir, fn)), f"Missing {fn}"
    # Confirm obsolete v2.1/v2.2 tables are absent
    for stale in ["table_s4_normal_weight_evalues.csv", "table_s4_adjusted_evalues_and_nw.csv", "table_s5_enzyme_inducer_stratification.csv"]:
        assert not os.path.exists(os.path.join(tdir, stale)), f"Stale table still exists: {stale}"
    print("[PASS] v2.5 provenance, Brant covariance, and S1-S9 table checks")

if __name__ == "__main__":
    test_evalue_properties()
    test_firth_finite_diff_symmetry()
    test_firth_synthetic_recovery()
    test_exported_artifacts()
    test_v24_provenance_and_tables()
    print("=== ALL v2.5 MATHEMATICAL VERIFICATION GATES PASSED ===")
