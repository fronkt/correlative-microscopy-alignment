"""Build the single-source-of-truth unified numbers ledger for the IMMI manuscript.

Consolidates exact verified numbers from:
  - CJSJ baseline triage & 15-candidate study (results/triage/summary.json & candidates.csv)
  - Arm 1 pre-registered overlay cropping (results/arm1/arm1_summary.json & arm1.csv)
  - Arm 2 pre-registered external replication & NIST gate (results/arm2/arm2_summary.json)
  - Arm 3 pre-registered 6-matcher causal / 6-detector / LOGO / 58-pair external study
    (results/arm3/arm3_summary.json & arm3_*.csv)
  - Exploratory scale-normalized 1%-diag AmalgaMatch LOGO-UCB & post-crop STEM drift audit

Writes results/immi_numbers.json so every number in prose, tables, figures, and verify_immi.py
traces back to one machine-verified file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cma.detectors import logo_selective_eval
from cma.triage import auroc, aurc

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ["ma_roma", "matchanything", "romav2", "minima_roma", "minima_loftr", "minima_sp_lg"]


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def compute_exploratory_diagnostics(res_arm3: Path, cjsj_csv: Path) -> dict:
    """Compute clearly labeled exploratory diagnostics from raw Arm-3 & CJSJ CSVs."""
    cjsj = pd.read_csv(cjsj_csv)
    gt_h = cjsj[(cjsj["backbone"] == "gt") & (cjsj["mode"] == "homography")].set_index("pair_id")

    am_1pct = {}
    post_crop_high_s1 = {}
    equiv_medians = {}
    fig1_examples = {}

    for bb in BACKBONES:
        df = pd.read_csv(res_arm3 / f"arm3_{bb}.csv")
        am = df[df["dataset"] == "amalgamatch"].copy()
        kept = am[am["treatment"] == "kept"].set_index("pair_id")
        crop = am[am["treatment"] == "overlay_crop"].set_index("pair_id")
        inpaint = am[am["treatment"] == "overlay_inpaint"].set_index("pair_id")

        mit_crop = kept.copy()
        for pid in crop.index:
            if pid in mit_crop.index:
                mit_crop.loc[pid] = crop.loc[pid]

        # 1. Scale-normalized 1%-diag AmalgaMatch diagnostic (raw vs crop)
        am_1pct[bb] = {}
        for regime, sub in [("raw", kept), ("crop", mit_crop)]:
            pct = pd.to_numeric(sub["mu_ed_pct_diag"], errors="coerce").to_numpy()
            ed = pd.to_numeric(sub["mu_ed"], errors="coerce").to_numpy()
            y_1pct = pct <= 1.0
            y_20 = ed <= 20.0
            s1 = pd.to_numeric(sub["s1"], errors="coerce").fillna(-np.inf).to_numpy()
            s1sp = pd.to_numeric(sub["s1_spatial"], errors="coerce").fillna(-np.inf).to_numpy()
            s1bg = pd.to_numeric(sub["s1_border_guard"], errors="coerce").fillna(-np.inf).to_numpy()
            groups = sub["group"].to_numpy()

            logo_s1sp = logo_selective_eval(s1sp, y_1pct, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb")
            logo_s1 = logo_selective_eval(s1, y_1pct, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb")
            acc17 = s1 >= 0.1711
            am_1pct[bb][regime] = dict(
                n=int(len(sub)),
                sr_20px=int(y_20.sum()),
                sr_1pct=int(y_1pct.sum()),
                auroc_1pct_s1=float(auroc(s1, y_1pct)),
                auroc_1pct_s1_spatial=float(auroc(s1sp, y_1pct)),
                auroc_1pct_s1_border_guard=float(auroc(s1bg, y_1pct)),
                aurc_1pct_s1=float(aurc(s1, y_1pct)),
                aurc_1pct_s1_spatial=float(aurc(s1sp, y_1pct)),
                fa_s1_01711_20px=int((acc17 & (~y_20)).sum()),
                fa_s1_01711_1pct=int((acc17 & (~y_1pct)).sum()),
                logo_ucb_s1sp_a10=dict(
                    n_accepted=logo_s1sp["alpha_0.10"]["pooled_n_accepted"],
                    coverage=logo_s1sp["alpha_0.10"]["pooled_coverage"],
                    emp_risk=logo_s1sp["alpha_0.10"]["pooled_emp_risk"],
                    accepted_sr=logo_s1sp["alpha_0.10"]["pooled_accepted_sr"],
                ),
                logo_ucb_s1sp_a20=dict(
                    n_accepted=logo_s1sp["alpha_0.20"]["pooled_n_accepted"],
                    coverage=logo_s1sp["alpha_0.20"]["pooled_coverage"],
                    emp_risk=logo_s1sp["alpha_0.20"]["pooled_emp_risk"],
                    accepted_sr=logo_s1sp["alpha_0.20"]["pooled_accepted_sr"],
                ),
                logo_ucb_s1_a10=dict(
                    n_accepted=logo_s1["alpha_0.10"]["pooled_n_accepted"],
                    coverage=logo_s1["alpha_0.10"]["pooled_coverage"],
                    emp_risk=logo_s1["alpha_0.10"]["pooled_emp_risk"],
                    accepted_sr=logo_s1["alpha_0.10"]["pooled_accepted_sr"],
                ),
            )

        # 2. Post-crop S1>=0.1711 & mu_ed>20 breakdown (how many are <=1% diag?)
        mc = mit_crop.copy()
        mc["mu_ed_f"] = pd.to_numeric(mc["mu_ed"], errors="coerce")
        mc["pct_f"] = pd.to_numeric(mc["mu_ed_pct_diag"], errors="coerce")
        mc["s1_f"] = pd.to_numeric(mc["s1"], errors="coerce")
        mc["gt_h_ed"] = pd.to_numeric(gt_h.reindex(mc.index)["mu_ed"], errors="coerce")
        hf = mc[(mc["mu_ed_f"] > 20.0) & (mc["s1_f"] >= 0.1711)]
        post_crop_high_s1[bb] = dict(
            n_fa_20px=int(len(hf)),
            n_within_1pct_diag=int((hf["pct_f"] <= 1.0).sum()),
            n_dislocation_group=int((hf["group"] == "DislocationCharacterization").sum()),
            median_mu_ed_px=float(hf["mu_ed_f"].median()) if len(hf) else None,
            median_pct_diag=float(hf["pct_f"].median()) if len(hf) else None,
        )

        # 3. Equiv90 & Cycle medians on raw AmalgaMatch successes vs failures
        k = kept.copy()
        k["ed"] = pd.to_numeric(k["mu_ed"], errors="coerce")
        k["eqd"] = pd.to_numeric(k["equiv_err_diag"], errors="coerce")
        k["cyd"] = pd.to_numeric(k["cycle_err_diag"], errors="coerce")
        succ = k[k["ed"] <= 20.0]
        fail = k[k["ed"] > 20.0]
        equiv_medians[bb] = dict(
            n_succ=int(len(succ)),
            n_fail=int(len(fail)),
            succ_med_equiv_diag=float(succ["eqd"].median()) if len(succ) else None,
            fail_med_equiv_diag=float(fail["eqd"].median()) if len(fail) else None,
            succ_med_cycle_diag=float(succ["cyd"].median()) if len(succ) else None,
            fail_med_cycle_diag=float(fail["cyd"].median()) if len(fail) else None,
        )

        # 4. Figure 1 exact numbers (Row 1: ma_roma on real STEM 3A; Row 2: minima_sp_lg on CoNi Cracks 3B)
        if bb == "ma_roma":
            p3a = "eval_MoTaTiZrHf-HEA-DDRX-1100C_TEM_DislocationCharacterization_0#4"
            p3b_mr = "eval_AF9628-Martensitic_SEM-SE-Stitch_EBSD_SameSlice_1#0"
            fig1_examples["stem_3a"] = {
                t: _extract_row_summary(am[(am["pair_id"] == p3a) & (am["treatment"] == t)].iloc[0])
                for t in ["kept", "overlay_crop", "overlay_inpaint"]
            }
            fig1_examples["synth_3b_ma_roma"] = {
                t: _extract_row_summary(am[(am["pair_id"] == p3b_mr) & (am["treatment"] == t)].iloc[0])
                for t in ["kept", "synth_bar", "synth_bar_crop"]
            }
            fig1_examples["stem_3a_pair_id"] = p3a
            fig1_examples["synth_3b_ma_roma_pair_id"] = p3b_mr
        if bb == "minima_sp_lg":
            p3b_sp = "eval_CoNi_SEM-SE_SEM-BSE_Cracks-SameSliceSerialSectioning_0#0"
            fig1_examples["synth_3b_minima_sp_lg"] = {
                t: _extract_row_summary(am[(am["pair_id"] == p3b_sp) & (am["treatment"] == t)].iloc[0])
                for t in ["kept", "synth_bar", "synth_bar_crop"]
            }
            fig1_examples["synth_3b_minima_sp_lg_pair_id"] = p3b_sp

    # 5. Arm-3 vs CJSJ ma_roma cross-hardware/cross-seed reproduction check
    a3_mr = pd.read_csv(res_arm3 / "arm3_ma_roma.csv")
    a3_k = a3_mr[(a3_mr["dataset"] == "amalgamatch") & (a3_mr["treatment"] == "kept")].set_index("pair_id")
    c_mr = cjsj[
        (cjsj["backbone"] == "ma_roma")
        & (cjsj["mode"] == "direct")
        & (cjsj["transform"] == "none")
        & (cjsj["seed"] == 0)
    ].set_index("pair_id")
    common = a3_k.index.intersection(c_mr.index)
    sr_a3 = pd.to_numeric(a3_k.loc[common, "mu_ed"], errors="coerce") <= 20.0
    sr_c = pd.to_numeric(c_mr.loc[common, "mu_ed"], errors="coerce") <= 20.0
    repro_a3_vs_cjsj = dict(
        n_pairs=int(len(common)),
        arm3_sr20=int(sr_a3.sum()),
        cjsj_sr20=int(sr_c.sum()),
        sr20_agreement=int((sr_a3 == sr_c).sum()),
        sr20_agreement_frac=float((sr_a3 == sr_c).mean()),
    )

    # 6. Per-source breakdown of the 58-pair external validation pool
    ext_breakdown = {}
    for bb in BACKBONES:
        df = pd.read_csv(res_arm3 / f"arm3_{bb}.csv")
        ext = df[(df["dataset"] == "external") & (df["treatment"] == "kept")].copy()
        ext["ed"] = pd.to_numeric(ext["mu_ed"], errors="coerce")
        ext["pct"] = pd.to_numeric(ext["mu_ed_pct_diag"], errors="coerce")
        ext["s1_f"] = pd.to_numeric(ext["s1"], errors="coerce")
        by_src = {}
        for gname, gdf in ext.groupby("group"):
            by_src[str(gname)] = dict(
                n=int(len(gdf)),
                sr_20px=int((gdf["ed"] <= 20.0).sum()),
                sr_1pct=int((gdf["pct"] <= 1.0).sum()),
            )
        ext_breakdown[bb] = by_src

    return dict(
        amalgamatch_1pct_diag=am_1pct,
        post_crop_high_s1_20px=post_crop_high_s1,
        equiv_and_cycle_medians_raw=equiv_medians,
        fig1_examples=fig1_examples,
        repro_arm3_vs_cjsj_ma_roma=repro_a3_vs_cjsj,
        external_58_by_group=ext_breakdown,
    )


def _extract_row_summary(row: pd.Series) -> dict:
    cols = [
        "mu_ed", "med_ed", "mu_ed_pct_diag", "s1", "s1_spatial", "s1_border_guard",
        "hull_area_tgt_frac", "border_inlier_frac", "frame_lock_err_px",
        "cycle_err_px", "cycle_err_diag", "equiv_err_px", "equiv_err_diag",
        "mean_inlier_residual", "n_matches", "n_inliers", "rows_src", "rows_tgt",
        "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    ]
    out = {}
    for c in cols:
        if c in row:
            try:
                out[c] = float(row[c])
            except (TypeError, ValueError):
                out[c] = str(row[c])
    return out


def main() -> None:
    triage = json.loads((ROOT / "results/triage/summary.json").read_text(encoding="utf-8"))
    arm1 = json.loads((ROOT / "results/arm1/arm1_summary.json").read_text(encoding="utf-8"))
    arm2 = json.loads((ROOT / "results/arm2/arm2_summary.json").read_text(encoding="utf-8"))
    arm3 = json.loads((ROOT / "results/arm3/arm3_summary.json").read_text(encoding="utf-8"))

    # Verify Arm 3 ran with full B=10,000 bootstrap replicates
    # (check presence of audit for all 6 backbones and 475 rows each)
    for bb in BACKBONES:
        assert arm3["audit"][bb]["unique_rows"] == 475, f"{bb} incomplete"
        assert arm3["audit"][bb]["n_infra"] == 0, f"{bb} has infra errors"

    exploratory = compute_exploratory_diagnostics(
        ROOT / "results/arm3",
        ROOT / "results/triage/candidates.csv",
    )

    ledger = dict(
        meta=dict(
            prereg_commits=dict(
                arm1="91c8b67",
                arm1_addendumA="ae57397",
                arm2="a59cb01",
                arm2_addendumA="f328135",
                arm2_addendumB="dc71e54",
                arm3="d78134e",
                arm3_infra_cudnn_fix="1265e10",
            ),
            total_arm3_rows=sum(arm3["audit"][bb]["unique_rows"] for bb in BACKBONES),
            total_arm3_forward_passes=sum(arm3["audit"][bb]["unique_rows"] for bb in BACKBONES) * 3,
            total_arm3_infra_errors=sum(arm3["audit"][bb]["n_infra"] for bb in BACKBONES),
        ),
        cjsj_triage=triage,
        arm1=arm1,
        arm2=arm2,
        arm3=arm3,
        exploratory=exploratory,
    )

    out_path = ROOT / "results/immi_numbers.json"
    out_path.write_text(json.dumps(_clean_json(ledger), indent=2), encoding="utf-8")
    print(f"Wrote unified ledger: {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
