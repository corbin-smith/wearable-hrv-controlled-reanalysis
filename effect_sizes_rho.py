"""
Spearman correlations with group for the comparisons reported in the main text (revision 1).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import comparison as CMP

N_BOOT = 2000
SEED = 0
OUT_DIR = os.path.join("outputs", "comparison", "healthy_hrvacc_vs_psych")
GCS_CSV = os.path.join(OUT_DIR, "group_comparison_stats.csv")
HRB_CSV = os.path.join(OUT_DIR, "HR_Adjusted_Bootstrap.csv")
BT_SUBJ_CSV = os.path.join(OUT_DIR, "Requantization_BeatTime_PerSubject.csv")
BT_CSV = os.path.join(OUT_DIR, "Requantization_BeatTime.csv")
PRIMARY_OUT = os.path.join(OUT_DIR, "Primary_Rho.csv")
BT_OUT = os.path.join(OUT_DIR, "Requantization_BeatTime_Rho.csv")


def load():
    df_h, df_p = CMP.load_cohorts(CMP.HRVACC_HEALTHY_CSV, CMP.PSYCH_CSV)
    if len(df_h) != 30 or len(df_p) != 30:
        sys.exit(f"expected 30 controls and 30 patients, found {len(df_h)} and {len(df_p)}")
    return df_h, df_p


def rho(y, g):
    ok = np.isfinite(y)
    if ok.sum() < 6 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(y[ok], g[ok])[0])


def rank_biserial(controls, patients):
    c, p = np.asarray(controls, float), np.asarray(patients, float)
    c, p = c[np.isfinite(c)], p[np.isfinite(p)]
    gt = (c[:, None] > p[None, :]).sum()
    eq = (c[:, None] == p[None, :]).sum()
    u = gt + 0.5 * eq
    return 1.0 - 2.0 * u / (len(c) * len(p))


def resample_indices(nh, npat):
    rng = np.random.default_rng(SEED)
    return [np.concatenate([rng.integers(0, nh, nh), nh + rng.integers(0, npat, npat)]) for _ in range(N_BOOT)]


def interval(values):
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v) < 0.99 * N_BOOT:
        sys.exit(f"too many undefined resamples ({len(v)} of {N_BOOT})")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), int(len(v))


def primary(df_h, df_p, write):
    gcs = pd.read_csv(GCS_CSV, index_col=0)
    gcs = gcs[gcs["FDR_Family"] == "primary"]
    label_to_metric = {CMP.METRIC_LABELS.get(m, m): m for m in CMP.PRIMARY_METRICS}
    missing = [lab for lab in gcs.index if lab not in label_to_metric]
    if missing or len(gcs) != 21:
        sys.exit(f"primary family is not the 21 measures of {GCS_CSV}: {missing}")
    nh, npat = len(df_h), len(df_p)
    g = np.concatenate([np.zeros(nh), np.ones(npat)])
    idx = resample_indices(nh, npat) if write else None
    hrb = pd.read_csv(HRB_CSV).set_index("Metric")
    rows, worst_rb, worst_shared = [], 0.0, 0.0
    for lab in gcs.index:
        m = label_to_metric[lab]
        y = CMP._stack(df_h, df_p, m)
        r = rho(y, g)
        rb = rank_biserial(y[:nh], y[nh:])
        worst_rb = max(worst_rb, abs(rb - float(gcs.loc[lab, "r_effect"])))
        row = {"Metric": m, "Label": lab, "rho": r, "r_rank_biserial": rb,
               "p_adj_mann_whitney": float(gcs.loc[lab, "p_adj"]),
               "Significant": str(gcs.loc[lab, "Significant"]) == "True"}
        if m in hrb.index:
            worst_shared = max(worst_shared, abs(r - float(hrb.loc[m, "r_partial_unadjusted"])))
        if write:
            lo, hi, kept = interval([rho(y[ix], g[ix]) for ix in idx])
            row.update({"rho_CI_low": lo, "rho_CI_high": hi, "N_boot_kept": kept, "N_Boot": N_BOOT, "Seed": SEED})
            if m in hrb.index:
                worst_shared = max(worst_shared, abs(lo - float(hrb.loc[m, "unadj_CI_low"])),
                                   abs(hi - float(hrb.loc[m, "unadj_CI_high"])))
        rows.append(row)
    if worst_rb > 1e-6:
        sys.exit(f"rank-biserial r does not reproduce {GCS_CSV} (largest difference {worst_rb:.3g})")
    if worst_shared > 1e-7:
        sys.exit(f"rho or its interval differs from {HRB_CSV} (largest difference {worst_shared:.3g})")
    n_shared = sum(1 for r_ in rows if r_["Metric"] in hrb.index)
    print(f"  primary family: rank-biserial r reproduces {GCS_CSV} for all 21 measures (largest difference {worst_rb:.1e})")
    print(f"  primary family: rho{' and its interval' if write else ''} identical to {HRB_CSV} for the {n_shared} shared "
          f"measures (largest difference {worst_shared:.1e})")
    out = pd.DataFrame(rows)
    factor = np.sqrt(3.0 * nh * npat / ((nh + npat) ** 2 - 1.0))
    out["rho_over_r_expected_no_ties"] = factor
    dev = float((out["rho"] - factor * out["r_rank_biserial"]).abs().max())
    print(f"  rho = {factor:.4f} x rank-biserial r without ties; largest deviation in the data {dev:.4f}")
    if write:
        out.to_csv(PRIMARY_OUT, index=False, float_format="%.8g")
        print(f"  wrote {PRIMARY_OUT} ({len(out)} measures)")
    return out


def beat_time(write):
    ps = pd.read_csv(BT_SUBJ_CSV)
    ref = pd.read_csv(BT_CSV).set_index("Metric")
    grp = ps["Group"].astype(str).str.lower()
    is_pat = grp.str.contains("psych") | grp.str.contains("patient") | grp.str.contains("treat") | (grp == "1")
    is_ctl = ~is_pat
    if int(is_pat.sum()) != 30 or int(is_ctl.sum()) != 30:
        sys.exit(f"{BT_SUBJ_CSV}: expected 30 controls and 30 patients, found {int(is_ctl.sum())} and {int(is_pat.sum())}")
    ps = pd.concat([ps[is_ctl], ps[is_pat]], ignore_index=True)
    nh = npat = 30
    g = np.concatenate([np.zeros(nh), np.ones(npat)])
    idx = resample_indices(nh, npat) if write else None
    rows, worst = [], 0.0
    for m in ref.index:
        cols = {k: f"{m}_{k}" for k in ("Recorded", "BeatTime", "IntervalRounding")}
        if any(c not in ps.columns for c in cols.values()):
            sys.exit(f"{BT_SUBJ_CSV}: missing columns for {m}")
        y = {k: ps[c].values.astype(float) for k, c in cols.items()}
        for k, ref_col in (("Recorded", "r_recorded"), ("BeatTime", "r_beat_time"), ("IntervalRounding", "r_interval_rounding")):
            worst = max(worst, abs(rank_biserial(y[k][:nh], y[k][nh:]) - float(ref.loc[m, ref_col])))
        r0, r1, r2 = rho(y["Recorded"], g), rho(y["BeatTime"], g), rho(y["IntervalRounding"], g)
        row = {"Metric": m, "Class": ref.loc[m, "Class"], "rho_recorded": r0, "rho_beat_time": r1,
               "delta_beat_time": r1 - r0, "rho_interval_rounding": r2, "delta_interval_rounding": r2 - r0}
        if write:
            b0 = np.array([rho(y["Recorded"][ix], g[ix]) for ix in idx])
            b1 = np.array([rho(y["BeatTime"][ix], g[ix]) for ix in idx])
            lo1, hi1, _ = interval(b1)
            dlo, dhi, kept = interval(b1 - b0)
            row.update({"rho_beat_time_CI_low": lo1, "rho_beat_time_CI_high": hi1,
                        "delta_beat_time_CI_low": dlo, "delta_beat_time_CI_high": dhi,
                        "delta_beat_time_CI_excludes_0": bool(dlo > 0 or dhi < 0),
                        "N_boot_kept": kept, "N_Boot": N_BOOT, "Seed": SEED})
        rows.append(row)
    if worst > 1e-6:
        sys.exit(f"rank-biserial r does not reproduce {BT_CSV} (largest difference {worst:.3g})")
    print(f"  128 Hz grid: rank-biserial r reproduces {BT_CSV} for all {len(rows)} measures and three conditions "
          f"(largest difference {worst:.1e})")
    out = pd.DataFrame(rows)
    if write:
        out.to_csv(BT_OUT, index=False, float_format="%.8g")
        print(f"  wrote {BT_OUT} ({len(out)} measures)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    grp_ = ap.add_mutually_exclusive_group(required=True)
    grp_.add_argument("--check", action="store_true", help="reproduction checks only")
    grp_.add_argument("--run", action="store_true", help="compute and write")
    a = ap.parse_args()
    df_h_, df_p_ = load()
    primary(df_h_, df_p_, write=a.run)
    beat_time(write=a.run)
