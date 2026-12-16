"""
HRV and symptom severity (PANSS) in the patient group, with mean heart rate held constant.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

import comparison as CMP

N_BOOT = 2000
SEED = 0
OUT_DIR = os.path.join("outputs", "comparison", "healthy_hrvacc_vs_psych")
OUT_MAIN = os.path.join(OUT_DIR, "PANSS_HeartRate.csv")
OUT_FAMILY = os.path.join(OUT_DIR, "PANSS_HeartRate_Family.csv")
GAPS_CSV = os.path.join(OUT_DIR, "Recording_Times_Gaps.csv")
PUBLISHED = {"total": (71.5, 20.2), "positive": (16.4, None), "negative": (19.8, None), "general": (35.3, None)}
HR = CMP.HR_ADJUSTMENT_COVARIATE
PRIMARY_MEASURE = "HRV_RMSSD"


def read_panss(path):
    raw = pd.read_csv(path, sep=None, engine="python")
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = {}
    for c in raw.columns[1:]:
        k = c.lower()
        for key, pat in (("positive", r"pos|_p$"), ("negative", r"neg|_n$"), ("general", r"gen|_g$"), ("total", r"tot")):
            if re.search(pat, k):
                if key in cols:
                    sys.exit(f"{path}: two columns look like the {key} score ({cols[key]}, {c})")
                cols[key] = c
    missing = [k for k in ("positive", "negative", "general") if k not in cols]
    if missing:
        sys.exit(f"{path}: cannot identify the column(s) for {missing}; columns are {list(raw.columns)}")
    ids = raw.iloc[:, 0].astype(str).str.extract(r"(\d+)")[0]
    if ids.isna().any() or ids.duplicated().any():
        sys.exit(f"{path}: the first column is not a unique patient identifier")
    out = pd.DataFrame({k: pd.to_numeric(raw[c], errors="coerce").values for k, c in cols.items()},
                       index=["treatment_" + i for i in ids])
    summed = out["positive"] + out["negative"] + out["general"]
    if "total" in out:
        if float((out["total"] - summed).abs().max()) > 1e-9:
            sys.exit(f"{path}: the total column is not the sum of the three subscales")
    else:
        out["total"] = summed
    return out, cols


def load(path):
    _, df_p = CMP.load_cohorts(CMP.HRVACC_HEALTHY_CSV, CMP.PSYCH_CSV)
    if len(df_p) != 30:
        sys.exit(f"expected 30 patients, found {len(df_p)}")
    panss, cols = read_panss(path)
    unmatched = sorted(set(df_p.index) ^ set(panss.index))
    if unmatched:
        sys.exit(f"patient identifiers do not match between the results and {path}: {unmatched[:10]}")
    panss = panss.loc[df_p.index]
    n_missing = int(panss[["positive", "negative", "general"]].isna().any(axis=1).sum())
    print(f"  {path}: {len(panss)} patients matched by identifier; columns {cols}; {n_missing} with a missing score")
    worst = 0.0
    for k, (mean, sd) in PUBLISHED.items():
        m = float(panss[k].mean())
        print(f"    {k:<9} mean {m:.2f} (published {mean})" + (f", SD {panss[k].std(ddof=1):.2f} (published {sd})" if sd else ""))
        worst = max(worst, abs(m - mean))
        if sd is not None:
            worst = max(worst, abs(float(panss[k].std(ddof=1)) - sd))
    if worst > 0.06:
        sys.exit("  the group means or SD differ from the published values by more than rounding: stop and check the file")
    print("  group means and SD agree with the published values to rounding")
    return df_p, panss


def pair(y, s, covs):
    ok = np.isfinite(y) & np.isfinite(s)
    for c in covs:
        ok &= np.isfinite(c)
    if ok.sum() < 6:
        return np.nan, np.nan, np.nan, np.nan, int(ok.sum())
    r_u, p_u = spearmanr(y[ok], s[ok])
    r_a, p_a = CMP.partial_spearman(y[ok], s[ok], [c[ok] for c in covs])
    return float(r_u), float(p_u), float(r_a), float(p_a), int(ok.sum())


def boot(y, s, covs, idx):
    ru, ra, d = [], [], []
    for ix in idx:
        r_u, _, r_a, _, _ = pair(y[ix], s[ix], [c[ix] for c in covs])
        if np.isfinite(r_u) and np.isfinite(r_a):
            ru.append(r_u); ra.append(r_a); d.append(r_a - r_u)
    if len(d) < 0.99 * N_BOOT:
        sys.exit(f"too many undefined resamples ({len(d)} of {N_BOOT})")
    q = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))
    return q(ru), q(ra), q(d), len(d)


def min_detectable_r(n, power=0.80, alpha=0.05):
    return float(np.tanh((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / np.sqrt(n - 3)))


def run(df_p, panss, write):
    n = len(df_p)
    hr = df_p[HR].values.astype(float)
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    rows = []

    def add(label, role, measure, scale, covs, cov_label, keep=None):
        y = df_p[measure].values.astype(float)
        s = panss[scale].values.astype(float)
        cv = list(covs)
        if keep is not None:
            y, s, cv = y[keep], s[keep], [c[keep] for c in cv]
        r_u, p_u, r_a, p_a, n_ = pair(y, s, cv)
        row = {"Analysis": label, "Role": role, "Measure": measure, "PANSS_scale": scale, "Covariates": cov_label, "N": n_,
               "rho": r_u, "p": p_u, "partial_rho": r_a, "partial_p": p_a, "delta": r_a - r_u}
        if keep is None:
            (ulo, uhi), (alo, ahi), (dlo, dhi), kept = boot(y, s, cv, idx)
            row.update({"rho_CI_low": ulo, "rho_CI_high": uhi, "partial_CI_low": alo, "partial_CI_high": ahi,
                        "delta_CI_low": dlo, "delta_CI_high": dhi, "N_boot_kept": kept})
        rows.append(row)
        return row

    add("RMSSD with PANSS general psychopathology", "primary", PRIMARY_MEASURE, "general", [hr], "mean heart rate")
    y_hr = hr
    s_gen = panss["general"].values.astype(float)
    ok = np.isfinite(y_hr) & np.isfinite(s_gen)
    r_hr, p_hr = spearmanr(y_hr[ok], s_gen[ok])
    hb = [float(spearmanr(y_hr[ix], s_gen[ix])[0]) for ix in idx]
    lo, hi = np.percentile([x for x in hb if np.isfinite(x)], [2.5, 97.5])
    rows.append({"Analysis": "Mean heart rate with PANSS general psychopathology", "Role": "baseline", "Measure": HR,
                 "PANSS_scale": "general", "Covariates": "", "N": int(ok.sum()), "rho": float(r_hr), "p": float(p_hr),
                 "rho_CI_low": float(lo), "rho_CI_high": float(hi)})
    for scale in ("total", "positive", "negative"):
        add(f"RMSSD with PANSS {scale}", "secondary", PRIMARY_MEASURE, scale, [hr], "mean heart rate")
    age = pd.to_numeric(df_p["Age"], errors="coerce").values.astype(float)
    sex = (df_p["Sex"].astype(str).str.upper().str[0] == "F").values.astype(float)
    add("RMSSD with PANSS general psychopathology, age and sex added", "sensitivity", PRIMARY_MEASURE, "general",
        [hr, age, sex], "mean heart rate, age, sex")
    if os.path.exists(GAPS_CSV):
        gaps = pd.read_csv(GAPS_CSV)
        gap_ids = set(gaps.loc[gaps.Gaps_Window > 0, "Record_ID"].astype(str))
        keep = np.array([i not in gap_ids for i in df_p.index])
        add(f"RMSSD with PANSS general psychopathology, without recordings with transmission gaps (n = {int(keep.sum())})",
            "sensitivity", PRIMARY_MEASURE, "general", [hr], "mean heart rate", keep=keep)
    main = pd.DataFrame(rows)
    main["Min_detectable_r_80pct_power"] = min_detectable_r(n)
    main["N_Boot"], main["Seed"] = N_BOOT, SEED

    fam = []
    members = [m for m in pd.read_csv(os.path.join(OUT_DIR, "HR_Adjusted_Comparison.csv")).Metric]
    for m in members:
        r_u, p_u, r_a, p_a, n_ = pair(df_p[m].values.astype(float), s_gen, [hr])
        fam.append({"Metric": m, "N": n_, "rho": r_u, "p": p_u, "partial_rho_HR": r_a, "partial_p": p_a})
    fam = pd.DataFrame(fam)
    fam["p_adj"] = CMP.benjamini_hochberg(fam["p"].values)
    fam["partial_p_adj"] = CMP.benjamini_hochberg(fam["partial_p"].values)

    pd.set_option("display.width", 250)
    print(main[["Analysis", "N", "rho", "p", "partial_rho", "partial_p"]].round(3).to_string(index=False))
    print(f"  smallest correlation detectable with 80% power, n = {n}: {min_detectable_r(n):.3f}")
    print(fam.round(3).to_string(index=False))
    if write:
        os.makedirs(OUT_DIR, exist_ok=True)
        main.to_csv(OUT_MAIN, index=False, float_format="%.8g")
        fam.to_csv(OUT_FAMILY, index=False, float_format="%.8g")
        print(f"  wrote {OUT_MAIN} and {OUT_FAMILY}")
    else:
        print("  dry run: nothing written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    g_ = ap.add_mutually_exclusive_group(required=True)
    g_.add_argument("--check", action="store_true", help="check the file and the matching only; compute no association")
    g_.add_argument("--run", action="store_true", help="compute and write")
    g_.add_argument("--dry-run-synthetic", action="store_true",
                    help="developer test: run every step on made-up scores and write nothing")
    ap.add_argument("--panss", default="PANSS.csv")
    a = ap.parse_args()
    if a.dry_run_synthetic:
        _, df_p_ = CMP.load_cohorts(CMP.HRVACC_HEALTHY_CSV, CMP.PSYCH_CSV)
        r_ = np.random.default_rng(12345)
        fake = pd.DataFrame({"positive": r_.integers(7, 30, 30), "negative": r_.integers(7, 35, 30),
                             "general": r_.integers(16, 60, 30)}, index=df_p_.index).astype(float)
        fake["total"] = fake.sum(axis=1)
        print("  SYNTHETIC SCORES (random numbers, unrelated to any patient): testing that the script runs")
        run(df_p_, fake, write=False)
        sys.exit(0)
    if not os.path.exists(a.panss):
        sys.exit(f"missing {a.panss}: download PANSS.csv from the HRV-ACC record on Zenodo into the project folder")
    df_p_, panss_ = load(a.panss)
    if a.run:
        run(df_p_, panss_, write=True)
