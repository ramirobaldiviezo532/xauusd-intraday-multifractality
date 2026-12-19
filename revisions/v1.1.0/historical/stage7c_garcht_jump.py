# -*- coding: utf-8 -*-
"""
STAGE 7C — Seasonal-GARCH-t + BNS-anchored structural jumps.

Objective
---------
Address the main limitation of Stage 7B: Jump-N could have used the "jump"
state to absorb ordinary heavy tails. Here the following are separated:

  (i) continuous Student-t innovations in a Seasonal-GARCH(1,1), and
  (ii) discrete Bernoulli/Poisson-limit jumps calibrated exclusively from
       BNS EVENT-DAY information, without using H_post or Delta_D_H.

The primary endpoint remains Mean_DeltaD for Treatment/30d at 15m and 30m.
The paired contrast is added as a co-primary endpoint:

    Mean[ Delta_D_H(Treatment) - Delta_D_H(Placebo) ]

using the same treatment-placebo pairs frozen in Stage 5 v3.

Frozen principles
-----------------
1) Neither events nor placebos are reselected.
2) No new horizons are added: primary 30d; 60d remains secondary/falsification.
3) Continuous background: ML-fitted Seasonal-GARCH-t preserving temporal order.
4) Per-bar jump intensity FIXED at the observed daily BNS-FDR rate:
       p_bar = 1 - (1-q_day)^(1/median_bars_per_day)
   p_jump is not optimized, avoiding the boundary problem in Stage 7B.
5) Jump marks: signed empirical bootstrap of the deseasonalized/scaled
   return at the bar with the largest absolute standardized GARCH-t residual
   on each BNS-FDR day. Only day t is used, never PRE/POST. This deliberately
   flexible/conservative BNS-anchored calibration includes residual continuous
   noise within the observed mark.
6) Simulated DGP:
       y_t = sqrt(h_t) z_t + I_t J_t,  z_t ~ standardized t_nu,
       h_t = omega + alpha*y_{t-1}^2 + beta*h_{t-1}
   A jump enters the subsequent volatility recursion.
7) Simulated Treatment requires: >=1 latent jump on day t AND a real-threshold
   BNS p<=p*. Simulated placebo requires BNS p>p*; latent jump absence is not
   imposed, mimicking the observed BNS-negative placebo classification.
8) BH-FDR uses predefined families, not redefined after observing the results.
9) A "strong" post-shock residual requires negative, BH-significant Treatment-
   Placebo contrasts replicated at 15m and 30m, as well as negative,
   BH-significant Treatment Mean_DeltaD at both frequencies.

Usage
-----
Place next to config.py, stage7_structural_discrimination.py and
stage7b_jump_regime.py.

python stage7c_garcht_jump.py \
  --stage5-excel ".../stage5_mechanism_v3_results.xlsx" \
  --stage7-excel ".../stage7_structural_discrimination_results.xlsx" \
  --stage7b-excel ".../stage7b_jump_regime_results.xlsx"
"""
from __future__ import annotations

from config import *
import stage7_structural_discrimination as e7
import stage7b_jump_regime as e7b

from stage7_structural_discrimination import (
    load_checkpoint, _make_frequency_data, estimate_seasonality,
    deseasonalized_returns, load_frozen_pairs, observed_pairs_frequency,
    _pair_features, _geometry_from_arrays, joint_discrepancy, geometry_mc,
    _robust_scale, _stable_int, _file_sig, _normalize_dates, _slot_minutes,
    _garch_h, fit_model, _draw_z, RANDOM_SEED, N_JOBS, DFA_R2_STAGE7,
    OUTPUT_DIR, CHECKPOINT_DIR, MATCH_PREVOL_DAYS
)
from stage7b_jump_regime import bns_p_one_sided, _template_pool_jump

import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

STAGE7C_VERSION = "XAUUSD_STAGE7C_GARCHT_JUMP_v1_2026-09-12"
OUTDIR = OUTPUT_DIR / "stage7c"
CPDIR = CHECKPOINT_DIR / "stage7c"
OUTDIR.mkdir(parents=True, exist_ok=True)
CPDIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
FREQUENCIES = (15, 30)
HORIZONS = (30, 60)
PRIMARY_HORIZON = 30
LIBRARY_N = int(os.getenv("XAUUSD_STAGE7C_LIBRARY_N", "1000"))
OUTER_MC = int(os.getenv("XAUUSD_STAGE7C_OUTER_MC", "12000"))
K_NEAREST = int(os.getenv("XAUUSD_STAGE7C_K_NEAREST", "25"))
MAX_REJECTION_ATTEMPTS = int(os.getenv("XAUUSD_STAGE7C_MAX_REJECTION", "160"))
LIB_BATCH = int(os.getenv("XAUUSD_STAGE7C_LIB_BATCH", "20"))
RNG_BASE = RANDOM_SEED + 780_000
RUN_TAG = "UNSET"
G_COMPONENTS = ("Mean_DeltaD", "Corr_Dpre_DeltaD", "Oldham", "Log_SDratio")


def _cp(name, *parts):
    return CPDIR / ("_".join([name, RUN_TAG] + [str(x) for x in parts]) + ".pkl")


def _full_deseasonalized_series(df, factors):
    """Full timestamp-aligned series, using the same seasonal transformation as fit_model."""
    r = pd.to_numeric(df["LogRet"], errors="coerce")
    m = r.notna()
    idx = pd.DatetimeIndex(df.index[m])
    x = r[m].to_numpy(float)
    slots = _slot_minutes(idx)
    sf = np.array([factors.get(int(s), 1.0) for s in slots], float)
    x = x / sf
    x = x - np.mean(x)
    return pd.Series(x, index=idx, name="Deseasonalized_LogRet")


def calibrate_bns_anchored_jump_marks(df, factors, fit_t, bns, realjump):
    """Extract one signed mark per BNS-FDR day, using day t only.

    The selected bar has the largest |z_t| under the continuous Seasonal-GARCH-t.
    Mark J is taken as y_t = x_t / global_scale. Under E[z_t]=0, y_t is a
    noisy but nondirected estimate of J_t; retaining it in full intentionally
    makes the null jump distribution broad/conservative.
    """
    s = _full_deseasonalized_series(df, factors)
    y = s.to_numpy(float) / float(fit_t["scale"])
    p = fit_t["params"]
    h = _garch_h(y, float(p["omega"]), float(p["alpha"]), float(p["beta"]))
    z = y / np.sqrt(np.maximum(h, 1e-12))
    tab = pd.DataFrame({"DateTime": s.index, "y": y, "h": h, "z": z})
    tab["Date"] = pd.DatetimeIndex(tab.DateTime).normalize()
    jump_dates = set(pd.DatetimeIndex(realjump["Date"]).normalize())
    rows = []
    for d, g in tab[tab.Date.isin(jump_dates)].groupby("Date", sort=True):
        if len(g) == 0:
            continue
        j = int(np.nanargmax(np.abs(g["z"].to_numpy(float))))
        rr = g.iloc[j]
        rows.append({
            "Date": pd.Timestamp(d), "DateTime_proxy": pd.Timestamp(rr.DateTime),
            "JumpMark_y": float(rr.y), "Abs_z_proxy": float(abs(rr.z)),
            "h_proxy": float(rr.h), "sign": int(np.sign(rr.y))
        })
    marks = pd.DataFrame(rows)
    if len(marks) < 30:
        raise RuntimeError(f"Too few BNS jump marks for calibration: {len(marks)}")

    valid_bns = bns[pd.to_numeric(bns["p_BNS_one_sided"], errors="coerce").notna()]
    q_day = len(realjump) / max(len(valid_bns), 1)
    rr = df.dropna(subset=["LogRet"])
    bars_day = rr.groupby(rr.index.normalize()).size()
    med_bars = float(bars_day.median())
    p_bar = 1.0 - (1.0 - q_day) ** (1.0 / max(med_bars, 1.0))
    diag = {
        "N_jump_marks": int(len(marks)), "BNS_day_rate": float(q_day),
        "median_bars_per_day": med_bars, "p_jump_bar_fixed": float(p_bar),
        "mark_mean": float(marks.JumpMark_y.mean()),
        "mark_sd": float(marks.JumpMark_y.std(ddof=1)),
        "mark_q01": float(marks.JumpMark_y.quantile(.01)),
        "mark_q05": float(marks.JumpMark_y.quantile(.05)),
        "mark_median": float(marks.JumpMark_y.median()),
        "mark_q95": float(marks.JumpMark_y.quantile(.95)),
        "mark_q99": float(marks.JumpMark_y.quantile(.99)),
        "abs_z_proxy_median": float(marks.Abs_z_proxy.median()),
        "abs_z_proxy_q95": float(marks.Abs_z_proxy.quantile(.95)),
    }
    return marks, diag


def simulate_garch_t_jump(fit_t, n, rng, jump_marks, p_jump_bar, burn=900):
    """Seasonality is reapplied outside; the deseasonalized scale is simulated here."""
    p = fit_t["params"]
    N = n + burn
    z = _draw_z(rng, N, "t", float(p["nu"]))
    hit = rng.random(N) < float(p_jump_bar)
    marks = np.zeros(N, float)
    nh = int(hit.sum())
    pool = np.asarray(jump_marks, float)
    if nh:
        marks[hit] = rng.choice(pool, size=nh, replace=True)
    h = np.empty(N, float)
    y = np.empty(N, float)
    pers = float(p["alpha"] + p["beta"])
    h[0] = max(float(p["omega"]) / max(1.0 - pers, 1e-4), 1e-8)
    y[0] = math.sqrt(h[0]) * z[0] + marks[0]
    for t in range(1, N):
        h[t] = float(p["omega"]) + float(p["alpha"]) * y[t-1] * y[t-1] + float(p["beta"]) * h[t-1]
        if not np.isfinite(h[t]) or h[t] < 1e-10:
            h[t] = 1e-10
        y[t] = math.sqrt(h[t]) * z[t] + marks[t]
    return y[burn:] * float(fit_t["scale"]), hit[burn:]


def build_library(fit_t, marks, p_jump_bar, L, templates, minutes, pstar,
                  target_n=LIBRARY_N, force=False):
    model_name = "J2_Seasonal_GARCH_t_BNSanchored_Jump"
    cp = _cp("j2lib", minutes, L)
    if cp.exists() and not force:
        old = pd.read_pickle(cp)
        if len(old) >= 2 * target_n:
            return old
        rows = old.to_dict("records")
    else:
        rows = []
    have = {(r.get("Role"), int(r.get("Library_ID", -1))) for r in rows}
    tasks = [(role, i) for role in ("Treatment", "Placebo") for i in range(target_n)
             if (role, i+1) not in have]
    mark_pool = marks["JumpMark_y"].to_numpy(float)

    def one(role, i):
        rng = np.random.default_rng(RNG_BASE + _stable_int(model_name + role) * 1000 + minutes * 100 + L * 10 + i)
        for attempt in range(1, MAX_REJECTION_ATTEMPTS + 1):
            tpl = templates[int(rng.integers(0, len(templates)))]
            npre = len(tpl["sf_pre"]); nev = len(tpl["sf_event"]); npost = len(tpl["sf_post"])
            base, hits = simulate_garch_t_jump(fit_t, npre + nev + npost, rng, mark_pool, p_jump_bar)
            a = 0
            pre = base[a:a+npre] * tpl["sf_pre"]; a += npre
            ev = base[a:a+nev] * tpl["sf_event"]; a += nev
            post = base[a:a+npost] * tpl["sf_post"]
            zb, pb = bns_p_one_sided(ev, tpl["event_slots"], minutes)
            if not np.isfinite(pb):
                continue
            latent = int(np.sum(hits[npre:npre+nev]))
            qualifies = pb <= pstar
            if role == "Treatment" and (not qualifies or latent < 1):
                continue
            if role == "Placebo" and qualifies:
                continue
            f = _pair_features(pre, post)
            if f is None or f["R2_pre"] < DFA_R2_STAGE7 or f["R2_post"] < DFA_R2_STAGE7:
                continue
            f.update({
                "Role": role, "Library_ID": i+1, "Model": model_name,
                "Frequency_min": minutes, "Window_days": L,
                "BNS_Z_event": zb, "BNS_p_event": pb,
                "Latent_jump_count_event": latent, "Attempts": attempt,
            })
            return f
        return None

    for k in range(0, len(tasks), LIB_BATCH):
        batch = tasks[k:k+LIB_BATCH]
        rr = Parallel(n_jobs=min(N_JOBS, len(batch)), backend="loky")(
            delayed(one)(role, i) for role, i in batch
        )
        rows.extend([x for x in rr if x is not None])
        pd.DataFrame(rows).to_pickle(cp)
        print(f"    [J2 {minutes}m {L}d] {len(rows)}/{2*target_n} accepted", flush=True)
    return pd.DataFrame(rows)


def _nearest_lists(lib, target_D, target_R, k=K_NEAREST):
    lib = lib.reset_index(drop=True)
    D = lib["D_pre"].to_numpy(float); R = lib["log_PreRV"].to_numpy(float)
    target_D = np.asarray(target_D, float); target_R = np.asarray(target_R, float)
    ds = _robust_scale(np.r_[D, target_D]); rs = _robust_scale(np.r_[R, target_R])
    kk = min(k, len(lib)); out = []
    for d, r in zip(target_D, target_R):
        dist = np.abs(D-d)/ds + np.abs(R-r)/rs
        out.append(np.argpartition(dist, kk-1)[:kk])
    return out


def paired_tminusp_mc(lib, op, B, seed):
    """Monte Carlo for paired Mean(Delta_T - Delta_P), conditioned on both baselines."""
    lt = lib[lib.Role == "Treatment"].reset_index(drop=True)
    lp = lib[lib.Role == "Placebo"].reset_index(drop=True)
    tnear = _nearest_lists(lt, op.T_D_pre.to_numpy(float), op.T_log_PreRV.to_numpy(float))
    pnear = _nearest_lists(lp, op.C_D_pre.to_numpy(float), op.C_log_PreRV.to_numpy(float))
    rng = np.random.default_rng(seed)
    out = np.empty(B, float)
    for b in range(B):
        ti = np.array([rng.choice(ix) for ix in tnear], int)
        pi = np.array([rng.choice(ix) for ix in pnear], int)
        dt = lt.iloc[ti]["Delta_D"].to_numpy(float)
        dp = lp.iloc[pi]["Delta_D"].to_numpy(float)
        out[b] = float(np.mean(dt - dp))
    return out


def _two_sided_emp(sim, obs):
    x = np.asarray(sim, float); x = x[np.isfinite(x)]
    if not len(x): return np.nan
    c = float(np.median(x)); d = abs(float(obs) - c)
    return float((np.sum(np.abs(x-c) >= d) + 1) / (len(x) + 1))


def _summarize_fit(fit_t, markdiag, freq):
    row = {"Frequency_min": freq, "Model": "J2_Seasonal_GARCH_t_BNSanchored_Jump"}
    for k, v in fit_t.items():
        if k != "params": row[f"Continuous_{k}"] = v
    for k, v in fit_t["params"].items(): row[f"param_{k}"] = v
    for k, v in markdiag.items(): row[k] = v
    row["Combined_BIC_available"] = False
    row["Combined_BIC_note"] = "No: jump marks/intensity are BNS-anchored, not jointly ML-estimated; do not compare combined BIC to Stage7 models."
    return row


def main(stage5_excel=None, stage7_excel=None, stage7b_excel=None, force=False, smoke=False):
    global LIBRARY_N, OUTER_MC, RUN_TAG
    if smoke:
        LIBRARY_N = min(LIBRARY_N, 28)
        OUTER_MC = min(OUTER_MC, 140)

    s1 = load_checkpoint("stage1_data", strict=not smoke)
    stage5_excel = Path(stage5_excel) if stage5_excel else OUTPUT_DIR / "stage5_mechanism_v3_results.xlsx"
    stage7_excel = Path(stage7_excel) if stage7_excel else OUTPUT_DIR / "stage7" / "stage7_structural_discrimination_results.xlsx"
    stage7b_excel = Path(stage7b_excel) if stage7b_excel else OUTPUT_DIR / "stage7b" / "stage7b_jump_regime_results.xlsx"
    if not stage5_excel.exists(): raise FileNotFoundError(stage5_excel)

    sig = {
        "input_sha": s1.get("input_sha", "NA"), "stage5": _file_sig(stage5_excel),
        "stage7": _file_sig(stage7_excel) if stage7_excel.exists() else "MISSING",
        "stage7b": _file_sig(stage7b_excel) if stage7b_excel.exists() else "MISSING",
        "version": STAGE7C_VERSION, "lib": LIBRARY_N, "mc": OUTER_MC,
        "k": K_NEAREST, "maxreject": MAX_REJECTION_ATTEMPTS,
    }
    RUN_TAG = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]
    print("="*100)
    print(f"STAGE 7C | {STAGE7C_VERSION} | RUN_TAG={RUN_TAG}")
    print("[PRE-REG] Student-t background + BNS-anchored jumps; Mean_DeltaD and T-P 30d are primary families.")

    pairs = load_frozen_pairs(stage5_excel)
    bns = pd.read_excel(stage5_excel, sheet_name="BNS_Daily_Jump_Test")
    bns["Date"] = _normalize_dates(bns["Date"])
    realjump = bns[bns["Jump_BNS_FDR"].astype(bool) & pd.to_numeric(bns["p_BNS_one_sided"], errors="coerce").notna()].copy()
    if len(realjump) == 0: raise RuntimeError("No BNS-FDR jumps in Stage 5 v3")
    pstar = float(realjump["p_BNS_one_sided"].max())
    print(f"[BNS] real jumps={len(realjump)}; p*={pstar:.8g}")

    fit_rows = []; mark_rows = []; libdiag = []; joint_rows = []; comp_rows = []; pair_rows = []; obs_rows = []

    for freq in FREQUENCIES:
        df, daily = _make_frequency_data(s1, freq)
        factors, _ = estimate_seasonality(df)
        obs, cache = observed_pairs_frequency(pairs, df, daily, freq)
        x = deseasonalized_returns(df, factors, True)

        fitcp = CPDIR / f"garchtfit_{RUN_TAG}_{freq}m.json"
        if fitcp.exists() and not force:
            fit_t = json.loads(fitcp.read_text(encoding="utf-8"))
        else:
            print(f"[FIT GARCH-t] {freq}m n={len(x):,}", flush=True)
            fit_t = fit_model(x, "garch_t")
            fit_t.update({"model": "Continuous_Seasonal_GARCH_t", "frequency": freq, "seasonal": True})
            fitcp.write_text(json.dumps(fit_t, indent=2), encoding="utf-8")

        marks, markdiag = calibrate_bns_anchored_jump_marks(df, factors, fit_t, bns, realjump)
        marks["Frequency_min"] = freq
        mark_rows.append(marks)
        fit_rows.append(_summarize_fit(fit_t, markdiag, freq))
        print(f"[JUMP CAL] {freq}m marks={len(marks)} p_bar={markdiag['p_jump_bar_fixed']:.7g} nu={fit_t['params']['nu']:.3f}")

        for L in HORIZONS:
            op = obs[obs.Window_days == L].copy().reset_index(drop=True)
            if len(op) < 4:
                print(f"[WARN] {freq}m {L}d: too few real pairs ({len(op)}); skipped")
                continue
            templates = _template_pool_jump(cache, pairs, L, factors)
            lib = build_library(fit_t, marks, markdiag["p_jump_bar_fixed"], L, templates, freq, pstar, LIBRARY_N, force)
            for role in ("Treatment", "Placebo"):
                lr = lib[lib.Role == role]
                libdiag.append({
                    "Frequency_min": freq, "Window_days": L, "Role": role, "N": len(lr),
                    "Mean_attempts": float(lr.Attempts.mean()) if len(lr) else np.nan,
                    "Acceptance_rate_proxy": float(len(lr)/max(lr.Attempts.sum(), 1)) if len(lr) else np.nan,
                    "Mean_BNS_p": float(lr.BNS_p_event.mean()) if len(lr) else np.nan,
                    "Mean_latent_jumps_event": float(lr.Latent_jump_count_event.mean()) if len(lr) else np.nan,
                })

                precol = "T_D_pre" if role == "Treatment" else "C_D_pre"
                postcol = "T_D_post" if role == "Treatment" else "C_D_post"
                rvcol = "T_log_PreRV" if role == "Treatment" else "C_log_PreRV"
                pre = op[precol].to_numpy(float); post = op[postcol].to_numpy(float); rv = op[rvcol].to_numpy(float)
                obsgeom = _geometry_from_arrays(pre, post)
                sublib = lib[lib.Role == role].reset_index(drop=True)
                mc = geometry_mc(sublib, pre, rv, OUTER_MC, RNG_BASE + _stable_int(role) + freq*1000 + L)
                jd, cd = joint_discrepancy(mc, obsgeom)
                joint_rows.append({"Model":"J2_Seasonal_GARCH_t_BNSanchored_Jump", "Frequency_min":freq,
                                   "Window_days":L, "Group":role, "N_real":len(pre), **obsgeom, **jd})
                cd["Model"] = "J2_Seasonal_GARCH_t_BNSanchored_Jump"; cd["Frequency_min"] = freq
                cd["Window_days"] = L; cd["Group"] = role; comp_rows.append(cd)

            obs_tp = float(np.mean(op.T_Delta.to_numpy(float) - op.C_Delta.to_numpy(float)))
            sim_tp = paired_tminusp_mc(lib, op, OUTER_MC, RNG_BASE + 90_000 + freq*1000 + L)
            pair_rows.append({
                "Frequency_min": freq, "Window_days": L, "N_pairs": len(op),
                "Observed_Mean_TminusP_DeltaD": obs_tp,
                "Null_mean": float(np.mean(sim_tp)), "Null_median": float(np.median(sim_tp)),
                "Null_q025": float(np.quantile(sim_tp, .025)), "Null_q975": float(np.quantile(sim_tp, .975)),
                "p_two_sided": _two_sided_emp(sim_tp, obs_tp),
                # N-10: Observed_negative tests obs_tp < 0, NOT obs_tp < Null_mean.
                "Observed_negative": bool(obs_tp < 0),
            })
            obs_rows.append({"Frequency_min":freq,"Window_days":L,"N_pairs":len(op),
                             "Mean_Delta_T":float(op.T_Delta.mean()),"Mean_Delta_P":float(op.C_Delta.mean()),
                             "Mean_TminusP":obs_tp})

    jtests = pd.DataFrame(joint_rows)
    jcomps = pd.concat(comp_rows, ignore_index=True) if comp_rows else pd.DataFrame()
    paired = pd.DataFrame(pair_rows)

    # Joint FDR: 8 cells per statistic (2f*2h*2groups).
    for pc, qc in [("p_Mahalanobis", "q_Mahalanobis_BH"), ("p_MaxZ", "q_MaxZ_BH")]:
        if len(jtests): jtests[qc] = multipletests(jtests[pc].to_numpy(float), method="fdr_bh")[1]
    if len(jtests):
        jtests["Adequate_after_BH"] = ((jtests.q_Mahalanobis_BH >= ALPHA) &
                                         (jtests.q_MaxZ_BH >= ALPHA) &
                                         (jtests.N_components_inside95 >= 3))

    # Components: frozen families.
    if len(jcomps):
        jcomps["q_component_BH"] = np.nan; jcomps["FDR_Family"] = "exploratory_unadjusted"
        m1 = (jcomps.Group=="Treatment") & (jcomps.Window_days==30) & (jcomps.Component=="Mean_DeltaD")
        if m1.sum():
            jcomps.loc[m1, "q_component_BH"] = multipletests(jcomps.loc[m1,"p_two_sided"], method="fdr_bh")[1]
            jcomps.loc[m1, "FDR_Family"] = "Primary_Treatment_MeanDeltaD_30d_15m30m"
        m2 = (jcomps.Group=="Placebo") & (jcomps.Window_days==30) & (jcomps.Component=="Mean_DeltaD")
        if m2.sum():
            jcomps.loc[m2, "q_component_BH"] = multipletests(jcomps.loc[m2,"p_two_sided"], method="fdr_bh")[1]
            jcomps.loc[m2, "FDR_Family"] = "Diagnostic_Placebo_MeanDeltaD_30d_15m30m"
        m3 = (jcomps.Group=="Treatment") & (jcomps.Window_days==30) & (jcomps.Frequency_min==30) & jcomps.Component.isin(["Oldham","Log_SDratio"])
        if m3.sum():
            jcomps.loc[m3, "q_component_BH"] = multipletests(jcomps.loc[m3,"p_two_sided"], method="fdr_bh")[1]
            jcomps.loc[m3, "FDR_Family"] = "Secondary_30m_Oldham_SDratio"

    # Co-primary T-P: 2 frequencies, 30d.
    paired["q_BH"] = np.nan; paired["FDR_Family"] = "Secondary_60d"
    mp = paired.Window_days == 30
    if mp.sum():
        paired.loc[mp, "q_BH"] = multipletests(paired.loc[mp,"p_two_sided"], method="fdr_bh")[1]
        paired.loc[mp, "FDR_Family"] = "Primary_TminusP_MeanDeltaD_30d_15m30m"

    # Strict pre-registered decisions.
    dec = []
    tj = jtests[(jtests.Window_days==30)&(jtests.Group=="Treatment")]
    dec.append({"Decision":"J2_explains_Treatment_joint_30d_both_freq",
                "Result":bool(len(tj)==2 and tj.Adequate_after_BH.all()),
                "Detail":"True only if the joint Treatment 30d geometry is adequate after BH at 15m and 30m."})
    ft = jcomps[(jcomps.FDR_Family=="Primary_Treatment_MeanDeltaD_30d_15m30m")].copy()
    freq_t = bool(len(ft)==2 and (ft.Observed < ft.Null_mean).all() and (ft.q_component_BH < ALPHA).all())
    dec.append({"Decision":"Treatment_MeanDeltaD_negative_residual_both_freq","Result":freq_t,
                "Detail":"Observed<Null_mean and q<0.05 at 15m and 30m."})
    fp = paired[paired.Window_days==30].copy()
    # N-10: This decision uses the observed sign relative to zero plus BH q;
    # it is distinct from the Treatment residual comparison to Null_mean.
    freq_tp = bool(len(fp)==2 and fp.Observed_negative.all() and (fp.q_BH < ALPHA).all())
    dec.append({"Decision":"TminusP_specific_negative_residual_both_freq","Result":freq_tp,
                "Detail":"Co-primary: Mean(Delta_T-Delta_P)<0 (Observed_negative means obs_tp<0, not obs_tp<Null_mean) and q<0.05 at 15m and 30m."})
    dec.append({"Decision":"Strong_postshock_candidate","Result":bool(freq_t and freq_tp),
                "Detail":"Requires both a Treatment residual and a T-P residual, each robust across frequencies."})
    p30 = jcomps[(jcomps.FDR_Family=="Diagnostic_Placebo_MeanDeltaD_30d_15m30m") & (jcomps.Frequency_min==30)]
    dec.append({"Decision":"Placebo_MeanDeltaD_30m_not_rejected","Result":bool(len(p30)==1 and float(p30.p_two_sided.iloc[0])>=ALPHA),
                "Detail":"Diagnostic; non-rejection does not prove equivalence."})

    outfile = OUTDIR / "stage7c_garcht_jump_results.xlsx"
    with pd.ExcelWriter(outfile, engine="openpyxl") as w:
        pd.DataFrame(fit_rows).to_excel(w, sheet_name="Continuous_GARCHt_Fits", index=False)
        pd.concat(mark_rows, ignore_index=True).to_excel(w, sheet_name="BNS_Anchored_Jump_Marks", index=False)
        pd.DataFrame(libdiag).to_excel(w, sheet_name="Library_Diagnostics", index=False)
        pd.DataFrame(obs_rows).to_excel(w, sheet_name="Observed_TP_30_60", index=False)
        jtests.to_excel(w, sheet_name="Joint_Tests_FDR", index=False)
        jcomps.to_excel(w, sheet_name="Component_Tests_FDR", index=False)
        paired.to_excel(w, sheet_name="Paired_TminusP_FDR", index=False)
        pd.DataFrame(dec).to_excel(w, sheet_name="Preregistered_Decisions", index=False)
        pd.DataFrame([
            {"Parameter":"STAGE7C_VERSION","Value":STAGE7C_VERSION},
            {"Parameter":"RUN_TAG","Value":RUN_TAG},
            {"Parameter":"LIBRARY_N_per_role","Value":LIBRARY_N},
            {"Parameter":"OUTER_MC","Value":OUTER_MC},
            {"Parameter":"BNS_pstar_real","Value":pstar},
            {"Parameter":"Primary_endpoint_1","Value":"Treatment Mean_DeltaD 30d across 15m/30m"},
            {"Parameter":"Primary_endpoint_2","Value":"Mean(Delta_T-Delta_P) 30d across 15m/30m"},
            {"Parameter":"Continuous_DGP","Value":"Seasonal GARCH(1,1)-t ML"},
            {"Parameter":"Jump_intensity","Value":"fixed to BNS-FDR daily rate transformed to per-bar Bernoulli intensity"},
            {"Parameter":"Jump_marks","Value":"empirical signed deseasonalized/scaled return at max |GARCH-t standardized residual| bar on each BNS-FDR day; event-day only"},
            {"Parameter":"Combined_BIC","Value":"Not defined: jump mechanism is BNS-anchored rather than joint ML"},
            {"Parameter":"Strong_claim_rule","Value":"Treatment MeanDeltaD residual AND paired T-P residual, both negative/significant after BH at 15m and 30m"},
        ]).to_excel(w, sheet_name="Stage7C_Parameters", index=False)
        # Traceability: copy only decision sheets when available.
        if stage7b_excel.exists():
            try: pd.read_excel(stage7b_excel, sheet_name="Preregistered_Decisions").to_excel(w, sheet_name="Prior_7B_Decisions", index=False)
            except Exception: pass
        if stage7_excel.exists():
            try: pd.read_excel(stage7_excel, sheet_name="Preregistered_Decisions").to_excel(w, sheet_name="Prior_7_Decisions", index=False)
            except Exception: pass

    print(f"[OK] {outfile}")
    print(pd.DataFrame(dec).to_string(index=False))
    return outfile


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage5-excel")
    ap.add_argument("--stage7-excel")
    ap.add_argument("--stage7b-excel")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.stage5_excel, a.stage7_excel, a.stage7b_excel, a.force, a.smoke)
