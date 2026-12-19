# -*- coding: utf-8 -*-
r"""
STAGE 5 — ADJUDICATION OF THE JUMP -> MEMORY CHANGE MECHANISM
================================================================

Objective
---------
This stage does NOT modify or reoptimize Stages 1-4. It reads the
`stage1_data` checkpoint and addresses a separate temporal question:

    Is a statistically significant jump at t followed by a smaller
    deviation of the DFA exponent from H=0.5?

Pre-specified architecture
--------------------------
1) Recomputes daily RV, bipower variation, and tripower quarticity using
   ONLY products of genuinely consecutive returns on the 15-minute grid.
   `Jump_Component > 0` is not treated as a formal statistical test.
2) Standardized daily BNS no-jump test, one-sided p-value, and BH-FDR
   over all valid days.
3) PRE/POST event study: the jump day is EXCLUDED from both DFA windows.
   Pre-specified primary windows: 30 and 60 trading days.
4) Retains ALL eligible BNS-FDR days as confirmatory candidates.
   Dynamic programming selects the MAXIMUM-CARDINALITY set of
   nonoverlapping Treatment windows; among solutions with equal N, it
   maximizes the sum of Z_BNS. Nearby jump episodes are exported ONLY
   descriptively and no longer reduce the candidate set. Selection never
   uses H_post or Delta_D_H.
5) Placebos are matched on year, PRE volatility, and D_H_pre (with the
   side of H as a preferred restriction). Baseline balance matters because
   the outcome is a CHANGE in |H-0.5|; omitting it induces regression
   to the mean in the difference-in-differences estimate.
   The decisive comparison is difference-in-differences:
       (Delta D_H jump) - (Delta D_H placebo) < 0
   Placebo matching is without replacement. Placebo-placebo spacing >2L
   is preferred but can be relaxed; Treatment-placebo windows can overlap.
6) Optional date-level FOMC/CPI classification using an official CSV calendar.
   This classification is AT THE DATE LEVEL and does not assign an intraday
   bar to an announcement while provider/timezone remain undocumented.

Outputs
-------
- checkpoints/stage5_bns_daily.pkl
- checkpoints/stage5_event_<L>d.pkl
- stage5_mechanism_results.xlsx
- stage_logs/stage5_mechanism.log

Usage
-----
Place this file in the SAME directory as config.py and the checkpoints
already created by the pipeline, then run:

    python stage5_mechanism.py

Optionally specify a calendar:

Windows CMD:
    set XAUUSD_MACRO_CALENDAR_PATH=C:\\ruta\\economic_calendar_publication_master.csv
    python stage5_mechanism.py

PowerShell:
    $env:XAUUSD_MACRO_CALENDAR_PATH="C:\ruta\economic_calendar_publication_master.csv"
    python stage5_mechanism.py

Methodological notes
--------------------
- The BNS test identifies days with evidence of at least one jump; it does
  not independently locate the exact minute of a jump.
- Lee-Mykland-type intraday localization is OUTSIDE the scope of this stage
  until the XAUUSD provider's timezone and session convention are documented.
- A null result is NOT "rescued" by changing thresholds or windows after
  observing the data. Primary thresholds are fixed below.
"""
from __future__ import annotations

import os
import json
import math
import hashlib
from pathlib import Path

from config import *
from scipy.special import gamma
from scipy.stats import norm, fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from tabulate import tabulate

STAGE = "stage5_mechanism_v3"
STAGE5_VERSION = "XAUUSD_STAGE5_BNS_EVENT_v3_2026-09-11"

# -----------------------------------------------------------------------------
# PRE-SPECIFIED PARAMETERS. DO NOT CHANGE BASED ON RESULTS.
# -----------------------------------------------------------------------------
BNS_FDR_Q = 0.05
BNS_STRICT_RAW_P = 0.001       # descriptive sensitivity; does NOT replace primary FDR
MIN_RETURNS_PER_DAY = 40
MIN_ADJACENT_PAIRS = 30
MIN_ADJACENT_TRIPLETS = 20
EVENT_WINDOWS = (30, 60)       # trading days before and after
PRIMARY_EVENT_WINDOW = 30
JUMP_EPISODE_GAP_DAYS = 2      # jump days separated by <=2 sessions belong to the same episode
MATCH_PREVOL_DAYS = 20
DFA_EVENT_R2_MIN = DFA_R2_MIN
RANDOMIZATION_REPS = 20000
BOOTSTRAP_REPS = 10000
WILD_CLUSTER_REPS = 49999
STAGE5_SEED = 20260911

STAGE5_EXCEL = OUTPUT_DIR / "stage5_mechanism_v3_results.xlsx"


def _fingerprint_stage5(input_sha: str) -> str:
    d = {
        "stage5_version": STAGE5_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "input_sha": input_sha,
        "expected_bar_minutes": EXPECTED_BAR_MINUTES,
        "bns_fdr_q": BNS_FDR_Q,
        "bns_strict_raw_p": BNS_STRICT_RAW_P,
        "min_returns_day": MIN_RETURNS_PER_DAY,
        "event_windows": EVENT_WINDOWS,
        "jump_episode_gap_days": JUMP_EPISODE_GAP_DAYS,
        "selection": "all_FDR_jump_days_max_cardinality_then_max_sum_Z_nonoverlap",
        "placebo_match": "same_year_preRV_DHpre_no_replacement",
        "match_prevol_days": MATCH_PREVOL_DAYS,
        "dfa_r2_min": DFA_EVENT_R2_MIN,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _save_stage5_cp(path: Path, payload: dict, fingerprint: str):
    pd.to_pickle({
        "stage5_version": STAGE5_VERSION,
        "fingerprint": fingerprint,
        "saved_at": pd.Timestamp.now().isoformat(),
        "payload": payload,
    }, path)


def _load_stage5_cp(path: Path, fingerprint: str):
    if not path.exists():
        return None
    obj = pd.read_pickle(path)
    if obj.get("stage5_version") != STAGE5_VERSION or obj.get("fingerprint") != fingerprint:
        return None
    return obj.get("payload")


# -----------------------------------------------------------------------------
# 1) DAILY BNS WITH ACTUAL TEMPORAL ADJACENCY
# -----------------------------------------------------------------------------
def _bns_one_day(g: pd.DataFrame) -> dict:
    """BNS ratio statistic with BV/TQ that do NOT cross gaps in the time grid.

    RV here denotes realized VARIANCE = sum(r_i^2), not the square-root
    daily RV stored by Stage 1.
    """
    g = g.sort_index()
    r = pd.to_numeric(g["LogRet"], errors="coerce").to_numpy(float)
    ts = g.index.view("i8")
    finite = np.isfinite(r)
    M = int(finite.sum())
    if M < MIN_RETURNS_PER_DAY:
        return {"N_returns": M}

    step_ns = int(pd.Timedelta(minutes=EXPECTED_BAR_MINUTES).value)
    consecutive_1 = (ts[1:] - ts[:-1]) == step_ns
    pair_mask = finite[1:] & finite[:-1] & consecutive_1
    P = int(pair_mask.sum())

    if len(r) >= 3:
        consecutive_2 = ((ts[2:] - ts[1:-1]) == step_ns) & ((ts[1:-1] - ts[:-2]) == step_ns)
        tri_mask = finite[2:] & finite[1:-1] & finite[:-2] & consecutive_2
        T = int(tri_mask.sum())
    else:
        tri_mask = np.zeros(0, dtype=bool); T = 0

    if P < MIN_ADJACENT_PAIRS or T < MIN_ADJACENT_TRIPLETS:
        return {"N_returns": M, "N_pairs": P, "N_triplets": T}

    rv = float(np.sum(r[finite] ** 2))
    if not np.isfinite(rv) or rv <= 0:
        return {"N_returns": M, "N_pairs": P, "N_triplets": T}

    # mu_1 = E|N(0,1)| = sqrt(2/pi)
    mu1 = math.sqrt(2.0 / math.pi)
    bv_raw = float(np.sum(np.abs(r[1:][pair_mask]) * np.abs(r[:-1][pair_mask])))
    # Without gaps P=M-1 and M/P reproduces the finite-sample correction n/(n-1).
    bv = (mu1 ** -2) * (M / P) * bv_raw

    mu43 = (2.0 ** (2.0 / 3.0)) * gamma(7.0 / 6.0) / gamma(0.5)
    tri_prod = (np.abs(r[2:][tri_mask]) ** (4.0 / 3.0) *
                np.abs(r[1:-1][tri_mask]) ** (4.0 / 3.0) *
                np.abs(r[:-2][tri_mask]) ** (4.0 / 3.0))
    # Without gaps T=M-2: M*(M/(M-2))*sum(...) * mu^{-3}.
    tq = M * (mu43 ** -3) * (M / T) * float(np.sum(tri_prod))

    omega = (mu1 ** -4) + 2.0 * (mu1 ** -2) - 5.0
    if not np.isfinite(bv) or bv <= 0 or not np.isfinite(tq) or tq <= 0:
        return {"N_returns": M, "N_pairs": P, "N_triplets": T,
                "RV_var": rv, "BV": bv, "TQ": tq}

    denom = math.sqrt(omega * max(1.0, tq / (bv ** 2)))
    z = math.sqrt(M) * (1.0 - bv / rv) / denom if denom > 0 else np.nan
    p_one = float(norm.sf(z)) if np.isfinite(z) else np.nan
    jump_var = max(rv - bv, 0.0)
    return {
        "N_returns": M, "N_pairs": P, "N_triplets": T,
        "RV_var": rv, "BV": bv, "TQ": tq,
        "JumpVar_raw": jump_var,
        "JumpShare_RV": jump_var / rv if rv > 0 else np.nan,
        "Z_BNS": z, "p_BNS_one_sided": p_one,
    }


def compute_bns_daily(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, g in df.groupby(df.index.normalize(), sort=True):
        d = _bns_one_day(g)
        d["Date"] = pd.Timestamp(date)
        rows.append(d)
    out = pd.DataFrame(rows).set_index("Date").sort_index()
    # Ensure a stable schema even if no day meets BNS minimum requirements.
    for col in ("p_BNS_one_sided", "JumpVar_raw", "Z_BNS"):
        if col not in out.columns:
            out[col] = np.nan
    out["p_BNS_FDR"] = np.nan
    out["Jump_BNS_FDR"] = False
    valid = out["p_BNS_one_sided"].notna()
    if valid.any():
        reject, padj, _, _ = multipletests(out.loc[valid, "p_BNS_one_sided"].values,
                                           alpha=BNS_FDR_Q, method="fdr_bh")
        out.loc[valid, "p_BNS_FDR"] = padj
        out.loc[valid, "Jump_BNS_FDR"] = reject
    out["Jump_BNS_p0001"] = out["p_BNS_one_sided"] < BNS_STRICT_RAW_P
    # Significant jump variation: zero on days without a primary formal jump.
    out["JumpVar_BNS_FDR"] = np.where(out["Jump_BNS_FDR"], out["JumpVar_raw"], 0.0)
    return out


# -----------------------------------------------------------------------------
# 2) PRE/POST EVENT STUDY EXCLUDING t
# -----------------------------------------------------------------------------
def _returns_for_date_span(df, start_day, end_day_inclusive):
    a = pd.Timestamp(start_day)
    b = pd.Timestamp(end_day_inclusive) + pd.Timedelta(days=1)
    x = pd.to_numeric(df.loc[(df.index >= a) & (df.index < b), "LogRet"], errors="coerce").to_numpy(float)
    return x[np.isfinite(x)]


def _event_metrics_one(pos: int, L: int, dates: pd.DatetimeIndex, df: pd.DataFrame,
                       daily: pd.DataFrame, bns: pd.DataFrame) -> dict | None:
    if pos < L or pos + L >= len(dates):
        return None
    event_date = pd.Timestamp(dates[pos])
    pre_dates = dates[pos-L:pos]
    post_dates = dates[pos+1:pos+1+L]
    if len(pre_dates) != L or len(post_dates) != L:
        return None

    rpre = _returns_for_date_span(df, pre_dates[0], pre_dates[-1])
    rpost = _returns_for_date_span(df, post_dates[0], post_dates[-1])
    Hpre, R2pre, _, _ = dfa(rpre)
    Hpost, R2post, _, _ = dfa(rpost)
    if not (np.isfinite(Hpre) and np.isfinite(Hpost) and np.isfinite(R2pre) and np.isfinite(R2post)):
        return None

    pre_rv_slice = daily["RV"].reindex(pre_dates).dropna().tail(MATCH_PREVOL_DAYS)
    pre_rv = float(pre_rv_slice.mean()) if len(pre_rv_slice) else np.nan
    z = bns.at[event_date, "Z_BNS"] if event_date in bns.index else np.nan
    jv = bns.at[event_date, "JumpVar_raw"] if event_date in bns.index else np.nan
    return {
        "Date": event_date, "Pos": int(pos), "L": int(L),
        "H_pre": Hpre, "R2_pre": R2pre, "D_H_pre": abs(Hpre - 0.5), "Nret_pre": len(rpre),
        "H_post": Hpost, "R2_post": R2post, "D_H_post": abs(Hpost - 0.5), "Nret_post": len(rpost),
        "Delta_H": Hpost - Hpre,
        "Delta_D_H": abs(Hpost - 0.5) - abs(Hpre - 0.5),
        "Pre_RV_mean": pre_rv,
        "Z_BNS": z, "JumpVar_raw": jv,
    }



def _positions_far_from_jump(jump_positions: np.ndarray, candidate_pos: int, radius: int) -> bool:
    if len(jump_positions) == 0:
        return True
    return bool(np.min(np.abs(jump_positions - candidate_pos)) > radius)


def build_jump_episodes(bns: pd.DataFrame, dates: pd.DatetimeIndex):
    """Group nearby BNS-FDR days into episodes and select one representative per episode.

    An episode joins successive jump days separated by no more than
    JUMP_EPISODE_GAP_DAYS sessions. Retain the highest Z_BNS (tie: earliest
    date). Unlike v1, multi-day episodes are NOT discarded.
    """
    pos_map = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    jump_dates = [pd.Timestamp(d) for d in bns.index[bns["Jump_BNS_FDR"].fillna(False)] if pd.Timestamp(d) in pos_map]
    jump_positions = np.array(sorted(pos_map[d] for d in jump_dates), dtype=int)
    if len(jump_positions) == 0:
        return pd.DataFrame(), jump_positions

    clusters = [[int(jump_positions[0])]]
    for p in jump_positions[1:]:
        p = int(p)
        if p - clusters[-1][-1] <= JUMP_EPISODE_GAP_DAYS:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    rows = []
    for eid, g in enumerate(clusters):
        best = sorted(
            g,
            key=lambda p: (
                -float(bns.at[pd.Timestamp(dates[p]), "Z_BNS"]),
                p,
            )
        )[0]
        rows.append({
            "Episode_ID": eid,
            "Episode_Start": pd.Timestamp(dates[g[0]]),
            "Episode_End": pd.Timestamp(dates[g[-1]]),
            "N_jump_days": len(g),
            "Representative_Pos": int(best),
            "Representative_Date": pd.Timestamp(dates[best]),
            "Representative_Z_BNS": float(bns.at[pd.Timestamp(dates[best]), "Z_BNS"]),
        })
    return pd.DataFrame(rows), jump_positions


def _max_cardinality_nonoverlap(candidates: list[tuple[int, float]], L: int) -> list[int]:
    """Exact interval scheduling: maximize N, then sum(Z_BNS).

    Each center p represents [p-L, p+L]. Two windows are compatible when
    their centers differ by > 2L. The solution uses no subsequent outcome.
    """
    if not candidates:
        return []
    cand = sorted((int(p), float(z)) for p, z in candidates)
    pos = np.array([p for p, _ in cand], dtype=int)
    n = len(cand)

    # compatible predecessor of each candidate
    pred = np.empty(n, dtype=int)
    for i in range(n):
        pred[i] = int(np.searchsorted(pos, pos[i] - 2 * L, side="left") - 1)

    # DP over the first i candidates: tuple (count, sum_z)
    dp_count = np.zeros(n + 1, dtype=int)
    dp_z = np.zeros(n + 1, dtype=float)
    take = np.zeros(n, dtype=bool)

    for i in range(1, n + 1):
        p, z = cand[i - 1]
        j = pred[i - 1] + 1
        c_take = dp_count[j] + 1
        z_take = dp_z[j] + z
        c_skip = dp_count[i - 1]
        z_skip = dp_z[i - 1]
        choose_take = (c_take > c_skip) or (c_take == c_skip and z_take > z_skip + 1e-15)
        if choose_take:
            dp_count[i] = c_take
            dp_z[i] = z_take
            take[i - 1] = True
        else:
            dp_count[i] = c_skip
            dp_z[i] = z_skip

    # reconstruct using the same comparisons, not the take array (which is local)
    selected = []
    i = n
    while i > 0:
        p, z = cand[i - 1]
        j = pred[i - 1] + 1
        c_take = dp_count[j] + 1
        z_take = dp_z[j] + z
        if dp_count[i] == c_take and abs(dp_z[i] - z_take) <= 1e-10:
            selected.append(p)
            i = j
        else:
            i -= 1
    return sorted(selected)


def select_nonoverlap_jump_positions(bns: pd.DataFrame, dates: pd.DatetimeIndex, L: int):
    """EXACT confirmatory selection over all eligible BNS-FDR days.

    Each jump day p defines the interval [p-L, p+L]. Weighted interval
    scheduling by dynamic programming first maximizes the number of
    nonoverlapping windows and then, among equal-cardinality solutions,
    the sum of Z_BNS. Candidates are not pre-collapsed into episodes:
    episode clustering is retained only as a descriptive diagnostic.
    """
    episodes, jump_positions = build_jump_episodes(bns, dates)
    pos_map = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    candidates = []
    for d in bns.index[bns["Jump_BNS_FDR"].fillna(False)]:
        d = pd.Timestamp(d)
        if d not in pos_map:
            continue
        p = int(pos_map[d])
        if p < L or p + L >= len(dates):
            continue
        z = float(bns.at[d, "Z_BNS"])
        if np.isfinite(z):
            candidates.append((p, z))
    selected = _max_cardinality_nonoverlap(candidates, L)
    diag = {
        "N_jump_days_FDR": int(len(jump_positions)),
        "N_episodes_descriptive": int(len(episodes)),
        "N_jump_candidates_with_margins": int(len(candidates)),
        "N_selected_nonoverlap": int(len(selected)),
    }
    return selected, jump_positions, episodes, diag


def _eligible_placebo_positions(dates, daily, bns, rolling, L, jump_positions):
    """Pool of placebo centers.

    Requires only that the CENTER is neither a formal jump nor adjacent to
    a jump episode. It does not exclude an entire window because it contains
    other jumps: Treatment windows are not guaranteed to be free of other
    jumps either. H_pre comes from the Stage 3 rolling output at t-1, allowing
    memory-baseline matching before calculating H_post.
    """
    out = []
    hcol, r2col = f"H_{L}d", f"R2_{L}d"
    if hcol not in rolling.columns or r2col not in rolling.columns:
        raise KeyError(f"Stage 3 does not contain {hcol}/{r2col}; cannot match H_pre.")
    rindex = pd.DatetimeIndex(rolling.index).normalize()
    rmap = {pd.Timestamp(d): i for i, d in enumerate(rindex)}

    for p in range(L, len(dates) - L):
        d = pd.Timestamp(dates[p])
        if d not in bns.index or not np.isfinite(bns.at[d, "p_BNS_one_sided"]):
            continue
        if bool(bns.at[d, "Jump_BNS_FDR"]):
            continue
        if not _positions_far_from_jump(jump_positions, p, JUMP_EPISODE_GAP_DAYS):
            continue

        prev_d = pd.Timestamp(dates[p - 1])
        if prev_d not in rmap:
            continue
        rr = rolling.iloc[rmap[prev_d]]
        hpre = float(rr[hcol]) if np.isfinite(rr[hcol]) else np.nan
        r2pre = float(rr[r2col]) if np.isfinite(rr[r2col]) else np.nan
        if not np.isfinite(hpre) or not np.isfinite(r2pre) or r2pre < DFA_EVENT_R2_MIN:
            continue

        pre = daily["RV"].iloc[p - MATCH_PREVOL_DAYS:p].dropna()
        if len(pre) < max(10, MATCH_PREVOL_DAYS // 2):
            continue
        prv = float(pre.mean())
        out.append({
            "Pos": int(p), "Date": d, "Year": int(d.year),
            "Pre_RV_mean": prv,
            "log_Pre_RV": float(np.log(max(prv, np.finfo(float).tiny))),
            "H_pre_proxy": hpre,
            "D_H_pre_proxy": abs(hpre - 0.5),
            "H_side_proxy": int(hpre >= 0.5),
            "R2_pre_proxy": r2pre,
        })
    return pd.DataFrame(out)


def _robust_scale(x):
    x = pd.Series(x).dropna().to_numpy(float)
    if len(x) < 2:
        return 1.0
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    if not np.isfinite(mad) or mad <= 1e-12:
        mad = np.std(x, ddof=0)
    return float(mad if np.isfinite(mad) and mad > 1e-12 else 1.0)


def match_placebos(treat_df: pd.DataFrame, placebo_pool: pd.DataFrame, L: int):
    """Nearest-neighbor matching without replacement on the PRE baseline.

    Time priority: same year -> +/-1 year -> full sample. The same side of
    H=0.5 is preferred when available. Joint distance is defined BEFORE
    observing POST outcomes and uses robust scales of log(PreRV) and D_H_pre,
    exactly the baseline of the primary outcome. Placebo centers are
    preferably spaced >2L apart, but only that restriction is relaxed when
    no spaced candidate remains (spacing_relaxed=True). Treatment centers
    are selected without overlapping Treatment windows; there is NO global
    nonoverlap constraint between Treatment and placebo windows.
    """
    if len(treat_df) == 0 or len(placebo_pool) == 0:
        return pd.DataFrame()

    pool = placebo_pool.copy()
    rv_scale = _robust_scale(pool["log_Pre_RV"])
    dh_scale = _robust_scale(pool["D_H_pre_proxy"])
    used_pos = set()
    rows = []

    # Treatments with more extreme baseline D_H are matched first to
    # reduce the risk of exhausting their best controls.
    order = treat_df.assign(_ext=treat_df["D_H_pre"]).sort_values(["_ext", "Date"], ascending=[False, True])
    for _, tr in order.iterrows():
        yr = int(pd.Timestamp(tr["Date"]).year)
        tr_log = float(np.log(max(tr["Pre_RV_mean"], np.finfo(float).tiny)))
        tr_h = float(tr["H_pre"])
        tr_dh = float(tr["D_H_pre"])
        tr_side = int(tr_h >= 0.5)

        base = pool[~pool["Pos"].isin(used_pos)].copy()
        if len(base) == 0:
            break

        tier_defs = [
            ("same_year", base[base["Year"] == yr]),
            ("plusminus1y", base[np.abs(base["Year"] - yr) <= 1]),
            ("all_years", base),
        ]
        tier_name, cand = next(((name, c.copy()) for name, c in tier_defs if len(c)), ("all_years", base.copy()))

        same_side = cand[cand["H_side_proxy"] == tr_side]
        side_relaxed = False
        if len(same_side):
            cand = same_side
        else:
            side_relaxed = True

        cand["dist_match"] = (
            np.abs(cand["log_Pre_RV"] - tr_log) / rv_scale +
            np.abs(cand["D_H_pre_proxy"] - tr_dh) / dh_scale
        )

        # N-05: Placebo centers are assigned without replacement. Placebo-placebo
        # spacing >2L is preferred, but is relaxed when none remain spaced;
        # Treatment-placebo PRE/POST windows may overlap (no global exclusion).
        spacing_relaxed = False
        if used_pos:
            cp = cand["Pos"].to_numpy(int)
            good = np.ones(len(cand), dtype=bool)
            for up in used_pos:
                good &= np.abs(cp - int(up)) > 2 * L
            if good.any():
                cand = cand.loc[good]
            else:
                spacing_relaxed = True

        best = cand.sort_values(["dist_match", "Date"]).iloc[0]
        pp = int(best["Pos"])
        used_pos.add(pp)
        rows.append({
            "Treatment_Date": tr["Date"], "Treatment_Pos": int(tr["Pos"]),
            "Treatment_Year": yr,
            "Placebo_Date": best["Date"], "Placebo_Pos": pp,
            "Match_Time_Tier": tier_name,
            "Treatment_Pre_RV": float(tr["Pre_RV_mean"]),
            "Placebo_Pre_RV": float(best["Pre_RV_mean"]),
            "Treatment_log_PreRV": tr_log,
            "Placebo_log_PreRV": float(best["log_Pre_RV"]),
            "AbsDiff_log_PreRV": abs(float(best["log_Pre_RV"]) - tr_log),
            "Treatment_H_pre": tr_h,
            "Placebo_H_pre_proxy": float(best["H_pre_proxy"]),
            "AbsDiff_H_pre_proxy": abs(float(best["H_pre_proxy"]) - tr_h),
            "Treatment_D_H_pre": tr_dh,
            "Placebo_D_H_pre_proxy": float(best["D_H_pre_proxy"]),
            "AbsDiff_D_H_pre_proxy": abs(float(best["D_H_pre_proxy"]) - tr_dh),
            "Same_H_side_proxy": bool(int(best["H_side_proxy"]) == tr_side),
            "H_side_constraint_relaxed": bool(side_relaxed),
            "Match_distance": float(best["dist_match"]),
            "Placebo_spacing_relaxed": bool(spacing_relaxed),
        })
    return pd.DataFrame(rows)


def _cluster_se_mean(y: np.ndarray, clusters: np.ndarray) -> float:
    y = np.asarray(y, float)
    clusters = np.asarray(clusters)
    ok = np.isfinite(y)
    y, clusters = y[ok], clusters[ok]
    n = len(y)
    uniq = pd.unique(clusters)
    G = len(uniq)
    if n < 2 or G < 2:
        return np.nan
    mu = float(np.mean(y))
    score_sq = 0.0
    for g in uniq:
        score_sq += float(np.sum(y[clusters == g] - mu)) ** 2
    # CR1 for an intercept-only regression: X'X=n.
    var = (G / (G - 1.0)) * score_sq / (n ** 2)
    return float(np.sqrt(max(var, 0.0)))


def wild_cluster_bootstrap_mean_test(df: pd.DataFrame, value_col: str, cluster_col: str,
                                     alternative="less", reps=WILD_CLUSTER_REPS,
                                     seed=STAGE5_SEED):
    """Rademacher wild-cluster bootstrap-t for H0: mean=0.

    Preserves the event-weighted estimand: does NOT replace events by one
    yearly average. +/-1 weights are assigned to entire calendar-year
    clusters. For <=16 clusters all patterns are enumerated exactly;
    otherwise reproducible Monte Carlo is used.
    """
    d = df[[value_col, cluster_col]].dropna().copy()
    if len(d) < 2:
        return np.nan, 0, np.nan, np.nan
    y = d[value_col].to_numpy(float)
    cl = d[cluster_col].to_numpy()
    uniq = pd.unique(cl)
    G = len(uniq)
    if G < 2:
        return np.nan, G, float(np.mean(y)), np.nan
    mu = float(np.mean(y))
    se = _cluster_se_mean(y, cl)
    if not np.isfinite(se) or se <= 0:
        return np.nan, G, mu, np.nan
    t_obs = mu / se
    g_index = {g:i for i,g in enumerate(uniq)}
    gi = np.array([g_index[g] for g in cl], dtype=int)

    def t_from_weights(w):
        ys = y * w[gi]  # residuals from the restricted H0: mu=0 model
        ses = _cluster_se_mean(ys, cl)
        if not np.isfinite(ses) or ses <= 0:
            return np.nan
        return float(np.mean(ys) / ses)

    if G <= 16:
        B = 1 << G
        tstar = np.empty(B, float)
        for mask in range(B):
            w = np.array([1.0 if (mask >> j) & 1 else -1.0 for j in range(G)])
            tstar[mask] = t_from_weights(w)
    else:
        rng = np.random.default_rng(seed)
        tstar = np.empty(reps, float)
        for b in range(reps):
            w = rng.choice((-1.0, 1.0), size=G)
            tstar[b] = t_from_weights(w)
    tstar = tstar[np.isfinite(tstar)]
    if len(tstar) == 0:
        return np.nan, G, mu, t_obs
    if alternative == "less":
        p = (np.sum(tstar <= t_obs) + 1) / (len(tstar) + 1)
    elif alternative == "greater":
        p = (np.sum(tstar >= t_obs) + 1) / (len(tstar) + 1)
    else:
        p = (np.sum(np.abs(tstar) >= abs(t_obs)) + 1) / (len(tstar) + 1)
    return float(p), G, mu, float(t_obs)


def cluster_signflip_test(df: pd.DataFrame, value_col: str, cluster_col: str,
                          alternative="less", seed=STAGE5_SEED):
    if len(df) == 0 or value_col not in df.columns or cluster_col not in df.columns:
        return np.nan, 0
    cm = df.groupby(cluster_col)[value_col].mean().dropna()
    return signflip_test(cm.values, alternative=alternative, seed=seed), int(len(cm))


def cluster_bootstrap_mean_ci(df: pd.DataFrame, value_col: str, cluster_col: str,
                              reps=BOOTSTRAP_REPS, seed=STAGE5_SEED):
    d = df[[value_col, cluster_col]].dropna()
    clusters = list(d[cluster_col].unique())
    if len(clusters) < 2:
        return (np.nan, np.nan)
    vals = {c: d.loc[d[cluster_col] == c, value_col].to_numpy(float) for c in clusters}
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        chosen = rng.choice(clusters, size=len(clusters), replace=True)
        sample = np.concatenate([vals[c] for c in chosen])
        means[i] = np.mean(sample)
    return tuple(np.quantile(means, [0.025, 0.975]))

def signflip_test(values, alternative="less", reps=RANDOMIZATION_REPS, seed=STAGE5_SEED):
    x = np.asarray(values, float); x = x[np.isfinite(x)]
    n = len(x)
    if n == 0: return np.nan
    obs = float(np.mean(x))
    # Exact for small size; reproducible Monte Carlo otherwise.
    if n <= 16:
        total = 1 << n; stats = np.empty(total)
        for mask in range(total):
            signs = np.array([1.0 if (mask >> j) & 1 else -1.0 for j in range(n)])
            stats[mask] = np.mean(x * signs)
    else:
        rng = np.random.default_rng(seed)
        # Batches avoid creating a huge matrix.
        parts = []
        left = reps
        while left > 0:
            m = min(left, 2000)
            signs = rng.choice((-1.0, 1.0), size=(m, n))
            parts.append((signs * x).mean(axis=1)); left -= m
        stats = np.concatenate(parts)
    if alternative == "less":
        return float((np.sum(stats <= obs) + 1) / (len(stats) + 1))
    if alternative == "greater":
        return float((np.sum(stats >= obs) + 1) / (len(stats) + 1))
    return float((np.sum(np.abs(stats) >= abs(obs)) + 1) / (len(stats) + 1))


def bootstrap_mean_ci(values, reps=BOOTSTRAP_REPS, seed=STAGE5_SEED):
    x = np.asarray(values, float); x = x[np.isfinite(x)]
    if len(x) < 2: return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        means[i] = np.mean(rng.choice(x, size=len(x), replace=True))
    return tuple(np.quantile(means, [0.025, 0.975]))



def _smd(a, b):
    a = pd.Series(a).dropna().to_numpy(float); b = pd.Series(b).dropna().to_numpy(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt((va + vb) / 2.0)
    if not np.isfinite(sp) or sp <= 1e-15:
        return 0.0 if abs(np.mean(a)-np.mean(b)) <= 1e-15 else np.nan
    return float((np.mean(a) - np.mean(b)) / sp)


def matching_balance_table(treat: pd.DataFrame, pool: pd.DataFrame, pairs: pd.DataFrame, L: int):
    rows=[]
    if len(treat) and len(pool):
        rows.append({
            "Window_days":L, "Moment":"BEFORE_matching_vs_pool",
            "N_treatment":len(treat), "N_control":len(pool),
            "Mean_log_PreRV_treat":float(np.log(treat["Pre_RV_mean"]).mean()),
            "Mean_log_PreRV_control":float(pool["log_Pre_RV"].mean()),
            "SMD_log_PreRV":_smd(np.log(treat["Pre_RV_mean"]),pool["log_Pre_RV"]),
            "Mean_D_H_pre_treat":float(treat["D_H_pre"].mean()),
            "Mean_D_H_pre_control":float(pool["D_H_pre_proxy"].mean()),
            "SMD_D_H_pre":_smd(treat["D_H_pre"],pool["D_H_pre_proxy"]),
        })
    if len(pairs):
        rows.append({
            "Window_days":L, "Moment":"AFTER_paired_matching",
            "N_treatment":len(pairs), "N_control":len(pairs),
            "Mean_log_PreRV_treat":float(pairs["Treatment_log_PreRV"].mean()),
            "Mean_log_PreRV_control":float(pairs["Placebo_log_PreRV"].mean()),
            "SMD_log_PreRV":_smd(pairs["Treatment_log_PreRV"],pairs["Placebo_log_PreRV"]),
            "Mean_D_H_pre_treat":float(pairs["Treatment_D_H_pre"].mean()),
            "Mean_D_H_pre_control":float(pairs["Placebo_D_H_pre_actual"].mean()),
            "SMD_D_H_pre":_smd(pairs["Treatment_D_H_pre"],pairs["Placebo_D_H_pre_actual"]),
            "Mean_absdiff_log_PreRV":float(pairs["AbsDiff_log_PreRV"].mean()),
            "Mean_absdiff_D_H_pre":float(pairs["AbsDiff_D_H_pre_actual"].mean()),
            "Frac_same_H_side":float(pairs["Same_H_side_actual"].mean()),
        })
    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# 3) OPTIONAL MACRO CALENDAR: DAILY CLASSIFICATION, NOT INTRADAY ATTRIBUTION
# -----------------------------------------------------------------------------
def find_macro_calendar(explicit_path=None):
    env = os.getenv("XAUUSD_MACRO_CALENDAR_PATH")
    candidates = []
    if explicit_path: candidates.append(Path(explicit_path))
    if env: candidates.append(Path(env))
    candidates += [
        BASE_DIR / "economic_calendar_publication_master.csv",
        BASE_DIR / "economic_calendar_debug.csv",
        BASE_DIR.parent / "economic_calendar_publication_master.csv",
        BASE_DIR.parent / "economic_calendar_debug.csv",
    ]
    for p in candidates:
        if p.exists(): return p
    return None


def load_macro_calendar(path: Path):
    c = pd.read_csv(path)
    date_col = next((x for x in ("date", "Date", "Date", "date") if x in c.columns), None)
    event_col = next((x for x in ("event", "Event", "Event", "event", "Type") if x in c.columns), None)
    if date_col is None or event_col is None:
        raise ValueError(f"Calendar missing recognizable date/event columns: {path}")
    c = c.copy(); c["Date"] = pd.to_datetime(c[date_col], errors="coerce").dt.normalize()
    c["Macro_Event"] = c[event_col].astype(str).str.upper().str.strip()
    c = c.dropna(subset=["Date"])
    c = c[c["Date"] <= STUDY_END_DATE.normalize()]
    c = c[c["Macro_Event"].isin(["FOMC", "CPI"])]
    return c


def macro_jump_analysis(bns: pd.DataFrame, calendar: pd.DataFrame):
    macro_by_date = calendar.groupby("Date")["Macro_Event"].agg(lambda x: "+".join(sorted(set(x))))
    x = bns.copy()
    x["Macro_Event"] = macro_by_date.reindex(x.index)
    x["Macro_Day"] = x["Macro_Event"].notna()
    valid = x["p_BNS_one_sided"].notna()
    y = x.loc[valid]
    a = int((y["Macro_Day"] & y["Jump_BNS_FDR"]).sum())
    b = int((y["Macro_Day"] & ~y["Jump_BNS_FDR"]).sum())
    c = int((~y["Macro_Day"] & y["Jump_BNS_FDR"]).sum())
    d = int((~y["Macro_Day"] & ~y["Jump_BNS_FDR"]).sum())
    if min(a+b, c+d) > 0:
        oratio, p_two = fisher_exact([[a,b],[c,d]], alternative="two-sided")
        _, p_greater = fisher_exact([[a,b],[c,d]], alternative="greater")
    else:
        oratio, p_two, p_greater = np.nan, np.nan, np.nan
    table = pd.DataFrame([{
        "Jump_macro":a, "NoJump_macro":b, "Jump_no_macro":c, "NoJump_no_macro":d,
        "P_jump_given_macro": a/(a+b) if a+b else np.nan,
        "P_jump_given_no_macro": c/(c+d) if c+d else np.nan,
        "OddsRatio":oratio, "Fisher_p_two_sided":p_two,
        "Fisher_p_macro_greater_than":p_greater,
    }])
    return x, table


# -----------------------------------------------------------------------------
# 4) MAIN
# -----------------------------------------------------------------------------
def main(force=False, calendar_path=None):
    with stage_logging(STAGE):
        print("STAGE 5 — temporal and counterfactual test of mechanism Jump -> D_H", flush=True)
        s1 = load_checkpoint("stage1_data")
        s3 = load_checkpoint("stage3_rolling")
        df = s1["df"].copy(); daily = s1["daily"].copy().sort_index()
        rolling = s3["rolling_df"].copy().sort_index()
        input_sha = s1.get("input_sha", "without_sha")
        fp = _fingerprint_stage5(input_sha)
        dates = pd.DatetimeIndex(daily.index).normalize()
        tables = {}

        # ---- Daily formal BNS
        cp_bns = CHECKPOINT_DIR / f"stage5_bns_daily_{fp}.pkl"
        payload_bns = None if force else _load_stage5_cp(cp_bns, fp)
        if payload_bns is not None:
            bns = payload_bns["bns"]
            print(f"[resume] Daily BNS loaded: {len(bns):,} days", flush=True)
        else:
            print("[1/4] Computing formal daily BNS (RV/BV/TQ using actual adjacency)...", flush=True)
            bns = compute_bns_daily(df)
            _save_stage5_cp(cp_bns, {"bns":bns}, fp)
        tables["BNS_Daily_Jump_Test"] = bns.reset_index()

        nvalid = int(bns["p_BNS_one_sided"].notna().sum())
        nfdr = int(bns["Jump_BNS_FDR"].sum())
        nstrict = int(bns["Jump_BNS_p0001"].sum())
        print(f"BNS: valid days={nvalid}; jumps FDR(q={BNS_FDR_Q})={nfdr}; p<0.001={nstrict}")

        # Optional macro data before event study to annotate events.
        cal_path = find_macro_calendar(calendar_path); macro_calendar = None
        if cal_path is not None:
            try:
                macro_calendar = load_macro_calendar(cal_path)
                bns_macro, macro_table = macro_jump_analysis(bns, macro_calendar)
                bns = bns_macro
                tables["Macro_Jump_Contingency"] = macro_table
                tables["Macro_Calendar_Used"] = macro_calendar
                print(f"Macro calendar loaded: {cal_path} ({len(macro_calendar)} FOMC/CPI within the study)")
            except Exception as e:
                print(f"[Macro] calendar found but unusable: {e}")
        else:
            print("[Macro] No calendar found; the event study will still run.")
        tables["BNS_Daily_Jump_Test"] = bns.reset_index()

        # ---- Event studies
        print("[2/4] PRE/POST event study excluding the jump day...", flush=True)
        summaries = []; all_treat=[]; all_placebo=[]; all_pairs=[]; selection_diag_rows=[]; balance_rows=[]
        reset_p_pairs=[]; did_p_pairs=[]
        for L in EVENT_WINDOWS:
            cp_ev = CHECKPOINT_DIR / f"stage5_event_{L}d_{fp}.pkl"
            ev_payload = None if force else _load_stage5_cp(cp_ev, fp)
            if ev_payload is not None:
                treat = ev_payload["treat"]; placebo = ev_payload["placebo"]; pairs = ev_payload["pairs"]
                episodes_df = ev_payload.get("episodes", pd.DataFrame())
                selection_diag = ev_payload.get("selection_diag", {
                    "N_jump_days_FDR": int(bns["Jump_BNS_FDR"].sum()),
                    "N_episodes_descriptive": np.nan,
                    "N_jump_candidates_with_margins": np.nan,
                    "N_selected_nonoverlap": len(treat),
                })
                print(f"  [resume] {L}d: treatment={len(treat)}, pairs={len(pairs)}")
            else:
                selected_pos, jump_positions, episodes_df, selection_diag = select_nonoverlap_jump_positions(bns, dates, L)
                print(
                    f"  {L}d: jump-days={selection_diag['N_jump_days_FDR']}; "
                    f"descriptive episodes={selection_diag['N_episodes_descriptive']}; "
                    f"jump candidates with margins={selection_diag['N_jump_candidates_with_margins']}; "
                    f"maximum-cardinality nonoverlap selection={selection_diag['N_selected_nonoverlap']}"
                )
                rows = Parallel(n_jobs=N_JOBS, backend="loky", verbose=JOBLIB_VERBOSE)(
                    delayed(_event_metrics_one)(p, L, dates, df, daily, bns) for p in selected_pos)
                treat = pd.DataFrame([r for r in rows if r is not None])
                if len(treat):
                    treat = treat[(treat["R2_pre"] >= DFA_EVENT_R2_MIN) & (treat["R2_post"] >= DFA_EVENT_R2_MIN)].copy()
                    if "Macro_Event" in bns.columns:
                        treat["Macro_Event"] = [bns.at[d,"Macro_Event"] if d in bns.index else np.nan for d in treat["Date"]]
                        treat["Macro_Day"] = treat["Macro_Event"].notna()
                placebo_pool = _eligible_placebo_positions(dates, daily, bns, rolling, L, jump_positions)
                matches = match_placebos(treat, placebo_pool, L)
                placebo_rows = Parallel(n_jobs=N_JOBS, backend="loky", verbose=JOBLIB_VERBOSE)(
                    delayed(_event_metrics_one)(int(p), L, dates, df, daily, bns) for p in matches.get("Placebo_Pos", pd.Series(dtype=int)).tolist())
                placebo = pd.DataFrame([r for r in placebo_rows if r is not None])
                if len(placebo):
                    placebo = placebo[(placebo["R2_pre"] >= DFA_EVENT_R2_MIN) & (placebo["R2_post"] >= DFA_EVENT_R2_MIN)].copy()
                # Join using placebo position rather than relying on order after filtering.
                if len(matches) and len(placebo):
                    pmap = placebo.set_index("Pos")
                    pair_rows=[]
                    tmap = treat.set_index("Pos") if len(treat) else pd.DataFrame()
                    for _,m in matches.iterrows():
                        tp=int(m["Treatment_Pos"]); pp=int(m["Placebo_Pos"])
                        if tp not in tmap.index or pp not in pmap.index: continue
                        tr=tmap.loc[tp]; pl=pmap.loc[pp]
                        pair_rows.append({**m.to_dict(),
                            "Treatment_Delta_D_H":float(tr["Delta_D_H"]),
                            "Placebo_Delta_D_H":float(pl["Delta_D_H"]),
                            "DiD_Delta_D_H":float(tr["Delta_D_H"]-pl["Delta_D_H"]),
                            "Treatment_Z_BNS":float(tr["Z_BNS"]),
                            "Placebo_H_pre_actual":float(pl["H_pre"]),
                            "AbsDiff_H_pre_actual":abs(float(tr["H_pre"])-float(pl["H_pre"])),
                            "Placebo_D_H_pre_actual":float(pl["D_H_pre"]),
                            "AbsDiff_D_H_pre_actual":abs(float(tr["D_H_pre"])-float(pl["D_H_pre"])),
                            "Same_H_side_actual":bool((float(tr["H_pre"])>=0.5)==(float(pl["H_pre"])>=0.5)),
                        })
                    pairs=pd.DataFrame(pair_rows)
                else:
                    pairs=pd.DataFrame()
                _save_stage5_cp(cp_ev, {"treat":treat,"placebo":placebo,"pairs":pairs,"episodes":episodes_df,"selection_diag":selection_diag}, fp)

            # PRE/POST matching balance. ALWAYS rebuild the pool for the current
            # horizon so resume does not accidentally reuse local variables
            # from another L. This is diagnostic only and does not change matches.
            try:
                _, _jump_positions_bal = build_jump_episodes(bns, dates)
                _pool_bal = _eligible_placebo_positions(dates, daily, bns, rolling, L, _jump_positions_bal)
                _bal = matching_balance_table(treat, _pool_bal, pairs, L)
                if len(_bal): balance_rows.append(_bal)
            except Exception as _e:
                print(f"  [WARN] Could not construct matching balance {L}d: {_e}")

            if len(episodes_df):
                tables[f"Jump_Episodes_{L}d"] = episodes_df
            selection_diag_rows.append({"Window_days": L, **selection_diag,
                                        "N_treat_valid_R2": len(treat),
                                        "N_pairs_placebo": len(pairs)})

            if len(treat):
                p_reset = signflip_test(treat["Delta_D_H"], alternative="less", seed=STAGE5_SEED+L)
                lo,hi = bootstrap_mean_ci(treat["Delta_D_H"], seed=STAGE5_SEED+L)
                mean_d=float(treat["Delta_D_H"].mean()); med_d=float(treat["Delta_D_H"].median())
                frac_neg=float((treat["Delta_D_H"]<0).mean())
            else:
                p_reset=lo=hi=mean_d=med_d=frac_neg=np.nan
            if len(pairs):
                # Confirmatory DiD: Rademacher wild-cluster bootstrap-t by year.
                # Preserves the event-weighted estimand and is suitable for a moderate
                # number of clusters; event-by-event sign-flip remains only
                # a descriptive sensitivity test.
                p_did_naive = signflip_test(pairs["DiD_Delta_D_H"], alternative="less",
                                            seed=STAGE5_SEED+1000+L)
                p_did, n_did_clusters, _, t_did_wcb = wild_cluster_bootstrap_mean_test(
                    pairs, "DiD_Delta_D_H", "Treatment_Year",
                    alternative="less", seed=STAGE5_SEED+2000+L)
                dlo,dhi = cluster_bootstrap_mean_ci(
                    pairs, "DiD_Delta_D_H", "Treatment_Year",
                    seed=STAGE5_SEED+3000+L)
                did_mean=float(pairs["DiD_Delta_D_H"].mean()); did_med=float(pairs["DiD_Delta_D_H"].median())
            else:
                p_did=p_did_naive=dlo=dhi=did_mean=did_med=np.nan
                n_did_clusters=0
                t_did_wcb=np.nan

            reset_p_pairs.append((f"Reset_DH_{L}d",p_reset))
            did_p_pairs.append((f"DiD_Reset_vs_Placebo_{L}d",p_did))
            summaries.append({
                "Window_pre_post_days":L,
                "N_events_inferential":len(treat), "N_pairs_placebo":len(pairs),
                "Mean_Delta_D_H_jump":mean_d, "Median_Delta_D_H_jump":med_d,
                "Frac_Delta_D_H_negative":frac_neg,
                "Bootstrap95_mean_DH_inf":lo, "Bootstrap95_mean_DH_sup":hi,
                "p_signflip_reset_one_sided":p_reset,
                "Mean_DiD_Delta_D_H":did_mean, "Median_DiD_Delta_D_H":did_med,
                "Bootstrap95_DiD_inf":dlo, "Bootstrap95_DiD_sup":dhi,
                "p_wildcluster_DiD_one_sided":p_did,
                "t_wildcluster_DiD":t_did_wcb,
                "p_eventlevel_signflip_DiD_sensitivity":p_did_naive,
                "N_clusters_year_DiD":n_did_clusters,
            })
            if len(treat):
                tmp=treat.copy(); tmp["Window_pre_post_days"]=L; all_treat.append(tmp)
            if len(placebo):
                tmp=placebo.copy(); tmp["Window_pre_post_days"]=L; all_placebo.append(tmp)
            if len(pairs):
                tmp=pairs.copy(); tmp["Window_pre_post_days"]=L; all_pairs.append(tmp)

        summary = pd.DataFrame(summaries)
        tables["EventSelection_Diagnostics"] = pd.DataFrame(selection_diag_rows)
        # N-07: Legacy p_raw_signflip holds sign-flip p for Treatment rows and
        # wild-cluster p for DiD rows. Preserve the historical sheet/column name.
        fdr_reset = fdr_table_from_pairs(reset_p_pairs,"Stage5_Reset_DH_Events").rename(columns={"p_HAC":"p_raw_signflip"})
        fdr_did = fdr_table_from_pairs(did_p_pairs,"Stage5_DiD_vs_Placebo").rename(columns={"p_HAC":"p_raw_signflip"})
        tables["EventStudy_Summary"] = summary
        tables["EventStudy_FDR"] = pd.concat([fdr_reset,fdr_did],ignore_index=True)
        tables["EventStudy_Jumps_Detail"] = pd.concat(all_treat,ignore_index=True) if all_treat else pd.DataFrame()
        tables["EventStudy_Placebos_Detail"] = pd.concat(all_placebo,ignore_index=True) if all_placebo else pd.DataFrame()
        tables["EventStudy_Pairs_DiD"] = pd.concat(all_pairs,ignore_index=True) if all_pairs else pd.DataFrame()
        tables["Placebo_Balance_PrePost"] = pd.concat(balance_rows,ignore_index=True) if balance_rows else pd.DataFrame()
        if len(tables["EventStudy_Pairs_DiD"]):
            bal = []
            for L, g in tables["EventStudy_Pairs_DiD"].groupby("Window_pre_post_days"):
                bal.append({
                    "Window_days": int(L),
                    "N_pairs": len(g),
                    "Mean_AbsDiff_log_PreRV": float(g["AbsDiff_log_PreRV"].mean()),
                    "Mean_AbsDiff_H_pre_actual": float(g["AbsDiff_H_pre_actual"].mean()),
                    "Median_AbsDiff_H_pre_actual": float(g["AbsDiff_H_pre_actual"].median()),
                    "Mean_AbsDiff_D_H_pre_actual": float(g["AbsDiff_D_H_pre_actual"].mean()),
                    "Frac_same_lado_H": float(g["Same_H_side_actual"].mean()),
                    "Frac_side_constraint_relaxed": float(g["H_side_constraint_relaxed"].mean()),
                    "Frac_spacing_placebo_relaxed": float(g["Placebo_spacing_relaxed"].mean()),
                    "Frac_same_year": float((g["Match_Time_Tier"]=="same_year").mean()),
                })
            tables["Placebo_Matching_Diagnostics"] = pd.DataFrame(bal)

        print("\nEvent study summary:")
        print(tabulate(summary, headers="keys", tablefmt="simple", showindex=False, floatfmt=".5f"))
        print("\nFDR for the two confirmatory Stage 5 families:")
        print(tabulate(tables["EventStudy_FDR"], headers="keys", tablefmt="simple", showindex=False, floatfmt=".5f"))

        # ---- Secondary macro stratification
        print("[3/4] Macro classification and secondary comparison...", flush=True)
        macro_strata=[]
        treat_all=tables["EventStudy_Jumps_Detail"]
        if len(treat_all) and "Macro_Day" in treat_all.columns:
            for L in EVENT_WINDOWS:
                sub=treat_all[treat_all["Window_pre_post_days"]==L]
                a=sub[sub["Macro_Day"]==True]["Delta_D_H"].dropna()
                b=sub[sub["Macro_Day"]==False]["Delta_D_H"].dropna()
                p=np.nan
                if len(a)>=3 and len(b)>=3:
                    try: p=float(mannwhitneyu(a,b,alternative="two-sided").pvalue)
                    except Exception: pass
                macro_strata.append({"Window_days":L,"N_macro":len(a),"N_no_macro":len(b),
                                     "Mean_Delta_DH_macro":a.mean() if len(a) else np.nan,
                                     "Mean_Delta_DH_no_macro":b.mean() if len(b) else np.nan,
                                     "MannWhitney_p_two_sided":p})
        tables["EventStudy_Macro_vs_NonMacro"] = pd.DataFrame(macro_strata)

        # ---- Metadata and independent output
        print("[4/4] Exporting Stage 5 evidence package...", flush=True)
        tables["Design_Amendment_v1_to_v3"] = pd.DataFrame([
            {"Item":"Trigger", "Description":"v1 produced an unusually low number of nonoverlapping events (12 at 30d; 2 at 60d), triggering an algorithm audit rather than a sign/p-value-driven change."},
            {"Item":"Default 1", "Description":"v1 transitively chained overlapping windows. v3 uses exact interval scheduling over ALL eligible BNS-FDR days; episodes remain descriptive only."},
            {"Item":"Default 2", "Description":"v1 did not match baseline D_H_pre. v3 uses robust joint log(PreRV)+D_H_pre distance and audits balance before/after."},
            {"Item":"Default 3", "Description":"v2 averaged DiD by year before sign-flip, changing the weights. v3 uses event-level Rademacher wild-cluster bootstrap-t with annual clusters."},
            {"Item":"Invariants", "Description":"BNS q=0.05, 30/60d windows, event-day exclusion, Delta D_H outcome and DiD<0 contrast remain unchanged."},
            {"Item":"Audit", "Description":"v1 results are neither deleted nor replaced; they must be retained as a record of the mechanical amendment before the v3 run."},
        ])
        meta = pd.DataFrame([
            {"Parameter":"Stage5 version","Value":STAGE5_VERSION},
            {"Parameter":"Pipeline base version","Value":PIPELINE_VERSION},
            {"Parameter":"OHLCV SHA256","Value":input_sha},
            {"Parameter":"BNS FDR q","Value":BNS_FDR_Q},
            {"Parameter":"BNS strict raw p (sensitivity)","Value":BNS_STRICT_RAW_P},
            {"Parameter":"Event windows trading days","Value":str(EVENT_WINDOWS)},
            {"Parameter":"Primary event window","Value":PRIMARY_EVENT_WINDOW},
            {"Parameter":"Jump episode gap days","Value":JUMP_EPISODE_GAP_DAYS},
            {"Parameter":"Event selection","Value":"ALL FDR jump-days; exact max-cardinality non-overlap; tie-break max sum Z_BNS"},
            {"Parameter":"Placebo matching","Value":"same-year/+-1y; robust distance log(PreRV)+D_H_pre; same H-side preferred; no replacement"}, 
            {"Parameter":"Placebo matching pre-RV days","Value":MATCH_PREVOL_DAYS},
            {"Parameter":"DFA R2 minimum","Value":DFA_EVENT_R2_MIN},
            {"Parameter":"Randomization reps","Value":RANDOMIZATION_REPS},
            {"Parameter":"Bootstrap reps","Value":BOOTSTRAP_REPS},
            {"Parameter":"Wild-cluster bootstrap-t reps","Value":WILD_CLUSTER_REPS},
            {"Parameter":"Design amendment","Value":"v1 retained; v3 corrects outcome-independent mechanical selection/matching/inference defects before rerun"},
            {"Parameter":"Calendar macro","Value":str(cal_path) if cal_path else "NO ENCONTRADO"},
            {"Parameter":"Atribucion macro","Value":"solo date; NO timing intraday"},
            {"Parameter":"Lee-Mykland intraday","Value":"NO ejecutado: requiere timezone/sesion documentados"},
            {"Parameter":"Data vendor","Value":DATA_VENDOR},
            {"Parameter":"Source timezone","Value":SOURCE_TIMEZONE},
        ])
        tables["Stage5_Parameters"] = meta

        used=set()
        with pd.ExcelWriter(STAGE5_EXCEL,engine="openpyxl") as writer:
            for name,t in tables.items():
                if t is None or len(t)==0:
                    t=pd.DataFrame({"Note":["No data / block unavailable"]})
                t.to_excel(writer,sheet_name=safe_sheet_name(name,used),index=False)
        print(f"[OK] Stage 5 Excel: {STAGE5_EXCEL}")

        final_payload={"bns":bns,"event_summary":summary,"event_fdr":tables["EventStudy_FDR"],
                       "excel_path":str(STAGE5_EXCEL),"fingerprint":fp}
        # Use the standard checkpoint solely to mark the stage; bulky content has its own checkpoints.
        save_checkpoint(STAGE,final_payload)
        mark_stage(5,"complete",f"BNS FDR jumps={nfdr}; event windows={EVENT_WINDOWS}")
        print("\nPRE-SPECIFIED INTERPRETATION:")
        print("  Reset hypothesis supported ONLY if Delta_D_H<0 and, above all, DiD vs placebo<0")
        print("  with consistent inference/FDR and adequate placebo balance.")
        print("  This v3 retains v1 for audit purposes and previously corrected confirmatory selection over all jump days, D_H_pre matching, and wild-cluster bootstrap-t.")


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description="Stage 5: BNS + event study + placebos + macro-day classification")
    p.add_argument("--force",action="store_true",help="recompute BNS/events ignoring Stage 5 checkpoints")
    p.add_argument("--calendar",default=None,help="optional path to economic_calendar_publication_master.csv")
    a=p.parse_args(); main(force=a.force, calendar_path=a.calendar)
