# -*- coding: utf-8 -*-
"""
STAGE 8 — Selective ablation of XAUUSD temporal organization.

Question
--------
Which type of temporal organization must be preserved to reproduce simultaneously:
  A) the global multifractal amplitude (MF-DFA h-range), and
  B) the general contraction of D_H=|H-0.5| on the frozen Treatment + Placebo
     dates at the 30-trading-day horizon?

This stage does NOT attempt to rescue Jump -> reset. The Treatment-Placebo
contrast remains only a negative diagnostic of jump specificity because
Stage 7C already showed that a GARCH-t+jump DGP reproduces that differential.

Pre-specified ablations / benchmarks
------------------------------------
S1 Shuffle_All
    Preserves only the marginal return distribution; destroys temporal order.
S2 IAAFT
    Approximately preserves the marginal distribution + power spectrum;
    destroys phases and much of the nonlinear temporal dependence.
S3 SignShuffle_Slot
    Preserves EXACTLY |r_t| at every timestamp (volatility clustering,
    intraday patterns, magnitudes/timing of extremes); shuffles signs within
    each slot. Destroys temporal sign organization and sign-magnitude coupling.
S4 MagnitudeShuffle_Slot
    Preserves the sign sequence and the distribution of |r| by intraday slot,
    but shuffles magnitudes within each slot. Destroys magnitude clustering/
    temporal order while preserving marginal intraday seasonality.
S5 DayBlock_Shuffle
    Permutes entire days only among days with identical slot signatures.
    Preserves all within-day microstructure, including observed extremes/jumps,
    but disrupts interday ordering and thus long-range interday organization.
P1 Seasonal_GARCH_t
    Parametric benchmark with conditional volatility + heavy tails.
P2 Seasonal_GARCH_t_Jump
    P1 + discrete BNS-anchored jumps, with intensity fixed by the real BNS rate.
P3 Seasonal_FIGARCH_t
    Parametric benchmark with long-memory volatility + heavy tails.

Primary endpoints (both at 15m and 30m)
---------------------------------------
1) MFDFA_h_range = max_q h(q)-min_q h(q).
2) Pooled_MeanDeltaD_30d = mean Delta_D_H pooled across the Treatment and
   Placebo dates frozen in Stage 5 v3. It is intentionally GENERAL, not
   jump-specific.

Secondary endpoints: MF-DFA Delta_alpha, pooled Oldham,
pooled log(SDpost/SDpre), Treatment MeanDelta, Placebo MeanDelta,
and Treatment-Placebo.

Interpretation rule
-------------------
A mechanism is described only as "compatible with the primary endpoints"
(NOT "proven sufficient") if the original lies within the central 95% of its
surrogate distribution and is not rejected after BH-FDR for MFDFA_h_range
and Pooled_MeanDeltaD at BOTH frequencies. Non-rejection does not prove
statistical equivalence or causality.

If IAAFT fails but SignShuffle_Slot is compatible, the magnitude/volatility
organization preserved by |r_t| is a candidate explanation of the residual.
If DayBlock_Shuffle fails while SignShuffle_Slot passes, the interday order of
magnitudes is necessary among the tested ablations. If MagnitudeShuffle_Slot
fails while SignShuffle_Slot passes, temporal magnitude clustering is necessary.
If FIGARCH-t passes while GARCH-t(+jump) fails, long-memory volatility is a
candidate mechanism. If none passes, residual structure remains unexplained
by the tested classes.

Execution
---------
Place next to config.py and checkpoints/ (the package includes the Stage 7 helper):

python stage8_temporal_ablation.py \
  --stage5-excel ".../stage5_mechanism_v3_results.xlsx"

The run can resume by mechanism/frequency. Do not use --force to resume.
"""
from __future__ import annotations

from config import *
import stage7_structural_discrimination as e7
from stage7_structural_discrimination import (
    _make_frequency_data, estimate_seasonality, deseasonalized_returns,
    fit_model, simulate_model, _slot_minutes, _garch_h, _draw_z,
    _geometry_from_arrays, _file_sig
)

import argparse
import hashlib
import json
import math
import re
import os
import platform
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

STAGE8_VERSION = "XAUUSD_STAGE8_TEMPORAL_ABLATION_v1_2026-09-12"
OUTDIR = OUTPUT_DIR / "stage8"
CPDIR = CHECKPOINT_DIR / "stage8"
OUTDIR.mkdir(parents=True, exist_ok=True)
CPDIR.mkdir(parents=True, exist_ok=True)

FREQUENCIES = (15, 30)
PRIMARY_HORIZON = 30
ALPHA = 0.05
REPS = int(os.getenv("XAUUSD_STAGE8_REPS", "199"))
BATCH = int(os.getenv("XAUUSD_STAGE8_BATCH", "4"))
MIN_PAIR_FRACTION = float(os.getenv("XAUUSD_STAGE8_MIN_PAIR_FRACTION", "0.80"))
RNG_BASE = RANDOM_SEED + 880_000
RUN_TAG = "UNSET"

MECHANISMS = (
    "S1_Shuffle_All",
    "S2_IAAFT",
    "S3_SignShuffle_Slot",
    "S4_MagnitudeShuffle_Slot",
    "S5_DayBlock_Shuffle",
    "P1_Seasonal_GARCH_t",
    "P2_Seasonal_GARCH_t_Jump",
    "P3_Seasonal_FIGARCH_t",
)
PRIMARY_ENDPOINTS = ("MFDFA_h_range", "Pooled_MeanDeltaD_30d")


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) % 1_000_000_007


def _cp(mech, freq):
    safe = mech.replace("/", "_")
    return CPDIR / f"stage8_{RUN_TAG}_{safe}_{freq}m.pkl"


def _normalize_dates(s):
    # N-06 fix: recognize Excel serial dates BEFORE pandas interprets integers as epoch nanoseconds.
    # ISO strings and datetime values retain their prior parsing path.
    values = pd.Series(s, copy=True)
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce").dt.normalize()
    numeric = pd.to_numeric(values, errors="coerce")
    numeric_values = values.map(lambda v: isinstance(v, (int, float, np.integer, np.floating))
                                and not isinstance(v, (bool, np.bool_)))
    numeric_strings = values.map(lambda v: isinstance(v, str) and
                                 bool(re.fullmatch(r"\d{4,6}(?:\.\d+)?", v.strip())))
    excel_serial = numeric.notna() & numeric.between(10000, 90000) & (numeric_values | numeric_strings)
    # Other numeric date values must not silently become timestamps in 1970.
    ambiguous_numeric = numeric.notna() & numeric_values & ~excel_serial
    if ambiguous_numeric.any():
        raise ValueError("Date column contains unsupported numeric dates; expected ISO/datetime or Excel serial 10000..90000")
    parsed = pd.to_datetime(values.mask(excel_serial), errors="coerce")
    if excel_serial.any():
        parsed.loc[excel_serial] = pd.to_datetime(
            numeric.loc[excel_serial], unit="D", origin="1899-12-30", errors="coerce")
    return pd.to_datetime(parsed).dt.normalize()


def load_pairs(path):
    p = pd.read_excel(path, sheet_name="EventStudy_Pairs_DiD")
    need = {"Window_pre_post_days", "Treatment_Date", "Placebo_Date"}
    miss = need - set(p.columns)
    if miss:
        raise RuntimeError(f"Missing columns in EventStudy_Pairs_DiD: {sorted(miss)}")
    p["Treatment_Date"] = _normalize_dates(p["Treatment_Date"])
    p["Placebo_Date"] = _normalize_dates(p["Placebo_Date"])
    return p[p["Window_pre_post_days"] == PRIMARY_HORIZON].dropna(subset=["Treatment_Date", "Placebo_Date"]).copy()


def build_window_specs(valid_index, pairs, L=PRIMARY_HORIZON):
    idx = pd.DatetimeIndex(valid_index)
    days = idx.normalize()
    unique_days = pd.DatetimeIndex(sorted(pd.unique(days)))
    starts = {}; ends = {}
    for d in unique_days:
        loc = np.flatnonzero(days == d)
        starts[pd.Timestamp(d)] = int(loc[0]); ends[pd.Timestamp(d)] = int(loc[-1] + 1)
    pos = {pd.Timestamp(d): i for i, d in enumerate(unique_days)}

    def one(d):
        d = pd.Timestamp(d).normalize()
        if d not in pos: return None
        j = pos[d]
        if j < L or j + L >= len(unique_days): return None
        pre_days = unique_days[j-L:j]
        post_days = unique_days[j+1:j+1+L]
        return (starts[pd.Timestamp(pre_days[0])], ends[pd.Timestamp(pre_days[-1])],
                starts[pd.Timestamp(post_days[0])], ends[pd.Timestamp(post_days[-1])])

    specs=[]
    for _, r in pairs.iterrows():
        t=one(r["Treatment_Date"]); c=one(r["Placebo_Date"])
        if t is not None and c is not None:
            specs.append({"Treatment_Date":pd.Timestamp(r["Treatment_Date"]),
                          "Placebo_Date":pd.Timestamp(r["Placebo_Date"]),
                          "T":t, "C":c})
    return specs


def _event_D(x, spec):
    a,b,c,d = spec
    hp,rp,_,_ = dfa(x[a:b]); hq,rq,_,_ = dfa(x[c:d])
    if not all(np.isfinite([hp,rp,hq,rq])): return None
    if rp < DFA_R2_MIN or rq < DFA_R2_MIN: return None
    dp=abs(float(hp)-.5); dq=abs(float(hq)-.5)
    return dp,dq,dq-dp,float(rp),float(rq)


def event_statistics(x, specs, min_pairs):
    Tpre=[]; Tpost=[]; Tdel=[]; Cpre=[]; Cpost=[]; Cdel=[]
    for s in specs:
        t=_event_D(x,s["T"]); c=_event_D(x,s["C"])
        if t is None or c is None: continue
        Tpre.append(t[0]); Tpost.append(t[1]); Tdel.append(t[2])
        Cpre.append(c[0]); Cpost.append(c[1]); Cdel.append(c[2])
    # N-11: Retain only pairs with valid PRE and POST DFA fits for both roles.
    # Fixed input dates can yield 73-79 valid pairs across historical draws.
    n=len(Tdel)
    if n < min_pairs:
        return None
    Tpre=np.asarray(Tpre); Tpost=np.asarray(Tpost); Tdel=np.asarray(Tdel)
    Cpre=np.asarray(Cpre); Cpost=np.asarray(Cpost); Cdel=np.asarray(Cdel)
    pre=np.r_[Tpre,Cpre]; post=np.r_[Tpost,Cpost]
    geom=_geometry_from_arrays(pre,post)
    return {
        "N_pairs":n,
        "MeanDelta_Treatment":float(np.mean(Tdel)),
        "MeanDelta_Placebo":float(np.mean(Cdel)),
        "Mean_TminusP":float(np.mean(Tdel-Cdel)),
        "Pooled_MeanDeltaD_30d":float(np.mean(np.r_[Tdel,Cdel])),
        "Pooled_Oldham_30d":float(geom["Oldham"]),
        "Pooled_Log_SDratio_30d":float(geom["Log_SDratio"]),
        "Pooled_Corr_Dpre_DeltaD_30d":float(geom["Corr_Dpre_DeltaD"]),
    }


def mf_statistics(x):
    mf=mf_dfa(x)
    if mf is None: return None
    hr=mfdfa_range(mf)
    aa=mf["alpha"].dropna().to_numpy(float) if "alpha" in mf else np.array([])
    da=float(np.max(aa)-np.min(aa)) if len(aa)>=2 else np.nan
    return {"MFDFA_h_range":float(hr), "MFDFA_Delta_alpha":da}, mf


def all_statistics(x, specs, min_pairs):
    ev=event_statistics(x,specs,min_pairs)
    if ev is None: return None
    mf,_=mf_statistics(x)
    if mf is None: return None
    out={**mf,**ev}
    # Simple magnitude/sign dependence diagnostics.
    if len(x)>2:
        out["AbsRet_ACF1"] = float(np.corrcoef(np.abs(x[:-1]),np.abs(x[1:]))[0,1])
        out["Ret_ACF1"] = float(np.corrcoef(x[:-1],x[1:])[0,1])
    else:
        out["AbsRet_ACF1"]=np.nan; out["Ret_ACF1"]=np.nan
    return out


def preprocess_structure(df):
    r=pd.to_numeric(df["LogRet"],errors="coerce")
    m=r.notna().to_numpy()
    idx=pd.DatetimeIndex(df.index[m]); x=r[m].to_numpy(float)
    slots=_slot_minutes(idx); days=idx.normalize()

    slot_groups={int(s):np.flatnonzero(slots==s) for s in np.unique(slots)}
    day_positions={}
    day_slots={}
    for d in pd.unique(days):
        p=np.flatnonzero(days==d)
        day_positions[pd.Timestamp(d)] = p
        day_slots[pd.Timestamp(d)] = tuple(slots[p].tolist())
    sig_groups={}
    for d,sig in day_slots.items(): sig_groups.setdefault(sig,[]).append(d)
    # N-13: movable is the share of returns ELIGIBLE for day-block permutation
    # (daily slot-signature group with >=2 days), not the share actually moved.
    # Random shuffling may leave fixed points, including entire unchanged days.
    movable=sum(len(day_positions[d]) for ds in sig_groups.values() if len(ds)>=2 for d in ds)
    return {"x":x,"idx":idx,"slots":slots,"slot_groups":slot_groups,
            "day_positions":day_positions,"sig_groups":sig_groups,
            "dayblock_movable_fraction":movable/max(len(x),1)}


def s_shuffle_all(ctx,rng):
    return rng.permutation(ctx["x"])


def s_iaaft(ctx,rng):
    y,err=iaaft_surrogate(ctx["x"],rng)
    return y,{"IAAFT_error_spectral_rel_L2":float(err)}


def s_signshuffle_slot(ctx,rng):
    x=ctx["x"]; out=np.empty_like(x); mag=np.abs(x); sg=np.sign(x)
    for p in ctx["slot_groups"].values():
        out[p]=mag[p]*rng.permutation(sg[p])
    return out


def s_magnitude_shuffle_slot(ctx,rng):
    x=ctx["x"]; out=np.empty_like(x); mag=np.abs(x); sg=np.sign(x)
    for p in ctx["slot_groups"].values():
        out[p]=sg[p]*rng.permutation(mag[p])
    return out


def s_dayblock(ctx,rng):
    x=ctx["x"]; out=x.copy()
    for ds in ctx["sig_groups"].values():
        if len(ds)<2: continue
        src=list(ds); rng.shuffle(src)
        for target,source in zip(ds,src):
            tp=ctx["day_positions"][target]; sp=ctx["day_positions"][source]
            out[tp]=x[sp]
    return out


def _full_deseasonalized_series(df,factors):
    r=pd.to_numeric(df["LogRet"],errors="coerce"); m=r.notna()
    idx=pd.DatetimeIndex(df.index[m]); x=r[m].to_numpy(float)
    sf=np.array([factors.get(int(s),1.0) for s in _slot_minutes(idx)],float)
    x=x/sf; x=x-np.mean(x)
    return pd.Series(x,index=idx)


def calibrate_jump_marks(df,factors,fit_t,bns,realjump,smoke=False):
    s=_full_deseasonalized_series(df,factors)
    y=s.to_numpy(float)/float(fit_t["scale"])
    p=fit_t["params"]
    h=_garch_h(y,float(p["omega"]),float(p["alpha"]),float(p["beta"]))
    z=y/np.sqrt(np.maximum(h,1e-12))
    tab=pd.DataFrame({"DateTime":s.index,"y":y,"z":z}); tab["Date"]=tab.DateTime.dt.normalize()
    dates=set(pd.DatetimeIndex(realjump["Date"]).normalize())
    marks=[]
    for d,g in tab[tab.Date.isin(dates)].groupby("Date"):
        if len(g):
            j=int(np.nanargmax(np.abs(g.z.to_numpy(float))))
            marks.append(float(g.iloc[j].y))
    min_marks=3 if smoke else 30
    if len(marks)<min_marks: raise RuntimeError(f"Only {len(marks)} BNS marks; minimum={min_marks}")
    valid=bns[pd.to_numeric(bns["p_BNS_one_sided"],errors="coerce").notna()]
    qday=len(realjump)/max(len(valid),1)
    bars=pd.Series(1,index=s.index).groupby(s.index.normalize()).sum()
    med=float(bars.median())
    pbar=1-(1-qday)**(1/max(med,1.0))
    return np.asarray(marks,float),float(pbar),{"N_marks":len(marks),"BNS_day_rate":qday,"median_bars_day":med,"p_jump_bar":pbar}


def simulate_garch_t_jump(fit,n,rng,marks,pbar,burn=900):
    p=fit["params"]; N=n+burn
    z=_draw_z(rng,N,"t",float(p["nu"]))
    hit=rng.random(N)<pbar; jm=np.zeros(N,float)
    if hit.any(): jm[hit]=rng.choice(marks,size=int(hit.sum()),replace=True)
    h=np.empty(N,float); y=np.empty(N,float)
    pers=float(p["alpha"]+p["beta"])
    h[0]=max(float(p["omega"])/max(1-pers,1e-4),1e-8)
    y[0]=math.sqrt(h[0])*z[0]+jm[0]
    for t in range(1,N):
        h[t]=float(p["omega"])+float(p["alpha"])*y[t-1]**2+float(p["beta"])*h[t-1]
        h[t]=max(h[t],1e-10) if np.isfinite(h[t]) else 1e-10
        y[t]=math.sqrt(h[t])*z[t]+jm[t]
    return y[burn:]*float(fit["scale"])


def _two_sided_emp(vals,obs):
    a=np.asarray(vals,float); a=a[np.isfinite(a)]
    if not len(a): return np.nan
    # A-01: empirical two-sided p=min(1, 2*min((r_le+1)/(B+1),
    # (r_ge+1)/(B+1))). With B=199 valid draws, p_min=0.010. An observed
    # BH q=0.020 depends on the actual family/order; it is not a universal floor.
    plo=(np.sum(a<=obs)+1)/(len(a)+1); phi=(np.sum(a>=obs)+1)/(len(a)+1)
    return float(min(1.0,2*min(plo,phi)))


def mechanism_one(mech,rep,ctx,specs,min_pairs,param,rngseed):
    rng=np.random.default_rng(rngseed)
    diag={}
    if mech=="S1_Shuffle_All": y=s_shuffle_all(ctx,rng)
    elif mech=="S2_IAAFT": y,diag=s_iaaft(ctx,rng)
    elif mech=="S3_SignShuffle_Slot": y=s_signshuffle_slot(ctx,rng)
    elif mech=="S4_MagnitudeShuffle_Slot": y=s_magnitude_shuffle_slot(ctx,rng)
    elif mech=="S5_DayBlock_Shuffle": y=s_dayblock(ctx,rng)
    elif mech=="P1_Seasonal_GARCH_t":
        y=simulate_model(param["garch_t"],len(ctx["x"]),rng)*param["sf"]
    elif mech=="P2_Seasonal_GARCH_t_Jump":
        y=simulate_garch_t_jump(param["garch_t"],len(ctx["x"]),rng,param["marks"],param["pbar"])*param["sf"]
    elif mech=="P3_Seasonal_FIGARCH_t":
        y=simulate_model(param["figarch_t"],len(ctx["x"]),rng)*param["sf"]
    else: raise ValueError(mech)
    st=all_statistics(np.asarray(y,float),specs,min_pairs)
    if st is None: return None
    return {"Mechanism":mech,"Replicate":rep+1,**st,**diag}


def run_mechanism(mech,freq,ctx,specs,min_pairs,param,reps,force=False):
    cp=_cp(mech,freq)
    done=pd.read_pickle(cp) if cp.exists() and not force else pd.DataFrame()
    got=set(done.get("Replicate",pd.Series(dtype=int)).astype(int).tolist())
    missing=[i for i in range(reps) if i+1 not in got]
    print(f"  [{mech} {freq}m] completed={len(got)}/{reps}; missing={len(missing)}",flush=True)
    for k in range(0,len(missing),BATCH):
        ids=missing[k:k+BATCH]
        rows=Parallel(n_jobs=min(N_JOBS,len(ids)),backend="loky")(
            delayed(mechanism_one)(mech,i,ctx,specs,min_pairs,param,
                RNG_BASE+freq*1_000_000+_stable_int(mech)+i) for i in ids)
        rows=[r for r in rows if r is not None]
        if rows:
            done=pd.concat([done,pd.DataFrame(rows)],ignore_index=True)
            done=done.drop_duplicates("Replicate",keep="last").sort_values("Replicate")
            pd.to_pickle(done,cp)
        print(f"    checkpoint={len(done)}/{reps}",flush=True)
    return done.reset_index(drop=True)


def summarize_tests(original, surrogates):
    rows=[]
    endpoints=["MFDFA_h_range","Pooled_MeanDeltaD_30d","MFDFA_Delta_alpha",
               "Pooled_Oldham_30d","Pooled_Log_SDratio_30d","Mean_TminusP"]
    for (mech,freq),g in surrogates.groupby(["Mechanism","Frequency_min"]):
        oo=original[original.Frequency_min==freq].iloc[0]
        for ep in endpoints:
            vals=pd.to_numeric(g[ep],errors="coerce").dropna().to_numpy(float)
            obs=float(oo[ep]);
            if not len(vals): continue
            rows.append({
                "Mechanism":mech,"Frequency_min":freq,"Endpoint":ep,"N_surrogates":len(vals),
                "Observed":obs,"Null_mean":float(np.mean(vals)),"Null_median":float(np.median(vals)),
                "Null_q025":float(np.quantile(vals,.025)),"Null_q975":float(np.quantile(vals,.975)),
                "Observed_percentile":float((np.sum(vals<=obs)+0.5)/(len(vals)+1)),
                "p_two_sided":_two_sided_emp(vals,obs),
                "p_lower":float((np.sum(vals<=obs)+1)/(len(vals)+1)),
                "p_upper":float((np.sum(vals>=obs)+1)/(len(vals)+1)),
                "Inside95":bool(np.quantile(vals,.025)<=obs<=np.quantile(vals,.975)),
                "Z_vs_null":float((obs-np.mean(vals))/np.std(vals,ddof=1)) if np.std(vals,ddof=1)>0 else np.nan,
            })
    tests=pd.DataFrame(rows); tests["q_BH"]=np.nan; tests["FDR_Family"]="secondary_descriptive"
    for ep,fam in [("MFDFA_h_range","Primary_MFDFA_h_range_all_mechanisms_freqs"),
                   ("Pooled_MeanDeltaD_30d","Primary_Pooled_MeanDeltaD_all_mechanisms_freqs")]:
        m=tests.Endpoint.eq(ep)
        if m.any():
            tests.loc[m,"q_BH"]=multipletests(tests.loc[m,"p_two_sided"].to_numpy(float),method="fdr_bh")[1]
            tests.loc[m,"FDR_Family"]=fam
    return tests


def adjudicate(tests):
    rows=[]; compat={}
    for mech in MECHANISMS:
        gm=tests[(tests.Mechanism==mech)&tests.Endpoint.isin(PRIMARY_ENDPOINTS)]
        ok=True; reasons=[]
        for freq in FREQUENCIES:
            for ep in PRIMARY_ENDPOINTS:
                z=gm[(gm.Frequency_min==freq)&(gm.Endpoint==ep)]
                if len(z)!=1:
                    ok=False; reasons.append(f"missing {freq}m/{ep}"); continue
                r=z.iloc[0]
                if not (bool(r.Inside95) and float(r.q_BH)>=ALPHA):
                    ok=False; reasons.append(f"reject {freq}m/{ep}")
        compat[mech]=ok
        rows.append({"Decision":f"Compatible_primary::{mech}","Result":bool(ok),
                     "Detail":"; ".join(reasons) if reasons else "Original within 95% and q>=0.05 for both endpoints at 15m and 30m; compatibility, not equivalence."})

    iaaft=compat.get("S2_IAAFT",False); sign=compat.get("S3_SignShuffle_Slot",False)
    mag=compat.get("S4_MagnitudeShuffle_Slot",False); day=compat.get("S5_DayBlock_Shuffle",False)
    g=compat.get("P1_Seasonal_GARCH_t",False); gj=compat.get("P2_Seasonal_GARCH_t_Jump",False); fig=compat.get("P3_Seasonal_FIGARCH_t",False)
    rows += [
        {"Decision":"Linear_marginal_IAAFT_sufficient","Result":iaaft,
         "Detail":"True means only compatibility with both endpoints/frequencies; it does not prove causal sufficiency."},
        {"Decision":"Magnitude_path_with_randomized_signs_compatible","Result":sign,
         "Detail":"If True and IAAFT=False, points to magnitude/volatility structure not captured by linear dependence."},
        {"Decision":"Magnitude_clustering_candidate","Result":bool(sign and not mag),
         "Detail":"SignShuffle preserves |r_t|; MagnitudeShuffle destroys its ordering. A True pattern suggests magnitude order/clustering is necessary among these ablations."},
        {"Decision":"Interday_order_candidate","Result":bool(sign and not day),
         "Detail":"DayBlock preserves intraday structure but disrupts day order. A True pattern suggests interday organization of magnitudes."},
        {"Decision":"Standard_GARCHt_compatible","Result":g,"Detail":"Conditional volatility + Student-t benchmark."},
        {"Decision":"GARCHt_jump_compatible","Result":gj,"Detail":"Conditional volatility + Student-t + BNS-anchored jumps benchmark."},
        {"Decision":"FIGARCHt_compatible","Result":fig,"Detail":"Long-memory volatility + Student-t benchmark."},
        {"Decision":"No_tested_mechanism_jointly_compatible","Result":bool(not any(compat.values())),
         "Detail":"If True, residual structure remains for the tested endpoints; it does not automatically identify its mechanism."},
    ]
    return pd.DataFrame(rows)


def _fitrow(name,freq,fit):
    r={"Model":name,"Frequency_min":freq,"Converged":fit.get("converged"),"N_fit":fit.get("n_fit"),
       "AIC":fit.get("AIC"),"BIC":fit.get("BIC"),"Scale":fit.get("scale")}
    r.update({f"param_{k}":v for k,v in fit.get("params",{}).items()}); return r


def main(stage5_excel=None,stage7c_excel=None,force=False,smoke=False):
    global REPS,RUN_TAG
    if smoke: REPS=min(REPS,3)
    s1=load_checkpoint("stage1_data",strict=not smoke)
    stage5_excel=Path(stage5_excel) if stage5_excel else OUTPUT_DIR/"stage5_mechanism_v3_results.xlsx"
    if not stage5_excel.exists(): raise FileNotFoundError(stage5_excel)
    stage7c_excel=Path(stage7c_excel) if stage7c_excel else OUTPUT_DIR/"stage7c"/"stage7c_garcht_jump_results.xlsx"
    sig={"version":STAGE8_VERSION,"input_sha":s1.get("input_sha","NA"),"stage5":_file_sig(stage5_excel),
         "stage7c":_file_sig(stage7c_excel) if stage7c_excel.exists() else "MISSING",
         "reps":REPS,"horizon":PRIMARY_HORIZON,"q":MF_Q_VALUES,"iaaft_iter":IAAFT_MAX_ITER}
    RUN_TAG=hashlib.sha256(json.dumps(sig,sort_keys=True,default=str).encode()).hexdigest()[:12]
    print("="*100); print(f"STAGE 8 | {STAGE8_VERSION} | RUN_TAG={RUN_TAG} | REPS={REPS}")
    print("[PRE-REG] Temporal ablation; endpoints: MF-DFA h-range + Pooled MeanDeltaD 30d; 15m/30m.")

    pairs=load_pairs(stage5_excel)
    bns=pd.read_excel(stage5_excel,sheet_name="BNS_Daily_Jump_Test"); bns["Date"]=_normalize_dates(bns["Date"])
    realjump=bns[bns["Jump_BNS_FDR"].astype(bool) & pd.to_numeric(bns["p_BNS_one_sided"],errors="coerce").notna()].copy()
    if len(realjump)==0: raise RuntimeError("No BNS-FDR jumps available to calibrate P2")

    original_rows=[]; surrogate_rows=[]; fit_rows=[]; diag_rows=[]; mf_orig_sheets={}
    contexts={}
    for freq in FREQUENCIES:
        df,daily=_make_frequency_data(s1,freq)
        ctx=preprocess_structure(df); specs=build_window_specs(ctx["idx"],pairs,PRIMARY_HORIZON)
        min_pairs=max(3 if smoke else 10,int(math.ceil(MIN_PAIR_FRACTION*len(specs))))
        ost=all_statistics(ctx["x"],specs,min_pairs)
        if ost is None: raise RuntimeError(f"Original {freq}m produced no valid statistics")
        original_rows.append({"Frequency_min":freq,"N_specs":len(specs),**ost})
        mf_orig_sheets[freq]=mf_dfa(ctx["x"])

        factors,stab=estimate_seasonality(df)
        sf=np.array([factors.get(int(s),1.0) for s in ctx["slots"]],float)
        xfit=deseasonalized_returns(df,factors,True)
        print(f"[FIT {freq}m] Seasonal GARCH-t + FIGARCH-t | n={len(xfit):,}")
        gfit=fit_model(xfit,"garch_t"); ffit=fit_model(xfit,"figarch_t")
        marks,pbar,jdiag=calibrate_jump_marks(df,factors,gfit,bns,realjump,smoke=smoke)
        fit_rows += [_fitrow("Seasonal_GARCH_t",freq,gfit),_fitrow("Seasonal_FIGARCH_t",freq,ffit)]
        diag_rows.append({"Frequency_min":freq,"Diagnostic":"DayBlock_movable_fraction","Value":ctx["dayblock_movable_fraction"]})
        for k,v in jdiag.items(): diag_rows.append({"Frequency_min":freq,"Diagnostic":f"Jump_{k}","Value":v})
        param={"garch_t":gfit,"figarch_t":ffit,"sf":sf,"marks":marks,"pbar":pbar}
        contexts[freq]=(ctx,specs,min_pairs,param)

    original=pd.DataFrame(original_rows)
    print("\n[ORIGINAL]"); print(original[["Frequency_min","MFDFA_h_range","Pooled_MeanDeltaD_30d","Mean_TminusP","N_pairs"]].to_string(index=False))

    for freq in FREQUENCIES:
        ctx,specs,min_pairs,param=contexts[freq]
        for mech in MECHANISMS:
            print(f"\n[{freq}m] {mech}")
            rr=run_mechanism(mech,freq,ctx,specs,min_pairs,param,REPS,force=force)
            if len(rr)<max(2,int(.8*REPS)):
                warnings.warn(f"{mech}/{freq}m only {len(rr)}/{REPS} valid replicates")
            rr["Frequency_min"]=freq; surrogate_rows.append(rr)

    sur=pd.concat(surrogate_rows,ignore_index=True)
    tests=summarize_tests(original,sur)
    decisions=adjudicate(tests)

    # Summary by mechanism/frequency.
    summary=sur.groupby(["Mechanism","Frequency_min"]).agg(
        N=("Replicate","count"),
        MF_mean=("MFDFA_h_range","mean"), MF_sd=("MFDFA_h_range","std"),
        Delta_mean=("Pooled_MeanDeltaD_30d","mean"), Delta_sd=("Pooled_MeanDeltaD_30d","std"),
        TminusP_mean=("Mean_TminusP","mean"), AbsRet_ACF1_mean=("AbsRet_ACF1","mean")
    ).reset_index()

    params=pd.DataFrame([
        {"Parameter":"STAGE8_VERSION","Value":STAGE8_VERSION},
        {"Parameter":"RUN_TAG","Value":RUN_TAG},
        {"Parameter":"REPS_per_mechanism_frequency","Value":REPS},
        {"Parameter":"Primary_horizon_days","Value":PRIMARY_HORIZON},
        {"Parameter":"Frequencies","Value":str(FREQUENCIES)},
        {"Parameter":"Primary_endpoints","Value":str(PRIMARY_ENDPOINTS)},
        {"Parameter":"Minimum_pair_fraction","Value":MIN_PAIR_FRACTION},
        {"Parameter":"MF_q_values","Value":str(MF_Q_VALUES)},
        {"Parameter":"IAAFT_max_iter","Value":IAAFT_MAX_ITER},
        {"Parameter":"N_JOBS","Value":N_JOBS},
        {"Parameter":"Python","Value":platform.python_version()},
        {"Parameter":"Stage5_SHA256","Value":_file_sig(stage5_excel)},
        {"Parameter":"Stage7C_SHA256","Value":_file_sig(stage7c_excel) if stage7c_excel.exists() else "MISSING"},
    ])

    outfile=OUTDIR/"stage8_temporal_ablation_results.xlsx"
    with pd.ExcelWriter(outfile,engine="openpyxl") as w:
        original.to_excel(w,sheet_name="Observed_Endpoints",index=False)
        sur.to_excel(w,sheet_name="Surrogate_Replicates",index=False)
        summary.to_excel(w,sheet_name="Mechanism_Summary",index=False)
        tests.to_excel(w,sheet_name="Endpoint_Tests_FDR",index=False)
        decisions.to_excel(w,sheet_name="Preregistered_Decisions",index=False)
        pd.DataFrame(fit_rows).to_excel(w,sheet_name="Parametric_Fits",index=False)
        pd.DataFrame(diag_rows).to_excel(w,sheet_name="Diagnostics",index=False)
        params.to_excel(w,sheet_name="Stage8_Parameters",index=False)
        for freq,mf in mf_orig_sheets.items(): mf.to_excel(w,sheet_name=f"MFDFA_Original_{freq}m",index=False)
        if stage7c_excel.exists():
            try: pd.read_excel(stage7c_excel,sheet_name="Preregistered_Decisions").to_excel(w,sheet_name="Prior_7C_Decisions",index=False)
            except Exception: pass
    print("\nPRE-REGISTERED DECISIONS:"); print(decisions.to_string(index=False))
    print(f"\n[OK] {outfile}")
    return outfile


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage5-excel")
    ap.add_argument("--stage7c-excel")
    ap.add_argument("--force",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    main(a.stage5_excel,a.stage7c_excel,a.force,a.smoke)
