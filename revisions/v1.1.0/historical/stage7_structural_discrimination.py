# -*- coding: utf-8 -*-
"""
STAGE 7 — Structural discrimination of the 30d anomaly in XAUUSD.

Question:
    Which minimal ingredient (intraday periodicity, heavy tails, asymmetry,
    or long memory in volatility) reproduces the local geometry of
    D_H=|H_DFA-0.5| observed around the XAUUSD v3 events/placebos?

IMPORTANT
---------
* This stage does NOT attempt to rescue Jump -> reset. That hypothesis
  was not confirmed.
* M0 addresses a problem detected after Stage 6: the Stage 6 GARCH fit
  used temporal thinning when n>250,000. By default, all models here
  preserve the complete temporal ordering.
* Decision rules are documented in PREREG_STAGE7.md and must not be
  changed after observing the final run.

Place next to config.py and checkpoints/.
Usage:
    python stage7_structural_discrimination.py \
      --stage5-excel "RUTA\\stage5_mechanism_v3_results.xlsx" \
      --stage6-excel "RUTA\\stage6_dh_calibration_results.xlsx"

For a NON-REPORTABLE technical test:
    python stage7_structural_discrimination.py --smoke

Resume by rerunning the same command. Checkpoints by model/frequency/
horizon prevent completed libraries from being repeated.
"""
from __future__ import annotations

from config import *

import argparse
import hashlib
import json
import math
import re
import os
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.signal import lfilter
from statsmodels.stats.multitest import multipletests

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco

STAGE7_VERSION = "XAUUSD_STAGE7_STRUCTDISC_v2_RESUME_SAFE_2026-11-01"
STAGE7_DIR = CHECKPOINT_DIR / "stage7"
STAGE7_DIR.mkdir(parents=True, exist_ok=True)
STAGE7_OUTPUT_DIR = OUTPUT_DIR / "stage7"
STAGE7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# NUMERIC PRE-REGISTRATION
# -----------------------------------------------------------------------------
PRIMARY_HORIZON = 30
SECONDARY_HORIZON = 60
HORIZONS = (30, 60)
FREQUENCIES = (15, 30)
MATCH_PREVOL_DAYS = 20
DFA_R2_STAGE7 = DFA_R2_MIN
ALPHA = 0.05

LIBRARY_N = int(os.getenv("XAUUSD_STAGE7_LIBRARY_N", "800"))
OUTER_MC = int(os.getenv("XAUUSD_STAGE7_OUTER_MC", "10000"))
BLOCK_MC = int(os.getenv("XAUUSD_STAGE7_BLOCK_MC", "3000"))
K_NEAREST = int(os.getenv("XAUUSD_STAGE7_K_NEAREST", "25"))
LIB_BATCH = int(os.getenv("XAUUSD_STAGE7_LIB_BATCH", "24"))
FIGARCH_TRUNC = int(os.getenv("XAUUSD_STAGE7_FIGARCH_TRUNC", "250"))
FIT_MAX_N = int(os.getenv("XAUUSD_STAGE7_FIT_MAX_N", "0"))  # 0=complete temporally ordered series
SEASON_MIN_COUNT = int(os.getenv("XAUUSD_STAGE7_SEASON_MIN_COUNT", "100"))

# Joint endpoints fixed BEFORE the final run.
G_COMPONENTS = ("Mean_DeltaD", "Corr_Dpre_DeltaD", "Oldham", "Log_SDratio")

# M0-M4 form the primary ladder. M5 is an alternative asymmetry sensitivity.
MODEL_SPECS = {
    "M0_GARCH_N_raw": {
        "kind": "garch_n", "seasonal": False, "role": "primary",
        "mechanism": "normal GARCH benchmark, complete temporal order"
    },
    "M1_Seasonal_GARCH_N": {
        "kind": "garch_n", "seasonal": True, "role": "primary",
        "mechanism": "intraday periodicity + GARCH clustering"
    },
    "M2_Seasonal_GARCH_t": {
        "kind": "garch_t", "seasonal": True, "role": "primary",
        "mechanism": "M1 + Student-t tails"
    },
    "M3_Seasonal_EGARCH_t": {
        "kind": "egarch_t", "seasonal": True, "role": "primary",
        "mechanism": "M2 + asymmetric/leverage log-volatility response"
    },
    "M4_Seasonal_FIGARCH_t": {
        "kind": "figarch_t", "seasonal": True, "role": "primary",
        "mechanism": "M2 + fractional long memory in volatility"
    },
    "M5_Seasonal_GJR_t": {
        "kind": "gjr_t", "seasonal": True, "role": "sensitivity",
        "mechanism": "sensitivity: alternative threshold asymmetry to EGARCH"
    },
}
PRIMARY_MODELS = tuple(k for k,v in MODEL_SPECS.items() if v["role"]=="primary")

RNG_BASE = RANDOM_SEED + 700_000
RUN_TAG = "UNSET"

# -----------------------------------------------------------------------------
# UTILITIES
# -----------------------------------------------------------------------------
def _stable_int(text, mod=1_000_000):
    h = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
    return int(h[:14], 16) % mod


def _safe_corr(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y); x=x[m]; y=y[m]
    if len(x)<3 or np.std(x)==0 or np.std(y)==0: return np.nan
    return float(np.corrcoef(x,y)[0,1])


def _robust_scale(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)==0: return 1.0
    med=np.median(x); mad=1.4826*np.median(np.abs(x-med))
    if not np.isfinite(mad) or mad<=1e-12:
        sd=np.std(x,ddof=1) if len(x)>1 else 1.0
        return float(sd if np.isfinite(sd) and sd>1e-12 else 1.0)
    return float(mad)


def _logit(p):
    p=float(np.clip(p,1e-8,1-1e-8)); return math.log(p/(1-p))


def _sigmoid(x):
    if x>=0:
        z=math.exp(-x); return 1/(1+z)
    z=math.exp(x); return z/(1+z)


def _softmax3(a,b):
    z=np.array([a,b,0.0],float); z-=z.max(); e=np.exp(z); return e/e.sum()


def _two_sided_empirical(sim, obs):
    x=np.asarray(sim,float); x=x[np.isfinite(x)]
    if len(x)==0: return np.nan
    center=np.median(x); d=abs(obs-center)
    return float((np.sum(np.abs(x-center)>=d)+1)/(len(x)+1))


def _upper_empirical(sim, obs):
    x=np.asarray(sim,float); x=x[np.isfinite(x)]
    return float((np.sum(x>=obs)+1)/(len(x)+1)) if len(x) else np.nan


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


def _file_sig(path: Path):
    if not path.exists(): return "MISSING"
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def _checkpoint_path(kind, *parts):
    name="__".join([kind]+[str(x) for x in parts]+[RUN_TAG])
    return STAGE7_DIR/f"{name}.pkl"


def _json_checkpoint(kind,*parts):
    name="__".join([kind]+[str(x) for x in parts]+[RUN_TAG])
    return STAGE7_DIR/f"{name}.json"

# -----------------------------------------------------------------------------
# DATA AND INTRADAY PERIODICITY
# -----------------------------------------------------------------------------
def _make_frequency_data(stage1, minutes):
    df15=stage1["df"].copy()
    if minutes==15:
        d=df15.copy()
        rv=by_day(d.dropna(subset=["LogRet"])["LogRet"]).apply(lambda x:np.sqrt(np.sum(np.asarray(x,float)**2)))
        daily=pd.DataFrame({"RV":rv})
        return d,daily
    rule=f"{minutes}min"
    ohlc=resample_ohlc(df15,rule)
    d,daily=realized_daily_from_frequency(ohlc,expected_minutes=minutes)
    return d,daily[["RV"]].copy()


def _slot_minutes(index):
    idx=pd.DatetimeIndex(index)
    return (idx.hour*60+idx.minute).to_numpy(int)


def estimate_seasonality(df, min_count=SEASON_MIN_COUNT):
    r=pd.to_numeric(df["LogRet"],errors="coerce")
    m=r.notna(); rr=r[m].to_numpy(float); slots=_slot_minutes(df.index[m])
    global_med=float(np.median(np.abs(rr)))
    rows=[]; factors={}
    for s in sorted(np.unique(slots)):
        x=np.abs(rr[slots==s]); n=len(x)
        med=float(np.median(x)) if n else np.nan
        f=med/global_med if global_med>0 and n>=min_count else 1.0
        f=float(np.clip(f,0.20,5.0))
        factors[int(s)]=f; rows.append({"Slot_minute":int(s),"N":n,"MedianAbsRet":med,"RawFactor":f})
    # Normalize the weighted RMS of the factor to 1 to separate global scale.
    weights={int(s):int(np.sum(slots==s)) for s in np.unique(slots)}
    rms=math.sqrt(sum(weights[s]*factors[s]**2 for s in factors)/sum(weights.values()))
    for s in factors: factors[s]/=rms
    out=pd.DataFrame(rows); out["Factor"]=[factors[int(s)] for s in out["Slot_minute"]]
    out["HHMM"]=out["Slot_minute"].map(lambda x:f"{x//60:02d}:{x%60:02d}")
    return factors,out


def deseasonalized_returns(df, factors, use_seasonality=True):
    r=pd.to_numeric(df["LogRet"],errors="coerce")
    m=r.notna(); x=r[m].to_numpy(float)
    if use_seasonality:
        slots=_slot_minutes(df.index[m]); sf=np.array([factors.get(int(s),1.0) for s in slots])
        x=x/sf
    x=x[np.isfinite(x)]; x=x-np.mean(x)
    return x

# -----------------------------------------------------------------------------
# LIKELIHOODS AND VOLATILITY MODELS
# -----------------------------------------------------------------------------
@njit(cache=True)
def _garch_h(y, omega, alpha, beta):
    n=len(y); h=np.empty(n); v=np.mean(y*y); h[0]=max(v,1e-8)
    for t in range(1,n):
        h[t]=omega+alpha*y[t-1]*y[t-1]+beta*h[t-1]
        if h[t]<1e-10 or not np.isfinite(h[t]): h[t]=1e-10
    return h

@njit(cache=True)
def _gjr_h(y, omega, alpha, gamma, beta):
    n=len(y); h=np.empty(n); v=np.mean(y*y); h[0]=max(v,1e-8)
    for t in range(1,n):
        e=y[t-1]; a=alpha+(gamma if e<0 else 0.0)
        h[t]=omega+a*e*e+beta*h[t-1]
        if h[t]<1e-10 or not np.isfinite(h[t]): h[t]=1e-10
    return h

@njit(cache=True)
def _egarch_h(y, omega, alpha, gamma, beta, eabs):
    n=len(y); h=np.empty(n); v=np.mean(y*y); h[0]=max(v,1e-8)
    lh=math.log(h[0])
    for t in range(1,n):
        z=y[t-1]/math.sqrt(max(h[t-1],1e-12))
        lh=omega+beta*lh+alpha*(abs(z)-eabs)+gamma*z
        if lh>20: lh=20
        if lh<-20: lh=-20
        h[t]=math.exp(lh)
    return h

@njit(cache=True)
def _sim_garch_core(n,burn,omega,alpha,beta,z):
    N=n+burn; h=np.empty(N); y=np.empty(N)
    h[0]=max(omega/max(1-alpha-beta,1e-4),1e-8); y[0]=math.sqrt(h[0])*z[0]
    for t in range(1,N):
        h[t]=omega+alpha*y[t-1]*y[t-1]+beta*h[t-1]
        if h[t]<1e-10: h[t]=1e-10
        y[t]=math.sqrt(h[t])*z[t]
    return y[burn:]

@njit(cache=True)
def _sim_gjr_core(n,burn,omega,alpha,gamma,beta,z):
    N=n+burn; h=np.empty(N); y=np.empty(N)
    pers=alpha+0.5*gamma+beta
    h[0]=max(omega/max(1-pers,1e-4),1e-8); y[0]=math.sqrt(h[0])*z[0]
    for t in range(1,N):
        e=y[t-1]; a=alpha+(gamma if e<0 else 0.0)
        h[t]=omega+a*e*e+beta*h[t-1]
        if h[t]<1e-10: h[t]=1e-10
        y[t]=math.sqrt(h[t])*z[t]
    return y[burn:]

@njit(cache=True)
def _sim_egarch_core(n,burn,omega,alpha,gamma,beta,eabs,z):
    N=n+burn; h=np.empty(N); y=np.empty(N); lh=omega/max(1-beta,1e-4)
    h[0]=math.exp(min(max(lh,-20),20)); y[0]=math.sqrt(h[0])*z[0]
    for t in range(1,N):
        zp=y[t-1]/math.sqrt(max(h[t-1],1e-12))
        lh=omega+beta*math.log(max(h[t-1],1e-12))+alpha*(abs(zp)-eabs)+gamma*zp
        if lh>20: lh=20
        if lh<-20: lh=-20
        h[t]=math.exp(lh); y[t]=math.sqrt(h[t])*z[t]
    return y[burn:]

@njit(cache=True)
def _sim_figarch_core(n,burn,omega_tilde,lam,z):
    m=len(lam); N=n+burn+m; y=np.zeros(N); h=np.empty(N)
    v=max(omega_tilde/max(1.0-np.sum(lam),1e-4),1e-8)
    for t in range(m):
        h[t]=v; y[t]=math.sqrt(v)*z[t]
    for t in range(m,N):
        s=0.0
        for j in range(m): s += lam[j]*y[t-1-j]*y[t-1-j]
        h[t]=omega_tilde+s
        if h[t]<1e-10: h[t]=1e-10
        y[t]=math.sqrt(h[t])*z[t]
    start=m+burn
    return y[start:start+n]


def _std_t_eabs(nu):
    # E|Z| for standardized t with Var=1.
    logv=math.log(2.0)+0.5*math.log(nu-2.0)+gammaln((nu+1)/2)-math.log(nu-1)-0.5*math.log(math.pi)-gammaln(nu/2)
    return float(math.exp(logv))


def _nll_normal(y,h):
    if not np.all(np.isfinite(h)) or np.any(h<=0): return 1e100
    return 0.5*float(np.sum(np.log(2*math.pi)+np.log(h)+y*y/h))


def _nll_std_t(y,h,nu):
    if nu<=2.02 or not np.all(np.isfinite(h)) or np.any(h<=0): return 1e100
    z=y/np.sqrt(h)
    c=gammaln((nu+1)/2)-gammaln(nu/2)-0.5*math.log(math.pi*(nu-2))
    ll=c-0.5*np.log(h)-((nu+1)/2)*np.log1p(z*z/(nu-2))
    val=-float(np.sum(ll))
    return val if np.isfinite(val) else 1e100


# A-02: FIGARCH coefficients use FIGARCH_TRUNC=250 lags by default.
# This is a truncated implementation; do not change weight alignment.
def _figarch_weights(phi,d,beta,trunc=FIGARCH_TRUNC):
    delta=np.empty(trunc,float); lam=np.empty(trunc,float)
    delta[0]=d; lam[0]=d-beta+phi
    for j in range(2,trunc+1):
        delta[j-1]=((j-1-d)/j)*delta[j-2]
        lam[j-1]=beta*lam[j-2]+delta[j-1]-phi*delta[j-2]
    return lam


def _fit_prepare(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    x=x-np.mean(x); scale=float(np.std(x,ddof=1)); y=x/scale
    if FIT_MAX_N>0 and len(y)>FIT_MAX_N:
        # Preserve continuity: final contiguous block. Never apply temporal thinning.
        y=y[-FIT_MAX_N:]
    return y,scale


def fit_model(x, kind):
    y,scale=_fit_prepare(x); n=len(y)
    if n<2000: raise RuntimeError(f"Too few returns for {kind}: {n}")
    var=float(np.var(y))

    if kind in ("garch_n","garch_t"):
        def unpack(th):
            omega=math.exp(th[0]); rho=.999*_sigmoid(th[1]); share=_sigmoid(th[2]); alpha=rho*share; beta=rho*(1-share)
            nu=2.05+97.95*_sigmoid(th[3]) if kind=="garch_t" else np.nan
            return omega,alpha,beta,nu
        def obj(th):
            omega,a,b,nu=unpack(th); h=_garch_h(y,omega,a,b)
            return _nll_std_t(y,h,nu) if kind=="garch_t" else _nll_normal(y,h)
        t0=[math.log(max(.02*var,1e-4)),_logit(.97/.999),_logit(.08),_logit((8-2.05)/97.95)] if kind=="garch_t" else [math.log(max(.02*var,1e-4)),_logit(.97/.999),_logit(.08)]
        res=minimize(obj,np.array(t0,float),method="L-BFGS-B",options={"maxiter":350,"ftol":1e-9})
        omega,a,b,nu=unpack(res.x)
        pars={"omega":omega,"alpha":a,"beta":b,"nu":nu,"persistence":a+b}
        k=4 if kind=="garch_t" else 3

    elif kind=="gjr_t":
        def unpack(th):
            omega=math.exp(th[0]); rho=.999*_sigmoid(th[1]); shares=_softmax3(th[2],th[3]); a=rho*shares[0]; gamma=2*rho*shares[1]; b=rho*shares[2]; nu=2.05+97.95*_sigmoid(th[4]); return omega,a,gamma,b,nu
        def obj(th):
            omega,a,g,b,nu=unpack(th); h=_gjr_h(y,omega,a,g,b); return _nll_std_t(y,h,nu)
        t0=np.array([math.log(.02),_logit(.97/.999),-1.5,-2.2,_logit((8-2.05)/97.95)])
        res=minimize(obj,t0,method="L-BFGS-B",options={"maxiter":450,"ftol":1e-9})
        omega,a,g,b,nu=unpack(res.x); pars={"omega":omega,"alpha":a,"gamma":g,"beta":b,"nu":nu,"persistence":a+0.5*g+b}; k=5

    elif kind=="egarch_t":
        def unpack(th):
            omega=th[0]; alpha=math.exp(np.clip(th[1],-8,2)); gamma=1.5*math.tanh(th[2]); beta=.999*_sigmoid(th[3]); nu=2.05+97.95*_sigmoid(th[4]); return omega,alpha,gamma,beta,nu
        def obj(th):
            omega,a,g,b,nu=unpack(th); h=_egarch_h(y,omega,a,g,b,_std_t_eabs(nu)); return _nll_std_t(y,h,nu)
        t0=np.array([(1-.97)*math.log(var),math.log(.08),-0.05,_logit(.97/.999),_logit((8-2.05)/97.95)])
        res=minimize(obj,t0,method="L-BFGS-B",options={"maxiter":450,"ftol":1e-9})
        omega,a,g,b,nu=unpack(res.x); pars={"omega":omega,"alpha":a,"gamma":g,"beta":b,"nu":nu,"persistence":b}; k=5

    elif kind=="figarch_t":
        def unpack(th):
            d=.98*_sigmoid(th[0]); phi=((1-d)/2)*_sigmoid(th[1]); beta=(d+phi)*_sigmoid(th[2]); nu=2.05+97.95*_sigmoid(th[3]); return phi,d,beta,nu
        def obj(th):
            phi,d,b,nu=unpack(th); lam=_figarch_weights(phi,d,b)
            if np.any(~np.isfinite(lam)) or np.any(lam< -1e-8) or np.sum(lam)>=.9995: return 1e100
            # Var(y)~1; omega chosen to target unit unconditional variance in the truncated recursion.
            # A-02: Variance targeting on standardized y (Var(y)~1).
            # Stored omega=(1-beta)*max(1-sum(lambda),1e-6), whereas the
            # recursion uses omega/max(1-beta,1e-6). FIGARCH-t uses k=4.
            # GARCH-t also uses k=4; neither is more parsimonious by count.
            omega=(1-b)*max(1-np.sum(lam),1e-6)
            pad=np.full(FIGARCH_TRUNC,var); xshift=np.concatenate([pad,y*y])
            conv=lfilter(lam,[1.0],xshift)
            h=omega/max(1-b,1e-6)+conv[FIGARCH_TRUNC-1:FIGARCH_TRUNC-1+n]
            return _nll_std_t(y,h,nu)
        t0=np.array([_logit(.35/.98),_logit(.5),_logit(.5),_logit((8-2.05)/97.95)])
        res=minimize(obj,t0,method="L-BFGS-B",options={"maxiter":350,"ftol":1e-8})
        phi,d,b,nu=unpack(res.x); lam=_figarch_weights(phi,d,b); omega=(1-b)*max(1-np.sum(lam),1e-6)
        pars={"omega":omega,"phi":phi,"d":d,"beta":b,"nu":nu,"lambda_sum":float(np.sum(lam)),"truncation":FIGARCH_TRUNC}; k=4
    else:
        raise ValueError(kind)

    nll=float(res.fun); return {"kind":kind,"scale":scale,"n_fit":int(n),"converged":bool(res.success),"message":str(res.message),"nll":nll,"AIC":2*k+2*nll,"BIC":k*math.log(n)+2*nll,"params":pars}


def _draw_z(rng,n,dist,nu=None):
    if dist=="normal": return rng.standard_normal(n)
    z=rng.standard_t(float(nu),size=n)*math.sqrt((float(nu)-2)/float(nu)); return z


def simulate_model(fit,n,rng):
    kind=fit["kind"]; p=fit["params"]; burn=800
    dist="normal" if kind=="garch_n" else "t"
    nu=p.get("nu",np.nan); z=_draw_z(rng,n+burn+FIGARCH_TRUNC+10,dist,nu)
    if kind in ("garch_n","garch_t"):
        y=_sim_garch_core(n,burn,p["omega"],p["alpha"],p["beta"],z[:n+burn])
    elif kind=="gjr_t":
        y=_sim_gjr_core(n,burn,p["omega"],p["alpha"],p["gamma"],p["beta"],z[:n+burn])
    elif kind=="egarch_t":
        y=_sim_egarch_core(n,burn,p["omega"],p["alpha"],p["gamma"],p["beta"],_std_t_eabs(p["nu"]),z[:n+burn])
    elif kind=="figarch_t":
        lam=_figarch_weights(p["phi"],p["d"],p["beta"]); omega_t=p["omega"]/max(1-p["beta"],1e-6)
        need=n+burn+len(lam); zz=z[:need]
        y=_sim_figarch_core(n,burn,omega_t,lam,zz)
    else: raise ValueError(kind)
    return np.asarray(y,float)*float(fit["scale"])

# -----------------------------------------------------------------------------
# REAL EVENTS AND TEMPLATES
# -----------------------------------------------------------------------------
def _returns_for_dates(df, dates):
    if len(dates)==0: return np.array([],float), pd.DatetimeIndex([])
    date_set=set(pd.DatetimeIndex(dates).normalize())
    idx=pd.DatetimeIndex(df.index); m=np.array([d in date_set for d in idx.normalize()]) & pd.to_numeric(df["LogRet"],errors="coerce").notna().to_numpy()
    return pd.to_numeric(df.loc[m,"LogRet"],errors="coerce").to_numpy(float), pd.DatetimeIndex(df.index[m])


def event_feature(df,daily,event_date,L):
    valid=df.dropna(subset=["LogRet"])
    dates=pd.DatetimeIndex(sorted(pd.unique(valid.index.normalize())))
    d=pd.Timestamp(event_date).normalize()
    loc=np.where(dates==d)[0]
    if len(loc)!=1: return None
    p=int(loc[0])
    if p<L or p+L>=len(dates): return None
    pre_dates=dates[p-L:p]; post_dates=dates[p+1:p+1+L]; event_dates=dates[p:p+1]
    rpre,tpre=_returns_for_dates(df,pre_dates); rpost,tpost=_returns_for_dates(df,post_dates); rev,tev=_returns_for_dates(df,event_dates)
    Hpre,R2pre,_,_=dfa(rpre); Hpost,R2post,_,_=dfa(rpost)
    if not all(np.isfinite([Hpre,R2pre,Hpost,R2post])): return None
    prv=daily["RV"].reindex(pre_dates).dropna().tail(MATCH_PREVOL_DAYS)
    pre_rv=float(prv.mean()) if len(prv) else np.nan
    return {
        "Date":d,"H_pre":Hpre,"R2_pre":R2pre,"D_pre":abs(Hpre-.5),"Npre":len(rpre),
        "H_post":Hpost,"R2_post":R2post,"D_post":abs(Hpost-.5),"Npost":len(rpost),
        "Delta_D":abs(Hpost-.5)-abs(Hpre-.5),"log_PreRV":math.log(max(pre_rv,1e-15)),
        "pre_slots":_slot_minutes(tpre),"event_slots":_slot_minutes(tev),"post_slots":_slot_minutes(tpost),
        "pre_returns":rpre,"post_returns":rpost,
    }


def load_frozen_pairs(stage5_path):
    p=pd.read_excel(stage5_path,sheet_name="EventStudy_Pairs_DiD")
    p["Treatment_Date"]=_normalize_dates(p["Treatment_Date"]); p["Placebo_Date"]=_normalize_dates(p["Placebo_Date"])
    return p[p["Window_pre_post_days"].isin(HORIZONS)].copy()


def observed_pairs_frequency(pairs,df,daily,minutes):
    rows=[]
    cache={}
    for _,r in pairs.iterrows():
        L=int(r["Window_pre_post_days"]); keyT=(pd.Timestamp(r["Treatment_Date"]),L); keyC=(pd.Timestamp(r["Placebo_Date"]),L)
        if keyT not in cache: cache[keyT]=event_feature(df,daily,*keyT)
        if keyC not in cache: cache[keyC]=event_feature(df,daily,*keyC)
        t=cache[keyT]; c=cache[keyC]
        if t is None or c is None: continue
        if min(t["R2_pre"],t["R2_post"],c["R2_pre"],c["R2_post"])<DFA_R2_STAGE7: continue
        rows.append({
            "Frequency_min":minutes,"Window_days":L,"Treatment_Date":keyT[0],"Placebo_Date":keyC[0],
            "T_D_pre":t["D_pre"],"T_D_post":t["D_post"],"T_Delta":t["Delta_D"],"T_log_PreRV":t["log_PreRV"],
            "C_D_pre":c["D_pre"],"C_D_post":c["D_post"],"C_Delta":c["Delta_D"],"C_log_PreRV":c["log_PreRV"],
            "T_R2_pre":t["R2_pre"],"T_R2_post":t["R2_post"],"C_R2_pre":c["R2_pre"],"C_R2_post":c["R2_post"],
        })
    return pd.DataFrame(rows),cache


def _geometry_from_arrays(pre,post):
    pre=np.asarray(pre,float); post=np.asarray(post,float); d=post-pre; mean=(pre+post)/2
    sdpre=float(np.std(pre,ddof=1)); sdpost=float(np.std(post,ddof=1)); ratio=sdpost/sdpre if sdpre>0 else np.nan
    return {"Mean_DeltaD":float(np.mean(d)),"Corr_Dpre_DeltaD":_safe_corr(pre,d),"Oldham":_safe_corr(mean,d),"Log_SDratio":float(np.log(ratio)) if ratio>0 else np.nan}


def observed_geometry_table(obs):
    rows=[]
    for (freq,L),g in obs.groupby(["Frequency_min","Window_days"]):
        for role in ("Treatment","Placebo"):
            pre=g["T_D_pre" if role=="Treatment" else "C_D_pre"].to_numpy(float)
            post=g["T_D_post" if role=="Treatment" else "C_D_post"].to_numpy(float)
            z=_geometry_from_arrays(pre,post); z.update({"Frequency_min":freq,"Window_days":L,"Group":role,"N":len(pre)}); rows.append(z)
    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# SIMULATED LIBRARIES WITH REAL TEMPLATES
# -----------------------------------------------------------------------------
def _template_pool(cache,pairs,L,factors,seasonal):
    out=[]
    for _,r in pairs[pairs["Window_pre_post_days"]==L].iterrows():
        for role,col in (("T","Treatment_Date"),("C","Placebo_Date")):
            key=(pd.Timestamp(r[col]).normalize(),L); z=cache.get(key)
            if z is None: continue
            sf_pre=np.array([factors.get(int(s),1.0) for s in z["pre_slots"]],float) if seasonal else np.ones(z["Npre"])
            sf_ev=np.array([factors.get(int(s),1.0) for s in z["event_slots"]],float) if seasonal else np.ones(len(z["event_slots"]))
            sf_post=np.array([factors.get(int(s),1.0) for s in z["post_slots"]],float) if seasonal else np.ones(z["Npost"])
            out.append({"role":role,"date":key[0],"sf_pre":sf_pre,"sf_event":sf_ev,"sf_post":sf_post})
    return out


def _pair_features(pre,post):
    Hp,Rp,_,_=dfa(pre); Hq,Rq,_,_=dfa(post)
    if not all(np.isfinite([Hp,Rp,Hq,Rq])): return None
    dpre=abs(Hp-.5); dpost=abs(Hq-.5); prv=float(np.sqrt(np.sum(np.asarray(pre,float)**2)))
    return {"H_pre":Hp,"H_post":Hq,"R2_pre":Rp,"R2_post":Rq,"D_pre":dpre,"D_post":dpost,"Delta_D":dpost-dpre,"log_PreRV":math.log(max(prv,1e-15))}


def generate_library(model_name,fit,L,templates,target_n=LIBRARY_N,force=False):
    """Complete each deterministic candidate ID at most once, including rejected draws.

    Acceptance/rejection rules and RNG seeds are IDENTICAL to the original fresh run.
    A sidecar stores attempted IDs, including unsuccessful candidates; a pickle stores
    accepted draws. Both files are persisted after each existing LIB_BATCH.
    """
    cp=_checkpoint_path("lib",model_name,fit["frequency"],L)
    ledger=cp.with_name(cp.name+".attempted.json")
    if force:
        cp.unlink(missing_ok=True)
        ledger.unlink(missing_ok=True)
    if cp.exists() and not ledger.exists():
        raise RuntimeError(
            f"Legacy Stage 7 library checkpoint without attempted-ID ledger: {cp}. "
            "Its failed candidate IDs cannot be inferred safely. Start in a NEW output directory "
            "instead of silently changing Monte Carlo samples."
        )
    if not ledger.exists():
        # The marker is created BEFORE the first batch, so an interrupted first
        # pickle write cannot be confused with an older, unaudited checkpoint.
        initial=ledger.with_name(ledger.name+".partial")
        initial.write_text(json.dumps({"format":1,"attempted_ids":[]}),encoding="utf-8")
        os.replace(initial,ledger)
    previous=json.loads(ledger.read_text(encoding="utf-8"))
    if previous.get("format") != 1:
        raise RuntimeError(f"Unsupported Stage 7 resume ledger: {ledger}")
    done=pd.read_pickle(cp) if cp.exists() else pd.DataFrame()
    attempted=set(int(i) for i in previous["attempted_ids"])
    if len(done):
        if "Library_ID" not in done.columns:
            raise RuntimeError(f"Malformed Stage 7 library checkpoint: {cp}")
        done=done.drop_duplicates("Library_ID",keep="last").sort_values("Library_ID")
        accepted_ids=set(int(i) for i in done["Library_ID"])
        if not all(1 <= i <= target_n for i in accepted_ids):
            raise RuntimeError(f"Stage 7 library contains candidate IDs outside 1..{target_n}: {cp}")
        # Crash after pickle replacement but before ledger replacement: accepted
        # draws are always known to have been attempted.
        attempted.update(accepted_ids)
    if not all(1 <= i <= target_n for i in attempted):
        raise RuntimeError(f"Stage 7 attempted-ID ledger does not match target_n={target_n}: {ledger}")
    ids=[i for i in range(target_n) if i+1 not in attempted]
    def one(i):
        rng=np.random.default_rng(RNG_BASE+_stable_int(model_name)*1000+fit["frequency"]*100+L*10+i)
        for attempt in range(20):
            tpl=templates[int(rng.integers(0,len(templates)))]
            npre=len(tpl["sf_pre"]); nev=len(tpl["sf_event"]); npost=len(tpl["sf_post"]); n=npre+nev+npost
            base=simulate_model(fit,n,rng); a=0; pre=base[a:a+npre]*tpl["sf_pre"]; a+=npre; a+=nev; post=base[a:a+npost]*tpl["sf_post"]
            z=_pair_features(pre,post)
            if z is not None and z["R2_pre"]>=DFA_R2_STAGE7 and z["R2_post"]>=DFA_R2_STAGE7:
                z.update({"Library_ID":i+1,"Model":model_name,"Frequency_min":fit["frequency"],"Window_days":L}); return z
        return None
    for k in range(0,len(ids),LIB_BATCH):
        batch=ids[k:k+LIB_BATCH]
        rr=Parallel(n_jobs=min(N_JOBS,len(batch)),backend="loky",verbose=JOBLIB_VERBOSE)(delayed(one)(i) for i in batch)
        rr=[x for x in rr if x is not None]
        if rr:
            done=pd.concat([done,pd.DataFrame(rr)],ignore_index=True)
            done=done.drop_duplicates("Library_ID",keep="last").sort_values("Library_ID")
        # Write accepted data first and the ID ledger second. If interrupted
        # between writes, the deterministic IDs missing from the ledger can be
        # retried safely, while accepted IDs are inferred from the pickle.
        partial_cp=cp.with_name(cp.name+".partial")
        pd.to_pickle(done,partial_cp)
        os.replace(partial_cp,cp)
        attempted.update(i+1 for i in batch)
        partial_ledger=ledger.with_name(ledger.name+".partial")
        partial_ledger.write_text(json.dumps({"format":1,"attempted_ids":sorted(attempted)}),encoding="utf-8")
        os.replace(partial_ledger,ledger)
        print(f"    [{model_name} {fit['frequency']}m {L}d] accepted {len(done)}/{target_n}; attempted {len(attempted)}/{target_n}",flush=True)
    if len(attempted)!=target_n:
        raise RuntimeError(f"Stage 7 incomplete library after resume: {len(attempted)}/{target_n}")
    if done.empty:
        raise RuntimeError(f"Stage 7 accepted no valid simulations in {target_n} deterministic draws")
    return done.dropna(subset=["D_pre","D_post","log_PreRV"]).reset_index(drop=True)


# -----------------------------------------------------------------------------
# CONDITIONAL MONTE CARLO AND JOINT TEST
# -----------------------------------------------------------------------------
def _nearest_lists(lib,target_D,target_R,k=K_NEAREST):
    D=lib["D_pre"].to_numpy(float); R=lib["log_PreRV"].to_numpy(float)
    ds=_robust_scale(np.r_[D,target_D]); rs=_robust_scale(np.r_[R,target_R]); kk=min(k,len(lib)); out=[]
    for d,r in zip(target_D,target_R):
        dist=np.abs(D-d)/ds+np.abs(R-r)/rs; out.append(np.argpartition(dist,kk-1)[:kk])
    return out


def geometry_mc(lib,pre_targets,rv_targets,B,seed):
    lib=lib.reset_index(drop=True); rng=np.random.default_rng(seed); near=_nearest_lists(lib,np.asarray(pre_targets,float),np.asarray(rv_targets,float)); rows=[]
    for b in range(B):
        idx=np.array([rng.choice(a) for a in near]); s=lib.iloc[idx]; z=_geometry_from_arrays(s["D_pre"],s["D_post"]); z["MC_ID"]=b+1; rows.append(z)
    return pd.DataFrame(rows)


def joint_discrepancy(mc,obs):
    X=mc[list(G_COMPONENTS)].dropna().to_numpy(float); o=np.array([obs[k] for k in G_COMPONENTS],float)
    if len(X) < 20 or not np.all(np.isfinite(o)):
        base={"T_Mahalanobis":np.nan,"p_Mahalanobis":np.nan,"T_MaxZ":np.nan,"p_MaxZ":np.nan,"N_components_inside95":0,"Adequate":False}
        return base,pd.DataFrame([{"Component":k,"Observed":obs.get(k,np.nan),"Null_mean":np.nan,"Null_q025":np.nan,"Null_q975":np.nan,"p_two_sided":np.nan,"Inside95":False,"Z_abs":np.nan} for k in G_COMPONENTS])
    mu=X.mean(axis=0); cov=np.cov(X,rowvar=False); ridge=max(np.trace(cov)/len(G_COMPONENTS)*1e-6,1e-12); cov=cov+np.eye(len(G_COMPONENTS))*ridge; inv=np.linalg.pinv(cov)
    dif=X-mu; To=float((o-mu)@inv@(o-mu)); Ts=np.einsum("ij,jk,ik->i",dif,inv,dif); pmah=_upper_empirical(Ts,To)
    sd=X.std(axis=0,ddof=1); sd=np.where(sd>1e-12,sd,1.0); zobs=np.abs((o-mu)/sd); zsim=np.max(np.abs((X-mu)/sd),axis=1); tmax=float(np.max(zobs)); pmax=_upper_empirical(zsim,tmax)
    inside=[]; rows=[]
    for j,k in enumerate(G_COMPONENTS):
        q025,q975=np.quantile(X[:,j],[.025,.975]); pin=_two_sided_empirical(X[:,j],o[j]); ok=bool(q025<=o[j]<=q975); inside.append(ok)
        rows.append({"Component":k,"Observed":o[j],"Null_mean":mu[j],"Null_q025":q025,"Null_q975":q975,"p_two_sided":pin,"Inside95":ok,"Z_abs":zobs[j]})
    adequate=bool(pmah>=ALPHA and pmax>=ALPHA and sum(inside)>=3)
    return {"T_Mahalanobis":To,"p_Mahalanobis":pmah,"T_MaxZ":tmax,"p_MaxZ":pmax,"N_components_inside95":int(sum(inside)),"Adequate":adequate},pd.DataFrame(rows)


def run_model_tests(model_name,fit,lib,obs_freq_L,B=OUTER_MC,block=False):
    rows=[]; comps=[]
    for role in ("Treatment","Placebo"):
        precol="T_D_pre" if role=="Treatment" else "C_D_pre"; postcol="T_D_post" if role=="Treatment" else "C_D_post"; rvcol="T_log_PreRV" if role=="Treatment" else "C_log_PreRV"
        pre=obs_freq_L[precol].to_numpy(float); post=obs_freq_L[postcol].to_numpy(float); obs=_geometry_from_arrays(pre,post)
        mc=geometry_mc(lib,pre,obs_freq_L[rvcol].to_numpy(float),B,RNG_BASE+_stable_int(model_name+role)+fit["frequency"]*1000+int(obs_freq_L["Window_days"].iloc[0]))
        jd,cd=joint_discrepancy(mc,obs); base={"Model":model_name,"Frequency_min":fit["frequency"],"Window_days":int(obs_freq_L["Window_days"].iloc[0]),"Group":role,"N_real":len(pre),**obs,**jd}; rows.append(base)
        cd["Model"]=model_name; cd["Frequency_min"]=fit["frequency"]; cd["Window_days"]=base["Window_days"]; cd["Group"]=role; comps.append(cd)
    return pd.DataFrame(rows),pd.concat(comps,ignore_index=True)


def temporal_blocks(obs30):
    x=obs30.sort_values("Treatment_Date").reset_index(drop=True); ids=np.array_split(np.arange(len(x)),4); out=[]
    for b,ii in enumerate(ids,1):
        g=x.iloc[ii].copy(); g["Temporal_Block"]=b; out.append(g)
    return pd.concat(out,ignore_index=True)

# -----------------------------------------------------------------------------
# PRE-REGISTERED DECISIONS
# -----------------------------------------------------------------------------
def adjudicate(test_summary):
    rows=[]
    # Full-sample primary: 15m, 30d, both groups.
    s=test_summary[(test_summary.Frequency_min==15)&(test_summary.Window_days==30)]
    passmap={m: bool(len(s[s.Model==m])==2 and s[s.Model==m]["Adequate"].all()) for m in PRIMARY_MODELS}
    first=next((m for m in PRIMARY_MODELS if passmap[m]),None)
    if first=="M0_GARCH_N_raw": interp="prior anomaly attributable to GARCH calibration/fit; no additional structural evidence"
    elif first=="M1_Seasonal_GARCH_N": interp="intraday periodicity is the minimal sufficient ingredient"
    elif first=="M2_Seasonal_GARCH_t": interp="additional heavy tails are necessary/sufficient within the model ladder"
    elif first=="M3_Seasonal_EGARCH_t": interp="EGARCH asymmetry is the first adequate mechanism within the model ladder"
    elif first=="M4_Seasonal_FIGARCH_t": interp="FIGARCH long-memory volatility is the first adequate mechanism within the model ladder"
    else: interp="no primary model jointly reproduces the 15m-30d geometry"
    rows.append({"Decision":"Minimal_ingredient_15m_30d","Result":first if first else "NONE","Interpretation":interp})

    # Frequency robustness: residual anomaly only if no primary model also passes at 30m.
    s30=test_summary[(test_summary.Frequency_min==30)&(test_summary.Window_days==30)]
    any30=any(bool(len(s30[s30.Model==m])==2 and s30[s30.Model==m]["Adequate"].all()) for m in PRIMARY_MODELS)
    rows.append({"Decision":"Frequency_robust_residual","Result":bool(first is None and not any30),"Interpretation":"residual persists at 15m and 30m" if (first is None and not any30) else "does not meet frequency-robust residual criterion"})
    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main(stage5_excel=None,stage6_excel=None,force=False,smoke=False):
    global LIBRARY_N,OUTER_MC,BLOCK_MC,RUN_TAG
    if smoke:
        LIBRARY_N=min(LIBRARY_N,24); OUTER_MC=min(OUTER_MC,100); BLOCK_MC=min(BLOCK_MC,80)
    s1=load_checkpoint("stage1_data", strict=not smoke)
    stage5_excel=Path(stage5_excel) if stage5_excel else OUTPUT_DIR/"stage5_mechanism_v3_results.xlsx"
    if not stage5_excel.exists(): raise FileNotFoundError(stage5_excel)
    stage6_excel=Path(stage6_excel) if stage6_excel else OUTPUT_DIR/"stage6"/"stage6_dh_calibration_results.xlsx"
    sig={"input_sha":s1.get("input_sha","NA"),"stage5":_file_sig(stage5_excel),"stage6":_file_sig(stage6_excel),"version":STAGE7_VERSION,"lib":LIBRARY_N,"mc":OUTER_MC,"figtrunc":FIGARCH_TRUNC,"fit_max_n":FIT_MAX_N,"season_min_count":SEASON_MIN_COUNT,"models":MODEL_SPECS}
    RUN_TAG=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()[:12]
    print("="*100); print(f"STAGE 7 — structural discrimination | {STAGE7_VERSION} | RUN_TAG={RUN_TAG}"); print(f"Numba={NUMBA_AVAILABLE}; N_JOBS={N_JOBS}; LIBRARY_N={LIBRARY_N}; OUTER_MC={OUTER_MC}")
    print("[AMENDMENT] M0 preserves complete temporal order; it does NOT use Stage 6 thinning.",flush=True)

    pairs=load_frozen_pairs(stage5_excel)
    all_obs=[]; season_tables=[]; fit_rows=[]; test_rows=[]; comp_rows=[]; block_rows=[]; libs_diag=[]

    freqdata={}
    for freq in FREQUENCIES:
        df,daily=_make_frequency_data(s1,freq); factors,stab=estimate_seasonality(df); stab["Frequency_min"]=freq; season_tables.append(stab)
        obs,cache=observed_pairs_frequency(pairs,df,daily,freq); all_obs.append(obs); freqdata[freq]=(df,daily,factors,cache,obs)
        print(f"[Data {freq}m] valid pairs: "+", ".join(f"{L}d={len(obs[obs.Window_days==L])}" for L in HORIZONS),flush=True)

    # Fits by frequency/model.
    fits={}
    for freq in FREQUENCIES:
        df,daily,factors,cache,obs=freqdata[freq]
        for name,spec in MODEL_SPECS.items():
            cp=_json_checkpoint("fit",name,freq)
            if cp.exists() and not force:
                fit=json.loads(cp.read_text(encoding="utf-8"))
            else:
                x=deseasonalized_returns(df,factors,spec["seasonal"])
                print(f"[FIT] {name} @ {freq}m n={len(x):,}",flush=True)
                fit=fit_model(x,spec["kind"]); fit.update({"model":name,"frequency":freq,"seasonal":spec["seasonal"],"mechanism":spec["mechanism"]})
                cp.write_text(json.dumps(fit,indent=2),encoding="utf-8")
            fits[(name,freq)]=fit
            rr={k:v for k,v in fit.items() if k!="params"}; rr.update({f"param_{k}":v for k,v in fit["params"].items()}); fit_rows.append(rr)
            print(f"    converged={fit['converged']} AIC={fit['AIC']:.1f} params={fit['params']}",flush=True)

    # Full-sample libraries and tests.
    for freq in FREQUENCIES:
        df,daily,factors,cache,obs=freqdata[freq]
        for L in HORIZONS:
            op=obs[obs.Window_days==L].copy()
            if len(op)<15:
                warnings.warn(f"Only {len(op)} pairs reales en {freq}m/{L}d; fragile secondary inference.")
            for name,spec in MODEL_SPECS.items():
                fit=fits[(name,freq)]; templates=_template_pool(cache,pairs,L,factors,spec["seasonal"])
                if not templates: raise RuntimeError(f"No templates for {freq}m {L}d")
                lib=generate_library(name,fit,L,templates,LIBRARY_N,force=force)
                libs_diag.append({"Model":name,"Frequency_min":freq,"Window_days":L,"N_library":len(lib),"Dpre_mean":lib.D_pre.mean(),"Dpre_sd":lib.D_pre.std(),"Delta_mean":lib.Delta_D.mean()})
                ts,cs=run_model_tests(name,fit,lib,op,OUTER_MC); test_rows.append(ts); comp_rows.append(cs)

    tests=pd.concat(test_rows,ignore_index=True); comps=pd.concat(comp_rows,ignore_index=True)

    # Chronological blocks: only 15m, 30d, pre-registered secondary endpoint.
    obs15=freqdata[15][4]; bdf=temporal_blocks(obs15[obs15.Window_days==PRIMARY_HORIZON])
    for b,g in bdf.groupby("Temporal_Block"):
        if len(g) < 8:
            print(f"[Blocks] block {b} skipped: n={len(g)} < 8", flush=True)
            continue
        for name,spec in MODEL_SPECS.items():
            fit=fits[(name,15)]; lib=pd.read_pickle(_checkpoint_path("lib",name,15,PRIMARY_HORIZON))
            ts,_=run_model_tests(name,fit,lib,g,BLOCK_MC); ts["Temporal_Block"]=int(b); block_rows.append(ts)
    blocks=pd.concat(block_rows,ignore_index=True) if block_rows else pd.DataFrame()

    decisions=adjudicate(tests)
    obs_all=pd.concat(all_obs,ignore_index=True); geom=observed_geometry_table(obs_all)
    season=pd.concat(season_tables,ignore_index=True); fitsdf=pd.DataFrame(fit_rows); libdiag=pd.DataFrame(libs_diag)

    # Recomputed 15m comparison against original v3 to audit unchanged outcome.
    audit=[]
    p15=obs_all[obs_all.Frequency_min==15]
    for L,g in p15.groupby("Window_days"):
        orig=pairs[pairs.Window_pre_post_days==L]
        mg=g.merge(orig[["Treatment_Date","Placebo_Date","Treatment_D_H_pre","Treatment_Delta_D_H","Placebo_D_H_pre_actual","Placebo_Delta_D_H"]],on=["Treatment_Date","Placebo_Date"],how="left")
        audit.append({"Window_days":L,"N":len(mg),"max_abs_diff_T_Dpre":float(np.nanmax(np.abs(mg.T_D_pre-mg.Treatment_D_H_pre))),"max_abs_diff_T_Delta":float(np.nanmax(np.abs(mg.T_Delta-mg.Treatment_Delta_D_H))),"max_abs_diff_C_Dpre":float(np.nanmax(np.abs(mg.C_D_pre-mg.Placebo_D_H_pre_actual))),"max_abs_diff_C_Delta":float(np.nanmax(np.abs(mg.C_Delta-mg.Placebo_Delta_D_H)))})
    audit=pd.DataFrame(audit)

    # Stage 6 GARCH amendment: documents older fit with thinning vs corrected M0.
    garch_amend=[]
    if stage6_excel.exists():
        try:
            old=pd.read_excel(stage6_excel,sheet_name="GARCH_Fit").iloc[0].to_dict()
            new=fits[("M0_GARCH_N_raw",15)]["params"]
            garch_amend=[
                {"Item":"Stage6_fit_method","Old":"if n>250000: uniform subsampling treated as consecutive","New":"complete temporal order (or a contiguous block only if FIT_MAX_N is explicitly set)"},
                {"Item":"alpha","Old":old.get("alpha",np.nan),"New":new.get("alpha",np.nan)},
                {"Item":"beta","Old":old.get("beta",np.nan),"New":new.get("beta",np.nan)},
                {"Item":"persistence","Old":old.get("alpha_plus_beta",np.nan),"New":new.get("persistence",np.nan)},
            ]
        except Exception as e:
            garch_amend=[{"Item":"Stage6_compare_error","Old":str(e),"New":""}]
    garch_amend=pd.DataFrame(garch_amend)

    params=pd.DataFrame([
        {"Parameter":"STAGE7_VERSION","Value":STAGE7_VERSION},{"Parameter":"RUN_TAG","Value":RUN_TAG},{"Parameter":"LIBRARY_N","Value":LIBRARY_N},{"Parameter":"OUTER_MC","Value":OUTER_MC},{"Parameter":"BLOCK_MC","Value":BLOCK_MC},{"Parameter":"K_NEAREST","Value":K_NEAREST},{"Parameter":"FIGARCH_TRUNC","Value":FIGARCH_TRUNC},{"Parameter":"FIT_MAX_N","Value":FIT_MAX_N},{"Parameter":"NUMBA_AVAILABLE","Value":NUMBA_AVAILABLE},{"Parameter":"Python","Value":platform.python_version()},{"Parameter":"Stage5_SHA256","Value":_file_sig(stage5_excel)},{"Parameter":"Stage6_SHA256","Value":_file_sig(stage6_excel)},
    ])

    out=STAGE7_OUTPUT_DIR/"stage7_structural_discrimination_results.xlsx"
    with pd.ExcelWriter(out,engine="openpyxl") as w:
        geom.to_excel(w,sheet_name="Observed_Geometry",index=False)
        obs_all.to_excel(w,sheet_name="Observed_Pairs_15_30m",index=False)
        audit.to_excel(w,sheet_name="Audit_15m_vs_Stage5",index=False)
        season.to_excel(w,sheet_name="Intraday_Seasonality",index=False)
        fitsdf.to_excel(w,sheet_name="Model_Fits",index=False)
        libdiag.to_excel(w,sheet_name="Library_Diagnostics",index=False)
        tests.to_excel(w,sheet_name="Joint_Model_Tests",index=False)
        comps.to_excel(w,sheet_name="Component_Tests",index=False)
        blocks.to_excel(w,sheet_name="Temporal_Block_Tests",index=False)
        decisions.to_excel(w,sheet_name="Preregistered_Decisions",index=False)
        garch_amend.to_excel(w,sheet_name="Stage6_GARCH_Amendment",index=False)
        params.to_excel(w,sheet_name="Stage7_Parameters",index=False)
    print("\nPRE-REGISTERED DECISIONS:"); print(decisions.to_string(index=False)); print(f"\n[OK] {out}")
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage5-excel",default=None)
    ap.add_argument("--stage6-excel",default=None)
    ap.add_argument("--force",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    main(args.stage5_excel,args.stage6_excel,args.force,args.smoke)
