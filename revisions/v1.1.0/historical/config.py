# -*- coding: utf-8 -*-
"""XAUUSD pipeline configuration and shared utilities.

Designed for Windows / Intel i7-1165G7 (4 cores / 8 threads):
- 4 CPU processes by default.
- BLAS/NumPy limited to 1 thread within each process to avoid oversubscription.
- Checkpoints between stages and granular checkpoints for rolling / surrogates."""
from __future__ import annotations

import os
# IMPORTANT: set BEFORE importing numpy/scipy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys
import json
import hashlib
import datetime as _dt
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.stats.mstats import winsorize
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
import statsmodels.api as sm
import ruptures as rpt
from joblib import Parallel, delayed

# -----------------------------------------------------------------------------
# VERSION / PATHS
# -----------------------------------------------------------------------------
PIPELINE_VERSION = "XAUUSD_AUDIT_PARALLEL_v1_2026-09-06"
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# User-supplied original dataset location (no scientific data are modified).
DATASET_DIR = Path(os.getenv("XAUUSD_DATASET_DIR", str(BASE_DIR / "data")))
OHLCV_PATH = Path(os.getenv("XAUUSD_OHLCV_PATH", str(DATASET_DIR / "OHLCV15MIN.csv")))
USD_PATH = Path(os.getenv("XAUUSD_USD_PATH", str(DATASET_DIR / "DTWEXBGS.csv")))
VIX_PATH = Path(os.getenv("XAUUSD_VIX_PATH", str(DATASET_DIR / "VIXCLS.csv")))
# All generated output stays with the English-language project by default.
OUTPUT_DIR = Path(os.getenv("XAUUSD_OUTPUT_DIR", str(BASE_DIR / "results")))

FIG_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "stage_logs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

FINAL_EXCEL = OUTPUT_DIR / "statistical_results.xlsx"
DAILY_CSV = BASE_DIR / "daily.csv"
ROLLING_CSV = BASE_DIR / "rolling_df.csv"
STATUS_JSON = CHECKPOINT_DIR / "pipeline_status.json"

# -----------------------------------------------------------------------------
# PRE-SPECIFIED PARAMETERS
# -----------------------------------------------------------------------------
STUDY_END_DATE = pd.Timestamp("2026-07-31 23:59:59")
RANDOM_SEED = 42
ROLLING_WINDOWS = (30, 45, 60, 90, 120)
PRIMARY_WINDOW = 60
DFA_R2_MIN = 0.95
EXPECTED_BAR_MINUTES = 15
YZ_MULTIDAY_WINDOW = 22
EXTREME_RETURN_THRESHOLD = 0.0020

PELT_MIN_SIZES = (15, 30, 60, 90)
PELT_PENALTY_MULTIPLIERS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PELT_CLUSTER_TOL_DAYS = 15
PELT_CONSENSUS_SUPPORT = 0.50
MS_SEARCH_REPS = int(os.getenv("XAUUSD_MS_SEARCH_REPS", "20"))

OOS_N_FOLDS = 4
OOS_FIRST_TEST_FRACTION = 0.60
MICROSTRUCTURE_WINDOWS = (60, 90)

MF_Q_VALUES = (-5, -3, -1, 0, 1, 2, 3, 5)
MF_VARIANCE_FLOOR = 1e-12
MF_FLOOR_SENSITIVITY = (1e-10, 1e-12, 1e-14)
N_SURROGATES = int(os.getenv("XAUUSD_N_SURROGATES", "99"))
N_IAAFT_SURROGATES = int(os.getenv("XAUUSD_N_IAAFT_SURROGATES", "39"))
IAAFT_MAX_ITER = 100
IAAFT_CONVERGENCE_TOL = 1e-8
SURROGATE_BATCH_SIZE = 4  # maximum progress lost if interrupted midway through a batch

# The i7-1165G7 CPU has 4 cores / 8 threads; 4 CPU-bound processes are reasonable.
N_JOBS = int(os.getenv("XAUUSD_N_JOBS", "4"))
N_JOBS = max(1, min(N_JOBS, os.cpu_count() or 1))
JOBLIB_VERBOSE = int(os.getenv("XAUUSD_JOBLIB_VERBOSE", "0"))

# Metadata must NOT be invented. DATA_VENDOR and SOURCE_TIMEZONE remain undocumented.
DATA_VENDOR = os.getenv("XAUUSD_DATA_VENDOR", "PENDING_DOCUMENTATION")
SOURCE_TIMEZONE = os.getenv("XAUUSD_SOURCE_TIMEZONE", "PENDING_DOCUMENTATION")
SESSION_DEFINITION = os.getenv(
    "XAUUSD_SESSION_DEFINITION",
    "calendar_day_from_source_file_timestamp"
)

# Per-year DFA figures are expensive/noisy and not needed for every audit run.
SAVE_APPENDIX_DFA_FIGURES = os.getenv("XAUUSD_SAVE_DFA_YEAR_FIGS", "0") == "1"

# LOGGING / CHECKPOINTS
# LOGGING / CHECKPOINTS
# -----------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

@contextmanager
def stage_logging(stage_name: str):
    log_path = LOG_DIR / f"{stage_name}.log"
    original = sys.stdout
    f = open(log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(original, f)
    try:
        print("\n" + "=" * 100, flush=True)
        print(f"[{stage_name}] start: {_dt.datetime.now().isoformat(timespec='seconds')}", flush=True)
        print(f"Pipeline: {PIPELINE_VERSION} | N_JOBS={N_JOBS}", flush=True)
        yield log_path
        print(f"[{stage_name}] end: {_dt.datetime.now().isoformat(timespec='seconds')}", flush=True)
    finally:
        sys.stdout = original
        f.flush(); f.close()


def _source_signature(path: Path):
    try:
        st = path.stat()
        return {"path": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except FileNotFoundError:
        return {"path": str(path), "missing": True}


def _hash_dict(d):
    raw = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def config_fingerprint(scope="all") -> str:
    base1 = {
        "version": PIPELINE_VERSION,
        "ohlcv": _source_signature(OHLCV_PATH),
        "study_end": str(STUDY_END_DATE),
        "expected_bar_minutes": EXPECTED_BAR_MINUTES,
        "yz_multiday_window": YZ_MULTIDAY_WINDOW,
        "extreme_threshold": EXTREME_RETURN_THRESHOLD,
    }
    if scope == "stage1": return _hash_dict(base1)
    base2 = {**base1, "pelt_min_sizes": PELT_MIN_SIZES, "pelt_penalties": PELT_PENALTY_MULTIPLIERS,
             "pelt_tol": PELT_CLUSTER_TOL_DAYS, "pelt_support": PELT_CONSENSUS_SUPPORT,
             "ms_search_reps": MS_SEARCH_REPS, "random_seed": RANDOM_SEED}
    if scope == "stage2": return _hash_dict(base2)
    base3 = {**base2, "rolling_windows": ROLLING_WINDOWS, "primary_window": PRIMARY_WINDOW,
             "dfa_r2_min": DFA_R2_MIN, "oos_folds": OOS_N_FOLDS, "oos_first": OOS_FIRST_TEST_FRACTION,
             "usd": _source_signature(USD_PATH), "vix": _source_signature(VIX_PATH)}
    if scope == "stage3": return _hash_dict(base3)
    base4 = {**base3, "mf_q": MF_Q_VALUES, "mf_floor": MF_VARIANCE_FLOOR,
             "mf_floor_sens": MF_FLOOR_SENSITIVITY, "n_shuffle": N_SURROGATES, "n_iaaft": N_IAAFT_SURROGATES,
             "iaaft_iter": IAAFT_MAX_ITER, "iaaft_tol": IAAFT_CONVERGENCE_TOL,
             "micro_windows": MICROSTRUCTURE_WINDOWS}
    return _hash_dict(base4)

def _infer_scope(name):
    if name.startswith("stage1"): return "stage1"
    if name.startswith("stage2"): return "stage2"
    if name.startswith("stage3"): return "stage3"
    return "stage4"

def rolling_fingerprint():
    return config_fingerprint("stage3")[:12]

def surrogate_fingerprint():
    # Does not include N_SURROGATES/N_IAAFT: permits increases 20->99 and 10->39 while reusing completed work.
    d={"stage3":config_fingerprint("stage3"),"mf_q":MF_Q_VALUES,"mf_floor":MF_VARIANCE_FLOOR,
       "iaaft_iter":IAAFT_MAX_ITER,"iaaft_tol":IAAFT_CONVERGENCE_TOL}
    return _hash_dict(d)[:12]

def save_checkpoint(name: str, payload: dict):
    path = CHECKPOINT_DIR / f"{name}.pkl"
    scope = _infer_scope(name)
    wrapper = {
        "pipeline_version": PIPELINE_VERSION,
        "config_fingerprint": config_fingerprint(scope),
        "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "payload": payload,
    }
    pd.to_pickle(wrapper, path)
    return path


def load_checkpoint(name: str, strict: bool = True) -> dict:
    path = CHECKPOINT_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Required checkpoint does not exist: {path}")
    wrapper = pd.read_pickle(path)
    if strict:
        if wrapper.get("pipeline_version") != PIPELINE_VERSION:
            raise RuntimeError(f"Checkpoint {name} belongs to a different pipeline version.")
        if wrapper.get("config_fingerprint") != config_fingerprint(_infer_scope(name)):
            raise RuntimeError(
                f"Checkpoint {name} no longer matches current data/configuration. "
                "Rerun from the corresponding stage or use --force in the launcher."
            )
    return wrapper["payload"]


def checkpoint_exists(name: str) -> bool:
    return (CHECKPOINT_DIR / f"{name}.pkl").exists()


def save_stage_tables(stage_name: str, tables: dict):
    return save_checkpoint(f"{stage_name}_tables", {"tables": tables})


def load_stage_tables(stage_name: str) -> dict:
    return load_checkpoint(f"{stage_name}_tables")["tables"]


def mark_stage(stage_num: int, status: str, detail: str = ""):
    data = {}
    if STATUS_JSON.exists():
        try:
            data = json.loads(STATUS_JSON.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[str(stage_num)] = {
        "status": status,
        "detail": detail,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "version": PIPELINE_VERSION,
    }
    STATUS_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def file_sha256(path, chunk_size=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

# -----------------------------------------------------------------------------
# SHARED STATISTICS
# -----------------------------------------------------------------------------
def newey_west_corr_pvalue(x, y, maxlags=120):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(maxlags)})
    r = np.corrcoef(x, y)[0, 1]
    return r, model.pvalues[1], model


def fdr_table_from_pairs(pairs, family_name, alpha=0.05):
    if not pairs:
        return pd.DataFrame(columns=["Family", "Test", "p_HAC", "p_adjusted_FDR", "Significant_after_FDR"])
    labels = [lbl for lbl, _ in pairs]
    raw_p = np.asarray([p for _, p in pairs], dtype=float)
    valid = np.isfinite(raw_p)
    out = pd.DataFrame({"Family": family_name, "Test": labels, "p_HAC": raw_p})
    out["p_adjusted_FDR"] = np.nan; out["Significant_after_FDR"] = False
    if valid.any():
        reject, p_adj, _, _ = multipletests(raw_p[valid], alpha=alpha, method="fdr_bh")
        out.loc[valid, "p_adjusted_FDR"] = p_adj
        out.loc[valid, "Significant_after_FDR"] = reject
    return out


def stationarity_report(series, name, regression="c"):
    s = pd.Series(series).dropna().astype(float)
    if len(s) < 30 or s.nunique() < 3:
        return {"Series": name, "N": len(s), "ADF_stat": np.nan, "ADF_p": np.nan,
                "KPSS_stat": np.nan, "KPSS_p": np.nan,
                "ADF_estacionaria(p<0.05)": False, "KPSS_estacionaria(p>0.05)": False}
    if len(s) > 50_000:
        adf_stat, adf_p, *_ = adfuller(s, regression=regression, autolag=None, maxlag=20)
    else:
        adf_stat, adf_p, *_ = adfuller(s, regression=regression, autolag="AIC")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, *_ = kpss(s, regression=regression, nlags="auto")
    return {"Series": name, "N": len(s), "ADF_stat": adf_stat, "ADF_p": adf_p,
            "KPSS_stat": kpss_stat, "KPSS_p": kpss_p,
            "ADF_estacionaria(p<0.05)": bool(adf_p < 0.05),
            "KPSS_estacionaria(p>0.05)": bool(kpss_p > 0.05)}


def robust_discrepancy_check(x, y, name_x, name_y, diff_threshold=0.10, winsor_limits=(0.05,0.05)):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y); x, y = x[mask], y[mask]
    r_p, _ = pearsonr(x, y); r_s, _ = spearmanr(x, y)
    if abs(r_p-r_s) < diff_threshold:
        return None
    xw = np.asarray(winsorize(x, limits=winsor_limits)); yw = np.asarray(winsorize(y, limits=winsor_limits))
    r_pw, p_pw = pearsonr(xw, yw)
    X = sm.add_constant(x)
    huber = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    print(f"  [Robustness] {name_x} vs {name_y}: Pearson={r_p:+.3f}, Spearman={r_s:+.3f}, "
          f"winsor={r_pw:+.3f} (p={p_pw:.4g}), beta_Huber={huber.params[1]:+.4g}", flush=True)
    return {"r_pearson": r_p, "r_spearman": r_s, "r_pearson_winsor": r_pw, "beta_huber": huber.params[1]}


def by_day(series):
    return series.groupby(series.index.normalize())


# C0/N-01: LogOC is the close-to-next-open term and may include session-opening
# movements across a gap; Stage 1 filters LogRet to adjacent bars, not LogOC.
# This implementation is retained unchanged.
def yang_zhang(group):
    n = len(group)
    if n < 3: return np.nan
    k = 0.34/(1.34+(n+1)/(n-1))
    sigma_oc = group["LogOC"].var(); sigma_co = group["LogCO"].var(); sigma_rs = group["RS_term"].mean()
    yz_bar = np.sqrt(np.maximum(sigma_oc+k*sigma_co+(1-k)*sigma_rs, 0))
    return yz_bar*np.sqrt(n)


def yang_zhang_multiday(df_ohlc_daily, window=22):
    o,h,l,c = df_ohlc_daily["Open"],df_ohlc_daily["High"],df_ohlc_daily["Low"],df_ohlc_daily["Close"]
    log_oc = np.log(o/c.shift(1)); log_co = np.log(c/o)
    rs = np.log(h/c)*np.log(h/o)+np.log(l/c)*np.log(l/o)
    n=window; k=0.34/(1.34+(n+1)/(n-1))
    return np.sqrt(np.maximum(log_oc.rolling(n).var()+k*log_co.rolling(n).var()+(1-k)*rs.rolling(n).mean(),0))


# C0/N-02: This function receives values, not timestamps. After excluding
# nonfinite returns it treats the remaining values as successive; unlike
# Stage 5 BNS, it cannot check original timestamp adjacency.
def bipower_variation(x):
    arr=np.asarray(x,dtype=float); arr=arr[np.isfinite(arr)]; n=len(arr)
    if n<2: return np.nan
    return (np.pi/2)*(n/(n-1))*np.sum(np.abs(arr[1:])*np.abs(arr[:-1]))


def annualize_rms(series, annualization_days):
    s=pd.Series(series).dropna().astype(float)
    return np.sqrt(np.mean(np.square(s))*annualization_days)*100 if len(s) else np.nan

# -----------------------------------------------------------------------------
# PELT / MS-AR
# -----------------------------------------------------------------------------
def _pelt_one_base(series_name, s, min_size, multipliers):
    s=pd.Series(s).dropna().astype(float)
    if len(s)<2*min_size: return [], []
    y=s.values; base=np.log(len(y))*np.var(y)
    algo=rpt.Pelt(model="l2", min_size=int(min_size), jump=1).fit(y)
    summary=[]; records=[]
    for mult in multipliers:
        bkps=algo.predict(pen=base*mult)[:-1]
        dates=[s.index[i] for i in bkps if i<len(s)]
        spec=f"{series_name}|min{min_size}|pen{mult:g}"
        summary.append({"Series":series_name,"Min_size_days":min_size,"Multiplicador_penalizacion":mult,
                        "N_changepoints":len(dates),"Dates":", ".join(str(pd.Timestamp(d).date()) for d in dates) if dates else "(ninguno)"})
        records.extend({"Date":pd.Timestamp(d),"Series":series_name,"Min_size_days":min_size,
                        "Multiplicador_penalizacion":mult,"Spec_ID":spec} for d in dates)
    return summary, records


def pelt_multispec_grid_parallel(series_dict, min_sizes=PELT_MIN_SIZES, multipliers=PELT_PENALTY_MULTIPLIERS, n_jobs=N_JOBS):
    tasks=[(name,s,m) for name,s in series_dict.items() for m in min_sizes]
    res=Parallel(n_jobs=n_jobs, backend="loky", verbose=JOBLIB_VERBOSE)(
        delayed(_pelt_one_base)(name,s,m,multipliers) for name,s,m in tasks)
    summary=[]; records=[]
    for a,b in res: summary.extend(a); records.extend(b)
    return pd.DataFrame(summary), pd.DataFrame(records)


def cluster_changepoint_records(records_df, total_specs, series_names, tolerance_days=15, support_threshold=0.50):
    if records_df is None or len(records_df)==0:
        return pd.DataFrame(columns=["Date_consensus","N_detections","N_specs_support","Support_pct","N_series_support","Robust"])
    recs=records_df.sort_values("Date").to_dict("records"); clusters=[]
    for rec in recs:
        d=pd.Timestamp(rec["Date"]); best_idx=None; best_dist=None
        for j,cl in enumerate(clusters):
            center=sorted(cl["dates"])[len(cl["dates"])//2]; dist=abs((d-center).days)
            if dist<=tolerance_days and (best_dist is None or dist<best_dist): best_idx,best_dist=j,dist
        if best_idx is None: clusters.append({"dates":[d],"records":[rec]})
        else: clusters[best_idx]["dates"].append(d); clusters[best_idx]["records"].append(rec)
    rows=[]; n_series_total=len(series_names)
    for cl in clusters:
        ds=sorted(cl["dates"]); center=ds[len(ds)//2]; specs={r["Spec_ID"] for r in cl["records"]}; ss={r["Series"] for r in cl["records"]}
        support=len(specs)/total_specs if total_specs else np.nan
        row={"Date_consensus":center,"Date_min":ds[0],"Date_max":ds[-1],"N_detections":len(cl["records"]),
             "N_specs_support":len(specs),"Support_pct":support,"N_series_support":len(ss),
             "Robust":bool(len(ss)==n_series_total and support>=support_threshold)}
        for sname in series_names:
            row[f"Specs_{sname}"]=len({r["Spec_ID"] for r in cl["records"] if r["Series"]==sname})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["Robust","Support_pct","Date_consensus"],ascending=[False,False,True]).reset_index(drop=True)


def markov_switching_regime(vol_series, ar_order=1):
    s=pd.Series(vol_series).dropna().astype(float)
    np.random.seed(RANDOM_SEED)
    mod=MarkovAutoregression(s,k_regimes=2,order=ar_order,trend="c",switching_variance=True)
    res=mod.fit(disp=False,search_reps=MS_SEARCH_REPS)
    probs=np.asarray(res.smoothed_marginal_probabilities,dtype=float); y=s.iloc[ar_order:].values
    weighted=[]
    for i in range(probs.shape[1]):
        w=probs[:,i]; weighted.append(float(np.sum(w*y)/np.sum(w)))
    high=int(np.argmax(weighted)); p=pd.Series(probs[:,high],index=s.index[ar_order:],name="Prob_Regime_High")
    return res,p,high,weighted


def find_high_regime_episodes(p_series,threshold=0.5,min_duration=10):
    above=(p_series>threshold).values; episodes=[]; i=0; n=len(above)
    while i<n:
        if above[i]:
            j=i
            while j<n and above[j]: j+=1
            if j-i>=min_duration: episodes.append((p_series.index[i],p_series.index[j-1],j-i))
            i=j
        else: i+=1
    return episodes

# -----------------------------------------------------------------------------
# OPTIMIZED DFA: order=1 uses a vectorized closed form equivalent to lstsq.
# -----------------------------------------------------------------------------
def _linear_detrend_variances(segs):
    segs=np.asarray(segs,dtype=float); s=segs.shape[1]
    t=np.arange(s,dtype=float); tc=t-t.mean(); denom=np.dot(tc,tc)
    means=segs.mean(axis=1)
    slopes=((segs-means[:,None])@tc)/denom
    fitted=means[:,None]+slopes[:,None]*tc[None,:]
    return np.mean((segs-fitted)**2,axis=1)


def _segment_variances(profile,s,order=1):
    n_seg=len(profile)//s
    if n_seg<2: return None
    f=profile[:n_seg*s].reshape(n_seg,s); b=profile[len(profile)-n_seg*s:][::-1].reshape(n_seg,s)
    if order==1:
        return np.concatenate([_linear_detrend_variances(f),_linear_detrend_variances(b)])
    t=np.arange(s); A=np.vander(t,order+1)
    cf,*_=np.linalg.lstsq(A,f.T,rcond=None); cb,*_=np.linalg.lstsq(A,b.T,rcond=None)
    rf=f-(A@cf).T; rb=b-(A@cb).T
    return np.concatenate([np.mean(rf**2,axis=1),np.mean(rb**2,axis=1)])


def dfa(x,min_window=10,max_window=None,n_scales=20,order=1):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if n<100: return np.nan,np.nan,None,None
    if max_window is None: max_window=n//4
    scales=np.unique(np.logspace(np.log10(min_window),np.log10(max_window),n_scales).astype(int))
    scales=scales[scales>=max(order+2,min_window)]
    if len(scales)<4: return np.nan,np.nan,None,None
    profile=np.cumsum(x-x.mean()); F=np.full(len(scales),np.nan)
    for i,s in enumerate(scales):
        vars_=_segment_variances(profile,int(s),order)
        if vars_ is not None: F[i]=np.sqrt(np.mean(vars_))
    valid=(F>0)&np.isfinite(F)
    if valid.sum()<4: return np.nan,np.nan,scales,F
    lx=np.log(scales[valid]); ly=np.log(F[valid]); slope,intercept=np.polyfit(lx,ly,1); pred=slope*lx+intercept
    den=np.sum((ly-ly.mean())**2); r2=1-np.sum((ly-pred)**2)/den if den>0 else np.nan
    return slope,r2,scales,F


def dfa_biscale(x,min_window=10,max_window=None,n_scales=32,order=1,min_points_per_segment=6,min_segments_per_scale=4):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if n<200: return None
    if max_window is None: max_window=max(min_window+1,n//min_segments_per_scale)
    scales=np.unique(np.logspace(np.log10(min_window),np.log10(max_window),n_scales).astype(int))
    scales=scales[scales>=max(order+2,min_window)]
    if len(scales)<2*min_points_per_segment: return None
    profile=np.cumsum(x-x.mean()); F=np.full(len(scales),np.nan)
    for i,s in enumerate(scales):
        vars_=_segment_variances(profile,int(s),order)
        if vars_ is not None and (n//s)>=min_segments_per_scale: F[i]=np.sqrt(np.mean(vars_))
    valid=(F>0)&np.isfinite(F); sv,Fv=scales[valid],F[valid]
    if len(sv)<2*min_points_per_segment: return None
    lx,ly=np.log(sv),np.log(Fv); npts=len(lx); m0,b0=np.polyfit(lx,ly,1); p0=m0*lx+b0
    ssr0=max(float(np.sum((ly-p0)**2)),np.finfo(float).tiny); bic0=npts*np.log(ssr0/npts)+2*np.log(npts)
    best=None
    for split in range(min_points_per_segment,npts-min_points_per_segment+1):
        x1,y1=lx[:split],ly[:split]; x2,y2=lx[split:],ly[split:]
        m1,b1=np.polyfit(x1,y1,1); m2,b2=np.polyfit(x2,y2,1); p1=m1*x1+b1; p2=m2*x2+b2
        ssr=max(float(np.sum((y1-p1)**2)+np.sum((y2-p2)**2)),np.finfo(float).tiny); bic2=npts*np.log(ssr/npts)+5*np.log(npts)
        if best is None or bic2<best["bic_two_lines"]:
            def r2(obs,pred):
                den=np.sum((obs-obs.mean())**2); return 1-np.sum((obs-pred)**2)/den if den>0 else np.nan
            best={"alpha_short":m1,"alpha_long":m2,"r2_short":r2(y1,p1),"r2_long":r2(y2,p2),
                  "break_scale_bars":float(np.sqrt(sv[split-1]*sv[split])),"n_short":len(x1),"n_long":len(x2),
                  "ssr_one_line":ssr0,"ssr_two_lines":ssr,"bic_one_line":bic0,"bic_two_lines":bic2,
                  "delta_bic_favor_two_lines":bic0-bic2,"alpha_single":m0,"scales":sv,"F":Fv,"split":split}
    return best

# -----------------------------------------------------------------------------
# PARALLEL ROLLING + PER-WINDOW CHECKPOINTS
# -----------------------------------------------------------------------------
def _rolling_point(i,w,dates,idx_values,logret,yz,rv,bv,jump,min_window_points):
    end_date=dates[i]; start_date=dates[i-w+1]; next_day=end_date+np.timedelta64(1,"D")
    sl=slice(i-w+1,i+1)
    yz_mean=float(np.nanmean(yz[sl])); rv_mean=float(np.nanmean(rv[sl])); bv_mean=float(np.nanmean(bv[sl])); jump_sum=float(np.nansum(jump[sl]))
    a=np.searchsorted(idx_values,start_date,side="left"); b=np.searchsorted(idx_values,next_day,side="left")
    rets=np.asarray(logret[a:b],dtype=float); rets=rets[np.isfinite(rets)]
    if len(rets)>=min_window_points: H,r2,_,_=dfa(rets)
    else: H,r2=np.nan,np.nan
    return end_date,yz_mean,rv_mean,bv_mean,jump_sum,H,r2,len(rets)


def rolling_window_parallel(df,daily,w,min_window_points=500,n_jobs=N_JOBS):
    dates=daily.index.to_numpy(); idx=df.index.values; logret=df["LogRet"].to_numpy(dtype=float)
    yz=daily["Yang_Zhang"].to_numpy(dtype=float); rv=daily["RV"].to_numpy(dtype=float)
    bv=daily["Bipower_Var"].to_numpy(dtype=float); jump=daily["Jump_Component"].to_numpy(dtype=float)
    indices=range(w-1,len(dates))
    rows=Parallel(n_jobs=n_jobs,backend="loky",batch_size="auto",max_nbytes="10M",mmap_mode="r",verbose=JOBLIB_VERBOSE)(
        delayed(_rolling_point)(i,w,dates,idx,logret,yz,rv,bv,jump,min_window_points) for i in indices)
    cols=["Date",f"YZ_{w}d",f"RV_{w}d",f"BV_{w}d",f"Jump_{w}d",f"H_{w}d",f"R2_{w}d",f"Nret_{w}d"]
    return pd.DataFrame(rows,columns=cols).set_index("Date")


def rolling_vol_and_dfa_parallel_resume(df,daily,windows=ROLLING_WINDOWS,n_jobs=N_JOBS):
    pieces=[]
    for w in windows:
        cp=CHECKPOINT_DIR/f"rolling_{w}d_{rolling_fingerprint()}.pkl"
        if cp.exists():
            part=pd.read_pickle(cp)
            print(f"  [resume] rolling {w}d loaded: {len(part):,} rows",flush=True)
        else:
            print(f"  [rolling] computing {w}d with {n_jobs} processes...",flush=True)
            part=rolling_window_parallel(df,daily,w,n_jobs=n_jobs)
            pd.to_pickle(part,cp)
            print(f"  [checkpoint] {cp.name} saved",flush=True)
        pieces.append(part)
    out=pd.concat(pieces,axis=1)
    for w in windows: out[f"D_H_{w}d"]=(out[f"H_{w}d"]-0.5).abs()
    return out

# -----------------------------------------------------------------------------
# MACRO / HAR / OOS
# -----------------------------------------------------------------------------
def load_fred_series(path,rename_to,end_date=None):
    raw=pd.read_csv(path,na_values=["."])
    if "observation_date" not in raw.columns: raise ValueError(f"FRED CSV missing observation_date: {path}")
    raw["observation_date"]=pd.to_datetime(raw["observation_date"]); raw=raw.set_index("observation_date")
    cols=list(raw.columns)
    if not cols: raise ValueError(f"FRED CSV contains no values: {path}")
    s=pd.to_numeric(raw[cols[0]],errors="coerce").rename(rename_to).dropna().sort_index()
    if end_date is not None: s=s[s.index<=end_date]
    return s


def build_har_features(rv_series):
    rv=rv_series.copy(); feat=pd.DataFrame(index=rv.index)
    feat["RV_d"]=rv.shift(1); feat["RV_w"]=rv.shift(1).rolling(5).mean(); feat["RV_m"]=rv.shift(1).rolling(22).mean(); feat["RV_target"]=rv
    return feat.dropna()


# C0/N-04: Purged OOS checks temporal stability of the contemporaneous
# Jump-D_H association; it is NOT a predictive forecasting test.
def purged_walk_forward_corr(data,x_col,y_col,window_days,n_folds=OOS_N_FOLDS,first_test_fraction=OOS_FIRST_TEST_FRACTION):
    d=data[[x_col,y_col]].dropna().copy(); n=len(d); rows=[]
    if n<200: return pd.DataFrame(rows)
    edges=np.linspace(first_test_fraction,1.0,n_folds+1)
    for fold in range(n_folds):
        ts=int(np.floor(edges[fold]*n)); te=n if fold==n_folds-1 else int(np.floor(edges[fold+1]*n)); tr_end=max(0,ts-int(window_days))
        train=d.iloc[:tr_end]; test=d.iloc[ts:te]
        if len(train)<60 or len(test)<30: continue
        rt,pt,_=newey_west_corr_pvalue(train[x_col],train[y_col],maxlags=window_days); rr,pr,_=newey_west_corr_pvalue(test[x_col],test[y_col],maxlags=window_days)
        rows.append({"Fold":fold+1,"Window_days":window_days,"N_train":len(train),"N_purge":ts-tr_end,"N_test":len(test),
                     "Train_end":train.index.max(),"Test_start":test.index.min(),"Test_end":test.index.max(),
                     "r_train":rt,"p_train_HAC":pt,"r_test":rr,"p_test_HAC":pr,"Sign_equal":bool(np.sign(rt)==np.sign(rr))})
    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# PARALLEL RESUMABLE MF-DFA + SHUFFLE / IAAFT
# -----------------------------------------------------------------------------
def mf_dfa(x,q_values=MF_Q_VALUES,min_window=10,max_window=None,n_scales=20,order=1,variance_floor=MF_VARIANCE_FLOOR,min_segments_per_scale=4):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if n<200: return None
    if max_window is None: max_window=max(min_window+1,n//min_segments_per_scale)
    scales=np.unique(np.logspace(np.log10(min_window),np.log10(max_window),n_scales).astype(int)); scales=scales[scales>=max(order+2,min_window)]
    if len(scales)<6: return None
    profile=np.cumsum(x-x.mean()); rows=[]
    for q in q_values:
        Fq=np.full(len(scales),np.nan)
        for i,s in enumerate(scales):
            if n//s<min_segments_per_scale: continue
            vars_=_segment_variances(profile,int(s),order)
            if vars_ is None: continue
            va=np.maximum(vars_,variance_floor)
            Fq[i]=np.exp(0.5*np.mean(np.log(va))) if q==0 else np.mean(va**(q/2.0))**(1.0/q)
        valid=(Fq>0)&np.isfinite(Fq)
        if valid.sum()<5: rows.append({"q":q,"h(q)":np.nan,"R2_hq":np.nan,"N_escalas":int(valid.sum())}); continue
        lx=np.log(scales[valid]); ly=np.log(Fq[valid]); m,b=np.polyfit(lx,ly,1); pred=m*lx+b; den=np.sum((ly-ly.mean())**2)
        rows.append({"q":q,"h(q)":m,"R2_hq":1-np.sum((ly-pred)**2)/den if den>0 else np.nan,"N_escalas":int(valid.sum())})
    out=pd.DataFrame(rows).sort_values("q").reset_index(drop=True); mask=out["h(q)"].notna()
    if mask.sum()>=3:
        qv=out.loc[mask,"q"].to_numpy(float); hv=out.loc[mask,"h(q)"].to_numpy(float); tau=qv*hv-1.0; alpha=np.gradient(tau,qv); f=qv*alpha-tau
        out.loc[mask,"tau(q)"]=tau; out.loc[mask,"alpha"]=alpha; out.loc[mask,"f(alpha)"]=f
    else: out["tau(q)"]=np.nan; out["alpha"]=np.nan; out["f(alpha)"]=np.nan
    return out


def mfdfa_range(result_df):
    vals=result_df["h(q)"].dropna().to_numpy(float)
    return float(vals.max()-vals.min()) if len(vals)>=2 else np.nan


def iaaft_surrogate(x,rng,max_iter=IAAFT_MAX_ITER,tol=IAAFT_CONVERGENCE_TOL):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if len(x)<8: return x.copy(),np.nan
    sx=np.sort(x); target=np.abs(np.fft.rfft(x)); denom=np.linalg.norm(target); y=rng.permutation(x); prev=np.inf; err=np.nan
    for _ in range(max_iter):
        Y=np.fft.rfft(y); phases=np.exp(1j*np.angle(Y)); ys=np.fft.irfft(target*phases,n=len(x)); order=np.argsort(ys,kind="mergesort"); ynew=np.empty_like(ys); ynew[order]=sx; y=ynew
        cur=np.abs(np.fft.rfft(y)); err=np.linalg.norm(cur-target)/denom if denom>0 else np.nan
        if np.isfinite(err) and np.isfinite(prev) and abs(prev-err)<=tol*max(prev,1e-15): break
        prev=err
    return y,err


def _one_shuffle(i,x,mf_kwargs):
    rng=np.random.default_rng(RANDOM_SEED+10_000+i); res=mf_dfa(rng.permutation(x),**mf_kwargs); hr=mfdfa_range(res) if res is not None else np.nan
    return {"Surrogate_ID":i+1,"h_range_shuffled":hr}


def _one_iaaft(i,x,mf_kwargs):
    rng=np.random.default_rng(RANDOM_SEED+100_000+i); xs,err=iaaft_surrogate(x,rng); res=mf_dfa(xs,**mf_kwargs); hr=mfdfa_range(res) if res is not None else np.nan
    av=res["alpha"].dropna().to_numpy(float) if res is not None and "alpha" in res else np.array([]); da=float(av.max()-av.min()) if len(av)>=2 else np.nan
    return {"Surrogate_ID":i+1,"h_range_IAAFT":hr,"Delta_alpha_IAAFT":da,"Error_spectral_rel_L2":err}


def _resume_surrogates(kind,x,n_total,batch_size=SURROGATE_BATCH_SIZE,n_jobs=N_JOBS,**mf_kwargs):
    cp=CHECKPOINT_DIR/f"mfdfa_{kind}_progress_{surrogate_fingerprint()}.pkl"; df_done=pd.read_pickle(cp) if cp.exists() else pd.DataFrame(); done=set(df_done.get("Surrogate_ID",pd.Series(dtype=int)).astype(int).tolist())
    missing=[i for i in range(n_total) if (i+1) not in done]
    print(f"  [{kind}] completed={len(done)}/{n_total}; missing={len(missing)}",flush=True)
    fn=_one_shuffle if kind=="shuffle" else _one_iaaft
    for k in range(0,len(missing),batch_size):
        ids=missing[k:k+batch_size]
        rows=Parallel(n_jobs=min(n_jobs,len(ids)),backend="loky",verbose=JOBLIB_VERBOSE)(delayed(fn)(i,x,mf_kwargs) for i in ids)
        df_done=pd.concat([df_done,pd.DataFrame(rows)],ignore_index=True).drop_duplicates("Surrogate_ID",keep="last").sort_values("Surrogate_ID")
        pd.to_pickle(df_done,cp)
        print(f"  [{kind}] checkpoint {len(df_done)}/{n_total}",flush=True)
    return df_done.reset_index(drop=True)


def mfdfa_shuffle_resume(x,n_surrogates=N_SURROGATES,**mf_kwargs):
    return _resume_surrogates("shuffle",np.asarray(x,float),n_surrogates,**mf_kwargs)


def mfdfa_iaaft_resume(x,n_surrogates=N_IAAFT_SURROGATES,**mf_kwargs):
    return _resume_surrogates("iaaft",np.asarray(x,float),n_surrogates,**mf_kwargs)

# -----------------------------------------------------------------------------
# FREQUENCY ROBUSTNESS
# -----------------------------------------------------------------------------
def resample_ohlc(df_source,rule):
    agg={"Open":"first","High":"max","Low":"min","Close":"last"}
    return df_source[["Open","High","Low","Close"]].resample(rule).agg(agg).dropna()


def realized_daily_from_frequency(df_freq,expected_minutes=30):
    d=df_freq.copy(); delta=d.index.to_series().diff().dt.total_seconds().div(60.0); good=np.isclose(delta.values,expected_minutes,rtol=0,atol=1e-9)
    d["LogRet_Global"]=np.log(d["Close"]/d["Close"].shift(1)); d["LogRet"]=d["LogRet_Global"].where(good)
    dr=d.dropna(subset=["LogRet"]).copy(); rv=by_day(dr["LogRet"]).apply(lambda x:np.sqrt(np.sum(np.asarray(x,float)**2))); bv=by_day(dr["LogRet"]).apply(bipower_variation)
    daily=pd.DataFrame({"RV":rv,"Bipower_Var":bv}); daily["Jump_Component"]=np.maximum(daily["RV"]**2-daily["Bipower_Var"],0); daily["BV_to_RV2_Ratio_Pct"]=np.where(daily["RV"]**2>0,daily["Bipower_Var"]/daily["RV"]**2*100,np.nan)
    return d,daily


def _rolling_freq_point(i,w,dates,idx,lr,j,min_window_points):
    end=dates[i]; start=dates[i-w+1]; nxt=end+np.timedelta64(1,"D")
    js=float(np.nansum(j[i-w+1:i+1])); a=np.searchsorted(idx,start,"left"); b=np.searchsorted(idx,nxt,"left")
    r=lr[a:b]; r=r[np.isfinite(r)]
    H,r2,_,_=dfa(r) if len(r)>=min_window_points else (np.nan,np.nan,None,None)
    return end,js,H,r2,len(r)

def rolling_jump_h_frequency(df_freq,daily_freq,windows=MICROSTRUCTURE_WINDOWS,min_window_points=250,n_jobs=N_JOBS):
    dates=daily_freq.index.to_numpy(); idx=df_freq.index.values; lr=df_freq["LogRet"].to_numpy(float); j=daily_freq["Jump_Component"].to_numpy(float)
    outs=[]
    for w in windows:
        rows=Parallel(n_jobs=n_jobs,backend="loky",batch_size="auto",max_nbytes="10M",mmap_mode="r",verbose=JOBLIB_VERBOSE)(
            delayed(_rolling_freq_point)(i,w,dates,idx,lr,j,min_window_points) for i in range(w-1,len(dates)))
        outs.append(pd.DataFrame(rows,columns=["Date",f"Jump30_{w}d",f"H30_{w}d",f"R2_30_{w}d",f"Nret30_{w}d"]).set_index("Date"))
    return pd.concat(outs,axis=1)

# -----------------------------------------------------------------------------
# FINAL EXPORT
# -----------------------------------------------------------------------------
def safe_sheet_name(name,used):
    clean=name
    for ch in [":","\\","/","?","*","[","]"]: clean=clean.replace(ch,"_")
    clean=clean[:31]; base=clean; i=1
    while clean in used:
        suffix=f"_{i}"; clean=base[:31-len(suffix)]+suffix; i+=1
    used.add(clean); return clean


def export_all_tables(tables,path=FINAL_EXCEL):
    used=set()
    with pd.ExcelWriter(path,engine="openpyxl") as writer:
        for name,df in tables.items():
            sheet=safe_sheet_name(name,used)
            if df is None or len(df)==0: df=pd.DataFrame({"Note":["No data / block not executed"]})
            df.to_excel(writer,sheet_name=sheet,index=False)
    return path
