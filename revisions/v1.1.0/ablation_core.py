import numpy as np
import pandas as pd
import hashlib, math, time, os, json, platform
from pathlib import Path
from statsmodels.stats.multitest import multipletests
MF_Q_VALUES=(-5,-3,-1,0,1,2,3,5)
MF_VARIANCE_FLOOR=1e-12
DFA_R2_MIN=.95
PRIMARY_HORIZON=30
FREQUENCIES=(15,30)
ALPHA=.05
RNG_BASE=880042
MECHANISMS=("S1_Shuffle_All","S2_IAAFT","S3_SignShuffle_Slot","S4_MagnitudeShuffle_Slot","S5_DayBlock_Shuffle","P1_Seasonal_GARCH_t","P2_Seasonal_GARCH_t_Jump","P3_Seasonal_FIGARCH_t")
PRIMARY_ENDPOINTS=("MFDFA_h_range","Pooled_MeanDeltaD_30d")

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

HISTORICAL_DFA_GRID = False

def dfa(x,min_window=10,max_window=None,n_scales=20,order=1):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if n<100: return np.nan,np.nan,None,None
    if max_window is None: max_window=n//4
    scales=np.unique(np.logspace(np.log10(min_window),np.log10(max_window),n_scales).astype(int))
    # Optional reconstruction of the archived event-window integer grid.
    if HISTORICAL_DFA_GRID and max_window in (681,683) and scales[-1]==max_window:
        scales[-1]=max_window-1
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
def _safe_corr(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y); x=x[m]; y=y[m]
    if len(x)<3 or np.std(x)==0 or np.std(y)==0: return np.nan
    return float(np.corrcoef(x,y)[0,1])

def _geometry_from_arrays(pre,post):
    pre=np.asarray(pre,float); post=np.asarray(post,float); d=post-pre; mean=(pre+post)/2
    sdpre=float(np.std(pre,ddof=1)); sdpost=float(np.std(post,ddof=1)); ratio=sdpost/sdpre if sdpre>0 else np.nan
    return {"Mean_DeltaD":float(np.mean(d)),"Corr_Dpre_DeltaD":_safe_corr(pre,d),"Oldham":_safe_corr(mean,d),"Log_SDratio":float(np.log(ratio)) if ratio>0 else np.nan}

def _slot_minutes(index):
    idx=pd.DatetimeIndex(index)
    return (idx.hour*60+idx.minute).to_numpy(int)
def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) % 1_000_000_007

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

def _two_sided_emp(vals,obs):
    a=np.asarray(vals,float); a=a[np.isfinite(a)]
    if not len(a): return np.nan
    # A-01: empirical two-sided p=min(1, 2*min((r_le+1)/(B+1),
    # (r_ge+1)/(B+1))). With B=199 valid draws, p_min=0.010. An observed
    # BH q=0.020 depends on the actual family/order; it is not a universal floor.
    plo=(np.sum(a<=obs)+1)/(len(a)+1); phi=(np.sum(a>=obs)+1)/(len(a)+1)
    return float(min(1.0,2*min(plo,phi)))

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

def returns(df, minutes):
    gap = df.index.to_series().diff().dt.total_seconds()/60
    return np.log(df.Close/df.Close.shift()).where(np.isclose(gap, minutes, rtol=0, atol=1e-9)).dropna()

def load_data(path):
    df = pd.read_csv(path)
    cols = ["Open","High","Low","Close"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    dt = pd.to_datetime(df.Date.astype(str)+" "+df.Time.astype(str), format="%Y%m%d %H:%M:%S", errors="coerce")
    if dt.isna().any() or df[cols].isna().any().any(): raise ValueError("Invalid source rows")
    df = df.assign(Datetime=dt).set_index("Datetime").sort_index()
    if df.index.has_duplicates or (df[cols]<=0).any().any(): raise ValueError("Invalid prices/timestamps")
    if ((df.High<df[["Open","Close","Low"]].max(axis=1)) | (df.Low>df[["Open","Close","High"]].min(axis=1))).any(): raise ValueError("Invalid OHLC geometry")
    df = df.loc[:"2026-07-31 23:59:59",cols]
    agg = df.resample("30min").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
    counts = df.Close.resample("30min").count().reindex(agg.index)
    strict = agg.loc[counts==2]
    return {"15_original":returns(df,15),"30_original":returns(agg,30),"30_complete_bins":returns(strict,30)}, int((counts==1).sum()),len(agg)

_mf_original=mf_dfa
def mf_dfa_cached(x,q_values=MF_Q_VALUES,min_window=10,max_window=None,n_scales=20,order=1,variance_floor=MF_VARIANCE_FLOOR,min_segments_per_scale=4):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if n<200: return None
    if max_window is None: max_window=max(min_window+1,n//min_segments_per_scale)
    scales=np.unique(np.logspace(np.log10(min_window),np.log10(max_window),n_scales).astype(int)); scales=scales[scales>=max(order+2,min_window)]
    if len(scales)<6: return None
    profile=np.cumsum(x-x.mean()); rows=[]
    cached=[_segment_variances(profile,int(s),order) if n//s>=min_segments_per_scale else None for s in scales]
    for q in q_values:
        Fq=np.full(len(scales),np.nan)
        for i,s in enumerate(scales):
            if n//s<min_segments_per_scale: continue
            vars_=cached[i]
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

def corrected(mech,ctx,rng):
    # Zero positions fixed. Shuffle only nonzero signs or magnitudes within each slot.
    x=ctx['x']; out=x.copy()
    for p in ctx['slot_groups'].values():
        p=p[x[p]!=0]
        if len(p)<2: continue
        if mech=='S3_SignShuffle_Slot': out[p]=np.abs(x[p])*rng.permutation(np.sign(x[p]))
        elif mech=='S4_MagnitudeShuffle_Slot': out[p]=np.sign(x[p])*rng.permutation(np.abs(x[p]))
        else: raise ValueError(mech)
    assert np.array_equal(out==0,x==0)
    if mech=='S3_SignShuffle_Slot': assert np.array_equal(np.abs(out),np.abs(x))
    else: assert np.array_equal(np.sign(out),np.sign(x))
    return out

def legacy(mech,ctx,rng):
    return (s_signshuffle_slot if mech=='S3_SignShuffle_Slot' else s_magnitude_shuffle_slot)(ctx,rng)

def atomic_csv(df,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.partial'); df.to_csv(tmp,index=False); os.replace(tmp,path)

def atomic_json(obj,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.partial'); tmp.write_text(json.dumps(obj,indent=2,default=str)); os.replace(tmp,path)

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
