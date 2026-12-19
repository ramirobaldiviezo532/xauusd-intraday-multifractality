# -*- coding: utf-8 -*-
"""
STAGE 7B — Final discrimination of the 30d residual: regime change vs jump mechanism.

Objective
---------
Resolve two explanations that Stage 7 could not separate:
H_B: the global rejection arises from temporal parameter/seasonality instability.
H_A: the Treatment rejection arises because continuous nulls lacked a jump mechanism.

This stage does NOT reopen the Jump -> reset hypothesis. The focal endpoint
is the DGP's ability to reproduce the already observed post-event geometry.

Frozen principles
-----------------
1) Recalibrate M1 (Seasonal-GARCH-N) in the four predefined chronological blocks.
2) Genuine J1 Seasonal-GARCH-Jump-N DGP: r_t = sqrt(h_t) z_t + I_t J_t,
   with Bernoulli I_t (discrete Poisson limit), parameters fitted by mixture
   maximum likelihood, and jumps entering the subsequent GARCH recursion.
3) Simulated Treatment paths must also exceed the SAME daily BNS threshold
   that defined real FDR jumps. Simulated placebos must not exceed it.
4) Pre-specified focal endpoint: Mean_DeltaD at 30d. Joint geometry remains
   a co-primary adequacy endpoint; Oldham/Log_SDratio at 30m are also monitored.
5) Raw p-values and BH-FDR are exported by predefined families. Families
   are not changed after running the study.

Place next to config.py and stage7_structural_discrimination.py.
Usage:
  python stage7b_jump_regime.py --stage5-excel "...stage5_mechanism_v3_results.xlsx" \
      --stage7-excel "...stage7_structural_discrimination_results.xlsx"
"""
from __future__ import annotations

from config import *
import stage7_structural_discrimination as e7
from stage7_structural_discrimination import (
    load_checkpoint, _make_frequency_data, estimate_seasonality, deseasonalized_returns,
    load_frozen_pairs, observed_pairs_frequency, _template_pool, _pair_features,
    _geometry_from_arrays, joint_discrepancy, geometry_mc, _robust_scale,
    _stable_int, _sigmoid, _logit, _garch_h, _nll_normal, _sim_garch_core,
    dfa, _normalize_dates, _file_sig, _slot_minutes, RANDOM_SEED, N_JOBS,
    DFA_R2_MIN, OUTPUT_DIR, CHECKPOINT_DIR, MATCH_PREVOL_DAYS
)

import argparse, hashlib, json, math, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

STAGE7B_VERSION = "XAUUSD_STAGE7B_JUMPREGIME_v1_2026-09-12"
OUTDIR = OUTPUT_DIR / "stage7b"
CPDIR = CHECKPOINT_DIR / "stage7b"
OUTDIR.mkdir(parents=True, exist_ok=True); CPDIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
HORIZONS = (30, 60)
FREQUENCIES = (15, 30)
PRIMARY_HORIZON = 30
LIBRARY_N = int(os.getenv("XAUUSD_STAGE7B_LIBRARY_N", "900"))
OUTER_MC = int(os.getenv("XAUUSD_STAGE7B_OUTER_MC", "10000"))
BLOCK_LIBRARY_N = int(os.getenv("XAUUSD_STAGE7B_BLOCK_LIBRARY_N", "600"))
BLOCK_MC = int(os.getenv("XAUUSD_STAGE7B_BLOCK_MC", "5000"))
K_NEAREST = int(os.getenv("XAUUSD_STAGE7B_K_NEAREST", "25"))
MAX_REJECTION_ATTEMPTS = int(os.getenv("XAUUSD_STAGE7B_MAX_REJECTION", "120"))
RNG_BASE = RANDOM_SEED + 770_000
G_COMPONENTS = ("Mean_DeltaD","Corr_Dpre_DeltaD","Oldham","Log_SDratio")
RUN_TAG = "UNSET"

# -----------------------------------------------------------------------------
# Exact BNS for a simulated day (same formula/adjacency as Stage 5)
# -----------------------------------------------------------------------------
MU1 = math.sqrt(2.0/math.pi)
OMEGA_BNS = MU1**(-4) + 2*MU1**(-2) - 5


def bns_p_one_sided(returns, slots, minutes):
    r=np.asarray(returns,float); s=np.asarray(slots,int)
    m=np.isfinite(r); r=r[m]; s=s[m]
    M=len(r)
    if M < 40: return np.nan, np.nan
    rv=float(np.sum(r*r))
    if rv<=0: return np.nan, np.nan
    if M<3: return np.nan, np.nan
    adj=np.diff(s)==minutes
    pair_idx=np.where(adj)[0]
    trip_idx=np.where(adj[:-1] & adj[1:])[0]
    P=len(pair_idx); T=len(trip_idx)
    if P<30 or T<20: return np.nan, np.nan
    # Gap-safe generalization matching Stage 5 when no gaps occur.
    bv=(math.pi/2.0)*(M/P)*float(np.sum(np.abs(r[pair_idx])*np.abs(r[pair_idx+1])))
    mu43 = (2.0**(2.0/3.0))*math.gamma(7.0/6.0)/math.sqrt(math.pi)
    tq=(M*(M/T))*(mu43**-3)*float(np.sum(np.abs(r[trip_idx])**(4/3)*np.abs(r[trip_idx+1])**(4/3)*np.abs(r[trip_idx+2])**(4/3)))
    denom=math.sqrt(max(OMEGA_BNS*max(1.0, tq/max(bv*bv,1e-30)),1e-30))
    z=math.sqrt(M)*(1.0-bv/rv)/denom
    # norm.sf without scipy.stats for speed
    p=0.5*math.erfc(z/math.sqrt(2.0))
    return float(z), float(p)

# -----------------------------------------------------------------------------
# Seasonal GARCH-Jump-N via mixture ML
# y_t = sqrt(h_t) z_t + I_t J_t, I_t~Bernoulli(p), J~N(muJ,sigJ^2)
# h_t = omega + alpha*y_{t-1}^2 + beta*h_{t-1}
# -----------------------------------------------------------------------------

def _fit_prepare_jump(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; x=x-np.mean(x)
    scale=float(np.std(x,ddof=1)); y=x/scale
    return y,scale


def _jump_unpack(th, p_low, p_high):
    omega=math.exp(float(th[0]))
    rho=.999*_sigmoid(float(th[1])); share=_sigmoid(float(th[2]))
    alpha=rho*share; beta=rho*(1-share)
    p=float(p_low) + (float(p_high)-float(p_low))*_sigmoid(float(th[3]))
    muJ=6.0*math.tanh(float(th[4]))
    sigJ=0.05+9.95*_sigmoid(float(th[5]))
    return omega,alpha,beta,p,muJ,sigJ


def _jump_mix_nll(y,th,p_low,p_high):
    omega,a,b,p,muJ,sigJ=_jump_unpack(th,p_low,p_high)
    h=_garch_h(y,omega,a,b)
    if np.any(~np.isfinite(h)) or np.any(h<=0): return 1e100
    # no-jump N(0,h), jump N(muJ,h+sigJ^2)
    l0=math.log(max(1-p,1e-12)) - .5*(np.log(2*math.pi*h)+y*y/h)
    hj=h+sigJ*sigJ
    l1=math.log(max(p,1e-12)) - .5*(np.log(2*math.pi*hj)+(y-muJ)**2/hj)
    ll=logsumexp(np.vstack([l0,l1]),axis=0)
    val=-float(np.sum(ll))
    return val if np.isfinite(val) else 1e100


def fit_garch_jump(x, p_center, garch_start=None):
    y,scale=_fit_prepare_jump(x); n=len(y)
    if n<2000: raise RuntimeError(f"Too few returns for GARCH-Jump: {n}")
    if garch_start:
        p0=garch_start["params"]
        rho=min(float(p0["alpha"]+p0["beta"]),.998)
        share=float(p0["alpha"])/max(rho,1e-8)
        omega=float(p0["omega"])
    else:
        omega=.01; rho=.97; share=.08
    # Intensity is estimated by ML, but within a range anchored to the real daily BNS rate.
    # This prevents the mixture from treating the "jump" state as a generic substitute for heavy tails.
    p_center=float(max(p_center,1e-6)); p_low=max(1e-6,0.50*p_center); p_high=min(0.02,2.0*p_center)
    pinit=p_center
    t0=np.array([math.log(max(omega,1e-8)),_logit(rho/.999),_logit(np.clip(share,1e-4,.9999)),
                 _logit(np.clip((pinit-p_low)/max(p_high-p_low,1e-12),1e-6,1-1e-6)),0.0,_logit((3.0-.05)/9.95)],float)
    res=minimize(lambda th:_jump_mix_nll(y,th,p_low,p_high),t0,method="L-BFGS-B",options={"maxiter":450,"ftol":1e-9,"maxls":30})
    omega,a,b,p,muJ,sigJ=_jump_unpack(res.x,p_low,p_high)
    nll=float(res.fun); k=6
    return {"kind":"garch_jump_n","scale":scale,"n_fit":int(n),"converged":bool(res.success),
            "message":str(res.message),"nll":nll,"AIC":2*k+2*nll,"BIC":k*math.log(n)+2*nll,
            "params":{"omega":omega,"alpha":a,"beta":b,"p_jump_bar":p,
                      "lambda_bar":-math.log(max(1-p,1e-12)),"mu_jump":muJ,"sigma_jump":sigJ,
                      "p_jump_center_BNS":p_center,"p_jump_lower":p_low,"p_jump_upper":p_high,
                      "p_jump_at_bound":bool((p-p_low)<0.02*(p_high-p_low) or (p_high-p)<0.02*(p_high-p_low)),
                      "persistence":a+b}}


def simulate_garch_jump(fit,n,rng,burn=800):
    p=fit["params"]; N=n+burn
    h=np.empty(N,float); y=np.empty(N,float)
    pers=p["alpha"]+p["beta"]
    h[0]=max(p["omega"]/max(1-pers,1e-4),1e-8)
    z=rng.standard_normal(N)
    hit=rng.random(N)<p["p_jump_bar"]
    J=np.zeros(N,float); nh=int(hit.sum())
    if nh: J[hit]=rng.normal(p["mu_jump"],p["sigma_jump"],size=nh)
    y[0]=math.sqrt(h[0])*z[0]+J[0]
    for t in range(1,N):
        h[t]=p["omega"]+p["alpha"]*y[t-1]*y[t-1]+p["beta"]*h[t-1]
        if not np.isfinite(h[t]) or h[t]<1e-10: h[t]=1e-10
        y[t]=math.sqrt(h[t])*z[t]+J[t]
    return y[burn:]*float(fit["scale"]), hit[burn:]

# -----------------------------------------------------------------------------
# Utilities for BNS-conditioned templates / libraries
# -----------------------------------------------------------------------------

def _template_pool_jump(cache,pairs,L,factors):
    out=[]
    for _,r in pairs[pairs["Window_pre_post_days"]==L].iterrows():
        for role,col in (("Treatment","Treatment_Date"),("Placebo","Placebo_Date")):
            key=(pd.Timestamp(r[col]).normalize(),L); z=cache.get(key)
            if z is None: continue
            out.append({"source_role":role,"date":key[0],
                "sf_pre":np.array([factors.get(int(s),1.0) for s in z["pre_slots"]],float),
                "sf_event":np.array([factors.get(int(s),1.0) for s in z["event_slots"]],float),
                "sf_post":np.array([factors.get(int(s),1.0) for s in z["post_slots"]],float),
                "event_slots":np.asarray(z["event_slots"],int)})
    return out


def _cp(name,*parts):
    return CPDIR/("_".join([name,RUN_TAG]+[str(x) for x in parts])+".pkl")


def build_jump_conditioned_library(model_name,fit,L,templates,minutes,pstar,target_n=LIBRARY_N,force=False):
    cp=_cp("jlib",model_name,minutes,L)
    if cp.exists() and not force:
        d=pd.read_pickle(cp)
        if len(d)>=2*target_n: return d
    rows=[] if force or not cp.exists() else pd.read_pickle(cp).to_dict("records")
    # Separate IDs by role; permits resumption.
    have={(r.get("Role"),int(r.get("Library_ID",-1))) for r in rows}
    tasks=[]
    for role in ("Treatment","Placebo"):
        for i in range(target_n):
            if (role,i+1) not in have: tasks.append((role,i))

    def one(role,i):
        rng=np.random.default_rng(RNG_BASE+_stable_int(model_name+role)*1000+minutes*100+L*10+i)
        for attempt in range(1,MAX_REJECTION_ATTEMPTS+1):
            tpl=templates[int(rng.integers(0,len(templates)))]
            npre=len(tpl["sf_pre"]); nev=len(tpl["sf_event"]); npost=len(tpl["sf_post"]); n=npre+nev+npost
            base,hits=simulate_garch_jump(fit,n,rng)
            a=0; pre=base[a:a+npre]*tpl["sf_pre"]; a+=npre
            ev=base[a:a+nev]*tpl["sf_event"]; a+=nev
            post=base[a:a+npost]*tpl["sf_post"]
            z_bns,p_bns=bns_p_one_sided(ev,tpl["event_slots"],minutes)
            if not np.isfinite(p_bns): continue
            qualifies = (p_bns <= pstar)
            latent_event=int(np.sum(hits[npre:npre+nev]))
            if role=="Treatment" and (not qualifies or latent_event<1): continue
            if role=="Placebo" and qualifies: continue
            f=_pair_features(pre,post)
            if f is None or f["R2_pre"]<DFA_R2_MIN or f["R2_post"]<DFA_R2_MIN: continue
            f.update({"Role":role,"Library_ID":i+1,"Model":model_name,"Frequency_min":minutes,
                      "Window_days":L,"BNS_Z_event":z_bns,"BNS_p_event":p_bns,
                      "Latent_jump_count_event":latent_event,"Attempts":attempt})
            return f
        return None

    batch=24
    for k in range(0,len(tasks),batch):
        rr=Parallel(n_jobs=min(N_JOBS,len(tasks[k:k+batch])),backend="loky")(delayed(one)(*x) for x in tasks[k:k+batch])
        rr=[x for x in rr if x is not None]; rows.extend(rr)
        pd.DataFrame(rows).to_pickle(cp)
        print(f"    [{model_name} {minutes}m {L}d] {len(rows)}/{2*target_n} accepted",flush=True)
    return pd.DataFrame(rows)


def nearest_mc_role(lib,role,pre_targets,rv_targets,B,seed):
    x=lib[lib.Role==role].reset_index(drop=True)
    return geometry_mc(x,pre_targets,rv_targets,B,seed)

# -----------------------------------------------------------------------------
# FDR families / decisions
# -----------------------------------------------------------------------------

def add_fdr(df,pcol,family_cols,outcol="p_FDR"):
    out=df.copy(); out[outcol]=np.nan
    if len(out)==0: return out
    for _,idx in out.groupby(family_cols,dropna=False).groups.items():
        ids=list(idx); p=pd.to_numeric(out.loc[ids,pcol],errors="coerce").to_numpy(float); m=np.isfinite(p)
        if m.any():
            q=np.full(len(ids),np.nan); q[m]=multipletests(p[m],alpha=ALPHA,method="fdr_bh")[1]; out.loc[ids,outcol]=q
    return out

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main(stage5_excel=None,stage7_excel=None,force=False,smoke=False):
    global LIBRARY_N,OUTER_MC,BLOCK_LIBRARY_N,BLOCK_MC,RUN_TAG
    if smoke:
        LIBRARY_N=min(LIBRARY_N,30); OUTER_MC=min(OUTER_MC,120); BLOCK_LIBRARY_N=min(BLOCK_LIBRARY_N,24); BLOCK_MC=min(BLOCK_MC,100)
    s1=load_checkpoint("stage1_data", strict=not smoke)
    stage5_excel=Path(stage5_excel) if stage5_excel else OUTPUT_DIR/"stage5_mechanism_v3_results.xlsx"
    stage7_excel=Path(stage7_excel) if stage7_excel else OUTPUT_DIR/"stage7"/"stage7_structural_discrimination_results.xlsx"
    if not stage5_excel.exists(): raise FileNotFoundError(stage5_excel)
    if not stage7_excel.exists(): raise FileNotFoundError(stage7_excel)
    sig={"input_sha":s1.get("input_sha","NA"),"stage5":_file_sig(stage5_excel),"stage7":_file_sig(stage7_excel),
         "version":STAGE7B_VERSION,"lib":LIBRARY_N,"mc":OUTER_MC,"blocklib":BLOCK_LIBRARY_N,"blockmc":BLOCK_MC}
    RUN_TAG=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()[:12]
    e7.RUN_TAG=RUN_TAG
    print("="*100); print(f"STAGE 7B | {STAGE7B_VERSION} | RUN_TAG={RUN_TAG}")

    pairs=load_frozen_pairs(stage5_excel)
    bns=pd.read_excel(stage5_excel,sheet_name="BNS_Daily_Jump_Test")
    bns["Date"]=_normalize_dates(bns["Date"])
    realjump=bns[bns["Jump_BNS_FDR"].astype(bool) & pd.to_numeric(bns["p_BNS_one_sided"],errors="coerce").notna()]
    if len(realjump)==0: raise RuntimeError("Could not extract real BNS threshold")
    pstar=float(realjump["p_BNS_one_sided"].max())
    print(f"[BNS] empirical threshold equivalent to actual FDR rejection: p <= {pstar:.8g}; real jumps={len(realjump)}")

    # Observed data/frequencies and pairs.
    freqdata={}; observed=[]
    for freq in FREQUENCIES:
        df,daily=_make_frequency_data(s1,freq); factors,stab=estimate_seasonality(df)
        obs,cache=observed_pairs_frequency(pairs,df,daily,freq)
        freqdata[freq]=(df,daily,factors,cache,obs); observed.append(obs)

    # ------------------------------------------------------------------
    # A) H_B: local M1 recalibration over the 4 predefined blocks (15m/30d)
    # ------------------------------------------------------------------
    local_fit_rows=[]; local_test_rows=[]; local_comp_rows=[]
    df15,daily15,fg15,cache15,obs15=freqdata[15]
    op30=obs15[obs15.Window_days==30].sort_values("Treatment_Date").reset_index(drop=True)
    split=np.array_split(np.arange(len(op30)),4)
    for b,ii in enumerate(split,1):
        g=op30.iloc[ii].copy(); d0=pd.Timestamp(g.Treatment_Date.min()).normalize(); d1=pd.Timestamp(g.Treatment_Date.max()).normalize()
        m=(df15.index.normalize()>=d0)&(df15.index.normalize()<=d1); dblock=df15.loc[m].copy()
        fac,_=estimate_seasonality(dblock)
        x=deseasonalized_returns(dblock,fac,True)
        from stage7_structural_discrimination import fit_model, generate_library, run_model_tests
        fit=fit_model(x,"garch_n"); fit.update({"model":f"B{b}_Local_M1","frequency":15,"seasonal":True,"mechanism":"local seasonal GARCH-N"})
        rr={"Temporal_Block":b,"Start":d0,"End":d1,**{k:v for k,v in fit.items() if k!="params"},**{f"param_{k}":v for k,v in fit["params"].items()}}
        local_fit_rows.append(rr)
        templates=_template_pool(cache15,pairs[pairs.Treatment_Date.isin(g.Treatment_Date)],30,fac,True)
        if not templates:
            # fallback templates from all pairs but local seasonal factors
            templates=_template_pool(cache15,pairs,30,fac,True)
        # unique model name prevents collision with Stage 7 checkpoints
        lib=generate_library(f"B{b}_Local_M1_7B",fit,30,templates,BLOCK_LIBRARY_N,force=force)
        ts,cs=run_model_tests(f"B{b}_Local_M1_7B",fit,lib,g,BLOCK_MC)
        ts["Temporal_Block"]=b; ts["Block_Start"]=d0; ts["Block_End"]=d1; local_test_rows.append(ts)
        cs["Temporal_Block"]=b; local_comp_rows.append(cs)
    localtests=pd.concat(local_test_rows,ignore_index=True); localcomps=pd.concat(local_comp_rows,ignore_index=True)
    # FDR: 8 Mahalanobis and 8 MaxZ tests (4 blocks x 2 groups), separate families.
    localtests=add_fdr(localtests,"p_Mahalanobis",[],"q_Mahalanobis_BH") if False else localtests
    for pc,qc in [("p_Mahalanobis","q_Mahalanobis_BH"),("p_MaxZ","q_MaxZ_BH")]:
        p=localtests[pc].to_numpy(float); localtests[qc]=multipletests(p,method="fdr_bh")[1]
    localtests["Adequate_after_BH"]=((localtests.q_Mahalanobis_BH>=ALPHA)&(localtests.q_MaxZ_BH>=ALPHA)&(localtests.N_components_inside95>=3))

    # ------------------------------------------------------------------
    # B) H_A: full-sample Seasonal GARCH-Jump-N capable of structural jumps.
    # ------------------------------------------------------------------
    jump_fit_rows=[]; jump_tests=[]; jump_comps=[]; jump_libdiag=[]
    for freq in FREQUENCIES:
        df,daily,factors,cache,obs=freqdata[freq]
        x=deseasonalized_returns(df,factors,True)
        # GARCH-N starting point to stabilize MLE.
        from stage7_structural_discrimination import fit_model
        g0=fit_model(x,"garch_n")
        fitcp=CPDIR/f"jumpfit_{RUN_TAG}_{freq}m.json"
        if fitcp.exists() and not force:
            jfit=json.loads(fitcp.read_text(encoding="utf-8"))
        else:
            print(f"[JUMP FIT] {freq}m n={len(x):,} (full temporal order)",flush=True)
            valid_bns=bns[pd.to_numeric(bns["p_BNS_one_sided"],errors="coerce").notna()]
            q_day=len(realjump)/max(len(valid_bns),1)
            med_bars=float(df.dropna(subset=["LogRet"]).groupby(df.dropna(subset=["LogRet"]).index.normalize()).size().median())
            p_center=1.0-(1.0-q_day)**(1.0/max(med_bars,1.0))
            jfit=fit_garch_jump(x,p_center,g0); jfit.update({"model":"J1_Seasonal_GARCH_Jump_N","frequency":freq,"seasonal":True,
                "real_BNS_day_rate":q_day,"median_bars_per_day":med_bars})
            fitcp.write_text(json.dumps(jfit,indent=2),encoding="utf-8")
        row={"frequency":freq,**{k:v for k,v in jfit.items() if k!="params"},**{f"param_{k}":v for k,v in jfit["params"].items()},
             "GARCH_N_AIC":g0["AIC"],"GARCH_N_BIC":g0["BIC"],"Delta_AIC_jump_minus_GARCH":jfit["AIC"]-g0["AIC"],"Delta_BIC_jump_minus_GARCH":jfit["BIC"]-g0["BIC"]}
        jump_fit_rows.append(row)
        for L in HORIZONS:
            op=obs[obs.Window_days==L].copy(); templates=_template_pool_jump(cache,pairs,L,factors)
            lib=build_jump_conditioned_library("J1_Seasonal_GARCH_Jump_N",jfit,L,templates,freq,pstar,LIBRARY_N,force)
            for role in ("Treatment","Placebo"):
                lr=lib[lib.Role==role]
                jump_libdiag.append({"Frequency_min":freq,"Window_days":L,"Role":role,"N":len(lr),
                                     "Acceptance_rate_proxy":float(len(lr)/max(lr.Attempts.sum(),1)) if len(lr) else np.nan,
                                     "Mean_attempts":float(lr.Attempts.mean()) if len(lr) else np.nan,
                                     "Mean_BNS_p":float(lr.BNS_p_event.mean()) if len(lr) else np.nan,
                                     "Mean_latent_jumps_event":float(lr.Latent_jump_count_event.mean()) if len(lr) else np.nan})
                precol="T_D_pre" if role=="Treatment" else "C_D_pre"; postcol="T_D_post" if role=="Treatment" else "C_D_post"; rvcol="T_log_PreRV" if role=="Treatment" else "C_log_PreRV"
                pre=op[precol].to_numpy(float); post=op[postcol].to_numpy(float); rv=op[rvcol].to_numpy(float)
                obsgeom=_geometry_from_arrays(pre,post)
                mc=nearest_mc_role(lib,role,pre,rv,OUTER_MC,RNG_BASE+_stable_int(role)+freq*1000+L)
                jd,cd=joint_discrepancy(mc,obsgeom)
                base={"Model":"J1_Seasonal_GARCH_Jump_N","Frequency_min":freq,"Window_days":L,"Group":role,"N_real":len(pre),**obsgeom,**jd}
                jump_tests.append(base)
                cd["Model"]="J1_Seasonal_GARCH_Jump_N"; cd["Frequency_min"]=freq; cd["Window_days"]=L; cd["Group"]=role; jump_comps.append(cd)
    jtests=pd.DataFrame(jump_tests); jcomps=pd.concat(jump_comps,ignore_index=True)

    # Predefined FDR for joint tests: each statistic separate, 8 cells (2f*2h*2groups).
    for pc,qc in [("p_Mahalanobis","q_Mahalanobis_BH"),("p_MaxZ","q_MaxZ_BH")]:
        p=jtests[pc].to_numpy(float); jtests[qc]=multipletests(p,method="fdr_bh")[1]
    jtests["Adequate_after_BH"]=((jtests.q_Mahalanobis_BH>=ALPHA)&(jtests.q_MaxZ_BH>=ALPHA)&(jtests.N_components_inside95>=3))

    # Component families: focal Treatment Mean_DeltaD 30d across 15/30m; secondary Oldham+Log_SDratio at 30m.
    jcomps["q_component_BH"]=np.nan; jcomps["FDR_Family"]="exploratory_unadjusted"
    mask=(jcomps.Group=="Treatment")&(jcomps.Window_days==30)&(jcomps.Component=="Mean_DeltaD")
    if mask.sum():
        jcomps.loc[mask,"q_component_BH"]=multipletests(jcomps.loc[mask,"p_two_sided"],method="fdr_bh")[1]; jcomps.loc[mask,"FDR_Family"]="Primary_MeanDeltaD_Treatment_30d_15m30m"
    mask2=(jcomps.Group=="Treatment")&(jcomps.Window_days==30)&(jcomps.Frequency_min==30)&(jcomps.Component.isin(["Oldham","Log_SDratio"]))
    if mask2.sum():
        jcomps.loc[mask2,"q_component_BH"]=multipletests(jcomps.loc[mask2,"p_two_sided"],method="fdr_bh")[1]; jcomps.loc[mask2,"FDR_Family"]="Secondary_30m_Oldham_SDratio"

    # Transparent decisions.
    dec=[]
    loc_pass=localtests.groupby("Temporal_Block")["Adequate_after_BH"].all()
    dec.append({"Decision":"H_B_local_recalibration_all4","Result":bool(loc_pass.all()),"Detail":f"blocks passing both groups after BH: {int(loc_pass.sum())}/4"})
    jt30=jtests[(jtests.Window_days==30)&(jtests.Group=="Treatment")]
    dec.append({"Decision":"H_A_jump_DGP_explains_Treatment_30d_both_freq","Result":bool(len(jt30)==2 and jt30.Adequate_after_BH.all()),"Detail":"J1 must be adequate at 15m and 30m after BH"})
    foc=jcomps[(jcomps.FDR_Family=="Primary_MeanDeltaD_Treatment_30d_15m30m")]
    dec.append({"Decision":"MeanDeltaD_residual_after_jump_DGP","Result":bool((foc.q_component_BH<ALPHA).any()),"Detail":"True means focal Mean_DeltaD remains rejected at >=1 frequency after BH"})

    outfile=OUTDIR/"stage7b_jump_regime_results.xlsx"
    with pd.ExcelWriter(outfile,engine="openpyxl") as w:
        pd.DataFrame(local_fit_rows).to_excel(w,sheet_name="Local_Block_Fits",index=False)
        localtests.to_excel(w,sheet_name="Local_Block_Joint_Tests",index=False)
        localcomps.to_excel(w,sheet_name="Local_Block_Components",index=False)
        pd.DataFrame(jump_fit_rows).to_excel(w,sheet_name="Jump_Model_Fits",index=False)
        pd.DataFrame(jump_libdiag).to_excel(w,sheet_name="Jump_Library_Diagnostics",index=False)
        jtests.to_excel(w,sheet_name="Jump_Joint_Tests_FDR",index=False)
        jcomps.to_excel(w,sheet_name="Jump_Component_Tests_FDR",index=False)
        pd.DataFrame(dec).to_excel(w,sheet_name="Preregistered_Decisions",index=False)
        pd.DataFrame([
            {"Parameter":"STAGE7B_VERSION","Value":STAGE7B_VERSION},{"Parameter":"RUN_TAG","Value":RUN_TAG},
            {"Parameter":"BNS_real_pstar","Value":pstar},{"Parameter":"LIBRARY_N_per_role","Value":LIBRARY_N},
            {"Parameter":"OUTER_MC","Value":OUTER_MC},{"Parameter":"BLOCK_LIBRARY_N","Value":BLOCK_LIBRARY_N},
            {"Parameter":"BLOCK_MC","Value":BLOCK_MC},{"Parameter":"ALPHA","Value":ALPHA},
            {"Parameter":"Primary_endpoint","Value":"Mean_DeltaD Treatment 30d across 15m/30m"},
            {"Parameter":"Jump_DGP","Value":"Seasonal GARCH + Bernoulli(Poisson-limit) Normal jumps, ML mixture fit; BNS-conditioned treatment/placebo"},
        ]).to_excel(w,sheet_name="Stage7B_Parameters",index=False)
    print(f"[OK] {outfile}")
    print(pd.DataFrame(dec).to_string(index=False))
    return outfile

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--stage5-excel"); ap.add_argument("--stage7-excel"); ap.add_argument("--force",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args(); main(a.stage5_excel,a.stage7_excel,a.force,a.smoke)
