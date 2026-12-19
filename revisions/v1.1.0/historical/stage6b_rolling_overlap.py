# -*- coding: utf-8 -*-
"""STAGE 6B — Secondary diagnosis of overlapping rolling windows, step=1.

Question: even when latent H is constant, how much apparent persistence or
cyclic behavior arises merely because adjacent windows share ~L-1 days?

This is a secondary stage and does NOT alter the confirmatory rules of Stage 6A.
Run it after 6A; use its GARCH parameters when available.
"""
from __future__ import annotations
from config import *

import json, os, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

STAGE6_VERSION="XAUUSD_STAGE6_NULLCAL_v1_2026-09-11"
OUTDIR=OUTPUT_DIR/"stage6"; OUTDIR.mkdir(parents=True,exist_ok=True)
CPDIR=CHECKPOINT_DIR/"stage6"; CPDIR.mkdir(parents=True,exist_ok=True)

ROLL_REPS=int(os.getenv("XAUUSD_STAGE6B_REPS","30"))
ROLL_DAYS=int(os.getenv("XAUUSD_STAGE6B_DAYS","500"))
HORIZONS=(30,60)
MODELS=("N1_Gaussian_IID","N2_Empirical_IID","N3_GARCH11","N4_fGn_H050")
SEED=RANDOM_SEED+1_600_000


def ac1(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<4 or np.std(x[:-1])==0 or np.std(x[1:])==0: return np.nan
    return float(np.corrcoef(x[:-1],x[1:])[0,1])


def max_run(mask):
    best=cur=0
    for z in np.asarray(mask,bool):
        if z: cur+=1; best=max(best,cur)
        else: cur=0
    return int(best)


def fgn_davies_harte(n,H,rng):
    k=np.arange(0,n,dtype=float); gamma=.5*(np.abs(k-1)**(2*H)-2*(k**(2*H))+np.abs(k+1)**(2*H))
    c=np.concatenate([gamma,[0.0],gamma[1:][::-1]]); lam=np.maximum(np.real(np.fft.fft(c)),0); N=2*n
    W=np.zeros(N,complex); W[0]=math.sqrt(lam[0]/N)*rng.standard_normal(); W[n]=math.sqrt(lam[n]/N)*rng.standard_normal()
    a=rng.standard_normal(n-1); b=rng.standard_normal(n-1); W[1:n]=np.sqrt(lam[1:n]/(2*N))*(a+1j*b); W[n+1:]=np.conj(W[n-1:0:-1])
    return np.fft.fft(W).real[:n]


def sim_garch(n,rng,p):
    h=np.empty(n); z=rng.standard_normal(n); y=np.empty(n); a=p['alpha']; b=p['beta']; o=p['omega_scaled']; scale=p['scale']
    h[0]=o/max(1-a-b,1e-6); y[0]=math.sqrt(h[0])*z[0]
    for t in range(1,n): h[t]=o+a*y[t-1]**2+b*h[t-1]; y[t]=math.sqrt(max(h[t],1e-12))*z[t]
    return y*scale


def generate_path(model,counts,empirical,sigma,garch,rng):
    n=int(np.sum(counts))
    if model=="N1_Gaussian_IID": x=rng.normal(0,sigma,n)
    elif model=="N2_Empirical_IID": x=rng.choice(empirical,size=n,replace=True)
    elif model=="N3_GARCH11": x=sim_garch(n,rng,garch)
    elif model=="N4_fGn_H050": x=fgn_davies_harte(n,.5,rng)*sigma
    else: raise ValueError(model)
    offsets=np.concatenate([[0],np.cumsum(counts)])
    return x,offsets


def rolling_H(x,offsets,L):
    nd=len(offsets)-1; ids=list(range(L-1,nd))
    def one(i):
        a=offsets[i-L+1]; b=offsets[i+1]; h,r2,_,_=dfa(x[a:b]); return h,r2
    rr=Parallel(n_jobs=N_JOBS,backend="loky",verbose=JOBLIB_VERBOSE)(delayed(one)(i) for i in ids)
    H=np.array([z[0] for z in rr],float); R=np.array([z[1] for z in rr],float); H[R<DFA_R2_MIN]=np.nan
    return H


def one_rep(model,rep,count_pool,empirical,sigma,garch):
    rng=np.random.default_rng(SEED+rep*100+int(hashlib.sha256(model.encode()).hexdigest()[:6],16)%100)
    counts=rng.choice(count_pool,size=ROLL_DAYS,replace=True).astype(int); x,off=generate_path(model,counts,empirical,sigma,garch,rng)
    out=[]
    for L in HORIZONS:
        # N-08: H is filtered for valid DFA fits before max_run is computed;
        # run length counts consecutive retained positions, not necessarily
        # uninterrupted calendar days. H[::L] is not assumed to overlap.
        H=rolling_H(x,off,L); D=np.abs(H-.5); valid=np.isfinite(D); H=H[valid]; D=D[valid]
        Hn=H[::L]; Dn=D[::L]
        threshold=float(np.nanquantile(Dn,.95)) if len(Dn)>=5 else np.nan
        rho=ac1(D); neff=len(D)*(1-rho)/(1+rho) if np.isfinite(rho) and rho<.999 else np.nan
        out.append({"Model":model,"Rep":rep+1,"Window_days":L,"N_step1":len(D),"N_nonoverlap":len(Dn),
                    "AC1_H_step1":ac1(H),"AC1_DH_step1":rho,"AC1_H_stepL":ac1(Hn),"AC1_DH_stepL":ac1(Dn),
                    "Approx_Neff_AR1_DH":neff,"MeanAbsDeltaDH_step1":float(np.nanmean(np.abs(np.diff(D)))) if len(D)>1 else np.nan,
                    "MeanAbsDeltaDH_stepL":float(np.nanmean(np.abs(np.diff(Dn)))) if len(Dn)>1 else np.nan,
                    "Threshold_DH_p95_nonoverlap":threshold,"MaxRun_step1_above_nonoverlap_p95":max_run(D>threshold) if np.isfinite(threshold) else np.nan})
    return out


def main(force=False):
    s1=load_checkpoint("stage1_data"); df=s1['df']; empirical=df['LogRet'].dropna().to_numpy(float); sigma=float(np.std(empirical,ddof=1))
    counts=df['LogRet'].groupby(df.index.normalize()).count().to_numpy(int); counts=counts[counts>=20]
    data_tag=str(s1.get('input_sha','NO_SHA'))[:12]
    gpath=CPDIR/f"garch_fit_{data_tag}.json"
    if not gpath.exists(): raise FileNotFoundError("Run stage6_dh_calibration.py first to calibrate N3 GARCH.")
    garch=json.loads(gpath.read_text(encoding='utf-8'))
    cp=CPDIR/f"rolling_overlap_{STAGE6_VERSION}_{data_tag}.pkl"; done=pd.read_pickle(cp) if cp.exists() and not force else pd.DataFrame()
    existing=set(zip(done.get('Model',[]),done.get('Rep',[]))) if len(done) else set()
    tasks=[(m,r) for m in MODELS for r in range(ROLL_REPS) if (m,r+1) not in existing]
    print(f"Stage6B: completed={len(existing)}/{len(MODELS)*ROLL_REPS}; missing={len(tasks)}")
    # Each replication already parallelizes rolling internally; running replications sequentially avoids oversubscription.
    for m,r in tasks:
        rr=one_rep(m,r,counts,empirical,sigma,garch); done=pd.concat([done,pd.DataFrame(rr)],ignore_index=True); pd.to_pickle(done,cp)
        print(f"  {m} rep {r+1}/{ROLL_REPS} saved",flush=True)
    summary=done.groupby(['Model','Window_days']).agg(
        Reps=('Rep','count'),AC1_DH_step1_mean=('AC1_DH_step1','mean'),AC1_DH_step1_q025=('AC1_DH_step1',lambda x:x.quantile(.025)),AC1_DH_step1_q975=('AC1_DH_step1',lambda x:x.quantile(.975)),
        AC1_DH_nonoverlap_mean=('AC1_DH_stepL','mean'),Approx_Neff_mean=('Approx_Neff_AR1_DH','mean'),MaxRun_mean=('MaxRun_step1_above_nonoverlap_p95','mean'),MaxRun_p95=('MaxRun_step1_above_nonoverlap_p95',lambda x:x.quantile(.95)),
        MeanAbsDelta_step1=('MeanAbsDeltaDH_step1','mean'),MeanAbsDelta_nonoverlap=('MeanAbsDeltaDH_stepL','mean')).reset_index()
    out=OUTDIR/'stage6b_rolling_overlap_results.xlsx'
    with pd.ExcelWriter(out,engine='openpyxl') as xw:
        summary.to_excel(xw,sheet_name='Summary',index=False); done.to_excel(xw,sheet_name='Replications',index=False)
        pd.DataFrame([{'Parameter':'ROLL_REPS','Value':ROLL_REPS},{'Parameter':'ROLL_DAYS','Value':ROLL_DAYS},{'Parameter':'HORIZONS','Value':str(HORIZONS)},{'Parameter':'MODELS','Value':str(MODELS)},{'Parameter':'DFA_R2_MIN','Value':DFA_R2_MIN}]).to_excel(xw,sheet_name='Parameters',index=False)
    summary.to_csv(OUTDIR/'rolling_overlap_summary.csv',index=False)
    print(summary.to_string(index=False)); print(f"[OK] {out}")

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--force',action='store_true'); a=ap.parse_args(); main(a.force)
