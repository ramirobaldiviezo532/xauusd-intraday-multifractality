# -*- coding: utf-8 -*-
"""STAGE 2: multi-specification PELT, MS-AR, and DFA by segment."""
from config import *
from tabulate import tabulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE="stage2_regime"


def _annual_dfa_one(year, values):
    H,r2,scales,F=dfa(values)
    return {"Year":year,"N_returns_intraday":int(np.isfinite(values).sum()),"H_DFA":H,"R2_scaling":r2}


def _segment_dfa_one(regime_id, days, vals):
    H,r2,_,_=dfa(vals); bs=dfa_biscale(vals,min_window=10)
    out={"Regime_ID":int(regime_id),"Days":int(days),"N_returns_intraday":int(np.isfinite(vals).sum()),"H_DFA_one_line":H,"R2_one_line":r2}
    if bs is not None:
        out.update({"alpha_short":bs["alpha_short"],"R2_short":bs["r2_short"],"alpha_long":bs["alpha_long"],"R2_long":bs["r2_long"],
                    "break_scale_bars":bs["break_scale_bars"],"Delta_BIC_favor_two_lines":bs["delta_bic_favor_two_lines"]})
    return out


def main(force=False):
    if checkpoint_exists(STAGE) and not force:
        print(f"[{STAGE}] Checkpoint already exists. Use --force to recompute."); return
    s1=load_checkpoint("stage1_data"); df=s1["df"]; daily=s1["daily"].copy(); ann=s1["ANNUALIZATION_DAYS"]; nret=s1["N_RETURNS_MEDIAN"]
    with stage_logging(STAGE):
        mark_stage(2,"running"); tables={}
        print("PELT: parallel grid of 2 series x 4 min_size values, reusing each fit for 6 penalties.")
        series={"log_RV":np.log(daily["RV"].replace(0,np.nan)).dropna(),"log_YZ_intraday":np.log(daily["Yang_Zhang"].replace(0,np.nan)).dropna()}
        grid,records=pelt_multispec_grid_parallel(series,n_jobs=N_JOBS)
        total=len(series)*len(PELT_MIN_SIZES)*len(PELT_PENALTY_MULTIPLIERS)
        consensus=cluster_changepoint_records(records,total,list(series.keys()),PELT_CLUSTER_TOL_DAYS,PELT_CONSENSUS_SUPPORT)
        robust=sorted(pd.to_datetime(consensus.loc[consensus["Robust"],"Date_consensus"].tolist())) if len(consensus) else []
        tables["PELT_Multispecification_Grid"]=grid; tables["PELT_All_Detections"]=records; tables["PELT_Consensus_Changepoints"]=consensus
        print(tabulate(grid[["Series","Min_size_days","Multiplicador_penalizacion","N_changepoints"]],headers="keys",tablefmt="simple",showindex=False))
        print(f"PELT robust consensus: {len(robust)} changepoints")

        ms_ok=True
        try:
            _,p_high,_,means=markov_switching_regime(series["log_RV"],1); episodes=find_high_regime_episodes(p_high,0.5,10)
        except Exception as exc:
            ms_ok=False; p_high=pd.Series(dtype=float); means=[np.nan,np.nan]; episodes=[]; print(f"[MS-AR] failure: {exc}")
        tables["MS_AR_High_Regime_Prob"]=pd.DataFrame({"Date":p_high.index,"Prob_Regime_High":p_high.values})
        tables["MS_AR_High_Vol_Episodes"]=pd.DataFrame([{"Start":a,"End":b,"Duration_obs":d} for a,b,d in episodes]) if episodes else pd.DataFrame(columns=["Start","End","Duration_obs"])
        if ms_ok: print(f"MS-AR weighted means: low={min(means):.6f}, high={max(means):.6f}; episodes={len(episodes)}")

        boundaries=[]
        for a,b,_ in episodes: boundaries.extend([(pd.Timestamp(a),"Start"),(pd.Timestamp(b),"End")])
        crows=[]; brows=[]
        if robust and boundaries:
            for d in robust:
                ds=[abs((pd.Timestamp(d)-bd).days) for bd,_ in boundaries]; j=int(np.argmin(ds)); bd,t=boundaries[j]
                crows.append({"Changepoint_PELT_robust":d,"Boundary_MSAR_more_nearest":bd,"Type_boundary_MSAR":t,"Separation_days":ds[j],"Matching_15d":ds[j]<=PELT_CLUSTER_TOL_DAYS})
            for bd,t in boundaries:
                ds=[abs((bd-pd.Timestamp(d)).days) for d in robust]; j=int(np.argmin(ds))
                brows.append({"Boundary_MSAR":bd,"Type_boundary_MSAR":t,"Changepoint_PELT_more_nearest":robust[j],"Separation_days":ds[j],"Covered_by_PELT_15d":ds[j]<=PELT_CLUSTER_TOL_DAYS})
        cdf=pd.DataFrame(crows); bdf=pd.DataFrame(brows); tables["PELT_MSAR_Agreement"]=cdf; tables["MSAR_Coverage_by_PELT"]=bdf
        if len(cdf): print(f"Agreement PELT->MSAR: {cdf['Matching_15d'].mean():.1%}; MSAR->PELT: {bdf['Covered_by_PELT_15d'].mean():.1%}")

        break_arr=np.asarray(robust,dtype="datetime64[ns]")
        daily["Regime_ID"]=np.searchsorted(break_arr,daily.index.values,side="right") if len(break_arr) else 0
        daily["Regime_ID"]=daily["Regime_ID"].astype("Int64")
        bounds=[]
        for rid,g in daily.groupby("Regime_ID"):
            bounds.append({"Regime_ID":int(rid),"Date_Start":g.index.min().date(),"Date_End":g.index.max().date(),"Days":len(g)})
        bounds_df=pd.DataFrame(bounds)
        reg=daily.groupby("Regime_ID").agg(
            Days=("RV","count"),RV=("RV",lambda x:annualize_rms(x,ann)),Parkinson=("Parkinson",lambda x:annualize_rms(x,ann)),
            Garman_Klass=("Garman_Klass",lambda x:annualize_rms(x,ann)),Rogers_Satchell=("Rogers_Satchell",lambda x:annualize_rms(x,ann)),Yang_Zhang=("Yang_Zhang",lambda x:annualize_rms(x,ann))).reset_index()
        tables["Volatility_Consensus_Segments"]=bounds_df.merge(reg,on=["Regime_ID","Days"])
        print(tabulate(bounds_df,headers="keys",tablefmt="simple",showindex=False))

        fig,ax=plt.subplots(figsize=(12,5)); ax.plot(daily.index,daily["RV"],lw=.8,label="Daily RV")
        for d in robust: ax.axvline(d,ls="--",lw=1,alpha=.8)
        ax.set_title("Daily RV and robust PELT consensus changepoints"); ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR/"changepoints_consensus_RV.png",dpi=150); plt.close(fig)

        lag1=float(df["LogRet"].autocorr(lag=1)); print(f"Lag-1 autocorr LogRet={lag1:+.4f}")

        # Parallel annual DFA.
        annual_tasks=[(int(y),g["LogRet"].values) for y,g in df.groupby(df.index.year)]
        drows=Parallel(n_jobs=N_JOBS,backend="loky",verbose=JOBLIB_VERBOSE)(delayed(_annual_dfa_one)(y,v) for y,v in annual_tasks)
        dfa_summary=pd.DataFrame(drows); tables["DFA_Annual_Context"]=dfa_summary
        print(tabulate(dfa_summary,headers="keys",tablefmt="simple",showindex=False,floatfmt=".4f"))

        bs=dfa_biscale(df["LogRet"].values,min_window=10); sens=[]
        if bs is not None:
            print(f"Two-scale DFA: alpha_short={bs['alpha_short']:.4f}; alpha_long={bs['alpha_long']:.4f}; crossover~{bs['break_scale_bars']:.0f} bars (~{bs['break_scale_bars']/max(nret,1):.1f} days); DeltaBIC={bs['delta_bic_favor_two_lines']:+.2f}")
            tables["DFA_TwoScale_Full_Sample"]=pd.DataFrame([{k:v for k,v in bs.items() if k not in ("scales","F","split")}])
        for mw in (10,12,15):
            z=dfa_biscale(df["LogRet"].values,min_window=mw)
            if z is not None:
                sens.append({"min_window":mw,"alpha_short":z["alpha_short"],"R2_short":z["r2_short"],"alpha_long":z["alpha_long"],"R2_long":z["r2_long"],"break_scale_bars":z["break_scale_bars"],"break_scale_approx_days":z["break_scale_bars"]/max(nret,1),"Delta_BIC_favor_two_lines":z["delta_bic_favor_two_lines"],"n_short":z["n_short"],"n_long":z["n_long"]})
        tables["DFA_TwoScale_Sensitivity"]=pd.DataFrame(sens)

        # Parallel segment-level DFA.
        seg_tasks=[]
        for _,row in bounds_df.iterrows():
            start=pd.Timestamp(row["Date_Start"]); end=pd.Timestamp(row["Date_End"])+pd.Timedelta(days=1)
            vals=df.loc[(df.index>=start)&(df.index<end),"LogRet"].to_numpy(dtype=float)
            seg_tasks.append((int(row["Regime_ID"]),int(row["Days"]),vals))
        segrows=Parallel(n_jobs=N_JOBS,backend="loky",max_nbytes="10M",mmap_mode="r",verbose=JOBLIB_VERBOSE)(delayed(_segment_dfa_one)(rid,days,vals) for rid,days,vals in seg_tasks)
        tables["DFA_by_Consensus_Segment"]=pd.DataFrame(segrows)

        payload={"daily":daily,"robust_break_dates":robust,"regime_bounds_df":bounds_df,"lag1_autocorr":lag1,
                 "pelt_consensus_df":consensus,"ms_episodes":episodes,"regime_weighted_means":means}
        save_checkpoint(STAGE,payload); save_stage_tables(STAGE,tables); daily.to_csv(DAILY_CSV)
        mark_stage(2,"complete",f"{len(robust)} robust changepoints; {len(bounds_df)} segments")
        print("[OK] Stage 2 saved. daily.csv enriched with Regime_ID.")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); a=p.parse_args(); main(a.force)
