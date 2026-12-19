# -*- coding: utf-8 -*-
"""STAGE 3: parallel rolling DFA, stationarity, correlations, macro, HAR, and purged OOS."""
from config import *
from tabulate import tabulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE="stage3_rolling"


def main(force=False):
    if checkpoint_exists(STAGE) and not force:
        print(f"[{STAGE}] Checkpoint already exists. Use --force to recompute."); return
    if force:
        for p in CHECKPOINT_DIR.glob("rolling_*d_*.pkl"):
            p.unlink()
    s1=load_checkpoint("stage1_data"); s2=load_checkpoint("stage2_regime")
    df=s1["df"]; daily=s2["daily"].copy()
    with stage_logging(STAGE):
        mark_stage(3,"running"); tables={}
        print(f"Multi-horizon rolling with {N_JOBS} processes. Each window is checkpointed separately.")
        rolling=rolling_vol_and_dfa_parallel_resume(df,daily,ROLLING_WINDOWS,N_JOBS)
        rolling.to_csv(ROLLING_CSV)
        print(f"Rolling generated: {rolling.shape[0]:,} rows x {rolling.shape[1]} cols")

        # Main figure.
        fig,ax1=plt.subplots(figsize=(12,5)); ax1.plot(rolling.index,rolling[f"Jump_{PRIMARY_WINDOW}d"],lw=1); ax1.set_ylabel(f"Jump proxy {PRIMARY_WINDOW}d")
        ax2=ax1.twinx(); ax2.plot(rolling.index,rolling[f"D_H_{PRIMARY_WINDOW}d"],lw=1,alpha=.8); ax2.set_ylabel(f"|H-0.5| {PRIMARY_WINDOW}d"); fig.tight_layout(); fig.savefig(FIG_DIR/"rolling_Jump_vs_DH_primary.png",dpi=150); plt.close(fig)

        # Actual stationarity of central variables.
        stats=[stationarity_report(df["LogRet"],"LogRet intraday (15min)")]
        for w in ROLLING_WINDOWS:
            for col in (f"H_{w}d",f"D_H_{w}d",f"Jump_{w}d",f"YZ_{w}d"):
                stats.append(stationarity_report(rolling[col],col))
        stat_df=pd.DataFrame(stats); tables["Stationarity_ADF_KPSS"]=stat_df
        print(tabulate(stat_df,headers="keys",tablefmt="simple",showindex=False,floatfmt=".4f"))

        # Central association + FDR families.
        primary_pairs=[]; yz_pairs=[]; change_pairs=[]; corr_rows=[]
        for w in ROLLING_WINDOWS:
            cols=[f"H_{w}d",f"D_H_{w}d",f"YZ_{w}d",f"Jump_{w}d",f"R2_{w}d"]
            sub=rolling[cols].dropna().copy(); n0=len(sub); sub=sub[sub[f"R2_{w}d"]>=DFA_R2_MIN]
            if len(sub)<30: continue
            jump=sub[f"Jump_{w}d"]; dh=sub[f"D_H_{w}d"]; H=sub[f"H_{w}d"]; yz=sub[f"YZ_{w}d"]
            rp,_=pearsonr(jump,dh); _,pp,_=newey_west_corr_pvalue(jump,dh,w); rs,_=spearmanr(jump,dh)
            _,ps,_=newey_west_corr_pvalue(pd.Series(jump).rank().values,pd.Series(dh).rank().values,w)
            ry,_=pearsonr(yz,H); _,py,_=newey_west_corr_pvalue(yz,H,w)
            # C0/N-03: diff() follows the R2 filter; successive valid observations
            # need not be consecutive calendar days.
            d=pd.DataFrame({"dJump":jump.diff(),"dDH":dh.diff()}).dropna(); rd,pdlt,_=newey_west_corr_pvalue(d["dJump"],d["dDH"],max(1,min(w,30))) if len(d)>=30 else (np.nan,np.nan,None)
            robust_discrepancy_check(jump,dh,f"Jump_{w}d",f"D_H_{w}d")
            primary_pairs += [(f"Jump_DH_{w}d_Pearson",pp),(f"Jump_DH_{w}d_Spearman",ps)]; yz_pairs.append((f"YZ_H_{w}d_Pearson",py)); change_pairs.append((f"DeltaJump_DeltaDH_{w}d",pdlt))
            corr_rows.append({"Window_days":w,"N_obs":len(sub),"N_excluded_R2":n0-len(sub),"Pearson_r_Jump_DH":rp,"Pearson_p_HAC":pp,"Spearman_rho_Jump_DH":rs,"Spearman_p_HAC_rangos":ps,"Delta_r":rd,"Delta_p_HAC":pdlt,"YZ_H_r":ry,"YZ_H_p_HAC":py})
            print(f"{w}d: Jump-DH Pearson={rp:+.3f} pHAC={pp:.4g}; Spearman={rs:+.3f} pHAC={ps:.4g}; Δ={rd:+.3f} p={pdlt:.4g}")
        corr_df=pd.DataFrame(corr_rows); tables["MultiHorizon_Correlations"]=corr_df
        fdr_primary=fdr_table_from_pairs(primary_pairs,"Primary_Jump_vs_DH"); fdr_yz=fdr_table_from_pairs(yz_pairs,"Secondary_YZ_vs_H"); fdr_changes=fdr_table_from_pairs(change_pairs,"Robustness_First_Diferencias")

        if len(corr_df):
            fig,ax=plt.subplots(figsize=(7,5)); ax.plot(corr_df["Window_days"],corr_df["Pearson_r_Jump_DH"],"o-",label="Pearson"); ax.plot(corr_df["Window_days"],corr_df["Spearman_rho_Jump_DH"],"s--",label="Spearman"); ax.axhline(0,ls=":"); ax.legend(); ax.set_xlabel("Window (days)"); ax.set_ylabel("corr Jump vs |H-.5|"); fig.tight_layout(); fig.savefig(FIG_DIR/"perfil_horizon_Jump_DH.png",dpi=150); plt.close(fig)

        # Macro: same sample / same horizon.
        macro_rows=[]; macro_detail=[]; macro_pairs=[]; extra_stats=[]
        broad=pd.Series(dtype=float); vix=pd.Series(dtype=float)
        if USD_PATH.exists() and VIX_PATH.exists():
            broad=load_fred_series(USD_PATH,"Broad_USD_DTWEXBGS",STUDY_END_DATE); vix=load_fred_series(VIX_PATH,"VIX",STUDY_END_DATE)
            extra_stats += [stationarity_report(broad,"Broad_USD_DTWEXBGS level"),stationarity_report(vix,"VIX level")]
            ba=broad.reindex(daily.index).ffill(limit=5); va=vix.reindex(daily.index).ffill(limit=5)
            for w in ROLLING_WINDOWS:
                ur=np.log(ba/ba.shift(w)).rename("BroadUSD_Return_w"); vm=va.rolling(w,min_periods=max(10,int(.8*w))).mean().rename("VIX_Mean_w")
                extra_stats += [stationarity_report(ur,f"BroadUSD log-return {w}d"),stationarity_report(vm,f"VIX mean {w}d")]
                sub=rolling[[f"D_H_{w}d",f"Jump_{w}d",f"R2_{w}d"]].dropna(); sub=sub[sub[f"R2_{w}d"]>=DFA_R2_MIN]
                mrg=pd.concat([sub[f"D_H_{w}d"].rename("dist_H"),sub[f"Jump_{w}d"].rename("Jump"),ur,vm],axis=1).dropna()
                if len(mrg)<60: continue
                m0=sm.OLS(mrg["dist_H"],sm.add_constant(mrg[["Jump"]])).fit(cov_type="HAC",cov_kwds={"maxlags":w})
                m1=sm.OLS(mrg["dist_H"],sm.add_constant(mrg[["Jump","BroadUSD_Return_w","VIX_Mean_w"]])).fit(cov_type="HAC",cov_kwds={"maxlags":w})
                z=(mrg-mrg.mean())/mrg.std(ddof=0).replace(0,np.nan); z=z.dropna(); beta_std=np.nan
                if len(z)>=60:
                    mz=sm.OLS(z["dist_H"],sm.add_constant(z[["Jump","BroadUSD_Return_w","VIX_Mean_w"]])).fit(cov_type="HAC",cov_kwds={"maxlags":w}); beta_std=mz.params["Jump"]
                macro_rows.append({"Window_days":w,"N_sample_common":int(m1.nobs),"Date_start":mrg.index.min(),"Date_end":mrg.index.max(),"Beta_Jump_M0_same_sample":m0.params["Jump"],"p_Jump_M0_HAC":m0.pvalues["Jump"],"Beta_Jump_M1_controls":m1.params["Jump"],"p_Jump_M1_HAC":m1.pvalues["Jump"],"Beta_std_Jump_M1":beta_std,"R2_M0":m0.rsquared,"R2_M1":m1.rsquared})
                macro_pairs.append((f"Jump_controlled_macro_{w}d",m1.pvalues["Jump"]))
                for mn,mdl in [("M0_same_sample",m0),("M1_controls_horizon",m1)]:
                    ci=mdl.conf_int()
                    for term in mdl.params.index:
                        macro_detail.append({"Window_days":w,"Modelo":mn,"Variable":term,"Coef":mdl.params[term],"Std_Err_HAC":mdl.bse[term],"z_t":mdl.tvalues[term],"p_value":mdl.pvalues[term],"IC95_inf":ci.loc[term,0],"IC95_sup":ci.loc[term,1],"N_obs":int(mdl.nobs),"R2":mdl.rsquared})
                print(f"Macro {w}d: M0 pJump={m0.pvalues['Jump']:.4g}; M1 pJump={m1.pvalues['Jump']:.4g}")
        else:
            print("[Macro] DTWEXBGS/VIXCLS missing; block skipped")
        if extra_stats: tables["Stationarity_ADF_KPSS"]=pd.concat([stat_df,pd.DataFrame(extra_stats)],ignore_index=True)
        tables["Macro_M0_vs_M1_Same_Sample"]=pd.DataFrame(macro_rows); tables["Macro_Regression_Detail"]=pd.DataFrame(macro_detail)
        fdr_macro=fdr_table_from_pairs(macro_pairs,"Robustness_Macro_Jump_controlled")
        fdr_all=pd.concat([fdr_primary,fdr_yz,fdr_changes,fdr_macro],ignore_index=True); tables["FDR_Predefined_Families"]=fdr_all
        print("Primary FDR:"); print(tabulate(fdr_primary,headers="keys",tablefmt="simple",showindex=False,floatfmt=".4f"))

        # HAR with no look-ahead.
        hname=f"H_{PRIMARY_WINDOW}d_lag1"; hlag=rolling[f"H_{PRIMARY_WINDOW}d"].shift(1).rename(hname); har=build_har_features(daily["RV"]).join(hlag).dropna(); har_rows=[]
        if len(har)>=200:
            split=int(len(har)*.8); tr,te=har.iloc[:split],har.iloc[split:]
            mb=sm.OLS(tr["RV_target"],sm.add_constant(tr[["RV_d","RV_w","RV_m"]])).fit(); me=sm.OLS(tr["RV_target"],sm.add_constant(tr[["RV_d","RV_w","RV_m",hname]])).fit()
            pb=mb.predict(sm.add_constant(te[["RV_d","RV_w","RV_m"]],has_constant="add")); pe=me.predict(sm.add_constant(te[["RV_d","RV_w","RV_m",hname]],has_constant="add"))
            eb=te["RV_target"]-pb; ee=te["RV_target"]-pe; rb=float(np.sqrt(np.mean(eb**2))); re=float(np.sqrt(np.mean(ee**2))); ld=(eb**2-ee**2).values
            lm=sm.OLS(ld,np.ones((len(ld),1))).fit(cov_type="HAC",cov_kwds={"maxlags":5}); lp=float(lm.pvalues[0])
            print(f"HAR holdout: RMSE base={rb:.6f}, +H(t-1)={re:.6f}, improvement={(rb-re)/rb*100:+.3f}%, p_loss={lp:.4g}")
            for mn,mdl,rmse in [("HAR_base",mb,rb),("HAR_more_H_lag1",me,re)]:
                for term in mdl.params.index: har_rows.append({"Modelo":mn,"Variable":term,"Coef":mdl.params[term],"p_value_in_sample":mdl.pvalues[term],"RMSE_holdout":rmse,"LossDiff_p_HAC":lp})
        tables["HAR_RV_OOS_No_Lookahead"]=pd.DataFrame(har_rows)

        # Purged multi-fold OOS.
        of=[]; osum=[]; oy=[]
        for w in ROLLING_WINDOWS:
            sub=rolling[[f"Jump_{w}d",f"D_H_{w}d",f"H_{w}d",f"YZ_{w}d",f"R2_{w}d"]].dropna(); sub=sub[sub[f"R2_{w}d"]>=DFA_R2_MIN]
            c=purged_walk_forward_corr(sub,f"Jump_{w}d",f"D_H_{w}d",w)
            if len(c):
                of.append(c); osum.append({"Window_days":w,"N_folds_valid":len(c),"Median_r_test":float(c["r_test"].median()),"Fraction_r_test_negative":float((c["r_test"]<0).mean()),"Fraction_p_test_less_than_0.10":float((c["p_test_HAC"]<.10).mean()),"Fraction_sign_train_test_equal":float(c["Sign_equal"].mean())})
                print(f"OOS {w}d: median r_test={c['r_test'].median():+.3f}; negative sign={(c['r_test']<0).mean():.0%}")
            y=purged_walk_forward_corr(sub,f"YZ_{w}d",f"H_{w}d",w)
            if len(y): y["Relacion"]="YZ_vs_H_secondary"; oy.append(y)
        tables["OOS_Purged_Jump_DH_Folds"]=pd.concat(of,ignore_index=True) if of else pd.DataFrame(); tables["OOS_Purged_Jump_DH_Summary"]=pd.DataFrame(osum); tables["OOS_Purged_YZ_H_Folds"]=pd.concat(oy,ignore_index=True) if oy else pd.DataFrame()

        payload={"rolling_df":rolling,"correlation_df":corr_df,"fdr_primary":fdr_primary,"fdr_all":fdr_all,
                 "macro_available":bool(USD_PATH.exists() and VIX_PATH.exists())}
        save_checkpoint(STAGE,payload); save_stage_tables(STAGE,tables); rolling.to_csv(ROLLING_CSV)
        mark_stage(3,"complete",f"rolling {ROLLING_WINDOWS}; {len(corr_df)} horizons valid")
        print("[OK] Stage 3 saved. Stage 4 can be started in a subsequent session.")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); a=p.parse_args(); main(a.force)
