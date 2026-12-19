# -*- coding: utf-8 -*-
"""STAGE 4: resumable MF-DFA, shuffle, and IAAFT; 30m robustness and final Excel."""
from config import *
from tabulate import tabulate
import platform
import importlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE="stage4_multifractal"


def _pkg_version(name):
    try:
        return getattr(importlib.import_module(name),"__version__","unknown")
    except Exception:
        return "not available"


def main(force=False):
    if checkpoint_exists(STAGE) and not force:
        print(f"[{STAGE}] Final checkpoint already exists. Use --force to regenerate it."); return
    if force:
        for p in CHECKPOINT_DIR.glob("mfdfa_*_progress_*.pkl"):
            p.unlink()
    s1=load_checkpoint("stage1_data"); s2=load_checkpoint("stage2_regime"); s3=load_checkpoint("stage3_rolling")
    df=s1["df"]; daily=s2["daily"].copy(); rolling=s3["rolling_df"]; corr=s3["correlation_df"]
    with stage_logging(STAGE):
        mark_stage(4,"running"); tables={}
        x=df["LogRet"].to_numpy(dtype=float); x=x[np.isfinite(x)]
        print(f"Original MF-DFA on {len(x):,} valid returns.")
        mf=mf_dfa(x)
        if mf is None:
            raise RuntimeError("MF-DFA could not be estimated.")
        hr=mfdfa_range(mf); av=mf["alpha"].dropna().to_numpy(float); da=float(av.max()-av.min()) if len(av)>=2 else np.nan
        print(tabulate(mf,headers="keys",tablefmt="simple",showindex=False,floatfmt=".4f"))
        print(f"h(q) range={hr:.4f}; Delta_alpha={da:.4f}")

        floors=[]
        for floor in MF_FLOOR_SENSITIVITY:
            z=mf_dfa(x,variance_floor=floor); a=z["alpha"].dropna().to_numpy(float) if z is not None else np.array([])
            floors.append({"Variance_floor":floor,"h_q_range":mfdfa_range(z) if z is not None else np.nan,"Delta_alpha":float(a.max()-a.min()) if len(a)>=2 else np.nan})
        floor_df=pd.DataFrame(floors); tables["MFDFA_hq_Spectrum"]=mf.assign(h_q_range=hr,Delta_alpha=da); tables["MFDFA_Floor_Sensitivity"]=floor_df

        # Shuffles: parallel batches + granular checkpoint.
        print(f"\nShuffle test: {N_SURROGATES} surrogates, batches={SURROGATE_BATCH_SIZE}, processes={N_JOBS}")
        sh=mfdfa_shuffle_resume(x,N_SURROGATES)
        shr=sh["h_range_shuffled"].dropna().to_numpy(float)
        # C0/M-07: empirical shuffle p is evaluated on h_range (W_h), NOT Delta_alpha.
        p_sh=(np.sum(shr>=hr)+1)/(len(shr)+1) if len(shr) else np.nan; q95=float(np.percentile(shr,95)) if len(shr) else np.nan
        print(f"Shuffle: mean={np.nanmean(shr):.4f}; p95={q95:.4f}; p_emp={p_sh:.4f}; n={len(shr)}")
        tables["MFDFA_Surrogates_Shuffle"]=sh

        # IAAFT: parallel batches + granular checkpoint.
        print(f"\nIAAFT: {N_IAAFT_SURROGATES} surrogates, max_iter={IAAFT_MAX_ITER}, processes={N_JOBS}")
        ia=mfdfa_iaaft_resume(x,N_IAAFT_SURROGATES)
        iar=ia["h_range_IAAFT"].dropna().to_numpy(float)
        # C0/M-08: empirical IAAFT p also uses h_range (W_h), NOT Delta_alpha.
        p_ia=(np.sum(iar>=hr)+1)/(len(iar)+1) if len(iar) else np.nan; q95ia=float(np.percentile(iar,95)) if len(iar) else np.nan
        spec_med=float(ia["Error_spectral_rel_L2"].median()) if len(ia) else np.nan; spec_max=float(ia["Error_spectral_rel_L2"].max()) if len(ia) else np.nan
        print(f"IAAFT: mean h_range={np.nanmean(iar):.4f}; p95={q95ia:.4f}; p_emp={p_ia:.4f}; n={len(iar)}")
        print(f"IAAFT spectral fidelity: median L2 error={spec_med:.3e}; max={spec_max:.3e}")
        tables["MFDFA_Surrogates_IAAFT"]=ia
        summary=pd.DataFrame([{
            "h_range_original":hr,"Delta_alpha_original":da,
            "shuffle_mean":float(np.nanmean(shr)) if len(shr) else np.nan,"shuffle_p95":q95,"shuffle_p_emp":p_sh,"N_shuffle_valid":len(shr),
            "IAAFT_mean":float(np.nanmean(iar)) if len(iar) else np.nan,"IAAFT_p95":q95ia,"IAAFT_p_emp":p_ia,"N_IAAFT_valid":len(iar),
            "IAAFT_error_spectral_median":spec_med,"IAAFT_error_spectral_max":spec_max,
            "Inference_shuffle":"marginal alone insufficient" if np.isfinite(p_sh) and p_sh<.05 else "not distinguishable from marginal",
            "Inference_IAAFT":"additional nonlinear temporal structure" if np.isfinite(p_ia) and p_ia<.05 else "not distinguishable from linear+marginal null",
        }]); tables["MFDFA_Surrogates_Summary"]=summary

        # MF-DFA figure.
        fig,ax=plt.subplots(figsize=(6,5)); ax.plot(mf["q"],mf["h(q)"],"o-"); ax.axhline(.5,ls=":"); ax.set_xlabel("q"); ax.set_ylabel("h(q)"); ax.set_title("MF-DFA: h(q) spectrum"); fig.tight_layout(); fig.savefig(FIG_DIR/"MFDFA_spectrum_hq.png",dpi=150); plt.close(fig)

        # 15m -> 30m frequency robustness, complete relationship.
        print("\n15m vs 30m frequency robustness: recomputing Jump-DH.")
        d30raw=resample_ohlc(df,"30min"); d30,day30=realized_daily_from_frequency(d30raw,30)
        comp=pd.DataFrame({"BV_RV2_Ratio_15min_mean":[daily["BV_to_RV2_Ratio_Pct"].mean()],"BV_RV2_Ratio_30min_mean":[day30["BV_to_RV2_Ratio_Pct"].mean()],"Jump_15min_mean":[daily["Jump_Component"].mean()],"Jump_30min_mean":[day30["Jump_Component"].mean()]})
        cj=pd.concat([daily["Jump_Component"].rename("Jump15"),day30["Jump_Component"].rename("Jump30")],axis=1).dropna()
        if len(cj)>=30:
            r,p=pearsonr(cj["Jump15"],cj["Jump30"]); comp["Corr_daily_Jump15_Jump30"]=r; comp["p_corr_daily"]=p
        roll30=rolling_jump_h_frequency(d30,day30,MICROSTRUCTURE_WINDOWS,n_jobs=N_JOBS)
        rows=[]
        for w in MICROSTRUCTURE_WINDOWS:
            sub=roll30[[f"Jump30_{w}d",f"H30_{w}d",f"R2_30_{w}d"]].dropna(); sub=sub[sub[f"R2_30_{w}d"]>=DFA_R2_MIN].copy(); sub["D_H30"]=(sub[f"H30_{w}d"]-.5).abs()
            if len(sub)>=30:
                r30,p30,_=newey_west_corr_pvalue(sub[f"Jump30_{w}d"],sub["D_H30"],w); rho,_=spearmanr(sub[f"Jump30_{w}d"],sub["D_H30"]); _,ps,_=newey_west_corr_pvalue(sub[f"Jump30_{w}d"].rank(),sub["D_H30"].rank(),w)
            else: r30=p30=rho=ps=np.nan
            base=corr.loc[corr["Window_days"]==w]
            r15=float(base.iloc[0]["Pearson_r_Jump_DH"]) if len(base) else np.nan; p15=float(base.iloc[0]["Pearson_p_HAC"]) if len(base) else np.nan; s15=float(base.iloc[0]["Spearman_rho_Jump_DH"]) if len(base) else np.nan
            rows.append({"Window_days":w,"Pearson_r_15min":r15,"p_HAC_15min":p15,"Spearman_15min":s15,"Pearson_r_30min":r30,"p_HAC_30min":p30,"Spearman_30min":rho,"p_HAC_rangos_30min":ps,"Same_sign_Pearson":bool(np.sign(r15)==np.sign(r30)) if np.isfinite(r15) and np.isfinite(r30) else False,"N_30min":len(sub)})
            print(f"{w}d: r15={r15:+.3f}; r30={r30:+.3f}; p30={p30:.4g}")
        tables["Frequency_Robustness_Summary"]=comp; tables["Jump_DH_Frequency_Robustness"]=pd.DataFrame(rows)

        # Final metadata.
        input_sha=s1["input_sha"]; usd_sha=file_sha256(USD_PATH) if USD_PATH.exists() else "UNAVAILABLE"; vix_sha=file_sha256(VIX_PATH) if VIX_PATH.exists() else "UNAVAILABLE"
        meta=[
            {"Parameter":"Methodological version","Value":PIPELINE_VERSION},
            {"Parameter":"Final execution date","Value":pd.Timestamp.now().isoformat()},
            {"Parameter":"CPU workers joblib","Value":N_JOBS},
            {"Parameter":"BLAS threads by worker","Value":"1 (OMP/MKL/OpenBLAS/NUMEXPR)"},
            {"Parameter":"OHLCV file","Value":str(OHLCV_PATH)}, {"Parameter":"SHA256 OHLCV","Value":input_sha},
            {"Parameter":"XAUUSD data provider","Value":DATA_VENDOR},{"Parameter":"Source time zone","Value":SOURCE_TIMEZONE},{"Parameter":"Session/day","Value":SESSION_DEFINITION},
            {"Parameter":"Date range","Value":f"{df.index.min()} -> {df.index.max()}"},{"Parameter":"STUDY_END_DATE","Value":str(STUDY_END_DATE)},
            {"Parameter":"Loaded bars","Value":len(df)},{"Parameter":"Days","Value":len(daily)},
            {"Parameter":"Median bars/day","Value":s1["N_CANDLES_MEDIAN"]},{"Parameter":"Median returns/day","Value":s1["N_RETURNS_MEDIAN"]},
            {"Parameter":"Effective trading days/year","Value":s1["ANNUALIZATION_DAYS"]},{"Parameter":"Rolling windows","Value":str(ROLLING_WINDOWS)},
            {"Parameter":"PELT min_size","Value":str(PELT_MIN_SIZES)},{"Parameter":"PELT penalties","Value":str(PELT_PENALTY_MULTIPLIERS)},{"Parameter":"Robust PELT change points","Value":len(s2["robust_break_dates"])},
            {"Parameter":"MS-AR search_reps","Value":MS_SEARCH_REPS},{"Parameter":"Random seed","Value":RANDOM_SEED},
            {"Parameter":"MF-DFA q","Value":str(MF_Q_VALUES)},{"Parameter":"N shuffles","Value":N_SURROGATES},{"Parameter":"N IAAFT","Value":N_IAAFT_SURROGATES},
            {"Parameter":"IAAFT max_iter/tol","Value":f"{IAAFT_MAX_ITER}/{IAAFT_CONVERGENCE_TOL}"},{"Parameter":"Median IAAFT spectral error","Value":spec_med},
            {"Parameter":"OOS folds","Value":OOS_N_FOLDS},{"Parameter":"OOS purge","Value":"equal to window length"},
            {"Parameter":"Series USD","Value":"FRED DTWEXBGS Nominal Broad U.S. Dollar Index"},{"Parameter":"SHA256 DTWEXBGS","Value":usd_sha},{"Parameter":"SHA256 VIX","Value":vix_sha},
            {"Parameter":"Python","Value":platform.python_version()},{"Parameter":"pandas","Value":_pkg_version("pandas")},{"Parameter":"numpy","Value":_pkg_version("numpy")},{"Parameter":"scipy","Value":_pkg_version("scipy")},{"Parameter":"statsmodels","Value":_pkg_version("statsmodels")},{"Parameter":"ruptures","Value":_pkg_version("ruptures")},{"Parameter":"joblib","Value":_pkg_version("joblib")},
        ]
        tables["Parameters_Reproducibility"]=pd.DataFrame(meta)

        # Merge all four stages and produce final Excel.
        all_tables={}
        for name in ("stage1_data","stage2_regime","stage3_rolling"):
            all_tables.update(load_stage_tables(name))
        all_tables.update(tables)
        path=export_all_tables(all_tables,FINAL_EXCEL)
        daily.to_csv(DAILY_CSV); rolling.to_csv(ROLLING_CSV)
        save_checkpoint(STAGE,{"mfdfa_result":mf,"mfdfa_summary":summary,"final_excel":str(path)})
        save_stage_tables(STAGE,tables); mark_stage(4,"complete",f"Excel final: {path}")
        print(f"\n[OK] Pipeline completed. Final Excel: {path}")
        print(f"[OK] If IAAFT/shuffle is interrupted, completed surrogates are retained on rerun in {CHECKPOINT_DIR}.")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); a=p.parse_args(); main(a.force)
