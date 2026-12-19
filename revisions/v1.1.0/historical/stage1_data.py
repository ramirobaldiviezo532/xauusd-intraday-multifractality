# -*- coding: utf-8 -*-
"""STAGE 1: loading, QA, equally spaced returns, daily estimators, and checkpoint."""
from config import *
from tabulate import tabulate

STAGE = "stage1_data"


def main(force=False):
    if checkpoint_exists(STAGE) and not force:
        print(f"[{STAGE}] Checkpoint already exists. Use --force to recompute.")
        return

    with stage_logging(STAGE):
        mark_stage(1, "running")
        np.random.seed(RANDOM_SEED)
        tables = {}

        if not OHLCV_PATH.exists():
            raise FileNotFoundError(f"OHLCV file not found: {OHLCV_PATH}")
        print(f"Loading dataset: {OHLCV_PATH}", flush=True)
        required = ["Date", "Time", "Open", "High", "Low", "Close"]
        df = pd.read_csv(OHLCV_PATH)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        for c in ["Open", "High", "Low", "Close"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        n_raw = len(df)
        df["Date"] = df["Date"].astype(str); df["Time"] = df["Time"].astype(str)
        df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y%m%d %H:%M:%S", errors="coerce")
        n_bad_dt = int(df["Datetime"].isna().sum())
        n_bad_num = int(df[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum())
        if n_bad_dt or n_bad_num:
            raise ValueError(f"Critical QA: invalid timestamps={n_bad_dt}, nonnumeric/NaN OHLC={n_bad_num}")
        df = df.set_index("Datetime").sort_index()

        n_dup = int(df.index.duplicated(keep=False).sum())
        nonpositive = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        invalid = ((df["High"] < df[["Open", "Close", "Low"]].max(axis=1)) |
                   (df["Low"] > df[["Open", "Close", "High"]].min(axis=1)) |
                   (df["High"] < df["Low"]))
        if n_dup:
            raise ValueError(f"Critical QA: {n_dup} rows with duplicate timestamps")
        if nonpositive.any():
            raise ValueError(f"Critical QA: {int(nonpositive.sum())} rows with nonpositive prices (<= 0)")
        if invalid.any():
            raise ValueError(f"Critical QA: {int(invalid.sum())} rows violate OHLC geometry")

        n_before = len(df)
        df = df[df.index <= STUDY_END_DATE].copy()
        n_dropped = n_before - len(df)
        gap_minutes = df.index.to_series().diff().dt.total_seconds().div(60.0)
        candles_per_day = df["Close"].groupby(df.index.normalize()).size()
        median_candles = float(candles_per_day.median())
        low_days = candles_per_day[candles_per_day < 0.75 * median_candles]

        qa = pd.DataFrame([
            {"Metric": "Raw rows read", "Value": n_raw},
            {"Metric": "Rows after STUDY_END_DATE", "Value": len(df)},
            {"Metric": "Duplicate timestamps", "Value": n_dup},
            {"Metric": "Invalid OHLC rows", "Value": int(invalid.sum())},
            {"Metric": "Non-positive prices", "Value": int(nonpositive.sum())},
            {"Metric": "Distinct days", "Value": int(candles_per_day.size)},
            {"Metric": "Median bars/day", "Value": median_candles},
            {"Metric": "Bars/day p05", "Value": float(candles_per_day.quantile(0.05))},
            {"Metric": "Bars/day p95", "Value": float(candles_per_day.quantile(0.95))},
            {"Metric": "Days below 75% of median", "Value": int(len(low_days))},
            {"Metric": "Gaps over 30 minutes", "Value": int((gap_minutes > 30).sum())},
            {"Metric": "Gaps over 6 hours", "Value": int((gap_minutes > 360).sum())},
            {"Metric": "Gaps over 24 hours", "Value": int((gap_minutes > 1440).sum())},
        ])
        tables["QA_Intraday_Data"] = qa
        tables["QA_Daily_Coverage"] = candles_per_day.rename("N_bars").to_frame().reset_index().rename(columns={"Datetime":"Date","index":"Date"})
        print(f"Range: {df.index.min()} -> {df.index.max()} | {len(df):,} bars | excluded by date={n_dropped}")
        if DATA_VENDOR == "PENDING_DOCUMENTATION" or SOURCE_TIMEZONE == "PENDING_DOCUMENTATION":
            print("[QA-METADATA] provider/timezone still pending documentation.")

        # Returns: only exactly equally spaced intervals.
        df["LogRet_Global"] = np.log(df["Close"] / df["Close"].shift(1))
        delta = df.index.to_series().diff().dt.total_seconds().div(60.0)
        good = np.isclose(delta.values, EXPECTED_BAR_MINUTES, rtol=0.0, atol=1e-9)
        # C0: Only temporally adjacent close-to-close LogRet is retained.
        df["LogRet"] = df["LogRet_Global"].where(good)
        n_nonstandard = int((delta.notna() & ~pd.Series(good, index=df.index)).sum())
        qa = pd.concat([qa, pd.DataFrame([{"Metric": f"Intervals != {EXPECTED_BAR_MINUTES}min excluded", "Value": n_nonstandard}])], ignore_index=True)
        tables["QA_Intraday_Data"] = qa
        print(f"Returns excluded because interval !={EXPECTED_BAR_MINUTES}m: {n_nonstandard:,}")

        df["LogHL"] = np.log(df["High"] / df["Low"])
        df["LogCO"] = np.log(df["Close"] / df["Open"])
        # C0: LogOC may reflect a session-opening gap even when LogRet is filtered.
        df["LogOC"] = np.log(df["Open"] / df["Close"].shift(1))
        df["LogHC"] = np.log(df["High"] / df["Close"])
        df["LogHO"] = np.log(df["High"] / df["Open"])
        df["LogLC"] = np.log(df["Low"] / df["Close"])
        df["LogLO"] = np.log(df["Low"] / df["Open"])
        df["GK_term"] = 0.5*df["LogHL"]**2 - (2*np.log(2)-1)*df["LogCO"]**2
        df["RS_term"] = df["LogHC"]*df["LogHO"] + df["LogLC"]*df["LogLO"]
        df_ret = df.dropna(subset=["LogRet"]).copy()

        n_candles = by_day(df["Close"]).apply(len)
        n_returns = by_day(df_ret["LogRet"]).apply(len)
        N_CANDLES_MEDIAN = int(n_candles.median()); N_RETURNS_MEDIAN = int(n_returns.median())
        n_years = (df.index.max() - df.index.min()).days / 365.25
        ANNUALIZATION_DAYS = df.index.normalize().nunique() / n_years
        print(f"Median bars/day={N_CANDLES_MEDIAN}; valid returns/day={N_RETURNS_MEDIAN}; days/year={ANNUALIZATION_DAYS:.2f}")

        daily = pd.DataFrame()
        daily["RV"] = by_day(df_ret["LogRet"]).apply(lambda x: np.sqrt(np.sum(np.asarray(x,float)**2)))
        daily["Parkinson"] = by_day(df["LogHL"]).apply(lambda x: np.sqrt(np.maximum(np.sum(x**2)/(4*np.log(2)),0)))
        daily["Garman_Klass"] = by_day(df["GK_term"]).apply(lambda x: np.sqrt(np.maximum(np.sum(x),0)))
        daily["Rogers_Satchell"] = by_day(df["RS_term"]).apply(lambda x: np.sqrt(np.maximum(np.sum(x),0)))
        daily["Yang_Zhang"] = df.groupby(df.index.normalize()).apply(yang_zhang)
        daily_ohlc = df.groupby(df.index.normalize()).agg(Open=("Open","first"),High=("High","max"),Low=("Low","min"),Close=("Close","last"))
        daily[f"Yang_Zhang_MultiDia_{YZ_MULTIDAY_WINDOW}d"] = yang_zhang_multiday(daily_ohlc, YZ_MULTIDAY_WINDOW)
        yz_comp = daily[["Yang_Zhang", f"Yang_Zhang_MultiDia_{YZ_MULTIDAY_WINDOW}d"]].dropna()
        if len(yz_comp) >= 30:
            r,_ = pearsonr(yz_comp.iloc[:,0], yz_comp.iloc[:,1])
            print(f"Intraday YZ vs conventional {YZ_MULTIDAY_WINDOW}d: r={r:+.3f} n={len(yz_comp)}")
            tables["YZ_Intraday_Multiday_Robust"] = yz_comp.reset_index().rename(columns={"Datetime":"Date","index":"Date"})

        daily["Bipower_Var"] = by_day(df_ret["LogRet"]).apply(bipower_variation)
        daily["Jump_Component"] = np.maximum(daily["RV"]**2 - daily["Bipower_Var"], 0)
        daily["Jump_Variation_Proxy"] = daily["Jump_Component"]
        daily["BV_to_RV2_Ratio_Pct"] = np.where(daily["RV"]**2>0, daily["Bipower_Var"]/daily["RV"]**2*100, np.nan)
        daily["Diffusion_Pct"] = daily["BV_to_RV2_Ratio_Pct"]
        daily["Kurtosis"] = by_day(df_ret["LogRet"]).apply(lambda x: x.kurtosis())
        daily["Skewness"] = by_day(df_ret["LogRet"]).apply(lambda x: x.skew())
        daily["Extreme_Candles"] = by_day(df_ret["LogRet"]).apply(lambda x: np.sum(np.abs(x)>EXTREME_RETURN_THRESHOLD))
        daily.index = pd.to_datetime(daily.index); daily["Year"] = daily.index.year

        summary = daily.groupby("Year").agg(
            Days=("RV","count"),
            RV=("RV",lambda x: annualize_rms(x,ANNUALIZATION_DAYS)),
            Parkinson=("Parkinson",lambda x: annualize_rms(x,ANNUALIZATION_DAYS)),
            Garman_Klass=("Garman_Klass",lambda x: annualize_rms(x,ANNUALIZATION_DAYS)),
            Rogers_Satchell=("Rogers_Satchell",lambda x: annualize_rms(x,ANNUALIZATION_DAYS)),
            Yang_Zhang=("Yang_Zhang",lambda x: annualize_rms(x,ANNUALIZATION_DAYS)),
        ).reset_index()
        summary_extra = daily.groupby("Year").agg(
            Kurtosis_Mean=("Kurtosis","mean"), Skewness_Mean=("Skewness","mean"),
            Jumps_Extreme=("Extreme_Candles","sum"), BV_RV2_Ratio_Pct=("BV_to_RV2_Ratio_Pct","mean"),
            RV_Max_Daily=("RV",lambda x: x.max()*np.sqrt(ANNUALIZATION_DAYS)*100),
            RV_Median=("RV",lambda x: x.median()*np.sqrt(ANNUALIZATION_DAYS)*100),
        ).reset_index()
        tables["Annual_Calendar_Context"] = summary.merge(summary_extra,on="Year")
        print(tabulate(summary.tail(8),headers="keys",tablefmt="simple",showindex=False,floatfmt=".2f"))

        input_sha = file_sha256(OHLCV_PATH)
        payload = {
            "df": df,
            "daily": daily,
            "N_CANDLES_MEDIAN": N_CANDLES_MEDIAN,
            "N_RETURNS_MEDIAN": N_RETURNS_MEDIAN,
            "ANNUALIZATION_DAYS": ANNUALIZATION_DAYS,
            "input_sha": input_sha,
            "n_nonstandard_intervals": n_nonstandard,
        }
        save_checkpoint(STAGE, payload)
        save_stage_tables(STAGE, tables)
        # Provisional daily output; Stage 2 enriches it with consensus segments.
        daily.to_csv(DAILY_CSV)
        mark_stage(1, "complete", f"{len(df):,} bars; {len(daily):,} days")
        print(f"[OK] Stage 1 checkpoint saved. SHA256 OHLCV={input_sha[:16]}...")


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); args=p.parse_args()
    main(force=args.force)
