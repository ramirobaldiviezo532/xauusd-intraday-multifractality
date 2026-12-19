# XAUUSD: reviewer reproducibility bundle

This is a double-anonymized review copy. The raw market data and original eight XLSX workbooks are not included. No credentials or private Drive link is needed.

## 1. Verify the delivered results without market data

Extract into a new directory. Use Python and install the packages in `requirements.txt` (e.g. `python -m pip install -r requirements.txt`). Run `python verify_results.py` from the extracted directory. This reconstructs the current combined library from the archived unaffected draws and corrected draws, checks the pooled endpoint identity, recalculates all 96 contrasts and both BH families, and compares them to the delivered files. It verifies arithmetic, not a fresh simulation.

## 2. Optional targeted rerun with authorized data

Obtain the exact historical `OHLCV15MIN.csv` independently, following the manuscript's export description. The program checks its SHA-256 and the three historical reference CSV digests before proceeding. If the input differs, do not override the guard. The quotation side and exact civil-time interpretation of EST+07 are not established.

```
python run_targeted.py --data /path/to/OHLCV15MIN.csv --out /path/to/new_diagnostics
python run_targeted.py --data /path/to/OHLCV15MIN.csv --out /path/to/new_full_run --full
```

The first command runs observed-series checks, the sensitivity grid and 12 legacy/corrected pilot draws; the second additionally reruns the 796 corrected ablation draws and updates the complete BH families. The output directory must be new or empty and outside the code bundle. The wrapper does not resume a previous run; it keeps per-draw checkpoints for inspection. The data path and output path are user supplied. No private account access, web requests or raw-data export is implemented. The recorded execution environment is `reference/environment.json`; dependency versions there are historical records, not a guarantee of availability on every platform. The original numerical functions, fixed historical pair centers, seeds and zero-mask correction are retained from the targeted notebook. The reviewer entry point is a portable adaptation, not the exact original notebook. For Colab, extract the ZIP to `/content/review`, install requirements, set the data path to your own authorized mounted Drive or uploaded file, and run the same command with `!python`.

## 3. Historical sources

`historical/` contains 12 recovered modules. Eleven are byte-identical; only the default path in `config.py` was replaced by a relative/configurable path. `SOURCE_PROVENANCE.csv` records both digests; `SHA256_HISTORICAL_REFERENCE.txt` lists original digests (the sanitized config will not match that historical manifest). Stage 5 matches the original declared hash; the earlier discrepancy was one trailing space, with identical Python ASTs. This verifies source identity relative to the notebook manifest, not that every original workbook can be reproduced. The later Stage 5 workbook differs from the historical workbook; it is not substituted. Original Stage 8 is the LEGACY implementation, not the corrected analysis. Historical modules are supplied for inspection; running the complete historical pipeline requires additional input files and stages and was not validated here. `requirements-historical.txt` lists observed dependencies without claiming a fully locked historical environment. Some auxiliary stages use macroeconomic series outside the final article.

## 4. Interpretation

The current inference uses 2,388 archived draws + 796 corrected draws. The original full-series ablation outputs remain historical references only. Recompute all 16 tests within each primary family; no equivalence or causal identification is established. The 34 estimator-sensitivity configurations concern observed series, not full null distributions. Raw data and third-party redistribution rights are not supplied or granted by this bundle.

`SHA256_PACKAGE.txt` verifies the bytes of this review bundle (excluding itself). A separate supplementary CSV archive contains the complete historical and targeted results and data dictionary. Identifying archive links are supplied separately to the editor.

## 5. Validation of this review copy

The no-data arithmetic verifier passed locally. With the exact historical dataset, the portable runner was also tested locally in a different dependency environment. It stopped before the pilot at the 15-minute pooled baseline: -0.004857336900754163 versus -0.0048596944448792 archived (absolute tolerance 1e-8). The cause has not been established. See `Cross_environment_diagnostic.json` for the actual environment. The submitted Colab run reported matching baselines and 12/12 pilot draws. No guard was relaxed and no results from the local test were substituted. A fresh successful replication is not claimed. `Stage5_source_recovery.json` records the subsequent recovery that supersedes the earlier unsuccessful source search.

## 6. Archived DFA-grid compatibility (subsequent diagnostic)
The stop in Section 5 is a historical diagnostic. The difference was localized to integer conversion of the final logarithmic DFA scale for nominal maxima 681 and 683: using 680 and 682 in the affected windows recovered both pooled observed values and 12 historical plus 12 corrected pilot draws. The maximum absolute endpoint difference in these pilots was 6.44e-14, below the original 1e-8 tolerance. This archive-informed reconstruction does not establish the exact dependency-level cause. It does not change any archived results. Use `--historical-grid` for the explicit compatibility mode, or `python diagnose_grid.py --data /path/to/OHLCV15MIN.csv --out /path/to/new_grid_diagnostics` for a targeted pilot check. The original guard remains in force; the full runner and all 796 draws have not been rerun locally. See DFA_grid_resolution.json.

## Scope of the historical secondary calibration outputs
The reported full-series comparison (Stage 8) uses independent parameter fits and the fixed historical event dates. It does not use the Stage 6 N3 fit or Stage 7/7B/7C conditional-library matching. Stage 6 N3 uniformly thins series above 250,000 observations and treats the resulting series as consecutive; Stage 6B reuses its calibration. Stage 7/7B/7C simulated PRE log volatility is log(sqrt(sum(r^2))) over the full window, whereas the observed feature uses log(mean daily realized volatility) over up to the last 20 valid days. Their effects have not been quantified. All associated historical conditional/composite and N3 overlap results are retained solely for provenance, not inferential corroboration. No correction or new simulation is claimed. Internal labels such as pre-specified/preregistered/frozen refer to internal analysis-plan language; no prospective public preregistration is established. Stage 5 was amended from v1 (12/2 events) to v3. The later workbook is a different version, with 7/79 changed 30-day DiD values and one different 60-day placebo; historical results remain authoritative. The historical vendor/timezone placeholders reflect an earlier script state; Dukascopy and the literal EST+07 label were later documented. Quote side and civil-time mapping remain unknown. The portable historical grid mode covers diagnosed nominal maxima 681/683 only. The exact full historical environment lock is unavailable; the targeted environment is documented separately.

`verify_results.py` checks consistency using original analysis functions. `verify_primary_independent.py` independently reconstructs the two primary families from the archived combined library without importing those functions; it does not rerun models.
