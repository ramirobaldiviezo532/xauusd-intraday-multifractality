# v1.1.0 — public code subset
 
This directory preserves the supplied original software files byte-for-byte. The original reviewer README and checksum manifests remain unchanged as historical provenance, and describe the complete reviewer bundle, not this restricted subset. They must not be read as claims that reference CSVs are available in this public subset. All detailed new numerical diagnostics and market-derived CSVs are withheld pending confirmed rights. Reference filenames and SHA-256 fingerprints in the preserved manifests, environment metadata and run-time guards are intentionally public for integrity verification; this is not authorization to redistribute the underlying data. SOURCE_PROVENANCE.csv contains module names and source-file checksums only; it is not a market-data table.
 
To check this subset, run `sha256sum -c SHA256_PUBLIC_SUBSET.txt` inside this directory. The original SHA256_PACKAGE.txt requires the complete private bundle and is expected to report missing files here. The historical manifest uses original historical config bytes; config.py in the reviewer copy has a documented portable-path change. No source file has been edited.
 
The original verifiers ran successfully in a private audit of the full supplied bundle. The public copy alone cannot rerun them without authorized reference CSVs. The notebook assumes the original private reviewer ZIP. Do not bypass input guards or substitute different results. A full independent replication from raw OHLCV has not been performed.
 
Release precondition: verify the exact downloadable source archive is free of historical workbooks and other restricted derivative files before triggering GitHub/Zenodo publication. No v1.1.0 DOI is claimed by this document.
 
Withheld from this directory:
- `Cross_environment_diagnostic.json`
- `DFA_grid_resolution.json`
- `reference/Combined_endpoint_tests_BH.csv`
- `reference/Combined_replicates_provenance.csv`
- `reference/Corrected_replicates.csv`
- `reference/Observed_baseline.csv`
- `reference/S3_Stage8_All_Replicates.csv`
- `reference/S4_Stage8_Endpoint_Tests_FDR.csv`
- `reference/S6_Stage5_EventStudy_Pairs_DiD.csv`
- `reference/Updated_decisions.csv`
