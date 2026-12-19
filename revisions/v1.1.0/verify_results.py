from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from ablation_core import summarize_tests, adjudicate
R=Path(__file__).resolve().parent/'reference'
arch=pd.read_csv(R/'S3_Stage8_All_Replicates.csv'); new=pd.read_csv(R/'Corrected_replicates.csv')
keys=['Mechanism','Frequency_min','Replicate']; groups=keys[:2]
assert len(arch)==3184 and len(new)==796 and not new.duplicated(keys).any()
assert (new.groupby(groups).size()==199).all()
assert set(new.Mechanism)=={'S3_SignShuffle_Slot','S4_MagnitudeShuffle_Slot'} and set(new.Frequency_min)=={15,30}
keep=~pd.MultiIndex.from_frame(arch[groups]).isin(pd.MultiIndex.from_frame(new[groups]))
merged=pd.concat([arch[keep].assign(Provenance='historical_archive'),new.assign(Provenance='new_fixed_zero_mask')],ignore_index=True)
assert len(merged)==3184 and not merged.duplicated(keys).any() and (merged.groupby(groups).size()==199).all()
assert np.allclose(merged.Pooled_MeanDeltaD_30d,(merged.MeanDelta_Treatment+merged.MeanDelta_Placebo)/2,rtol=0,atol=1e-12)
def compare(a,b,keys):
    a=a.sort_values(keys).reset_index(drop=True); b=b.sort_values(keys).reset_index(drop=True)
    assert set(a.columns)==set(b.columns) and len(a)==len(b)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
            assert np.allclose(a[c],b[c],atol=1e-12,rtol=1e-12,equal_nan=True),c
        else: assert a[c].fillna('NA').equals(b[c].fillna('NA')),c
compare(merged,pd.read_csv(R/'Combined_replicates_provenance.csv'),keys)
obs=pd.read_csv(R/'Observed_baseline.csv'); tests=summarize_tests(obs,merged)
compare(tests,pd.read_csv(R/'Combined_endpoint_tests_BH.csv'),groups+['Endpoint'])
compare(adjudicate(tests),pd.read_csv(R/'Updated_decisions.csv'),['Decision'])
assert len(tests)==96 and tests.q_BH.notna().sum()==32
print('PASS: 796 corrected + 2388 archived = 3184 unique records; 96 contrasts, 32 BH values, 16 decision rows agree.')
