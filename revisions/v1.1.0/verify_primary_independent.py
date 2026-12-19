"""Independent arithmetic check of archived full-series primary endpoints (no OHLCV)."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'reference'
raw=pd.read_csv(R/'S3_Stage8_All_Replicates.csv'); new=pd.read_csv(R/'Corrected_replicates.csv'); keys=['Mechanism','Frequency_min','Replicate']; grp=keys[:2]
assert len(raw)==3184 and len(new)==796 and not new.duplicated(keys).any()
replaced=set(zip(new.Mechanism,new.Frequency_min)); old=raw.loc[[(m,f) not in replaced for m,f in zip(raw.Mechanism,raw.Frequency_min)]]
combined=pd.concat([old,new],ignore_index=True); assert len(combined)==3184 and not combined.duplicated(keys).any() and (combined.groupby(grp).size()==199).all()
obs=pd.read_csv(R/'Observed_baseline.csv').set_index('Frequency_min'); expected=pd.read_csv(R/'Combined_endpoint_tests_BH.csv'); results=[]
for endpoint in ['MFDFA_h_range','Pooled_MeanDeltaD_30d']:
 rows=[]
 for (m,f),g in combined.groupby(grp):
  v=np.asarray(g[endpoint],float); x=float(obs.loc[f,endpoint]); assert len(v)==199 and np.isfinite(v).all()
  lo,hi=np.percentile(v,[2.5,97.5]); p=min(1,2*min((1+(v<=x).sum())/(1+len(v)),(1+(v>=x).sum())/(1+len(v))))
  rows.append([m,f,endpoint,v.mean(),np.median(v),lo,hi,p,lo<=x<=hi])
 p=np.array([r[7] for r in rows]); order=np.argsort(p); ordered=np.minimum.accumulate((len(p)*p[order]/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1); q=np.empty(len(p));q[order]=ordered
 for r,z in zip(rows,q): results.append(r+[z])
a=pd.DataFrame(results,columns=grp+['Endpoint','Null_mean','Null_median','Null_q025','Null_q975','p_two_sided','Inside95','q_BH']); b=expected.merge(a,on=grp+['Endpoint'],suffixes=('_archive','_independent'))
assert len(b)==32
for c in ['Null_mean','Null_median','Null_q025','Null_q975','p_two_sided','q_BH']:np.testing.assert_allclose(b[c+'_archive'],b[c+'_independent'],atol=1e-12,rtol=1e-12)
assert (b.Inside95_archive==b.Inside95_independent).all()
actual=a.assign(pass_rule=a.Inside95&(a.q_BH>=.05)).groupby('Mechanism').pass_rule.all(); dec=pd.read_csv(R/'Updated_decisions.csv'); dec=dec[dec.Decision.str.startswith('Compatible_primary::')]; lookup=dict(zip(dec.Decision.str.split('::').str[1],dec.Result)); assert all(bool(x)==lookup[m] for m,x in actual.items())
print('PASS: independent primary statistics, both BH families (32 contrasts), and all 8 global classifications.')
