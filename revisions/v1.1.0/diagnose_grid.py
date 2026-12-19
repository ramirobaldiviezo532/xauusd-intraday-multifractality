import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,argparse
import ablation_core as a
import numpy as np,pandas as pd
from pathlib import Path
parser=argparse.ArgumentParser(description="Targeted archive-grid diagnostic (not a fresh inference)")
parser.add_argument('--data',required=True,type=Path)
parser.add_argument('--out',required=True,type=Path)
args=parser.parse_args(); root=Path(__file__).resolve().parent/'reference'; dest=args.out
assert not dest.exists(), 'Choose a new output directory'
assert a.hashlib.sha256(args.data.read_bytes()).hexdigest()=='8ecc6e7386d2ae1659759f849253cc18e4fec3eefae40dfb60db28777be71664'
dest.mkdir(parents=True)
p=pd.read_csv(root/'S6_Stage5_EventStudy_Pairs_DiD.csv');p=p[p.Window_pre_post_days==30];s,_,_=a.load_data(args.data); hist=pd.read_csv(root/'S4_Stage8_Endpoint_Tests_FDR.csv');arch=pd.read_csv(root/'S3_Stage8_All_Replicates.csv'); new=pd.read_csv(root/'Corrected_replicates.csv'); ep=list(hist.Endpoint.unique())
a.HISTORICAL_DFA_GRID=True; a.mf_dfa=a.mf_dfa_cached
rows=[]
for f in (15,30):
 x=s[f'{f}_original']; specs=a.build_window_specs(x.index,p); ctx={'x':x.values,'slot_groups':{int(i):np.flatnonzero(a._slot_minutes(x.index)==i) for i in np.unique(a._slot_minutes(x.index))}}
 z=a.all_statistics(x.values,specs,64); ref=hist[hist.Frequency_min==f].groupby('Endpoint').Observed.first().to_dict(); rows.append({'frequency':f,'mechanism':'observed','replicate':0,'type':'baseline', 'max_abs_error':max(abs(z[e]-ref[e]) for e in ep),'matches':all(np.isclose(z[e],ref[e],atol=1e-8,rtol=0) for e in ep)})
 for m in ('S3_SignShuffle_Slot','S4_MagnitudeShuffle_Slot'):
  for rep in (1,2,3):
   seed=a.RNG_BASE+f*1000000+a._stable_int(m)+rep-1
   for label,fn,tab in [('legacy',a.legacy,arch),('corrected',a.corrected,new)]:
    zz=a.all_statistics(fn(m,ctx,np.random.default_rng(seed)),specs,64); ref=tab[(tab.Mechanism==m)&(tab.Frequency_min==f)&(tab.Replicate==rep)].iloc[0]; ee=ep+['N_pairs']; rows.append({'frequency':f,'mechanism':m,'replicate':rep,'type':label,'max_abs_error':max(abs(zz[e]-ref[e]) for e in ee),'matches':all(np.isclose(zz[e],ref[e],atol=1e-8,rtol=0) for e in ee)})
   pd.DataFrame(rows).to_csv(dest/'DFA_grid_diagnostic.csv',index=False)
   print(f,m,rep,rows[-2:],flush=True)
pd.DataFrame(rows).to_csv(dest/'DFA_grid_diagnostic.csv',index=False); print(pd.DataFrame(rows).groupby('type').agg({'matches':['sum','count'],'max_abs_error':'max'}))
