# Portable reviewer entry point. No network or private Drive access.
import os, sys, json, hashlib, argparse, shutil, zipfile
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Targeted fixed-zero-mask replication; historical inputs are read only")
parser.add_argument('--data',required=True,type=Path,help='Path to the authorized historical OHLCV15MIN.csv')
parser.add_argument('--out',required=True,type=Path,help='New or empty output directory')
parser.add_argument('--full',action='store_true',help='Run all 796 corrected draws after diagnostics and pilot')
parser.add_argument('--historical-grid',action='store_true',help='Use the diagnosed archived DFA endpoint grid for maxima 681 and 683')
a=parser.parse_args(); DATA=a.data.resolve(); OUT=a.out.resolve(); LOCAL=ROOT/'reference'
if OUT.exists() and any(OUT.iterdir()): raise RuntimeError('Choose a new empty output directory; existing checkpoints are not reused by this reviewer wrapper')
if OUT==ROOT or ROOT in OUT.parents: raise RuntimeError('Use an output directory outside the code bundle')
OUT.mkdir(parents=True,exist_ok=True)
RUN_CORRECTED=a.full; REPS=199; PILOT_IDS=(1,2,3)
EXPECTED_SHA='8ecc6e7386d2ae1659759f849253cc18e4fec3eefae40dfb60db28777be71664'
REF_SHA={'S3_Stage8_All_Replicates.csv': '71c6a28c1697df9ec3d85ac9784c5b6f692a8692aa03a3f1ab17e95a76a03d61', 'S4_Stage8_Endpoint_Tests_FDR.csv': '901fcb149d9a8b8582d2e2dd16fa0a4990e5b627284019f49603b84d77febf4c', 'S6_Stage5_EventStudy_Pairs_DiD.csv': '0579ba2d8344799b0a7e2ace2cb4143a9b8ec8521f377a7c69ad60ad704a278a'}
if hashlib.sha256(DATA.read_bytes()).hexdigest()!=EXPECTED_SHA: raise RuntimeError('Historical input digest mismatch')
for n,h in REF_SHA.items():
    if hashlib.sha256((LOCAL/n).read_bytes()).hexdigest()!=h: raise RuntimeError('Historical reference digest mismatch: '+n)
from ablation_core import *
from ablation_core import _mf_original, _slot_minutes, _stable_int
import ablation_core
ablation_core.HISTORICAL_DFA_GRID=a.historical_grid

# 4. Baseline, auditoría de ceros y sensibilidad de la serie observada.
import importlib.metadata as md
ENV={'python':platform.python_version(),'packages':{k:md.version(k) for k in ('numpy','pandas','scipy','statsmodels')},'input_sha':EXPECTED_SHA,'reference_sha':REF_SHA,'protocol':'fixed-zero-mask_v1','historical_dfa_grid':a.historical_grid}
lock=OUT/'environment.json'
if lock.exists() and json.loads(lock.read_text())!=ENV: raise RuntimeError('Entorno diferente: use otro RUN_NAME para no mezclar réplicas')
atomic_json(ENV,lock)
arch=pd.read_csv(LOCAL/'S3_Stage8_All_Replicates.csv'); hist=pd.read_csv(LOCAL/'S4_Stage8_Endpoint_Tests_FDR.csv'); pairs=pd.read_csv(LOCAL/'S6_Stage5_EventStudy_Pairs_DiD.csv')
assert len(arch)==3184 and (arch.groupby(['Mechanism','Frequency_min']).size()==199).all() and not arch.duplicated(['Mechanism','Frequency_min','Replicate']).any()
assert set(arch.Mechanism)==set(MECHANISMS)
pairs=pairs.loc[pairs.Window_pre_post_days==30].copy()
for k in ('Treatment_Date','Placebo_Date'): pairs[k]=pd.to_datetime(pairs[k],errors='raise')
assert len(pairs)==79
# Comparación explícita de MF-DFA original y la optimización (mismos cálculos, menos repeticiones).
test_x=np.random.default_rng(42).normal(size=4096)
assert np.allclose(_mf_original(test_x).select_dtypes('number'),mf_dfa_cached(test_x).select_dtypes('number'),rtol=0,atol=1e-12,equal_nan=True)
mf_dfa=mf_dfa_cached
import ablation_core
ablation_core.mf_dfa=mf_dfa_cached
series,partial,total=load_data(DATA)
contexts={}; observed=[]; zeros=[]; sens=[]
endpoints=list(hist.Endpoint.unique())
for freq in FREQUENCIES:
    r=series[f'{freq}_original']; x=r.to_numpy(); idx=r.index; slots=_slot_minutes(idx)
    ctx={'x':x,'slot_groups':{int(s):np.flatnonzero(slots==s) for s in np.unique(slots)}}
    specs=build_window_specs(idx,pairs); minimum=math.ceil(.8*len(specs)); assert len(specs)==79
    assert len(x)=={15:552350,30:276200}[freq]
    check=all_statistics(x,specs,minimum); assert check is not None
    assert np.allclose(_mf_original(x).select_dtypes('number'),mf_dfa_cached(x).select_dtypes('number'),rtol=0,atol=1e-12,equal_nan=True)
    for ep in endpoints:
        ref=hist.loc[(hist.Frequency_min==freq)&(hist.Endpoint==ep),'Observed'].unique(); assert len(ref)==1
        if not np.isclose(check[ep],ref[0],rtol=0,atol=1e-8): raise RuntimeError(f'Baseline diferente: {freq} {ep}: {check[ep]} vs {ref[0]}')
    observed.append({'Frequency_min':freq,**check}); contexts[freq]=(ctx,specs,minimum)
    for slot,p in ctx['slot_groups'].items(): zeros.append({'Frequency_min':freq,'Slot_minute':slot,'N':len(p),'Zeros':int((x[p]==0).sum()),'Mixed':bool((x[p]==0).any() and (x[p]!=0).any())})
    print(freq,'min: baseline OK; retornos cero=',int((x==0).sum()),flush=True)
atomic_csv(pd.DataFrame(observed),OUT/'Observed_baseline.csv'); atomic_csv(pd.DataFrame(zeros),OUT/'Zeros_by_slot.csv')
# Sensibilidad solo observada. No comparar con nulos de otra configuración.
for name,r in series.items():
    specs=[(o,d,1e-12) for o in (1,2) for d in (4,10,20)] + [(1,4,1e-10),(1,4,1e-14)] if name.endswith('original') else [(1,4,1e-12)]
    for order,div,floor in specs:
        m=mf_dfa(r.to_numpy(),max_window=len(r)//div,order=order,variance_floor=floor)
        for label,sub in [('full',m),('restricted',m[m.q.between(-3,3)])]:
            sens.append({'series':name,'N':len(r),'order':order,'max_scale_divisor':div,'floor':floor,'q_grid':label,'W_h':mfdfa_range(sub),'min_R2':sub.R2_hq.min()})
        print('Sensibilidad',name,order,div,floor,flush=True)
    atomic_csv(pd.DataFrame(sens),OUT/'Observed_MFDFA_sensitivity.csv')
atomic_json({'partial_30m_bins':partial,'total_30m_bins':total},OUT/'Aggregation_diagnostics.json')

# 5. Piloto con semillas históricas y corrección propuesta.
# No se usa el hash discrepante de Stage 5 para fabricar pares nuevos.
affected=[(m,f) for f,(ctx,_,_) in contexts.items() if any((ctx['x'][p]==0).any() and (ctx['x'][p]!=0).any() for p in ctx['slot_groups'].values()) for m in ('S3_SignShuffle_Slot','S4_MagnitudeShuffle_Slot')]
rows=[]; timings=[]; pass_pilot=True
for mech,freq in affected:
    ctx,specs,minimum=contexts[freq]; x=ctx['x']
    for rep in PILOT_IDS:
        seed=RNG_BASE+freq*1_000_000+_stable_int(mech)+rep-1
        old=legacy(mech,ctx,np.random.default_rng(seed)); new=corrected(mech,ctx,np.random.default_rng(seed))
        old_stats=all_statistics(old,specs,minimum); t=time.perf_counter(); new_stats=all_statistics(new,specs,minimum); elapsed=time.perf_counter()-t
        ref=arch[(arch.Mechanism==mech)&(arch.Frequency_min==freq)&(arch.Replicate==rep)].iloc[0]
        match=old_stats is not None and all(np.isclose(old_stats[ep],ref[ep],atol=1e-8,rtol=0,equal_nan=True) for ep in endpoints+['N_pairs'])
        pass_pilot &= bool(match); timings.append({'Mechanism':mech,'Frequency_min':freq,'seconds':elapsed})
        rows.append({'Mechanism':mech,'Frequency_min':freq,'Replicate':rep,'legacy_matches_archive':match,'legacy_magnitude_changes':int((np.abs(old)!=np.abs(x)).sum()),'legacy_sign_changes':int((np.sign(old)!=np.sign(x)).sum()),'legacy_zero_count':int((old==0).sum()),'corrected_zero_count':int((new==0).sum()),**{f'legacy_{ep}':None if old_stats is None else old_stats[ep] for ep in endpoints},**{f'archive_{ep}':ref[ep] for ep in endpoints},**{f'corrected_{ep}':None if new_stats is None else new_stats[ep] for ep in endpoints}})
    print(mech,freq,'piloto terminado',flush=True)
atomic_csv(pd.DataFrame(rows,columns=None if rows else ['Mechanism','Frequency_min','Replicate','legacy_matches_archive']),OUT/'Pilot_comparison.csv')
seconds=sum(np.mean([r['seconds'] for r in timings if (r['Mechanism'],r['Frequency_min'])==(m,f)])*REPS for m,f in affected)
atomic_json({'affected':affected,'pilot_matches':pass_pilot,'estimated_serial_hours':seconds/3600,'pilot_timings':timings,'note':'Proyección de tiempo de CPU en esta VM; no incluye desconexiones.'},OUT/'Pilot_status.json')
print('Grupos afectados:',affected,'| Piloto coincide:',pass_pilot,'| horas estimadas:',round(seconds/3600,2))

# 6. Reejecución selectiva, reanudable por ID. Nunca sobrescribe resultados históricos.
if not pass_pilot:
    print('STOP: el piloto no reproduce el archivo histórico. Envíe las salidas; no combinar resultados.')
elif not RUN_CORRECTED:
    print('Modo diagnóstico. Cambie RUN_CORRECTED=True y ejecute de nuevo para continuar.')
else:
    new_parts=[]; rejected=[]
    for mech,freq in affected:
        ctx,specs,minimum=contexts[freq]; cp=OUT/f'checkpoint_{mech}_{freq}.csv'
        done=pd.read_csv(cp).to_dict('records') if cp.exists() else []
        ids={int(r['Replicate']) for r in done}
        if len(ids)!=len(done) or not ids.issubset(set(range(1,REPS+1))): raise RuntimeError('Checkpoint inválido')
        for rep in range(1,REPS+1):
            if rep in ids: continue
            seed=RNG_BASE+freq*1_000_000+_stable_int(mech)+rep-1
            y=corrected(mech,ctx,np.random.default_rng(seed)); st=all_statistics(y,specs,minimum)
            done.append({'Mechanism':mech,'Frequency_min':freq,'Replicate':rep,'valid':int(st is not None),**(st or {})})
            # Guarda cada réplica (incluidos rechazos), sin reemplazarlas por semillas nuevas.
            atomic_csv(pd.DataFrame(done),cp)
            if rep%10==0 or rep==REPS: print(mech,freq,rep,'/',REPS,flush=True)
        d=pd.DataFrame(done); new_parts.append(d[d.valid==1].drop(columns='valid')); rejected.append(d[d.valid==0][['Mechanism','Frequency_min','Replicate']]);
    if affected:
        corrected_df=pd.concat(new_parts,ignore_index=True); atomic_csv(corrected_df,OUT/'Corrected_replicates.csv'); atomic_csv(pd.concat(rejected,ignore_index=True),OUT/'Rejected_replicates.csv')
        counts=corrected_df.groupby(['Mechanism','Frequency_min']).size()
        if any(counts.get((m,f),0)!=REPS for m,f in affected): raise RuntimeError('Different accepted draw count; do not combine')
        keep=~pd.MultiIndex.from_frame(arch[['Mechanism','Frequency_min']]).isin(affected)
        merged=pd.concat([arch[keep].assign(Provenance='historical_archive'),corrected_df.assign(Provenance='new_fixed_zero_mask')],ignore_index=True)
    else:
        merged=arch.assign(Provenance='historical_archive_no_mixed_zero_slots')
        print('No hay slots mixtos: no se requiere reejecución por esta causa.')
    # Recalcula BH en cada familia completa (8 mecanismos x 2 frecuencias).
    newtests=summarize_tests(pd.DataFrame(observed),merged)
    assert all(len(newtests[newtests.Endpoint==ep])==16 for ep in PRIMARY_ENDPOINTS)
    old=hist[['Mechanism','Frequency_min','Endpoint','Null_mean','Null_q025','Null_q975','p_two_sided','q_BH','Inside95']]
    comp=old.merge(newtests,on=['Mechanism','Frequency_min','Endpoint'],suffixes=('_archived','_updated'),validate='one_to_one')
    atomic_csv(merged,OUT/'Combined_replicates_provenance.csv'); atomic_csv(newtests,OUT/'Combined_endpoint_tests_BH.csv'); atomic_csv(comp,OUT/'Endpoint_comparison.csv'); atomic_csv(adjudicate(newtests),OUT/'Updated_decisions.csv')
    atomic_json({'status':'complete','affected':affected,'historical_replicates_retained':int(len(merged)-sum(len(d) for d in new_parts)),'new_valid_replicates':sum(len(d) for d in new_parts),'interpretation':'Sensitivity comparison using archived unaffected mechanisms and newly computed affected mechanisms; not a full independent reproduction.'},OUT/'Run_status.json')
    print(adjudicate(newtests).to_string(index=False))

if not pass_pilot: raise SystemExit('Pilot failed: do not combine with historical results.')
if RUN_CORRECTED:
    # For the submitted protocol, all four affected cells must have 199 valid draws.
    if len(merged)!=3184 or len(corrected_df)!=796: raise RuntimeError('Replication differs from submitted draw counts; inspect outputs, do not substitute')
    print('Completed targeted computation. Compare with the supplied reference outputs before substitution.')
