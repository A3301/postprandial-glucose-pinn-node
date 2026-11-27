import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, scenario_s1
from prep_phase2 import build_windows

HORIZON_INDEX = 11
MMOL_TO_MG = 18.0182


def audit_d1(source):
    manifest = json.loads((source/'d1namo_manifest.json').read_text(encoding='utf-8-sig'))
    assets = []
    for row in manifest['assets']:
        f = source/row['name']
        with f.open('rb') as stream:
            actual = hashlib.file_digest(stream,'sha256').hexdigest()
        assert actual == row['sha256'] and row['size'] == f.stat().st_size, f.name
        assets.append({'filename':f.name,'bytes':f.stat().st_size,'sha256':actual})
    summaries, grids, all_meals = {}, [], []
    for kind in ('healthy','diabetes'):
        path = next(source.glob(f'{kind}_subset_pictures*.zip'))
        with ZipFile(path) as archive:
            members = {name for name in archive.namelist() if '__MACOSX' not in name and '/._' not in name}
            find = lambda suffix: sorted(n for n in members if n.endswith('/'+suffix))
            specs = []
            for name in find('glucose.csv'):
                sid = name.split('/')[-2]
                glucose = pd.read_csv(archive.open(name))
                is_cgm = glucose.type.astype(str).str.strip().str.lower().eq('cgm')
                spec = {'sid':sid,'rows':len(glucose),'source_cgm_rows':int(is_cgm.sum())}
                specs.append(spec)
                if kind!='diabetes':
                    continue
                assert is_cgm.any()
                g = glucose[is_cgm].copy()
                g['t'] = pd.to_datetime(g.date.astype(str)+' '+g.time.astype(str),errors='coerce',format='mixed')
                g['g'] = pd.to_numeric(g.glucose,errors='coerce')*MMOL_TO_MG
                g = g.dropna(subset=['t','g'])
                # Contradictory values at the same exact timestamp cannot identify a native target.
                inconsistent = g.groupby('t').g.nunique().gt(1)
                g = g[~g.t.isin(inconsistent[inconsistent].index)].drop_duplicates('t').sort_values('t')
                spec['clean_unique_cgm_rows'] = len(g)
                spec['five_minute_deltas'] = int(g.t.diff().eq(pd.Timedelta(minutes=5)).sum())
                g['bin'] = g.t.dt.ceil('5min')
                grid = pd.DataFrame(index=pd.date_range(g.bin.min(),g.bin.max(),freq='5min'))
                grid['glucose'] = g.groupby('bin').g.last()
                grid['glucose_alt'] = grid['hr'] = grid['act'] = np.nan
                grids.append(grid.rename_axis('t').reset_index().assign(sid=sid))
                food = pd.read_csv(archive.open(name.rsplit('/',1)[0]+'/food.csv'))
                spec['food_rows'] = len(food)
                time = pd.to_datetime(food.datetime,format='%Y:%m:%d %H:%M:%S',errors='coerce')
                spec['valid_food_times'] = int(time.notna().sum())
                meals = pd.DataFrame({'t_meal':time,'kcal':pd.to_numeric(food.calories,errors='coerce')}).dropna(subset=['t_meal'])
                meals = meals.groupby('t_meal',as_index=False).agg(kcal=('kcal',lambda x:x.sum(min_count=1)),n_merged=('kcal','size'))
                meals['carbs'] = meals['fat'] = meals['protein'] = meals['fiber'] = np.nan
                meals['qc_bad'] = False  # CGM-only analysis uses the food log as an occasion marker.
                all_meals.append(meals.assign(sid=sid))
            summaries[kind] = {'persons_with_glucose_file':len(specs),'source_cgm_rows':sum(s['source_cgm_rows'] for s in specs),
                               'glucose_rows':sum(s['rows'] for s in specs),'food_header':list(pd.read_csv(archive.open(find('food.csv')[0]),nrows=0).columns)}
    grid = pd.concat(grids,ignore_index=True)
    meta, arrays = build_windows(grid,pd.concat(all_meals,ignore_index=True),'d1namo')
    return assets,summaries,meta,arrays


def metrics(y,p,ids):
    diff = y-p
    groups, inv = np.unique(ids,return_inverse=True)
    n = np.bincount(inv)
    s = np.bincount(inv,weights=diff**2)
    sel = np.random.default_rng(20261126).integers(0,len(n),(5000,len(n)))
    draws = np.sqrt(s[sel].sum(1)/n[sel].sum(1))
    return {'windows':len(y),'persons':len(groups),'rmse':float(np.sqrt(np.mean(diff**2))),
            'mae':float(np.mean(np.abs(diff))),'mean_person_rmse':float(np.mean(np.sqrt(s/n))),
            'lo':float(np.quantile(draws,.025)),'hi':float(np.quantile(draws,.975))}


def run(source,out):
    cg = load('cgmacros')
    known = cg.tgt_mask[:,HORIZON_INDEX]
    history = cg.hist_g
    future = cg.tgt_g[:,HORIZON_INDEX]
    delta = future-history[:,-1]
    candidates = (0.1,1,10,30,100,300,1000)
    losses = {}
    for alpha in candidates:
        errors = []
        for k in range(5):
            training, test = scenario_s1(cg,k)
            training,test = training[known[training]],test[known[test]]
            model = make_pipeline(StandardScaler(),Ridge(alpha=alpha))
            model.fit(history[training],delta[training])
            errors.extend((model.predict(history[test])-delta[test])**2)
        losses[alpha] = float(np.mean(errors))
    selected = min(losses,key=losses.get)
    model = make_pipeline(StandardScaler(),Ridge(alpha=selected))
    model.fit(history[known],delta[known])
    assets,d1,meta,a = audit_d1(source)
    bsets = [load('bigideas'),load('bigideas_strict')]
    results = []
    def summarize(cohort,history,target,ids):
        assert np.isfinite(history).all() and np.isfinite(target).all()
        models = {'Persistence':history[:,-1], 'CGMacros-trained CGM-only ridge':history[:,-1]+model.predict(history)}
        predictions = [np.clip(p,40,400) for p in models.values()]
        for name,pred in zip(models,predictions):
            results.append({'cohort':cohort,'model':name,**metrics(target,pred,ids)})
        _,inv = np.unique(ids,return_inverse=True)
        n = np.bincount(inv)
        a,b = (np.bincount(inv,weights=(target-p)**2) for p in predictions)
        sample = np.random.default_rng(20261126).integers(0,len(n),(5000,len(n)))
        d = np.sqrt(b[sample].sum(1)/n[sample].sum(1))-np.sqrt(a[sample].sum(1)/n[sample].sum(1))
        results[-1]['paired_pooled_difference_lo'],results[-1]['paired_pooled_difference_hi'] = map(float,np.quantile(d,[.025,.975]))
    m = meta.eligible & meta.tgt_obs_60
    summarize('D1NAMO T1D exploratory', a['hist_g'][m], a['tgt_g'][m,HORIZON_INDEX],meta.sid[m])
    for name,w in zip(('BIG IDEAs original 30-min grouping','BIG IDEAs no later log entry'),bsets):
        ok = w.tgt_mask[:,HORIZON_INDEX]
        summarize(name,w.hist_g[ok],w.tgt_g[ok,HORIZON_INDEX],w.meta.sid[ok])
    r = {'d1namo_source':'https://zenodo.org/records/5651217',
         'd1namo_files':assets,'d1namo_inventory':d1,
         'd1namo_windows':{'recorded_occasions':len(meta),'eligible_120_min':int(meta.eligible.sum()),'eligible_60_min':int(m.sum()),
                           'eligible_60_min_people':int(meta.sid[m].nunique())},
         'cgmacros_ridge':{'alpha':selected,'alpha_cv_selection_mse':losses,'development_rows':int(known.sum())},
         'results':results}
    out.mkdir(exist_ok=True,parents=True)
    (out/'d1namo_bigideas_audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'exploratory_60min_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(results[1]))
        writer.writeheader();writer.writerows(results)
    print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.archive,args.output)
