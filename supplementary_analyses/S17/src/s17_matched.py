import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import inner_split,load
from model_hybrid import HybridModel,Scaler,train_model,predict
from run_hybrid import Builder


def history_as_features(data):
    events = data['ev']
    available = data['evm'][...,None]
    return pd.DataFrame(torch.cat([torch.where(available,events,0),available.float()],dim=-1).flatten(1).numpy())


def run(seed,variant,experiment_log,out,shanghai=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with experiment_log.open(encoding='utf-8-sig',newline='') as f:
        exp_id = 'S4-full' if shanghai else 'F4-full-S3'
        row = next(r for r in csv.DictReader(f) if r['experiment_id']==exp_id)
    cfg = json.loads(list(row.values())[-1])
    if shanghai:
        cfg = cfg['cfg']
    sensor = 'libre' if shanghai else 'primary'
    train = load('cgmacros',sensor=sensor)
    tr,va = inner_split(sorted(train.meta.sid.unique()),seed=0)
    trw,vaw = (train.subset(np.flatnonzero(train.meta.sid.isin(ids))) for ids in (tr,va))
    static = ('Age','BMI','sex_m') if shanghai else ('sex_m',)
    b = Builder(trw,static,False,not shanghai)
    a,v = b(trw,'cgmacros'),b(vaw,'cgmacros')
    scale = Scaler().fit(history_as_features(a))
    def add(t):
        t['xw'] = torch.cat([t['xw'],scale(history_as_features(t))],dim=1)
        return t
    a,v = add(a),add(v)
    torch.manual_seed(seed)
    model = HybridModel(a['xs'].shape[1],a['xc'].shape[1],a['xw'].shape[1],cfg,variant)
    fitted, validation, epochs = train_model(model,a,v,cfg,seed,max_epochs=40,patience=6,log_every=6)
    results = {'validation_rmse':validation,'epochs':epochs,'seed':seed,'variant':variant,'cfg':cfg}
    for ds in (('shanghai',) if shanghai else ('bigideas','bigideas_strict')):
        w = load(ds,sensor=sensor)
        yhat = predict(fitted,add(b(w,ds)),cold=True)
        assert np.isfinite(yhat).all()
        indices = (60-w.meta.libre_delta.to_numpy().astype(int))//5-1 if shanghai else np.full(len(w),11)
        results[ds] = yhat[np.arange(len(w)),indices].tolist()
    out.mkdir(exist_ok=True,parents=True)
    (out/f'{variant}_seed{seed}.json').write_text(json.dumps(results,indent=1),encoding='utf-8')
    print(variant,seed,'complete',validation,epochs,flush=True)


def cohorts(shanghai):
    if shanghai:
        w = load('shanghai',sensor='libre')
        columns = (60-w.meta.libre_delta.to_numpy().astype(int))//5-1
        valid = w.tgt_mask[np.arange(len(w)),columns]
        insulin = w.meta.person_insulin.astype(bool).to_numpy()
        complete = w.meta.macro_complete.astype(bool).to_numpy()
        for name,scope in [('shanghai_no_insulin',~insulin),('shanghai_insulin',insulin)]:
            yield name,'shanghai',w,valid & complete & scope,columns,w.meta.person.to_numpy()
        return
    original = load('bigideas')
    strict = load('bigideas_strict')
    def keys(w):
        return pd.MultiIndex.from_frame(w.meta.loc[w.tgt_mask[:,11],['sid','t_meal']])
    a,b = keys(original),keys(strict)
    common = a.intersection(b)
    for ds,w,mask,tag in [
            ('bigideas',original,None,'bigideas'),
            ('bigideas_strict',strict,None,'bigideas_strict'),
            ('bigideas',original,a.isin(common),'bigideas_common_merged'),
            ('bigideas_strict',strict,b.isin(common),'bigideas_common_strict')]:
        ok = w.tgt_mask[:,11].copy()
        if mask is not None:
            ok[np.flatnonzero(ok)] = mask
        assert ok.sum() in (386,389,len(common)) and len(set(w.meta.sid[ok]))==15
        yield tag,ds,w,ok,np.full(len(w),11),w.meta.sid.to_numpy()


def consolidate(scratch,out,shanghai=False):
    from s17_baseline import metrics
    results = []
    all_runs = {v:[json.loads((scratch/f'{v}_seed{i}.json').read_text()) for i in (0,1,2)]
                for v in ('full','neural_ode')}
    for tag,ds,w,ok,columns,persons in cohorts(shanghai):
        y = w.tgt_g[np.flatnonzero(ok),columns[ok]]
        sid = persons[ok]
        predictions = {v:np.mean([r[ds] for r in runs],axis=0)[ok] for v,runs in all_runs.items()}
        for v,p in predictions.items():
            results.append({'cohort':tag,'model':v,**metrics(y,p,sid)})
        group,inv = np.unique(sid,return_inverse=True)
        n = np.bincount(inv)
        se = [np.bincount(inv,weights=(y-p)**2) for p in predictions.values()]
        b = np.random.default_rng(20261126).integers(0,len(group),(5000,len(group)))
        d = np.sqrt(se[0][b].sum(1)/n[b].sum(1))-np.sqrt(se[1][b].sum(1)/n[b].sum(1))
        results[-2]['matched_difference'] = results[-2]['rmse']-results[-1]['rmse']
        results[-2]['matched_difference_lo'],results[-2]['matched_difference_hi'] = map(float,np.quantile(d,[.025,.975]))
    bundle = {'results':results,'run_log':[{k:v for k,v in r.items() if not k.startswith('bigideas')}
                                          for group in all_runs.values() for r in group]}
    file = 'shanghai_equal_input_ode.json' if shanghai else 'bigideas_equal_input_ode.json'
    (out/file).write_text(json.dumps(bundle,indent=2),encoding='utf-8')
    print(bundle,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed',type=int)
    ap.add_argument('--variant',choices=('full','neural_ode'))
    ap.add_argument('--log',type=Path)
    ap.add_argument('scratch',type=Path)
    ap.add_argument('--consolidate',type=Path)
    ap.add_argument('--shanghai',action='store_true')
    args=ap.parse_args()
    if args.consolidate:
        consolidate(args.scratch,args.consolidate,args.shanghai)
    else:
        run(args.seed,args.variant,args.log,args.scratch,args.shanghai)
