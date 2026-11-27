import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from dataset import ROOT, inner_split, load, scenario_s1
from model_hybrid import HybridModel, Scaler, predict, train_model, window_ctx
from physio import meal_events

STUDY_CG = 'cg_temporal'
STUDY_BI = 'bi_temporal'
H = 11
MODELS = ('full','neural_ode','catboost','persistence')


def feature_parts(w, ds, shanghai=False):
    meals, present = meal_events(w.meta,ds,ROOT)
    assert not (meals[...,0][present] > 0).any()
    raw_meals = np.concatenate([meals,present[...,None]],axis=-1).reshape(len(w),-1)
    direct = window_ctx(w,use_activity=False,use_hr=not shanghai)
    if shanghai:
        direct['minutes_since_native_anchor'] = w.meta.libre_delta.to_numpy()
    lag = pd.DataFrame(w.hist_g,columns=[f'CGM_{j}' for j in range(37)])
    events = pd.DataFrame(raw_meals,columns=[f'meal_{j}' for j in range(raw_meals.shape[1])])
    features = pd.concat([direct,lag,events],axis=1)
    assert np.isfinite(lag.to_numpy()).all() and features.shape[1]==(71 if shanghai else 72),features.shape
    return features,meals,present


def target_columns(w, shanghai):
    if shanghai:
        return (60-w.meta.libre_delta.to_numpy().astype(int))//5-1
    return np.full(len(w),H)


def fit_for_split(fold, model, out, config_path):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    shanghai = fold=='sh'
    ds_development = 'cgmacros' if shanghai else STUDY_CG
    cg = load(ds_development,sensor='libre' if shanghai else 'primary')
    static = ['Age','BMI','sex_m'] if shanghai else ['sex_m']
    if fold in ('bi','sh'):
        ds_test = 'shanghai' if shanghai else STUDY_BI
        development,test = cg,load(ds_test,sensor='libre' if shanghai else 'primary')
    else:
        fit_index,test_index = scenario_s1(cg,int(fold))
        development,test = cg.subset(fit_index),cg.subset(test_index)
        assert not (set(development.meta.sid)&set(test.meta.sid))
        ds_test = STUDY_CG
    fit_people,val_people = inner_split(sorted(development.meta.sid.unique()),seed=0)
    train,val = (development.subset(np.flatnonzero(development.meta.sid.isin(p))) for p in (fit_people,val_people))
    records = {'fold':fold,'variant':model,'n_test':len(test),
               'train_people':len(fit_people),'validation_people':len(val_people)}
    parts = [feature_parts(train,ds_development,shanghai),feature_parts(val,ds_development,shanghai),
             feature_parts(test,ds_test,shanghai)]
    if model == 'catboost':
        from catboost import CatBoostRegressor
        features = [pd.concat([p[0],w.meta[static].reset_index(drop=True)],axis=1) for w,p in zip((train,val,test),parts)]
        columns = [target_columns(w,shanghai) for w in (train,val)]
        eligible = [w.tgt_mask[np.arange(len(w)),h] for w,h in zip((train,val),columns)]
        y_native = [w.tgt_g[np.arange(len(w)),h] for w,h in zip((train,val),columns)]
        truth = [y-w.hist_g[:,-1] for y,w in zip(y_native,(train,val))]
        best = None
        configs = []
        for depth in (4,6):
            for lr in (.03,.066,.10):
                fit = CatBoostRegressor(depth=depth,learning_rate=lr,iterations=600,thread_count=2,
                                         random_seed=0,loss_function='RMSE',verbose=False,allow_writing_files=False)
                fit.fit(features[0][eligible[0]],truth[0][eligible[0]],eval_set=(features[1][eligible[1]],truth[1][eligible[1]]),
                        use_best_model=True,early_stopping_rounds=35)
                val_pred = np.clip(fit.predict(features[1][eligible[1]])+val.hist_g[eligible[1],-1],40,400)
                error = float(np.sqrt(np.mean((val_pred-y_native[1][eligible[1]])**2)))
                configs.append({'depth':depth,'lr':lr,'iteration':fit.get_best_iteration()+1,'validation_rmse':error})
                if best is None or error < best[0]:
                    best = error, fit
        forecast = np.clip(best[1].predict(features[2])+test.hist_g[:,-1],40,400)
        records.update(validation_candidates=configs,best_validation_rmse=best[0])
    else:
        with config_path.open(encoding='utf-8-sig',newline='') as inp:
            configs = {r['experiment_id']:list(r.values())[-1] for r in csv.DictReader(inp)
                       if r['experiment_id'] in ('F4-full-S3','F4-full-S1','S4-full')}
        if shanghai:
            cfg = json.loads(configs['S4-full'])['cfg']
        elif fold=='bi':
            cfg = json.loads(configs['F4-full-S3'])
        else:
            cfg = next(x['cfg'] for x in ast.literal_eval(configs['F4-full-S1']) if x['fold']==int(fold))
        scale = Scaler().fit(parts[0][0])
        scale_static = Scaler().fit(train.meta[static])
        def as_tensors(w, feature):
            features,meals,mask = feature
            cold = torch.zeros((len(w),7),dtype=torch.float32)
            return {'xs':scale_static(w.meta[static]),'xc':cold,'xc_cold':cold,
                    'xw':scale(features),'hg':torch.tensor(w.hist_g),'hm':torch.tensor(np.isfinite(w.hist_g)),
                    'ev':torch.tensor(meals),'evm':torch.tensor(mask),
                    'y':torch.tensor(np.nan_to_num(w.tgt_g)),'m':torch.tensor(w.tgt_mask).float()}
        tr,va,te = [as_tensors(w,f) for w,f in zip((train,val,test),parts)]
        # A window with no observed outcome can receive a prediction but cannot contribute to a loss.
        mask_train = tr['m'].any(dim=1)
        mask_val = va['m'].any(dim=1)
        tr = {k:v[mask_train] for k,v in tr.items()}
        va = {k:v[mask_val] for k,v in va.items()}
        individual, log = [],[]
        for seed in (0,1,2):
            torch.manual_seed(seed)
            m = HybridModel(tr['xs'].shape[1],tr['xc'].shape[1],tr['xw'].shape[1],cfg,model)
            m, error, epochs = train_model(m,tr,va,cfg,seed,max_epochs=40,patience=6,p_drop=0,log_every=10)
            individual.append(predict(m,te,cold=True)[np.arange(len(test)),target_columns(test,shanghai)])
            log.append({'seed':seed,'validation_rmse':error,'epochs':epochs})
            w = out/f'{fold}_{model}_seed{seed}.npz'
            np.savez_compressed(w,forecast=individual[-1])
            print(fold,model,seed,error,epochs,flush=True)
        forecast = np.mean(individual,axis=0)
        records.update(ensemble=log,config=cfg)
    assert np.isfinite(forecast).all()
    filename = out/f'{fold}_{model}.json'
    tmp = filename.with_suffix('.tmp')
    tmp.write_text(json.dumps({**records,'forecast':forecast.tolist()},indent=1),encoding='utf-8')
    tmp.replace(filename)
    print(fold,model,'complete',flush=True)


def comparisons(y,pred,people):
    group,idx = np.unique(people,return_inverse=True)
    n = np.bincount(idx)
    se = {m:np.bincount(idx,weights=(y-p)**2) for m,p in pred.items()}
    samples = np.random.default_rng(20261126).integers(0,len(n),(5000,len(n)))
    per_person = {m:np.sqrt(e/n) for m,e in se.items()}
    rows = {m:{'rmse':float(np.sqrt(e.sum()/n.sum())),'equal_person_rmse':float(per_person[m].mean()),
               'mae':float(np.mean(np.abs(y-pred[m])))} for m,e in se.items()}
    paired = {}
    for a,b in [('full','catboost'),('full','lstm'),('full','neural_ode'),('full','no_physloss'),('no_physloss','neural_ode')]:
        if a not in pred or b not in pred:
            continue
        pooled = np.sqrt(se[a][samples].sum(1)/n[samples].sum(1))-np.sqrt(se[b][samples].sum(1)/n[samples].sum(1))
        pdiff = per_person[a]-per_person[b]
        ci = lambda s:[float(v) for v in np.quantile(s,[.025,.975])]
        paired[f'{a}_minus_{b}'] = {'difference':rows[a]['rmse']-rows[b]['rmse'],'ci95':ci(pooled),
                                      'equal_person_difference':float(pdiff.mean()),'equal_person_ci95':ci(pdiff[samples].mean(1)),
                                      'persons_with_lower_error':int((pdiff<0).sum()),
                                      'wilcoxon_two_sided_descriptive':float(wilcoxon(pdiff).pvalue) if np.any(pdiff) else 1.0}
    return {'windows':len(y),'people':len(group),'models':rows,'paired':paired}


def summarize(out, destination):
    counts = json.loads((ROOT/'data/processed/temporal_counts.json').read_text(encoding='utf-8'))
    external_model = json.loads((out/'chronos_zero_shot.json').read_text(encoding='utf-8'))
    cohorts = {}
    for name,ds,folds in [('CGMacros',STUDY_CG,[str(i) for i in range(5)]),('BIG IDEAs',STUDY_BI,['bi'])]:
        w = load(ds)
        models = MODELS+('no_physloss',) if folds==['bi'] else MODELS
        values = {m:np.full(len(w),np.nan) for m in models}
        values['persistence'] = w.hist_g[:,-1].clip(40,400)
        for fold in folds:
            ii = np.arange(len(w)) if fold=='bi' else scenario_s1(w,int(fold))[1]
            for model in models:
                if model=='persistence':
                    continue
                r = json.loads((out/f'{fold}_{model}.json').read_text(encoding='utf-8'))
                assert r['n_test']==len(ii)
                values[model][ii] = r['forecast']
        assert all(np.isfinite(v).all() for v in values.values())
        chrono = np.asarray(external_model['cohorts'][ds]['forecasts'],dtype=float)
        assert chrono.shape==(len(w),) and np.isfinite(chrono).all()
        values['chronos_bolt_tiny'] = chrono
        if ds==STUDY_BI and (out/'bi_lstm.json').is_file():
            lstm = np.asarray(json.loads((out/'bi_lstm.json').read_text(encoding='utf-8'))['forecast'])
            assert lstm.shape==(len(w),) and np.isfinite(lstm).all()
            values['lstm'] = lstm
        reference = w.tgt_mask[:,H]
        meals = pd.read_parquet(ROOT/f'data/processed/{ds}_meals.parquet')
        by_person = {s:m.t_meal.sort_values().to_numpy(dtype='datetime64[ns]') for s,m in meals.groupby('sid')}
        later = np.zeros(len(w),dtype=bool)
        for sid, group in w.meta.groupby('sid'):
            times = by_person[sid]
            origins = group.t0.to_numpy(dtype='datetime64[ns]')
            nearest = np.searchsorted(times,origins,side='right')
            has_later = nearest < len(times)
            later[group.index[has_later]] = times[nearest[has_later]]-origins[has_later] <= np.timedelta64(120,'m')
        counts[name]['scored_later_meal_after_grid_origin'] = int((reference & later).sum())
        assert reference.sum()==counts[name]['scored_windows']
        cohorts[name] = {}
        for label,sel in [('all_observed',reference),('recorded_later_meal',reference & later),('no_recorded_later_meal',reference & ~later)]:
            cohorts[name][label] = comparisons(w.tgt_g[sel,H],{m:p[sel] for m,p in values.items()},w.meta.sid.to_numpy()[sel])
        if ds==STUDY_CG:
            eligible_rows = np.flatnonzero(pd.read_parquet(ROOT/f'data/processed/{ds}_windows.parquet').eligible.to_numpy())
            audited = np.load(ROOT/'data/processed/cg_temporal_buffer_stable.npy',allow_pickle=False)
            sel = reference & np.isin(eligible_rows,audited)
            cohorts[name]['phase_buffer_stable'] = comparisons(w.tgt_g[sel,H],{m:p[sel] for m,p in values.items()},w.meta.sid.to_numpy()[sel])
    w = load('shanghai',sensor='libre')
    columns = target_columns(w,True)
    observed = w.tgt_mask[np.arange(len(w)),columns]
    truth = w.tgt_g[np.arange(len(w)),columns]
    ins = w.meta.person_insulin.astype(bool).to_numpy()
    complete = w.meta.macro_complete.astype(bool).to_numpy()
    cohort = {}
    preds = {'persistence':w.hist_g[:,-1].clip(40,400)}
    for model in ('full','neural_ode','no_physloss','catboost'):
        record = json.loads((out/f'sh_{model}.json').read_text(encoding='utf-8'))
        assert record['n_test']==len(w)
        preds[model] = np.array(record['forecast'])
    for label,sel in [('no_insulin',observed & complete & ~ins),('insulin_treated',observed & complete & ins)]:
        cohort[label] = comparisons(truth[sel],{m:p[sel] for m,p in preds.items()},w.meta.person.to_numpy()[sel])
    cohorts['ShanghaiT2DM'] = cohort
    result = {'counts':counts,'cohorts':cohorts,
              'chronos':{'model':external_model['model'],'revision':external_model['revision']}}
    destination.mkdir(exist_ok=True,parents=True)
    (destination/'chronological_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({n:v.get('all_observed',v) for n,v in cohorts.items()},indent=1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--fold')
    parser.add_argument('--model')
    parser.add_argument('--config-path',type=Path)
    parser.add_argument('--summarize',type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.summarize:
        summarize(args.out,args.summarize)
    else:
        fit_for_split(args.fold,args.model,args.out,args.config_path)
