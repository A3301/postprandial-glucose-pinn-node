from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from shutil import copyfileobj

import numpy as np
import pandas as pd
import prep_phase2 as prep
from bigideas_to_parquet import do_dexcom, do_food, do_hr


def prepare(project):
    output = prep.OUT
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=prep.ROOT) as temp:
        path = Path(temp)
        source = project / 'archives/cgmacros_1.0.0/cgmacros_1.0.0.zip'
        with ZipFile(source) as bundle:
            names = [n for n in bundle.namelist() if n.endswith('/CGMacros_dateshifted365.zip')]
            assert len(names) == 1
            inner = path / 'source.zip'
            with bundle.open(names[0]) as reader, inner.open('wb') as writer:
                copyfileobj(reader, writer)
        with ZipFile(inner) as bundle:
            members = [n for n in bundle.namelist() if n.lower().endswith('.csv') and (
                Path(n).name == 'bio.csv' or Path(n).parent.name.startswith('CGMacros-'))]
            assert len(members) == 46, len(members)
            for n in members:
                target = path / ('bio.csv' if Path(n).name == 'bio.csv' else '/'.join(Path(n).parts[-2:]))
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(bundle.read(n))
        prep.CG = path
        _, raw, _, _ = prep.load_cgmacros()
        meals = prep.qc_meals(raw)
        grouped = pd.concat([prep.merge_meals(m).assign(sid=s) for s, m in meals.groupby('sid')])
        grouped.to_parquet(output / 'cgmacros_meals.parquet', index=False)
        print('CGMacros meal reconstruction',len(grouped),flush=True)
        audit_causal(path,output)

    raw = project / 'Makaleler/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3'
    demo = pd.read_csv(raw / 'Demographics.csv')
    demo['sid'] = demo.ID.astype(int).map('{:03d}'.format)
    demo['group'] = demo.HbA1c.map(prep.ada_group)
    all_meals, all_grids = [], []
    for sid in demo.sid:
        folder = raw/sid
        g,_ = do_dexcom(folder/f'Dexcom_{sid}.csv')
        g = g.dropna(subset=['glucose'])
        f,_ = do_food(folder/f'Food_Log_{sid}.csv')
        f = f.dropna(subset=['time_begin'])
        m = pd.DataFrame({'sid':sid,'t_meal':f.time_begin,'kcal':f.calorie,'carbs':f.total_carb,
                          'protein':f.protein,'fat':f.total_fat,'fiber':f.dietary_fiber})
        all_meals.append(m)
        grid = pd.DataFrame(index=pd.date_range(g.timestamp.min().ceil('5min'),g.timestamp.max().ceil('5min'),freq='5min'))
        grid['glucose'] = pd.Series(g.glucose.values,index=prep.to_grid_ceil(g.timestamp)).groupby(level=0).last()
        hr,_ = do_hr(folder/f'HR_{sid}.csv')
        h = hr.set_index('minute').hr_mean
        h.index += pd.Timedelta(minutes=1)
        grid['hr'] = prep.right_label_agg(h,'mean')
        grid['glucose_alt'] = grid['act'] = np.nan
        all_grids.append(grid.rename_axis('t').reset_index().assign(sid=sid))
    meals = prep.qc_meals(pd.concat(all_meals,ignore_index=True))
    grid = pd.concat(all_grids,ignore_index=True)
    for mode in ('bigideas','bigideas_strict'):
        prep.MERGE_MIN = 30 if mode=='bigideas' else 0
        grouped = pd.concat([prep.merge_meals(m).assign(sid=s) for s,m in meals.groupby('sid')])
        grouped.to_parquet(output/f'{mode}_meals.parquet',index=False)
        meta,arrays = prep.build_windows(grid,grouped,'bigideas')
        meta = meta.merge(demo[['sid','group','Gender','HbA1c']].rename(columns={'HbA1c':'hba1c'}),on='sid',how='left')
        meta.to_parquet(output/f'{mode}_windows.parquet',index=False)
        np.savez_compressed(output/f'{mode}_windows.npz',**arrays)
        print(mode,len(meta),int(meta.eligible.sum()),int((meta.eligible & meta.tgt_obs_60).sum()),flush=True)


def audit_causal(path, output):
    meta = pd.read_parquet(output/'cgmacros_windows.parquet')
    stored = np.load(output/'cgmacros_windows.npz')
    counts = []
    for sid, rows in meta[meta.eligible].groupby('sid'):
        src = pd.read_csv(path/f'CGMacros-{sid}'/f'CGMacros-{sid}.csv')
        src.columns = src.columns.str.strip()
        s = src.set_index(pd.to_datetime(src.Timestamp))['Dexcom GL'].sort_index().dropna()
        offline,_ = prep.native_readings(s,5)
        for i,row in rows.iterrows():
            cutoff = row.t0
            causal,_ = prep.native_readings(s.loc[:cutoff],5)
            hidx = pd.date_range(cutoff-pd.Timedelta(hours=3),cutoff,freq='5min')
            def values(data):
                ce = data.copy()
                ce.index = ce.index.ceil('5min')
                return ce.groupby(level=0).last().reindex(hidx).to_numpy()
            a,b = values(offline),values(causal)
            assert np.isfinite(a[-1]) and np.isclose(a[-1],stored['hist_g'][i,-1]), (sid,i)
            counts.append({'sid':sid, 'recovered_at_origin':bool(np.isfinite(b[-1])),
                           'same_origin':bool(np.isclose(a[-1],b[-1])),
                           'same_native_history':bool(np.array_equal(a,b,equal_nan=True))})
    pd.DataFrame(counts).to_csv(output/'cgmacros_causal_phase.csv',index=False)
    print('native phase',pd.DataFrame(counts).select_dtypes('bool').sum().to_dict(),flush=True)


if __name__ == '__main__':
    import sys
    prepare(Path(sys.argv[1]))
