import argparse
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import prep_phase2 as prep
from bigideas_to_parquet import do_dexcom, do_food, do_hr


def extract_cgmacros(outer, destination):
    with ZipFile(outer) as z:
        member, = [n for n in z.namelist() if n.endswith('/CGMacros_dateshifted365.zip')]
        nested = destination/'source.zip'
        with z.open(member) as inp, nested.open('wb') as out:
            copyfileobj(inp,out)
    with ZipFile(nested) as z:
        selected = [n for n in z.namelist() if n.lower().endswith('.csv') and
                    (Path(n).name == 'bio.csv' or Path(n).parent.name.startswith('CGMacros-'))]
        assert len(selected) == 46
        for item in selected:
            tail = Path(item)
            target = destination / ('bio.csv' if tail.name == 'bio.csv' else '/'.join(tail.parts[-2:]))
            assert target.resolve().is_relative_to(destination.resolve())
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(z.read(item))


def windows(grid, meals, source, demographics, causal_source=None):
    # Entries at exactly the same logged time describe one meal.
    prep.MERGE_MIN = 0
    meals = prep.qc_meals(meals)
    grouped = pd.concat([prep.merge_meals(data).assign(sid=sid) for sid,data in meals.groupby('sid')])
    grouped.to_parquet(prep.OUT/f'{source}_meals.parquet',index=False)
    meta, arrays = prep.build_windows(grid,grouped,source)
    meta = meta.merge(demographics[['sid','group','Gender','hba1c']],on='sid',validate='many_to_one')

    if causal_source is not None:
        for sid, anchors in meta.groupby('sid',sort=False):
            raw = pd.read_csv(causal_source/f'CGMacros-{sid}'/f'CGMacros-{sid}.csv')
            raw.columns = raw.columns.str.strip()
            glucose = raw.set_index(pd.to_datetime(raw.Timestamp))['Dexcom GL'].sort_index().dropna()
            for index, t0 in anchors.t0.items():
                visible,_ = prep.native_readings(glucose.loc[:t0],5)
                grid_time = pd.date_range(t0-pd.Timedelta(hours=3),t0,freq='5min')
                cgm = visible.groupby(visible.index.ceil('5min')).last().reindex(grid_time)
                arrays['hist_mask'][index] = cgm.notna().to_numpy()
                arrays['hist_g'][index] = cgm.interpolate(limit=4,limit_area='inside').to_numpy()

    history_raw = arrays['hist_mask'].astype(bool)
    history = arrays['hist_g']
    meta['eligible'] = (history_raw[:,-1] & (history_raw.mean(axis=1)>=0.8) &
                        np.isfinite(history).all(axis=1) & ~meta.qc_bad.to_numpy())
    meta['g0'] = history[:,-1]
    meta.to_parquet(prep.OUT/f'{source}_windows.parquet',index=False)
    np.savez_compressed(prep.OUT/f'{source}_windows.npz',**arrays)
    scored = meta.eligible & arrays['tgt_mask'][:,11]
    return {'people_with_input':int(meta.loc[meta.eligible,'sid'].nunique()),
            'forecast_windows':int(meta.eligible.sum()),'scored_windows':int(scored.sum()),
            'scored_people':int(meta.loc[scored,'sid'].nunique()),
            'scored_later_meal':int((scored & meta.future_meal_within_120).sum()),
            'distinct_logged_meals':len(meta)}


def load_bigideas(project):
    raw = project/'Makaleler/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3'
    demo = pd.read_csv(raw/'Demographics.csv')
    demo['sid'] = demo.ID.astype(int).map('{:03d}'.format)
    demo['group'] = demo.HbA1c.map(prep.ada_group)
    all_meals,all_grid = [],[]
    for sid in demo.sid:
        home = raw/sid
        g,_ = do_dexcom(home/f'Dexcom_{sid}.csv')
        g = g.dropna(subset=['glucose'])
        f,_ = do_food(home/f'Food_Log_{sid}.csv')
        f = f.dropna(subset=['time_begin'])
        all_meals.append(pd.DataFrame({'sid':sid,'t_meal':f.time_begin,'kcal':f.calorie,'carbs':f.total_carb,
                                       'protein':f.protein,'fat':f.total_fat,'fiber':f.dietary_fiber}))
        grid = pd.DataFrame(index=pd.date_range(g.timestamp.min().ceil('5min'),g.timestamp.max().ceil('5min'),freq='5min'))
        grid['glucose'] = pd.Series(g.glucose.values,index=prep.to_grid_ceil(g.timestamp)).groupby(level=0).last()
        h,_ = do_hr(home/f'HR_{sid}.csv')
        hr = h.set_index('minute').hr_mean
        hr.index += pd.Timedelta(minutes=1)
        grid['hr'] = prep.right_label_agg(hr,'mean')
        grid['glucose_alt'] = grid['act'] = np.nan
        all_grid.append(grid.rename_axis('t').reset_index().assign(sid=sid))
    return pd.concat(all_grid,ignore_index=True),pd.concat(all_meals,ignore_index=True),demo.rename(columns={'HbA1c':'hba1c'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('project',type=Path)
    args = parser.parse_args()
    prep.OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=prep.ROOT) as temp:
        folder = Path(temp)
        extract_cgmacros(args.project/'archives/cgmacros_1.0.0/cgmacros_1.0.0.zip',folder)
        prep.CG = folder
        grid,meals,bio,_ = prep.load_cgmacros()
        summary = {'CGMacros':windows(grid,meals,'cg_temporal',bio.rename(columns={'A1c PDL (Lab)':'hba1c'}),folder)}
    grid,meals,bio = load_bigideas(args.project)
    summary['BIG IDEAs'] = windows(grid,meals,'bi_temporal',bio)
    (prep.OUT/'temporal_counts.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary,flush=True)
