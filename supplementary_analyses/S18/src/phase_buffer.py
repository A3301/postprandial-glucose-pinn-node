"""Compare CGMacros prefix-based phase selection with an earlier phase freeze."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import prep_phase2 as prep
from temporal_inputs import extract_cgmacros


def assess(project, destination):
    meta = pd.read_parquet(prep.OUT/'cg_temporal_windows.parquet')
    history = np.load(prep.OUT/'cg_temporal_windows.npz')['hist_g']
    count = {'eligible':int(meta.eligible.sum()),'same_anchor':0,'same_history':0,'no_anchor_with_buffer':0,
             'late_slot_disparity':0,'guarded_people':0}
    stable = []
    stable_people = set()
    with TemporaryDirectory(dir=prep.ROOT) as temp:
        folder = Path(temp)
        extract_cgmacros(project/'archives/cgmacros_1.0.0/cgmacros_1.0.0.zip',folder)
        for sid,anchors in meta[meta.eligible].groupby('sid'):
            data = pd.read_csv(folder/f'CGMacros-{sid}'/f'CGMacros-{sid}.csv')
            data.columns = data.columns.str.strip()
            s = data.set_index(pd.to_datetime(data.Timestamp))['Dexcom GL'].sort_index().dropna()
            first = s.index[0]
            def minute(t):
                return (t-first) // pd.Timedelta(minutes=1)
            for index,t0 in anchors.t0.items():
                freeze = t0-pd.Timedelta(minutes=5)
                before,_ = prep.native_readings(s.loc[:freeze],5)
                late = s.loc[freeze+pd.Timedelta(microseconds=1):t0]
                known_blocks = {minute(t)//360:minute(t)%5 for t in before.index}
                keep = [t for t,y in late.items() if known_blocks.get(minute(t)//360)==minute(t)%5 and
                        np.isclose(y,round(y),atol=1e-6)]
                stitched = pd.concat([before,late.loc[keep]])
                ticks = pd.date_range(t0-pd.Timedelta(hours=3),t0,freq='5min')
                aligned = stitched.groupby(stitched.index.ceil('5min')).last().reindex(ticks)
                if pd.isna(aligned.iloc[-1]):
                    count['no_anchor_with_buffer'] += 1
                    continue
                if np.isclose(aligned.iloc[-1],history[index,-1]):
                    count['same_anchor'] += 1
                else:
                    count['late_slot_disparity'] += 1
                filled = aligned.interpolate(limit=4,limit_area='inside').to_numpy()
                if np.allclose(filled,history[index],rtol=0,atol=1e-6):
                    count['same_history'] += 1
                    stable.append(index)
                    stable_people.add(sid)
    count['guarded_people'] = len(stable_people)
    count['assumption'] = 'Phase locked from the published series no later than t0 minus 5 minutes, separately in each 6-hour block. At most one integer-valued source anchor is admitted in the last 5 minutes based on that phase. Raw sensor/meal logging times unavailable.'
    (destination/'phase_buffer_audit.json').write_text(json.dumps(count,indent=2),encoding='utf-8')
    np.save(prep.OUT/'cg_temporal_buffer_stable.npy',stable)
    print(count,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('project',type=Path)
    parser.add_argument('results',type=Path)
    args = parser.parse_args()
    assess(args.project,args.results)
