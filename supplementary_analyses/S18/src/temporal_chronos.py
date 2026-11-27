import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from chronos import BaseChronosPipeline
from dataset import load

MODEL = 'amazon/chronos-bolt-tiny'
REVISION = 'f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f'


def run(out, weights):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    snapshot = snapshot_download(MODEL,revision=REVISION,local_dir=weights,allow_patterns=['config.json','*.safetensors'])
    assert list(weights.glob('*.safetensors')),'Expected safe tensor weights'
    model = BaseChronosPipeline.from_pretrained(snapshot,device_map='cpu',torch_dtype=torch.float32)
    results={}
    for src in ('cg_temporal','bi_temporal'):
        w=load(src)
        point=[]
        with torch.inference_mode():
            for beg in range(0,len(w),64):
                batch=torch.tensor(w.hist_g[beg:beg+64])
                q,_=model.predict_quantiles(batch,prediction_length=12,quantile_levels=[0.5])
                point.extend(q[:,-1,0].cpu().numpy())
        forecast=np.clip(point,40,400)
        assert len(forecast)==len(w) and np.isfinite(forecast).all()
        use=w.tgt_mask[:,11]
        d=float(np.sqrt(np.mean((w.tgt_g[use,11]-forecast[use])**2)))
        results[src]={'forecast_windows':len(w),'scored_windows':int(use.sum()),'rmse':d,'forecasts':forecast.tolist()}
        print(src,d,flush=True)
    (out/'chronos_zero_shot.json').write_text(json.dumps({'model':MODEL,'revision':REVISION,'cohorts':results},indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('weights',type=Path)
    a=p.parse_args()
    run(a.out,a.weights)
