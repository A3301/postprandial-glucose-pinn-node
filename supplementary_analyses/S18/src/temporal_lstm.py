import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dataset import inner_split, load
from model_hybrid import Scaler
from temporal_fit import feature_parts


class LSTMReference(nn.Module):
    def __init__(self, width, context_size):
        super().__init__()
        self.sequence = nn.LSTM(1,width,batch_first=True)
        self.head = nn.Sequential(nn.Linear(width+context_size,width),nn.GELU(),nn.Linear(width,1))

    def forward(self, sequence, context):
        _, (state,_) = self.sequence(sequence)
        return self.head(torch.cat((state[-1],context),dim=1)).squeeze(-1)


def run(out):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cg, bi = load('cg_temporal'),load('bi_temporal')
    tr,va = inner_split(sorted(cg.meta.sid.unique()),seed=0)
    tr,va = (cg.subset(np.flatnonzero(cg.meta.sid.isin(split).to_numpy() & cg.tgt_mask[:,11])) for split in (tr,va))
    def context(w,ds):
        features,*_ = feature_parts(w,ds)
        features['sex_m']=w.meta.sex_m
        return features.drop(columns=[c for c in features if c.startswith('CGM_')])
    scale=Scaler().fit(context(tr,'cg_temporal'))
    center, sd=float(tr.hist_g.mean()),float(tr.hist_g.std())
    def tensors(w,ds):
        x=torch.tensor((w.hist_g-center)/sd)[...,None]
        ctx=scale(context(w,ds))
        anchor=torch.tensor(w.hist_g[:,-1])
        delta=torch.tensor(w.tgt_g[:,11]-w.hist_g[:,-1])
        return x,ctx,anchor,delta
    X=tensors(tr,'cg_temporal')
    V=tensors(va,'cg_temporal')
    T=tensors(bi,'bi_temporal')
    def fit(width,lr,seed):
        torch.manual_seed(seed)
        model=LSTMReference(width,X[1].shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
        rng=torch.Generator().manual_seed(seed)
        best=np.inf
        best_params=None
        stale=0
        for _ in range(60):
            model.train()
            for sub in torch.randperm(len(X[0]),generator=rng).split(128):
                opt.zero_grad()
                loss=((model(X[0][sub],X[1][sub])-X[3][sub])/sd).square().mean()
                loss.backward();opt.step()
            model.eval()
            with torch.inference_mode():
                p=(model(V[0],V[1])+V[2]).clip(40,400)
                rmse=float((p-V[2]-V[3]).square().mean().sqrt())
            if rmse<best-1e-3:
                best=rmse;best_params=deepcopy(model.state_dict());stale=0
            else:
                stale+=1
                if stale>=10:break
        model.load_state_dict(best_params)
        return model.eval(),best
    configurations = [(width,lr) for width in (32,64) for lr in (.001,.003,.006)]
    values = [fit(*cfg,0)[1] for cfg in configurations]
    chosen = configurations[int(np.argmin(values))]
    preds=[]
    for seed in (0,1,2):
        model,error=fit(*chosen,seed)
        with torch.inference_mode():
            preds.append((model(T[0],T[1])+T[2]).clip(40,400).numpy())
        print('LSTM',seed,error,flush=True)
    forecast=np.mean(preds,axis=0)
    assert len(forecast)==len(bi) and np.isfinite(forecast).all()
    (out/'bi_lstm.json').write_text(json.dumps({'n_test':len(bi),'forecast':forecast.tolist(),'chosen':chosen,
                                               'configs':configurations,'validation_rmse':values},indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    run(p.parse_args().out)
