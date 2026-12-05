# ==================== Presented by: Reza Saadatyar (2026) ====================
"""JEPA-inspired latent forecasting, with training-only target encoder."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from longitudinal_data import HORIZONS,scale_history,stress_histories
from temporal_models import forecast_metrics


# =============================== 01. Worldmodel ==============================
class WorldModel(nn.Module):
    def __init__(self,width=16):
        super().__init__(); self.context=nn.GRU(9,width,batch_first=True)
        self.online_target=nn.Sequential(nn.Linear(1,width),nn.Tanh(),nn.Linear(width,width))
        self.target=copy.deepcopy(self.online_target).requires_grad_(False)
        self.predictor=nn.Sequential(nn.Linear(width+1,width),nn.GELU(),nn.Linear(width,width))
        self.readout=nn.Linear(width,1)
        self.target_readout=nn.Linear(width,1)
    def forward(self,x,m,dt):
        _,h=self.context(torch.cat([torch.where(m,x,torch.zeros_like(x)),m.float(),dt],-1)); h=h[-1]
        horizon=torch.tensor(HORIZONS,device=x.device,dtype=x.dtype)/6
        z=self.predictor(torch.cat([h[:,None].expand(-1,3,-1),horizon[None,:,None].expand(len(x),-1,-1)],-1))
        return z,self.readout(z).squeeze(-1)
    @torch.no_grad()
    def update_ema(self,rate=.98):
        for t,o in zip(self.target.parameters(),self.online_target.parameters()): t.mul_(rate).add_(o,alpha=1-rate)
    def objective(self,x,m,dt,y,valid,anti=.2):
        z,p=self(x,m,dt)
        if not valid.any(): raise ValueError('No eligible target tokens.')
        with torch.no_grad(): target=self.target(y[valid].unsqueeze(-1))
        online=self.online_target(y[valid].unsqueeze(-1)); decoded=self.target_readout(online).squeeze(-1)
        zz=z[valid]; centered=zz-zz.mean(0); var=(centered.square().mean(0)+1e-4).sqrt()
        cov=centered.T@centered/max(len(zz)-1,1); off=cov-torch.diag(torch.diagonal(cov))
        reg=torch.relu(.5-var).mean()+.05*off.square().mean()
        return (zz-target).square().mean()+(p[valid]-y[valid]).square().mean()+.5*(decoded-y[valid]).square().mean()+anti*reg


# ============================== 02. Diagnostics ==============================
def diagnostics(z):
    z=np.asarray(z); c=z-z.mean(0); s=np.linalg.svd(c,compute_uv=False); p=s*s
    p=p/p.sum() if p.sum()>1e-12 else np.zeros_like(p)
    return dict(mean_std=float(z.std(0).mean()),effective_rank=float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())) if p.any() else 0.)


# ============================ 03. World Experiment ===========================
def world_experiment(manifest,a,epochs=30,seed=57):
    tr=manifest.split.eq('train').to_numpy();va=manifest.split.eq('validation').to_numpy()
    x,mean,sd=scale_history(a,tr); m=a['mask']; dt=a['delta']; y=a['y'];valid=a['target_mask']
    inputs=tuple(torch.tensor(v) for v in (x,m,dt)); ty=torch.tensor(np.nan_to_num(y)); tm=torch.tensor(valid)
    rows=[]; diag=[]; stress_rows=[]; config=dict(seed=seed,epochs=epochs,ema=.98)
    masked, shifted_manifest, shifted=stress_histories(a)
    test=manifest.split.eq('test').to_numpy()
    stress_sets=[('missing_modality',manifest.loc[test].reset_index(drop=True),{k:v[test] if k!='horizons' else v for k,v in masked.items()}),('parameter_shift',shifted_manifest,shifted)]
    for name,anti in [('jepa_inspired',.2),('without_latent_regulariser',0.)]:
        torch.manual_seed(seed); model=WorldModel(); opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.004);best=float('inf');state=None
        for _ in range(epochs):
            model.train();loss=model.objective(*(v[tr] for v in inputs),ty[tr],tm[tr],anti);opt.zero_grad();loss.backward();opt.step();model.update_ema()
            model.eval()
            with torch.no_grad():
                _,pred=model(*(v[va] for v in inputs)); score=float((pred[tm[va]]-ty[va][tm[va]]).square().mean())
            if score<best:best=score;state=copy.deepcopy(model.state_dict())
        if state is None:raise RuntimeError('No finite validation model.')
        model.load_state_dict(state);model.eval()
        with torch.no_grad():z,p=model(*inputs);z,p=z.numpy(),p.numpy()
        for split in manifest.split.unique():
            idx=manifest.split.eq(split).to_numpy();diag.append(dict(model=name,split=split,**diagnostics(z[idx].reshape(-1,z.shape[-1]))))
        for i,r in enumerate(manifest.itertuples()):
            for j,h in enumerate(HORIZONS):rows.append((r.patient_id,r.origin,h,r.split,name,y[i,j],p[i,j]))
        with torch.no_grad():
            for condition,sm,st in stress_sets:
                xs=np.where(st['mask'],(st['x']-mean)/sd,0).astype('float32')
                zz,pp=model(torch.tensor(xs),torch.tensor(st['mask']),torch.tensor(st['delta']))
                pp=pp.numpy()
                for i,r in enumerate(sm.itertuples()):
                    for j,h in enumerate(HORIZONS):stress_rows.append((r.patient_id,r.origin,h,'test',name,st['y'][i,j],pp[i,j],condition))
        config[name+'_validation_mse']=best
    f=pd.DataFrame(rows,columns=['patient_id','origin','horizon','split','model','target','prediction']);f['task']='synthetic_state_forecast';f['target_status']='simulator_reference'
    f['time_unit']='simulated_month'
    stress=pd.DataFrame(stress_rows,columns=['patient_id','origin','horizon','split','model','target','prediction','condition'])
    stress['task']='synthetic_state_forecast';stress['target_status']='simulator_reference';stress['time_unit']='simulated_month'
    return f,pd.DataFrame(diag),config,stress
