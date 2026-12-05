# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Matched temporal baselines and mask-aware PyTorch forecasting."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from longitudinal_data import summaries, scale_history, HORIZONS, stress_histories


# =============================== 01. Masked Mse ==============================
def masked_mse(pred, target, mask):
    if pred.shape != target.shape or mask.shape != target.shape or not mask.any():
        raise ValueError('Incompatible or empty target mask.')
    return (pred[mask]-target[mask]).square().mean()


# ================================== 02. Grud =================================
class GRUD(nn.Module):
    """Decay towards training mean (zero after scaling), and decay hidden state."""
    def __init__(self, d=3, width=24):
        super().__init__()
        self.dx = nn.Parameter(torch.zeros(d)); self.dh = nn.Linear(d,width)
        self.cell = nn.GRUCell(3*d,width); self.head = nn.Linear(width,3)
    def forward(self,x,m,dt):
        last = torch.zeros_like(x[:,0]); h = x.new_zeros((len(x),self.cell.hidden_size))
        for t in range(x.shape[1]):
            decay = torch.exp(-torch.relu(dt[:,t]*torch.nn.functional.softplus(self.dx)))
            v = torch.where(m[:,t],x[:,t],decay*last)
            h = h*torch.exp(-torch.relu(self.dh(dt[:,t])))
            h = self.cell(torch.cat([v,m[:,t].float(),dt[:,t]],-1),h)
            last = torch.where(m[:,t],x[:,t],last)
        return self.head(h)


# ============================== 03. Temporalnet ==============================
class TemporalNet(nn.Module):
    def __init__(self, kind, d=3, width=24):
        super().__init__(); self.kind=kind
        self.embed=nn.Linear(d*3+1,width)
        self.seq = (nn.LSTM(width,width,batch_first=True) if kind=='lstm' else
                    nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,48,batch_first=True,dropout=.1),2))
        self.head=nn.Linear(width,3)
    def forward(self,x,m,dt):
        time=torch.arange(x.shape[1],device=x.device,dtype=x.dtype).view(1,-1,1).expand(len(x),-1,-1)/x.shape[1]
        z=self.embed(torch.cat([torch.where(m,x,torch.zeros_like(x)),m.float(),dt,time],-1))
        if self.kind=='lstm': z,_=self.seq(z)
        else:
            causal=torch.ones(z.shape[1],z.shape[1],dtype=torch.bool,device=x.device).triu(1)
            z=self.seq(z,mask=causal)
        return self.head(z[:,-1])


# ============================== 04. Fit Network ==============================
def fit_network(net, inputs, y, mask, train, val, epochs=18, seed=54):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    best=float('inf'); state=None
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(rng.permutation(np.flatnonzero(train)), max(1,int(train.sum())//32)):
            if not mask[idx].any(): continue
            loss=masked_mse(net(*(v[idx] for v in inputs)),y[idx],mask[idx]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): score=float(masked_mse(net(*(v[val] for v in inputs)),y[val],mask[val]))
        if score<best: best=score; state=copy.deepcopy(net.state_dict())
    if state is None: raise RuntimeError('No finite validation fit.')
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): return net(*inputs).cpu().numpy(),best


# ========================= 05. Mixed Effect Forecast =========================
def mixed_effect_forecast(x, mask, train, horizons=HORIZONS):
    """Fit population random intercept/slope; update test effects from past only."""
    import statsmodels.api as sm
    # Feature 0 is a noisy measurement of the latent reference.
    i,t=np.where(mask[train,:,0]); v=x[train,:,0][i,t]
    time=t+1.-x.shape[1]; design=np.column_stack([np.ones(len(t)),time])
    fit=sm.MixedLM(v, design, groups=i, exog_re=design).fit(reml=True,method='lbfgs',disp=False)
    beta=np.asarray(fit.fe_params); cov=np.asarray(fit.cov_re); noise=max(float(fit.scale),1e-8)
    out=[]
    for values, m in zip(x[:,:,0],mask[:,:,0]):
        t=np.flatnonzero(m)+1.-x.shape[1]; d=np.column_stack([np.ones(len(t)),t]); obs=values[m]
        random=cov@d.T@np.linalg.solve(d@cov@d.T+noise*np.eye(len(t)),obs-d@beta) if len(t) else np.zeros(2)
        out.append(np.column_stack([np.ones(len(horizons)),horizons])@(beta+random))
    return np.array(out), bool(fit.converged)


# ============================== 06. Predictions ==============================
def predictions(manifest,a,epochs=18,seed=54,device='cpu'):
    train=manifest.split.eq('train').to_numpy(); val=manifest.split.eq('validation').to_numpy()
    x,m,dt=a['x'],a['mask'],a['delta']; y,ym=a['y'],a['target_mask']
    xs,mean,sd=scale_history(a,train); s=summaries(xs,m); raw=summaries(x,m)
    pred={}; settings={'seed':seed,'epochs':epochs,'mean':mean.tolist(),'sd':sd.tolist()}
    baseline=np.where(m[:,:,0].any(1),raw[:,0],np.mean(y[train&ym[:,0],0]))
    pred['persistence']=np.repeat(baseline[:,None],3,1)
    pred['historical_mean']=np.repeat(np.where(m[:,:,0].any(1),raw[:,1],baseline)[:,None],3,1)
    pred['past_trend']=baseline[:,None]+raw[:,3:4]*HORIZONS
    try:
        pred['mixed_effects'],settings['mixed_converged']=mixed_effect_forecast(x,m,train)
        if not settings['mixed_converged']: settings['mixed_warning']='Optimiser did not converge; descriptive only.'
    except (ValueError,np.linalg.LinAlgError,RuntimeError) as exc: settings['mixed_failure']=str(exc)
    ridge_models=[Ridge(alpha=1).fit(s[train&ym[:,j]],y[train&ym[:,j],j]) for j in range(3)]
    pred['ridge']=np.column_stack([model.predict(s) for model in ridge_models])
    masked, shifted_manifest, shifted = stress_histories(a)
    test=manifest.split.eq('test').to_numpy()
    stress_sets=[('missing_modality',manifest.loc[test].reset_index(drop=True),{k:v[test] if k!='horizons' else v for k,v in masked.items()}),('parameter_shift',shifted_manifest,shifted)]
    stress_rows=[]
    def scaled(st):
        return np.where(st['mask'],(st['x']-mean)/sd,0).astype('float32')
    def append_stress(name,condition,sm,st,p):
        for i,r in enumerate(sm.itertuples()):
            for j,h in enumerate(HORIZONS):
                stress_rows.append((r.patient_id,r.origin,h,'test',name,st['y'][i,j],p[i,j],condition))
    for condition,sm,st in stress_sets:
        z=summaries(scaled(st),st['mask'])
        append_stress('ridge',condition,sm,st,np.column_stack([model.predict(z) for model in ridge_models]))
    quant={}
    for q in (.1,.9):
        quant[q]=np.column_stack([GradientBoostingRegressor(loss='quantile',alpha=q,n_estimators=60,random_state=seed).fit(s[train&ym[:,j]],y[train&ym[:,j],j]).predict(s) for j in range(3)])
    inputs=(torch.tensor(xs,device=device),torch.tensor(m,device=device),torch.tensor(dt,device=device))
    ty=torch.tensor(np.nan_to_num(y),device=device); tm=torch.tensor(ym,device=device)
    for name in ('grud','lstm','transformer'):
        torch.manual_seed(seed); net=(GRUD() if name=='grud' else TemporalNet(name)).to(device)
        pred[name],settings[name+'_val_mse']=fit_network(net,inputs,ty,tm,train,val,epochs,seed)
        with torch.no_grad():
            for condition,sm,st in stress_sets:
                p=net(torch.tensor(scaled(st),device=device),torch.tensor(st['mask'],device=device),torch.tensor(st['delta'],device=device)).cpu().numpy()
                append_stress(name,condition,sm,st,p)
    rows=[]
    for name,p in pred.items():
        for i,r in enumerate(manifest.itertuples()):
            for j,h in enumerate(HORIZONS):
                rows.append((r.patient_id,r.origin,h,r.split,name,y[i,j],p[i,j],np.nan,np.nan))
    for i,r in enumerate(manifest.itertuples()):
        for j,h in enumerate(HORIZONS):
            lo,hi=sorted([quant[.1][i,j],quant[.9][i,j]])
            rows.append((r.patient_id,r.origin,h,r.split,'quantile_gb',y[i,j],(lo+hi)/2,lo,hi))
    frame=pd.DataFrame(rows,columns=['patient_id','origin','horizon','split','model','target','prediction','lower','upper'])
    frame['task']='synthetic_state_forecast'; frame['target_status']='simulator_reference'
    metrics=forecast_metrics(frame)
    eligible=metrics.query("split=='validation' and model!='quantile_gb'")
    if not settings.get('mixed_converged',False): eligible=eligible[eligible.model.ne('mixed_effects')]
    settings['selected']=str(eligible.groupby('model').mae.mean().idxmin())
    stress=pd.DataFrame(stress_rows,columns=['patient_id','origin','horizon','split','model','target','prediction','condition'])
    stress['task']='synthetic_state_forecast';stress['target_status']='simulator_reference';stress['time_unit']='simulated_month'
    frame['time_unit']='simulated_month'
    return frame,metrics,settings,stress


# ============================ 07. Forecast Metrics ===========================
def forecast_metrics(frame):
    rows=[]
    for (model,split,h),g in frame.groupby(['model','split','horizon']):
        g=g.dropna(subset=['target','prediction']); err=g.prediction-g.target
        patient=pd.DataFrame({'patient_id':g.patient_id,'ae':abs(err),'se':err**2}).groupby('patient_id').mean()
        rows.append((model,split,h,len(patient),len(g),patient.ae.mean(),np.sqrt(patient.se.mean())))
    return pd.DataFrame(rows,columns=['model','split','horizon','patients','rows','mae','rmse'])


# ============================== 08. Change Alert =============================
def change_alert(values, threshold=2.5):
    """Past-only sequential standardised deviation; no clinical diagnosis."""
    v=np.asarray(values,float); out=np.zeros(len(v),bool)
    for t in range(4,len(v)):
        out[t]=abs(v[t]-v[:t].mean())>threshold*max(v[:t].std(ddof=1),.1)
    return out
