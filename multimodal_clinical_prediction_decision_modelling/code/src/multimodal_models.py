# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small PyTorch prediction heads over genuinely paired synthetic features."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import average_precision_score
from clinical_tasks import MODALITIES, FEATURES, MASKS
from clinical_evaluation import records, fit_calibration, apply_calibration, select_threshold


# ================ 01. Masked Modality Prediction Architecture ================

class ClinicalFusion(nn.Module):
    """Inputs (B,M,4), availability (B,M); outputs one logit per encounter."""
    def __init__(self, kind, width=24):
        super().__init__()
        self.kind=kind
        self.encoders=nn.ModuleList([nn.Sequential(nn.Linear(4,width),nn.GELU()) for _ in MODALITIES])
        self.gates=nn.Linear(width,1)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(width,16),nn.GELU(),nn.Linear(16,1))
        self.concat_head=nn.Sequential(nn.Linear(len(MODALITIES)*(width+1),24),nn.GELU(),nn.Linear(24,1))

    def forward(self,x,mask):
        if x.ndim!=3 or x.shape[1:]!=(len(MODALITIES),4) or mask.shape!=x.shape[:2]:
            raise ValueError('Expected (batch, modality, 4) and matching mask.')
        if not mask.any(dim=1).all(): raise ValueError('At least one available modality is required.')
        x=torch.where(mask.unsqueeze(-1),x,0.)
        z=torch.stack([enc(x[:,i]) for i,enc in enumerate(self.encoders)],1)
        z=z*mask.unsqueeze(-1)
        if self.kind in MODALITIES:
            i=MODALITIES.index(self.kind)
            if not mask[:,i].all(): raise ValueError('Unimodal predictor received absent modality.')
            return self.head(z[:,i]).squeeze(-1)
        if self.kind=='concat':
            return self.concat_head(torch.cat([z,mask.unsqueeze(-1).to(z.dtype)],-1).flatten(1)).squeeze(-1)
        if self.kind=='gated':
            weights=self.gates(z).squeeze(-1).masked_fill(~mask,float('-inf')).softmax(1)
            h=(z*weights.unsqueeze(-1)).sum(1)
        elif self.kind=='attention':
            query=torch.where(mask[:,0:1],z[:,0],z.sum(1)/mask.sum(1,keepdim=True))
            h,_=self.attention(query.unsqueeze(1),z,z,key_padding_mask=~mask,need_weights=False)
            h=h.squeeze(1)
        else: raise ValueError(f'Unknown fusion model: {self.kind}')
        return self.head(h).squeeze(-1)


# =================== 02. Train-only Scaling and Inference ====================

def scaled_arrays(frame, fit_eligible=None):
    """Fit each modality scaler using only observed training values."""
    mask=frame[MASKS].to_numpy(bool)
    x=np.stack([frame[FEATURES[m]].to_numpy(float) for m in MODALITIES],axis=1)
    train=frame.split.eq('train').to_numpy();stats=[]
    if fit_eligible is not None: train &= fit_eligible
    for j in range(len(MODALITIES)):
        observed=x[train&mask[:,j],j]
        if not len(observed): raise ValueError('Modality has no observed training support.')
        mu=observed.mean(0);sd=np.maximum(observed.std(0),1e-6)
        x[:,j]=(x[:,j]-mu)/sd
        stats.append({'mean':mu.tolist(),'scale':sd.tolist()})
    x=np.where(mask[:,:,None],x,0.)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite eligible representation.')
    return x.astype(np.float32),mask,stats


def predict(model,x,m,device):
    model.eval()
    with torch.no_grad():
        z=model(torch.tensor(x,device=device),torch.tensor(m,device=device)).cpu().numpy()
    return expit(z)


# =================== 03. Checkpoint Selection and Training ===================

def fit_head(kind,x,m,y,train,val,*,device='cpu',seed=42,epochs=22,dropout=0.):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=ClinicalFusion(kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=-np.inf;best_state=None;history=[]
    tr=np.flatnonzero(train)
    for epoch in range(epochs):
        model.train();losses=[]
        for idx in np.array_split(rng.permutation(tr),max(1,int(np.ceil(len(tr)/64)))):
            mm=m[idx].copy()
            if dropout:
                mm &= rng.random(mm.shape)>=dropout
                # Preserve at least one originally observed modality.
                empty=~mm.any(1)
                for j in np.flatnonzero(empty): mm[j,np.flatnonzero(m[idx[j]])[0]]=True
            logits=model(torch.tensor(x[idx],device=device),torch.tensor(mm,device=device))
            loss=F.binary_cross_entropy_with_logits(logits,torch.tensor(y[idx],dtype=torch.float32,device=device))
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        score=average_precision_score(y[val],predict(model,x[val],m[val],device))
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation_ap':float(score)})
        if score>best: best=score;best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model,history


# ================ 04. Matched Fusion and Ablation Experiments ================

def fit_multimodal(frame,device='cpu',seed=42,epochs=22):
    f=frame.dropna(subset=['target']).reset_index(drop=True)
    m=f[MASKS].to_numpy(bool);y=f.target.to_numpy();spl=f.split.to_numpy()
    complete=m.all(1);tables=[];history=[];configs={};states={};scalers={}
    for condition,kinds in [('complete',[*MODALITIES,'concat','gated','attention']),('available',['gated','attention'])]:
        eligible=complete if condition=='complete' else m.any(1)
        x,m,stats=scaled_arrays(f,eligible);scalers[condition]=stats
        tr=eligible&(spl=='train');va=eligible&(spl=='validation')
        if min(len(np.unique(y[tr])),len(np.unique(y[va])))<2: raise ValueError('Insufficient classes for comparison.')
        scores={}
        for kind in kinds:
            model,h=fit_head(kind,x,m,y,tr,va,device=device,seed=seed,epochs=epochs,dropout=.2 if condition=='available' else 0.)
            scores[kind]=max(q['validation_ap'] for q in h)
            vp=predict(model,x[va],m[va],device)
            cal=fit_calibration(y[va],vp);threshold=select_threshold(y[va],apply_calibration(vp,cal))
            key=f'{condition}/{kind}';configs[key]={'calibration':cal,'threshold':threshold,'validation_ap':scores[kind],
               'selected_epoch':int(np.argmax([q['validation_ap'] for q in h])+1),'width':24,'epochs':epochs,
               'modality_dropout':.2 if condition=='available' else 0.}
            states[key]={k:v.detach().cpu() for k,v in model.state_dict().items()}
            history.extend([{'condition':condition,'model':kind,**q} for q in h])
            for role in ['validation','test']:
                idx=eligible&(spl==role);raw=predict(model,x[idx],m[idx],device)
                tables.append(records(f.loc[idx],f'neural_{kind}',raw,apply_calibration(raw,cal),threshold,condition=condition))
            # Inference perturbations on the identical complete-case test set;
            # the original validation-fitted calibrator stays unchanged.
            if condition=='available':
                idx=complete&(spl=='test')
                for j,mod in enumerate(MODALITIES):
                    mm=m[idx].copy();mm[:,j]=False;raw=predict(model,x[idx],mm,device)
                    tables.append(records(f.loc[idx],f'neural_{kind}',raw,apply_calibration(raw,cal),threshold,condition=f'withhold_{mod}'))
                raw=predict(model,x[idx],m[idx],device)
                tables.append(records(f.loc[idx],f'neural_{kind}',raw,apply_calibration(raw,cal),threshold,condition='ablation_reference'))
        configs[f'{condition}/selected']=max(scores,key=scores.get)
    configs['feature_order']=FEATURES;configs['scaling']=scalers;configs['seed']=seed
    configs['selection']='Validation AP; same validation used for calibration/threshold. No test-informed selection.'
    return pd.concat(tables,ignore_index=True),pd.DataFrame(history),configs,states
