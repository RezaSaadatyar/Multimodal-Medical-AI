# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Comparable PyTorch fusion models; binary logits and explicit availability."""
import torch
from torch import nn
from torch.nn import functional as F


# =========================== 01. Fusion Architectures ==========================
class FusionModel(nn.Module):
    def __init__(self,dx,dy,kind,width=16):
        super().__init__()
        self.kind=kind
        self.ex=nn.Sequential(nn.Linear(dx,width),nn.GELU())
        self.ey=nn.Sequential(nn.Linear(dy,width),nn.GELU())
        self.x_head=nn.Linear(width,1); self.y_head=nn.Linear(width,1)
        if kind=='early':
            self.head=nn.Sequential(nn.Linear(dx+dy,width),nn.GELU(),nn.Linear(width,1))
        elif kind=='intermediate':
            self.head=nn.Linear(2*width,1)
        elif kind=='tensor':
            self.head=nn.Linear((width+1)**2,1)
        elif kind=='bilinear':
            self.bilinear=nn.Bilinear(width,width,1)
        elif kind in ('gated','adaptive'):
            self.gate=nn.Linear(2*width+2,2)
        elif kind=='attention':
            self.x_token=nn.Linear(1,width); self.y_token=nn.Linear(1,width)
            self.x_position=nn.Parameter(torch.zeros(dx,width))
            self.y_position=nn.Parameter(torch.zeros(dy,width))
            self.xy=nn.MultiheadAttention(width,2,batch_first=True)
            self.yx=nn.MultiheadAttention(width,2,batch_first=True)
            self.head=nn.Linear(2*width,1)
        elif kind not in ('x_only','y_only'):
            raise ValueError(f'Unknown fusion architecture {kind}')

    def forward(self,x,y,mask=None):
        if mask is None:
            mask=torch.ones((len(x),2),dtype=torch.bool,device=x.device)
        if mask.shape!=(len(x),2) or mask.dtype!=torch.bool:
            raise ValueError('Availability mask must be Boolean [B,2].')
        if self.kind=='x_only':
            if not mask[:,0].all(): raise ValueError('X input absent.')
            return self.x_head(self.ex(x)).squeeze(-1)
        if self.kind=='y_only':
            if not mask[:,1].all(): raise ValueError('Y input absent.')
            return self.y_head(self.ey(y)).squeeze(-1)
        if self.kind!='adaptive' and not mask.all():
            raise ValueError('Complete-input model requires both modalities.')
        if not mask.any(1).all():
            raise ValueError('No input: abstain outside the model.')
        # torch.where prevents missing NaNs from contaminating hidden vectors.
        x=torch.where(mask[:,0,None],x,0.); y=torch.where(mask[:,1,None],y,0.)
        a=self.ex(x)*mask[:,0,None]; b=self.ey(y)*mask[:,1,None]
        if self.kind=='early':
            return self.head(torch.cat((x,y),1)).squeeze(-1)
        if self.kind=='intermediate':
            return self.head(torch.cat((a,b),1)).squeeze(-1)
        if self.kind=='bilinear':
            return self.bilinear(a,b).squeeze(-1)
        if self.kind=='tensor':
            a=F.pad(a,(0,1),value=1.); b=F.pad(b,(0,1),value=1.)
            return self.head(torch.einsum('bi,bj->bij',a,b).flatten(1)).squeeze(-1)
        if self.kind in ('gated','adaptive'):
            gate=self.gate(torch.cat((a,b,mask.float()),1)).masked_fill(~mask,-torch.inf)
            weights=gate.softmax(1)
            experts=torch.cat((self.x_head(a),self.y_head(b)),1)
            return (weights*experts).sum(1)
        if self.kind=='attention':
            a=self.x_token(x[:,:,None])+self.x_position
            b=self.y_token(y[:,:,None])+self.y_position
            ab,_=self.xy(a,b,b,need_weights=False)
            ba,_=self.yx(b,a,a,need_weights=False)
            return self.head(torch.cat((ab.mean(1),ba.mean(1)),1)).squeeze(-1)
        raise ValueError('Unhandled architecture.')


def model_eligible(kind,mask):
    if kind=='x_only': return mask[:,0]
    if kind=='y_only': return mask[:,1]
    if kind=='adaptive': return mask.any(1)
    return mask.all(1)
