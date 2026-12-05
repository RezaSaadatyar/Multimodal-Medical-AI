# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Regularised CCA, linear prediction and symmetric contrastive alignment."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge


# ========================= 01. Classical Projections ==========================
class RegularisedCCA:
    def __init__(self, dimensions=4, ridge=.01):
        if dimensions<1 or ridge<=0:
            raise ValueError('Positive dimension and regularisation required.')
        self.dimensions,self.ridge=dimensions,ridge

    def fit(self,x,y):
        if len(x)!=len(y) or len(x)<2:
            raise ValueError('CCA requires matched training pairs.')
        self.mx,self.my=x.mean(0),y.mean(0)
        a,b=x-self.mx,y-self.my
        def whiten(z):
            c=z.T@z/(len(z)-1)+self.ridge*np.eye(z.shape[1])
            d,v=np.linalg.eigh(c)
            return (v/d**.5)@v.T
        wx,wy=whiten(a),whiten(b)
        u,s,vt=np.linalg.svd(wx@a.T@b@wy/(len(a)-1),full_matrices=False)
        k=min(self.dimensions,len(s))
        self.ax,self.ay=wx@u[:,:k],wy@vt.T[:,:k]
        return self

    def transform(self,x,y):
        return (x-self.mx)@self.ax,(y-self.my)@self.ay


def linear_projection(x,y,train):
    """Asymmetric ridge X-to-Y conditional prediction; not a measured Y."""
    return Ridge(alpha=1.).fit(x[train],y[train]).predict(x),y


def cosine(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return (a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)) @ (b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)).T


# ======================== 02. Masked Contrastive Loss =========================
def pair_masks(relevance,groups):
    relevance=np.asarray(relevance); groups=np.asarray(groups)
    positive=relevance[:,None]==relevance[None,:]
    allowed=positive | (groups[:,None]!=groups[None,:])
    return positive,allowed


def contrastive_loss(a,b,positive,allowed,temperature=.1,hard_k=None):
    if temperature<=0 or a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1]:
        raise ValueError('Invalid embedding dimensions or temperature.')
    logits=F.normalize(a,dim=1)@F.normalize(b,dim=1).T/temperature
    pos=torch.as_tensor(positive,device=a.device,dtype=torch.bool)
    allow=torch.as_tensor(allowed,device=a.device,dtype=torch.bool)
    if pos.shape!=logits.shape or allow.shape!=logits.shape or (pos & ~allow).any():
        raise ValueError('Invalid relevance masks.')
    def direction(scores,p,m):
        valid=p.any(1)&(m&~p).any(1)
        if not valid.any():
            raise ValueError('No anchor with a valid positive and negative.')
        scores,p,m=scores[valid],p[valid],m[valid]
        if hard_k is not None:
            if hard_k<1:
                raise ValueError('hard_k must be positive.')
            idx=scores.masked_fill(~(m&~p),-torch.inf).topk(min(hard_k,scores.shape[1]),dim=1).indices
            chosen=torch.zeros_like(m).scatter_(1,idx,True)
            m=p|(m&~p&chosen)
        return (torch.logsumexp(scores.masked_fill(~m,-torch.inf),1)-torch.logsumexp(scores.masked_fill(~p,-torch.inf),1)).mean()
    return .5*(direction(logits,pos,allow)+direction(logits.T,pos.T,allow.T))


class DualEncoder(nn.Module):
    def __init__(self,dx,dy,width=24,dim=8,frozen=False):
        super().__init__()
        self.x_encoder=nn.Sequential(nn.Linear(dx,width),nn.GELU())
        self.y_encoder=nn.Sequential(nn.Linear(dy,width),nn.GELU())
        self.x_head=nn.Linear(width,dim)
        self.y_head=nn.Linear(width,dim)
        if frozen:
            for encoder in (self.x_encoder,self.y_encoder):
                encoder.requires_grad_(False)

    def forward(self,x,y):
        return self.x_head(self.x_encoder(x)),self.y_head(self.y_encoder(y))


def fit_dual(x,y,frame,*,seed=42,epochs=20,frozen=False,hard_k=None):
    """Fixed random features vs jointly trained encoders; Train only."""
    torch.manual_seed(seed)
    model=DualEncoder(x.shape[1],y.shape[1],frozen=frozen)
    optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=.003)
    train=np.flatnonzero(frame.split.eq('train') & frame.x_present & frame.y_present)
    rng=np.random.default_rng(seed)
    history=[]
    for _ in range(epochs):
        model.train(); losses=[]
        for ix in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/64)))):
            p,m=pair_masks(frame.relevance_id.iloc[ix],frame.group_id.iloc[ix])
            if not (m&~p).any():
                continue
            a,b=model(torch.tensor(x[ix],dtype=torch.float32),torch.tensor(y[ix],dtype=torch.float32))
            loss=contrastive_loss(a,b,p,m,hard_k=hard_k)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        if not losses:
            raise ValueError('No informative training batches.')
        history.append(float(np.mean(losses)))
    model.eval()
    with torch.no_grad():
        a,b=model(torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32))
    return F.normalize(a,dim=1).numpy(),F.normalize(b,dim=1).numpy(),history
