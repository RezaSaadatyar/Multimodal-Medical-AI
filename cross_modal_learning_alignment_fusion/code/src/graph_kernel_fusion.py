# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Inductive within-sample graph fusion and PSD multiple kernel learning."""
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse.csgraph import shortest_path
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import rbf_kernel
from scipy.special import expit


# ========================= 01. Typed Within-sample Graph =======================
def adjacency(dx,dy):
    """Nodes: two modality hubs followed by scalar feature tokens.

    Edges: hub-hub cross-modal and hub-feature intra-modal; self-loops for GNN.
    No edges across patients, labels, timestamps or dataset partitions.
    """
    adj=np.eye(2+dx+dy,dtype=np.float32)
    adj[0,1]=adj[1,0]=1
    adj[0,2:2+dx]=adj[2:2+dx,0]=1
    adj[1,2+dx:]=adj[2+dx:,1]=1
    return adj


class GraphFusion(nn.Module):
    def __init__(self,dx,dy,kind,width=16):
        super().__init__()
        if kind not in ('gcn','gat'): raise ValueError('Unknown graph model.')
        self.kind=kind; self.dx=dx; self.dy=dy
        self.register_buffer('adj',torch.tensor(adjacency(dx,dy)))
        self.register_buffer('node_types',F.one_hot(torch.tensor([0,1]+[2]*dx+[3]*dy),4).float())
        self.in_layer=nn.Linear(5,width)
        self.layers=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
        self.q=nn.ModuleList([nn.Linear(width,1,bias=False) for _ in range(2)])
        self.k=nn.ModuleList([nn.Linear(width,1,bias=False) for _ in range(2)])
        self.head=nn.Linear(2*width,1)

    def forward(self,x,y,mask=None):
        if mask is not None and not mask.all():
            raise ValueError('Graph baseline requires complete input.')
        vals=torch.cat((torch.zeros((len(x),2),device=x.device),x,y),1)
        types=self.node_types.expand(len(x),-1,-1)
        h=F.gelu(self.in_layer(torch.cat((vals[:,:,None],types),2)))
        for i,layer in enumerate(self.layers):
            z=layer(h)
            if self.kind=='gcn':
                d=self.adj.sum(1).rsqrt()
                weights=d[:,None]*self.adj*d[None,:]
            else:
                logits=F.leaky_relu(self.q[i](z)+self.k[i](z).transpose(1,2),.2)
                weights=logits.masked_fill(~self.adj.bool(),-torch.inf).softmax(-1)
            h=F.gelu(weights@z)
        return self.head(h[:,:2].flatten(1)).squeeze(-1)


# ========================= 02. Explicit Graph Kernels ==========================
def graph_histograms(x,y,iterations=2):
    """WL subtree and labelled shortest-path count features.

    Fixed bins on train-standardised values; labels include modality/node type.
    The explicit count dot product is a PSD graph kernel.
    """
    dx,dy=len(x),len(y)
    adj=adjacency(dx,dy); np.fill_diagonal(adj,0)
    labels=['hub_x','hub_y']+[f'x:{v}' for v in np.digitize(x,[-1,0,1])]+[f'y:{v}' for v in np.digitize(y,[-1,0,1])]
    original=labels.copy(); wl=Counter('0:'+s for s in labels)
    for t in range(1,iterations+1):
        labels=[str((s,tuple(sorted(labels[j] for j in np.flatnonzero(adj[i]))))) for i,s in enumerate(labels)]
        wl.update(f'{t}:'+s for s in labels)
    dist=shortest_path(adj,directed=False,unweighted=True)
    sp=Counter(str((tuple(sorted((original[i],original[j]))),int(dist[i,j])))
               for i in range(len(labels)) for j in range(i,len(labels)) if np.isfinite(dist[i,j]))
    return dict(wl),dict(sp)


def kernel_blocks(x_train,y_train,x_eval,y_eval):
    """Fit count vocabularies on train only, normalise feature vectors."""
    train=[graph_histograms(a,b) for a,b in zip(x_train,y_train)]
    query=[graph_histograms(a,b) for a,b in zip(x_eval,y_eval)]
    from sklearn.preprocessing import normalize
    blocks=[rbf_kernel(x_eval,x_train,gamma=1/x_train.shape[1]),rbf_kernel(y_eval,y_train,gamma=1/y_train.shape[1])]
    for j in (0,1):
        vec=DictVectorizer(sparse=True).fit([g[j] for g in train])
        a=normalize(vec.transform([g[j] for g in train])); b=normalize(vec.transform([g[j] for g in query]))
        blocks.append((b@a.T).toarray())
    return np.stack(blocks)


def combine_kernels(blocks,weights):
    w=np.asarray(weights,float)
    if len(w)!=len(blocks) or (w<0).any() or not np.isclose(w.sum(),1):
        raise ValueError('Nonnegative simplex weights required.')
    return np.tensordot(w,blocks,axes=1)


def check_psd(k,tolerance=1e-7):
    if k.ndim!=2 or k.shape[0]!=k.shape[1] or not np.allclose(k,k.T,atol=tolerance):
        raise ValueError('Expected symmetric Gram matrix.')
    low=float(np.linalg.eigvalsh((k+k.T)/2).min())
    if low < -tolerance*max(1.,np.linalg.norm(k,2)):
        raise ValueError('Gram matrix is not PSD within numerical tolerance.')
    return low


def fit_mkl(x,y,target,train,val):
    """Finite simplex search on Validation, regularised kernel ridge logits.

    Binary targets mapped to +/-1; this is not a probabilistic SVM. A separate
    validation-fitted logistic mapping is applied by the evaluation module.
    """
    from sklearn.metrics import log_loss
    xt,yt=x[train],y[train]
    tr=kernel_blocks(xt,yt,xt,yt)
    va=kernel_blocks(xt,yt,x[val],y[val])
    eigen=[check_psd(k) for k in tr]
    candidates=[np.eye(4)[i] for i in range(4)]+[np.full(4,.25),np.array([.4,.4,.1,.1]),np.array([.1,.1,.4,.4])]
    fits=[]
    for w in candidates:
        gram=combine_kernels(tr,w)
        dual=np.linalg.solve(gram+.5*np.eye(len(xt)),2*target[train]-1)
        score=combine_kernels(va,w)@dual
        fits.append((log_loss(target[val],expit(score),labels=[0,1]),w,dual))
    best=min(fits,key=lambda t:t[0])
    return {'x_train':xt,'y_train':yt,'weights':best[1],'dual':best[2],'min_eigenvalues':eigen,
            'validation_candidates':[{'weights':w.tolist(),'log_loss':float(loss)} for loss,w,_ in fits]}


def mkl_logits(state,x,y):
    return combine_kernels(kernel_blocks(state['x_train'],state['y_train'],x,y),state['weights'])@state['dual']
