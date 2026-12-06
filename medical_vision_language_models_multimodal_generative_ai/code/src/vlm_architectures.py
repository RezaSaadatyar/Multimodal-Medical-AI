# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small image-conditioned causal decoders, not pretrained medical VLMs."""
import torch
from torch import nn
from torch.nn import functional as F
from vision_language_tokens import patchify

PAD,BOS,EOS,LEFT,RIGHT,YES,NO,REPORT,LP,LA,RP,RA = range(12)


# ====================== 01. Connectors and Causal Loss ========================
def causal_mask(n,device):
    return torch.ones(n,n,dtype=torch.bool,device=device).triu(1)


def shifted_loss(logits, labels):
    """Targets use -100 outside assistant response. Shift once."""
    if logits.shape[:2] != labels.shape or not labels[:,1:].ne(-100).any():
        raise ValueError('No valid shifted targets or shape mismatch')
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                           labels[:,1:].reshape(-1),ignore_index=-100)


class TinyVLM(nn.Module):
    """Linear/MLP visual prefix or cross-attention with shared causal decoder."""
    def __init__(self, mode='prefix', dim=32, p=8, size=32, freeze_visual=False):
        super().__init__()
        if mode not in {'prefix','cross'}:
            raise ValueError('Unknown connector mode')
        self.mode,self.p,self.n=mode,p,(size//p)**2
        self.encoder=nn.Linear(p*p,dim)
        self.connector=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,dim))
        self.vpos=nn.Parameter(torch.randn(self.n,dim)*.02)
        self.tok=nn.Embedding(12,dim,padding_idx=PAD)
        self.tpos=nn.Parameter(torch.randn(32,dim)*.02)
        self.cross=nn.MultiheadAttention(dim,4,batch_first=True)
        layer=nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0,batch_first=True)
        self.decoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Linear(dim,12)
        if freeze_visual:
            self.encoder.requires_grad_(False)

    def forward(self,x,ids,visual_valid=None):
        if ids.shape[1]>len(self.tpos) or (ids[:,0]==PAD).any():
            raise ValueError('Text budget or initial token invalid')
        v=self.connector(self.encoder(patchify(x,self.p)))+self.vpos
        mask=torch.ones(v.shape[:2],dtype=torch.bool,device=v.device) if visual_valid is None else visual_valid.bool()
        if mask.shape!=v.shape[:2]:
            raise ValueError('Invalid visual mask')
        t=self.tok(ids)+self.tpos[:ids.shape[1]]
        if self.mode=='prefix':
            # A null visual token is not evidence; it avoids fully masked queries.
            v=v.masked_fill(~mask[...,None],0)
            valid=mask.clone(); valid[:,0]|=~mask.any(1)
            z=torch.cat([v,t],1)
            pad=torch.cat([~valid,ids.eq(PAD)],1)
            z=self.decoder(z,mask=causal_mask(z.shape[1],z.device),src_key_padding_mask=pad)
            return self.head(z[:,self.n:])
        safe=mask.clone(); safe[:,0]|=~mask.any(1)
        v=v.masked_fill(~mask[...,None],0)
        c,_=self.cross(t,v,v,key_padding_mask=~safe,need_weights=False)
        t=t+c*mask.any(1)[:,None,None]
        return self.head(self.decoder(t,mask=causal_mask(t.shape[1],t.device),src_key_padding_mask=ids.eq(PAD)))


def qa_batch(frame):
    """Two questions per image, with explicit independent answer fields."""
    import pandas as pd
    rows=[]
    for i,r in frame.reset_index(drop=True).iterrows():
        for field,q in [('left',LEFT),('right',RIGHT)]:
            rows.append(dict(image_index=i,image_id=r.image_id,group_id=r.group_id,
                             split=r.split,question=field,question_token=q,
                             answer=int(r[field]),case_id=f'{r.image_id}:{field}'))
    return pd.DataFrame(rows)


def qa_tensors(rows,images,device):
    x=torch.as_tensor(images[rows.image_index.to_numpy()],device=device,dtype=torch.float32)
    q=torch.tensor(rows.question_token.to_numpy(),device=device)
    a=torch.where(torch.tensor(rows.answer.to_numpy(),device=device).bool(),YES,NO)
    ids=torch.stack([torch.full_like(q,BOS),q,a,torch.full_like(q,EOS)],1)
    labels=ids.clone();labels[:,:2]=-100
    return x,ids,labels


def predict_qa(model,x,q,condition='matched'):
    """Only BOS/question supplied at inference; restricted binary answer probabilities."""
    ids=torch.stack([torch.full_like(q,BOS),q],1)
    visual=None
    if condition in {'text_only','missing_image'}:
        x=torch.zeros_like(x)
        if condition=='missing_image':
            visual=torch.zeros((len(x),model.n),dtype=torch.bool,device=x.device)
    if condition=='image_only':
        ids[:,1]=BOS
    logits=model(x,ids,visual)[:,-1,[NO,YES]]
    return logits.softmax(-1)


def greedy(model,x,prefix,max_new=6):
    """Autoregressive generation; stop per row on EOS, no reference input."""
    ids=prefix.clone();finished=torch.zeros(len(x),dtype=torch.bool,device=x.device)
    for _ in range(max_new):
        nxt=model(x,ids)[:,-1].argmax(-1)
        nxt=torch.where(finished,torch.full_like(nxt,EOS),nxt)
        ids=torch.cat([ids,nxt[:,None]],1);finished|=nxt.eq(EOS)
        if finished.all():break
    return ids[:,prefix.shape[1]:]
