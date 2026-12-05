# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent reference populations and held-out trajectory phenotyping."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


# ========================== 01. Normative Reference ==========================
def normative_reference(n=180,seed=56):
    rng=np.random.default_rng(seed); age=rng.uniform(40,75,n); group=rng.integers(0,3,n)
    group[:n//2]=0  # explicitly reference-eligible first half, not selected by measured outcome
    site=rng.integers(0,2,n); time=np.arange(5,dtype=float); x=age[:,None]+time
    mu=.03*(x-55)+.002*(x-55)**2+.25*site[:,None]
    drift=np.where(group==1,.22,np.where(group==2,-.22,0))[:,None]*time
    y=mu+drift+rng.normal(0,.25,(n,1))+rng.normal(0,.15,(n,5))
    return x,site,y,group


# ============================== 02. Trajectoryae =============================
class TrajectoryAE(nn.Module):
    def __init__(self,variational=False):
        super().__init__(); self.variational=variational
        self.enc=nn.Sequential(nn.Linear(5,16),nn.ReLU(),nn.Linear(16,4 if variational else 2)); self.dec=nn.Sequential(nn.Linear(2,16),nn.ReLU(),nn.Linear(16,5))
    def forward(self,x):
        z=self.enc(x)
        if not self.variational: return self.dec(z),z,z.new_tensor(0.)
        mu,lv=z.chunk(2,1); lv=lv.clamp(-6,4); zz=mu+torch.randn_like(mu)*torch.exp(lv/2)
        return self.dec(zz),mu,.5*(mu.square()+lv.exp()-lv-1).sum(1).mean()


# ============================ 03. Norm Experiment ============================
def norm_experiment(n=180,epochs=40,seed=56):
    import statsmodels.api as sm
    x,site,y,group=normative_reference(n,seed); rng=np.random.default_rng(seed)
    ref=rng.permutation(np.arange(n//2)); fit,cal,ref_test=np.split(ref,[int(len(ref)*.6),int(len(ref)*.8)])
    target=rng.permutation(np.arange(n//2,n)); tr,te=np.split(target,[int(len(target)*.65)])
    design=np.column_stack([x.ravel(),np.repeat(site,5)]); flat=y.ravel(); idx=lambda ids:(ids[:,None]*5+np.arange(5)).ravel()
    models={'linear':Ridge(1.),'spline_gam':make_pipeline(ColumnTransformer([('age_spline',SplineTransformer(n_knots=5,degree=3),[0]),('site','passthrough',[1])]),Ridge(.1)),
            'gp':GaussianProcessRegressor(kernel=RBF([10.,1.])+WhiteKernel(.1),normalize_y=True,optimizer=None)}
    rows=[]; metrics=[]; residuals={}
    support=(x>=x[fit].min())&(x<=x[fit].max())&np.isin(site[:,None],np.unique(site[fit]))
    def record(name,mean,scale=None):
        res=y-mean; residuals[name]=res
        if scale is None: scale=np.ones_like(y)
        scale=np.maximum(scale,1e-6)
        factor=max(float(np.sqrt(np.mean((res[cal]/scale[cal])**2))),1e-6)
        sigma=scale*factor
        for p in range(n):
            role=('reference_train' if p in fit else 'reference_calibration' if p in cal else 'reference_test' if p in ref_test else 'phenotype_train' if p in tr else 'phenotype_test')
            for j in range(5): rows.append((p,j,x[p,j],site[p],role,name,y[p,j],mean[p,j],sigma[p,j],res[p,j]/sigma[p,j],bool(support[p,j])))
        for role,ids in [('reference_calibration',cal),('reference_test',ref_test),('phenotype_test',te)]:
            metrics.append(dict(task='normative',model=name,split=role,patients=len(ids),mae=float(abs(res[ids]).mean()),coverage=float((abs(res[ids])<=1.96*sigma[ids]).mean()),width=float((3.92*sigma[ids]).mean()),out_of_support=int((~support[ids]).sum())))
    for name,model in models.items():
        model.fit(design[idx(fit)],flat[idx(fit)])
        if name=='gp':
            mu,std=model.predict(design,return_std=True);record(name,mu.reshape(n,5),std.reshape(n,5))
        else: record(name,model.predict(design).reshape(n,5))
    # Population prediction from mixed-effects norm; no held-out random effect fitting.
    d=np.column_stack([np.ones(len(design)),design[:,0]-55,(design[:,0]-55)**2,design[:,1]])
    mixed=sm.MixedLM(flat[idx(fit)],d[idx(fit)],groups=np.repeat(fit,5)).fit(reml=True,method='powell',disp=False)
    record('hierarchical_mixed', (d@np.asarray(mixed.fe_params)).reshape(n,5))
    for record_row in metrics:
        if record_row['model']=='hierarchical_mixed':record_row['converged']=bool(mixed.converged)
    r=residuals['spline_gam']; scaler=StandardScaler().fit(r[tr]); z=scaler.transform(r); assignments=[]
    for kind in ('classical','ae','vae'):
        embeddings=[]
        for s in (seed,seed+1):
            if kind=='classical': e=z
            else:
                torch.manual_seed(s); net=TrajectoryAE(kind=='vae'); opt=torch.optim.AdamW(net.parameters(),lr=.01); t=torch.tensor(z,dtype=torch.float32)
                for _ in range(epochs):
                    rec,_,kl=net(t[tr]); loss=(rec-t[tr]).square().mean()+.05*kl;opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad(): _,latent,_=net(t); e=latent.numpy()
            cluster=KMeans(3,n_init=10,random_state=s).fit(e[tr]); pred=cluster.predict(e[te]); embeddings.append(pred)
            for p,k in zip(te,pred): assignments.append((p,kind,s,k,int(group[p]),'phenotype_test'))
        metrics.append(dict(task='phenotype',model=kind,split='phenotype_test',patients=len(te),ari_reference=adjusted_rand_score(group[te],embeddings[0]),ari_stability=adjusted_rand_score(*embeddings)))
    return pd.DataFrame(rows,columns=['patient_id','visit','age','site','split','model','simulated_value','norm','residual_scale','deviation','in_reference_support']),pd.DataFrame(assignments,columns=['patient_id','model','seed','cluster','simulated_group','split']),pd.DataFrame(metrics)
