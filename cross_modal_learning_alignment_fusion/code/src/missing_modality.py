# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Controlled missingness, training dropout and resource scenarios."""
import numpy as np
from scipy.special import expit


# ========================= 01. Availability Interventions ======================
def simulate_missingness(x,y,base,mechanism,seed=42,rate=.3):
    """MCAR independent; MAR depends on observed X; MNAR on hidden Y reference.

    These are explicit simulations, not estimates of natural medical missingness.
    MAR retains X for the mechanism; MNAR requires a synthetic reference Y.
    """
    if not 0<=rate<=1: raise ValueError('rate outside [0,1].')
    rng=np.random.default_rng(seed); base=np.asarray(base,bool)
    if mechanism=='mcar':
        return base & (rng.random(base.shape)>=rate)
    if mechanism=='mar':
        probability=np.where(base[:,0],np.clip(rate*(.5+expit(x[:,0])),0,1),rate)
    elif mechanism=='mnar':
        probability=np.clip(rate*(.5+expit(y[:,0])),0,1)
    else: raise ValueError('Unknown missingness mechanism.')
    out=base.copy(); out[:,1]&=rng.random(len(base))>=probability
    return out


def modality_dropout(mask,probability,rng):
    if not 0<=probability<=1: raise ValueError('Invalid dropout probability.')
    mask=np.asarray(mask,bool)
    if not mask.any(1).all(): raise ValueError('Exclude empty inputs before fit.')
    out=mask & (rng.random(mask.shape)>=probability)
    for i in np.flatnonzero(~out.any(1)):
        out[i,rng.choice(np.flatnonzero(mask[i]))]=True
    return out


def budget_mask(mask,budget,cost=(1.,2.)):
    """Predefined acquisition order X then Y; illustrative cost units only."""
    if budget<0 or any(c<=0 for c in cost): raise ValueError('Invalid cost scenario.')
    mask=np.asarray(mask,bool); out=np.zeros_like(mask)
    remaining=np.full(len(mask),float(budget))
    for j,c in enumerate(cost):
        take=mask[:,j] & (remaining>=c)
        out[take,j]=True; remaining[take]-=c
    return out
