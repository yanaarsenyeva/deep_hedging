"""Empirical SPY call hedging. Run python run.py in this folder."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit
import matplotlib.pyplot as plt
O=Path('output')
O.mkdir(exist_ok=True)
H=10
def save(df,name):
    df.to_csv(O/(name+'.csv'),index=False)
def read(z,name):
    return pd.read_csv(z.open(name+'.csv'),parse_dates=['date','expiration'] if name!='underlying' else ['date'])
with ZipFile('real_sample.zip') as z:
    e,q,s=[read(z,k) for k in ['entries','quotes','underlying']]
    print(pd.read_csv(z.open('audit.csv')).sum())
s=s.set_index('date').sort_index()
assert s.index.is_unique and (s.split_coefficient==1).all() and s.close.gt(0).all()
assert e.date.is_unique and (e.date<e.expiration).all()
assert not q.duplicated(['contract_id','date']).any()
assert np.allclose(s.close.reindex(q.date),q.spot)
print(len(e),e.contract_id.nunique(),len(q))
save(e.assign(year=e.date.dt.year,floorIV=e.implied_volatility.eq(.01488)).groupby('year').agg(entries=('date','size'),floorIV=('floorIV','sum'),medianIV=('implied_volatility','median')).reset_index(),'quality')
# Signal at t, execution at t+1, close at t+11. No use of future quotes for ranking.
i=s.index.get_indexer(e.date)
assert (i>=0).all()
idx=np.minimum(i[:,None]+np.arange(H+2),len(s)-1)
dates=s.index.values[idx]
mi=pd.MultiIndex.from_arrays([np.repeat(e.contract_id.values,H+2),dates.ravel()],names=['contract_id','date'])
panel=q.set_index(['contract_id','date']).reindex(mi)
def field(name): return panel[name].values.reshape(idx.shape)
S=s.close.values[idx]
div=s.dividend_amount.values[idx]
ask,bid,delta,iv,gamma=map(field,['ask','bid','delta','implied_volatility','gamma'])
D=(e.expiration.values[:,None]-dates)/np.timedelta64(1,'D')
assert np.allclose(bid[:,0],e.bid) and np.allclose(ask[:,0],e.ask)
y=e.date.dt.year.values
split=np.where(y<2019,'train',np.where(y==2019,'validation','test'))
endyear=pd.DatetimeIndex(dates[:,-1]).year.values
reason=np.select([y<2011,i+H+1>=len(s),np.where(y<2019,endyear>2018,(y==2019)&(endyear>2019)),
 D[:,-1]<=0,~((ask[:,[1,-1]]>=bid[:,[1,-1]])&(bid[:,[1,-1]]>0)).all(1),
 ~((delta[:,:H]>=0)&(delta[:,:H]<=1)&(iv[:,:H]>0)&(gamma[:,:H]>=0)).all(1)],
 ['early_IV','right_edge','boundary','expired','bad_trade_quotes','missing_or_invalid_signal'],default='used')
audit=e[['date','contract_id','expiration','strike']].assign(split=split,reason=reason)
save(audit,'audit')
print(pd.crosstab(split,reason).to_string())
use=reason=='used'
meta=audit.loc[use].copy().reset_index(drop=True)
meta['start']=dates[use,1]
meta['exit']=dates[use,-1]
tr,va,te=[np.where(meta.split==k)[0] for k in ['train','validation','test']]
assert meta.exit.iloc[tr].max()<meta.date.iloc[va].min() and meta.exit.iloc[va].max()<meta.date.iloc[te].min()
print('split',len(tr),len(va),len(te))
# Dollar P&L per $100 starting spot. Dividends accrue to yesterday's inventory.
scale=100/S[use,1:2]
px=S[use,1:]*scale
moves=np.diff(px)+div[use,2:]*scale
base=(bid[use,1]-ask[use,-1])*scale[:,0]
mid=((bid[use,1]+ask[use,1])-(ask[use,-1]+bid[use,-1]))*scale[:,0]/2
target=delta[use,:H]
rv=np.log(s.close).diff().rolling(21).std().values[idx[:,:H]]*np.sqrt(252)
raw=np.stack([np.log(S[:,:H]/e.strike.values[:,None]),D[:,:H],rv,iv[:,:H],gamma[:,:H]*S[:,:H]],axis=-1)[use]
assert np.isfinite(raw).all() and np.isfinite(base).all()
mu=raw[tr].mean((0,1))
sd=raw[tr].std((0,1))
X=np.clip((raw-mu)/sd,-6,6)
def tail(loss,a):
    # Fractional weight at quantile if n*(1-alpha) is not integral.
    m=round(len(loss)*(1-a),10)
    j=int(np.ceil(m))
    ix=np.argsort(-loss)[:j]
    g=np.zeros(len(loss))
    g[ix]=1/m
    g[ix[-1]]=(m-j+1)/m
    return loss@g,g
def pnl(q,bp=0):
    turn=(abs(np.diff(q,axis=1,prepend=0.,append=0.))*px).sum(1)
    return base+(q*moves).sum(1)-bp*1e-4*turn,turn
def fixed(w):
    a=np.zeros_like(target)
    prev=0
    for t,col in enumerate(target.T):
        prev=a[:,t]=np.clip(prev,col-w,col+w)
    return a
assert np.allclose(fixed(0),target)
assert np.allclose(pnl(fixed(0))[0],base+(target*moves).sum(1))
assert np.allclose(pnl(np.ones_like(target))[0],base+px[:,-1]-px[:,0]+(div[use,2:]*scale).sum(1))
def net(x,p):
    A,b,B,c,C,d=p
    h=np.tanh(x@A+b)
    z=np.tanh(h@B+c)
    return expit(z@C+d),h,z
def objective(p,x):
    q,h,z=net(x,p)
    risk,g=tail(-base[tr]-(q*moves[tr]).sum(1),alpha)
    a=-g[:,None]*moves[tr]*q*(1-q)
    dz=a[:,:,None]*p[4]*(1-z*z)
    dh=dz@p[2].T*(1-h*h)
    def flat(v): return v.reshape(-1,v.shape[-1])
    return risk,[flat(x).T@flat(dh),dh.sum((0,1)),flat(h).T@flat(dz),dz.sum((0,1)),flat(z).T@a.ravel(),np.array([a.sum()])]
history=[]
def train(k,seed):
    r=np.random.default_rng(seed)
    p=[r.normal(0,.35,(k,8)),np.zeros(8),r.normal(0,.35,(8,8)),np.zeros(8),r.normal(0,.2,8),np.zeros(1)]
    m=[np.zeros_like(u) for u in p]
    v=[u.copy() for u in m]
    x=X[tr,:,:k].copy()
    best=np.inf
    for step in range(1,301):
        risk,gr=objective(p,x)
        if step==1:
            for a,g in zip(p,gr):
                j=np.unravel_index(abs(g).argmax(),g.shape)
                old=a[j]
                a[j]=old+1e-7
                up=objective(p,x)[0]
                a[j]=old-1e-7
                dn=objective(p,x)[0]
                a[j]=old
                assert abs((up-dn)/2e-7-g[j])<1e-5
        for j,g in enumerate(gr):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.012*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if step%10==0:
            pos=net(X[va,:,:k],p)[0]
            val=tail(-base[va]-(pos*moves[va]).sum(1),alpha)[0]
            history.append([alpha,k,seed,step,val])
            if val<best: best,weights=val,[a.copy() for a in p]
    return best,weights
positions={'Unhedged':np.zeros_like(target),'Delta':target}
for alpha in [.50,.99]:
    for k in (3,5):
        val,p=min([train(k,j) for j in (7,21)],key=lambda pair:pair[0])
        key=('Basic' if k==3 else 'Full')+str(int(alpha*100))
        positions[key]=net(X[:,:,:k],p)[0]
        np.savez(O/(key+'.npz'),*p,mu=mu,sd=sd)
        print(key,val,flush=True)
save(pd.DataFrame(history,columns=['alpha','features','seed','epoch','validation_CVaR']),'training')
def metrics(l):
    return [-l.mean(),l.std(),np.abs(l).mean(),tail(l,.5)[0],tail(l,.99)[0]]
def hac(l1,l2,lag):
    # Paired influence function for ES50. Bartlett weights account for overlap.
    v=lambda l:2*np.maximum(l-np.median(l),0)
    u=v(l1)-v(l2)
    u-=u.mean()
    lr=u@u+2*sum((1-j/(lag+1))*(u[j:]@u[:-j]) for j in range(1,lag+1))
    se=np.sqrt(max(0,lr))/len(u)
    gap=tail(l1,.5)[0]-tail(l2,.5)[0]
    return [gap,gap-1.96*se,gap+1.96*se]
def nonoverlap():
    last=pd.Timestamp.min
    for j in te:
        if meta.date[j]>last:
            yield j
            last=meta.exit[j]
sub=np.array(list(nonoverlap()))
rows=[]; regimes=[]; intervals=[]; robustness=[]
out=meta.iloc[te].copy()
out['premium_bid']=bid[use,1][te]
out['exit_ask']=ask[use,-1][te]
out['spot_entry']=S[use,1][te]
out['delta_signal']=target[te,0]
out['nn_signal']=positions['Full50'][te,0]
out['IV']=raw[te,0,3]
out['rv']=raw[te,0,2]
for bp in [0,1,5,10]:
    w=min(np.arange(0,.201,.01),key=lambda a:tail(-pnl(fixed(a),bp)[0][va],.5)[0])
    positions['Fixed']=fixed(w)
    losses={}
    for k,qpos in positions.items():
        p,t=pnl(qpos,bp)
        l=-p[te]
        losses[k]=l
        rows.append([bp,k,w if k=='Fixed' else np.nan,*metrics(l),t[te].mean(),t[te].mean()*bp/10000])
        if bp==0:
            out[k]=p[te]
            for yr,a in out.groupby(out.date.dt.year):
                regimes.append([yr,k,len(a),*metrics(-p[a.index])])
            for group,j in [('nonoverlap',sub),('post2020',te[out.date.dt.year>2020]),('all',te)]:
                robustness.append([group,k,len(j),*metrics(-p[j])])
    for lag in (10,21,42):
        for k in ('Delta','Fixed','Basic50'):
            intervals.append([bp,k,lag,*hac(losses[k],losses['Full50'],lag)])
cols=['mean','sd','MAE','ES50','ES99']
table=pd.DataFrame(rows,columns=['bp','strategy','width',*cols,'turnover','cost'])
save(table,'scores')
print(table[table.bp.isin([0,10])].round(4).to_string(index=False))
ci=pd.DataFrame(intervals,columns=['bp','baseline','lag','gap','low','high'])
save(ci,'intervals')
print(ci[ci.lag==21].round(4))
save(out,'test')
annual=pd.DataFrame(regimes,columns=['year','strategy','n',*cols])
save(annual,'annual')
rob=pd.DataFrame(robustness,columns=['group','strategy','n',*cols])
save(rob,'robustness')
print(rob[rob.strategy.isin(['Delta','Fixed','Full50'])].round(4))
print(out[['date','exit']].agg(['min','max']),out.contract_id.nunique())
print('spread drag',np.mean(mid[te]-base[te]))
print(out.groupby(pd.qcut(out.IV,4,duplicates='drop'),observed=True)[['delta_signal','nn_signal']].mean())
