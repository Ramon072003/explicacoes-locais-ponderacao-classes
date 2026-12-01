import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

SEEDS=[100,101,102]; ALPHAS=[0.,.5,1.]; NCLI=50; NREF=32; NPATH=512; NREP=2

def sig(z): return 1/(1+np.exp(-np.clip(z,-700,700)))
def logits(Z,p):
    H=np.maximum(Z@p[0]+p[1],0);H=np.maximum(H@p[2]+p[3],0);return (H@p[4]+p[5]).ravel()

def run(base,dest,k):
    o=Path(dest);o.mkdir(parents=True,exist_ok=True)
    df=pd.read_excel(base,header=1);X=df.drop(columns=['ID',df.columns[-1]]);y=df.iloc[:,-1].to_numpy(dtype=int)
    groups=df.groupby(list(X.columns),sort=False,dropna=False).ngroup().to_numpy()
    dev,hold=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,groups))
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=43).split(X.iloc[dev],y[dev],groups[dev]))
    a,b=folds[k];tr,va=dev[a],dev[b]
    assert not (set(groups[tr])&set(groups[va]) or set(groups[dev])&set(groups[hold]))
    cats=['SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'];nums=[c for c in X if c not in cats]
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    pre=ColumnTransformer([('cat',enc,cats),('num',StandardScaler(),nums)])
    A=pre.fit_transform(X.iloc[tr]);V=pre.transform(X.iloc[va])
    gf=[];pos=0
    for name,levels in zip(cats,pre.named_transformers_['cat'].categories_):
        gf.append((name,np.arange(pos,pos+len(levels))));pos+=len(levels)
    for name in nums: gf.append((name,np.array([pos])));pos+=1
    assert pos==A.shape[1] and len(gf)==23
    rng=np.random.default_rng(700+k)
    selected=np.r_[rng.choice(np.where(y[va]==0)[0],NCLI,replace=False),rng.choice(np.where(y[va]==1)[0],NCLI,replace=False)]
    ex=va[selected];reference=tr[np.random.default_rng(701+k).permutation(len(tr))[:NREF]];B=pre.transform(X.iloc[reference])
    ratio=float((y[tr]==0).sum()/(y[tr]==1).sum())
    def train(alpha,seed):
        rng=np.random.default_rng(seed);p=[]
        for ni,no in zip([A.shape[1],32,16],[32,16,1]):p.extend([rng.normal(size=(ni,no))*np.sqrt(2/ni),np.zeros((1,no))])
        m=[np.zeros_like(t) for t in p];v=[np.zeros_like(t) for t in p];yy=y[tr,None]
        weights=np.where(yy==1,ratio**alpha,1.);weights/=weights.mean();order_rng=np.random.default_rng(seed+10000);step=0
        for epoch in range(30):
            order=order_rng.permutation(len(A))
            for start in range(0,len(A),256):
                ix=order[start:start+256];xx=A[ix];z1=xx@p[0]+p[1];h1=np.maximum(z1,0);z2=h1@p[2]+p[3];h2=np.maximum(z2,0)
                dz=(sig(h2@p[4]+p[5])-yy[ix])*weights[ix]/len(ix)
                dw3=h2.T@dz;db3=dz.sum(0,keepdims=True);e2=(dz@p[4].T)*(z2>0);e1=(e2@p[2].T)*(z1>0)
                gr=[xx.T@e1,e1.sum(0,keepdims=True),h1.T@e2,e2.sum(0,keepdims=True),dw3,db3];step+=1
                for j in range(6):
                    m[j]=.9*m[j]+.1*gr[j];v[j]=.999*v[j]+.001*gr[j]**2
                    p[j]-=.001*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        return p
    out={};perf=[];maxres=0.
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for alpha in ALPHAS:
                p=train(alpha,seed);prob=sig(logits(V,p))
                perf.append(dict(dobra=k,semente=seed,alpha=alpha,roc_auc=roc_auc_score(y[va],prob),average_precision=average_precision_score(y[va],prob),brier=brier_score_loss(y[va],prob)))
                shifts=[0.]+([np.log(ratio**.5),np.log(ratio)] if alpha==0 else [])
                def heads(Z):
                    z=logits(Z,p)
                    return np.column_stack([sig(z+c) for c in shifts]+[z])
                base_values=heads(B).mean(axis=0);K=len(shifts)+1
                phis=np.zeros((len(ex),NREP,23,K))
                for i,x in enumerate(V[selected]):
                    target=heads(x[None,:])[0]
                    for rep in range(NREP):
                        r=np.random.default_rng(900+rep+1000*i);alloc=np.tile(np.arange(NREF),NPATH//NREF);r.shuffle(alloc);phi=np.zeros((23,K))
                        for start in range(0,NPATH,64):
                            hybrid=[];orders=[]
                            for ref in alloc[start:start+64]:
                                z=B[ref].copy();order=r.permutation(23);hybrid.append(z.copy());orders.append(order)
                                for j in order:
                                    z[gf[j][1]]=x[gf[j][1]];hybrid.append(z.copy())
                            vals=heads(np.asarray(hybrid)).reshape(64,24,K);delta=np.diff(vals,axis=1)
                            for q,order in enumerate(orders):phi[order]+=delta[q]/NPATH
                        res=np.max(abs(phi.sum(axis=0)+base_values-target));maxres=max(maxres,res);assert res<1e-10
                        phis[i,rep]=phi
                out[f'phi_s{seed}_a{alpha}']=phis
            print('dobra',k+1,'semente',seed,'ok',flush=True)
    np.savez_compressed(o/f'dobra{k}.npz',ratio=ratio,maxres=maxres,ntr=len(tr),nva=len(va),**out)
    pd.DataFrame(perf).to_csv(o/f'desempenho_dobra{k}.csv',index=False)
    pd.DataFrame({'ID':df.iloc[ex].ID.to_numpy(),'alvo':y[ex]}).to_csv(o/f'clientes_dobra{k}.csv',index=False)
    pd.DataFrame({'ID':df.iloc[reference].ID.to_numpy()}).to_csv(o/f'referencia_dobra{k}.csv',index=False)
    print('dobra',k+1,'concluida; razao',ratio,'residuo max',maxres,flush=True)

if __name__=='__main__':
    # uso: python reproduzir_cinco_dobras.py <dobra 0..4> [planilha] [pasta_saida]
    k=int(sys.argv[1]);base=sys.argv[2] if len(sys.argv)>2 else 'default-of-credit-card-clients.xls'
    dest=sys.argv[3] if len(sys.argv)>3 else 'resultados_cinco_dobras'
    run(base,dest,k)
