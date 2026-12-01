import json, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

S=[100,101,102]; AL=[0.,.5,1.]
DIR=Path('resultados_cinco_dobras')
BASE=sys.argv[1] if len(sys.argv)>1 else 'default-of-credit-card-clients.xls'
VARS=['SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']

perf=pd.concat([pd.read_csv(DIR/f'desempenho_dobra{k}.csv') for k in range(5)])
D={k:np.load(DIR/f'dobra{k}.npz') for k in range(5)}
out=DIR/'tabelas';out.mkdir(exist_ok=True)

perf.groupby('alpha')[['roc_auc','average_precision','brier']].mean().round(4).to_csv(out/'tabela1_desempenho.csv')
rows=[];fs=[];cli=[];pay=[]
for k in range(5):
    P={(s,a):D[k][f'phi_s{s}_a{a}'] for s in S for a in AL}
    for a,sh in [(.5,1),(1.,2)]:
        for sc,wi,bi,ci in [('probabilidade',0,0,sh),('logit',1,3,3)]:
            Db=np.stack([np.abs(P[(s,a)][...,wi]-P[(s,0.)][...,bi]) for s in S]);Dc=np.stack([np.abs(P[(s,a)][...,wi]-P[(s,0.)][...,ci]) for s in S])
            fb=Db.mean(axis=(0,1,2));fc=Dc.mean(axis=(0,1,2))
            rows.append(dict(dobra=k+1,alpha=a,escala=sc,bruto=fb.mean(),controle=fc.mean(),Rg=1-fc.mean()/fb.mean(),Rbar=np.mean(1-fc/fb)))
            if sc=='probabilidade':
                for j in range(3,9):pay.append(dict(dobra=k+1,alpha=a,variavel=VARS[j],bruto=fb[j],controle=fc[j]))
                for si,s in enumerate(S):fs.append(dict(dobra=k+1,alpha=a,semente=s,Rg=1-Dc[si].mean()/Db[si].mean()))
                cli.append(dict(dobra=k+1,alpha=a,menor=int((Dc.mean(axis=(0,2,3))<Db.mean(axis=(0,2,3))).sum()),n=int(Db.shape[1])))
R=pd.DataFrame(rows);F=pd.DataFrame(fs);C=pd.DataFrame(cli)
g=R.groupby(['alpha','escala'])
t2=g[['bruto','controle','Rg','Rbar']].mean();t2['Rg_min']=g.Rg.min();t2['Rg_max']=g.Rg.max();t2.to_csv(out/'tabela2_contraste.csv')
R[R.escala=='probabilidade'].pivot(index='alpha',columns='dobra',values='Rg').to_csv(out/'tabela3_por_dobra.csv')
V=[]
for k in range(5):
    P={(s,a):D[k][f'phi_s{s}_a{a}'] for s in S for a in AL}
    for a in AL:
        for sc,ix in [('probabilidade',0),('logit',3 if a==0 else 1)]:
            ph=np.stack([P[(s,a)][...,ix] for s in S]);m=ph.mean(axis=2)
            V.append(dict(escala=sc,alpha=a,entre_repeticoes=np.abs(ph[:,:,0]-ph[:,:,1]).mean(),entre_sementes=np.mean([np.abs(m[i]-m[j]).mean() for i,j in [(0,1),(0,2),(1,2)]])))
pd.DataFrame(V).groupby(['escala','alpha']).mean().to_csv(out/'tabela4_variabilidade.csv')
pd.DataFrame(pay).groupby(['alpha','variavel'])[['bruto','controle']].mean().to_csv(out/'figura1_PAY.csv')
resumo=dict(
    razoes_classes=[float(D[k]['ratio']) for k in range(5)],
    treinamento=[int(D[k]['ntr']) for k in range(5)],validacao=[int(D[k]['nva']) for k in range(5)],
    max_residuo_aditividade=max(float(D[k]['maxres']) for k in range(5)),
    reducao_dobra_semente_min_max={str(a):[float(F[F.alpha==a].Rg.min()),float(F[F.alpha==a].Rg.max())] for a in [.5,1.]},
    fracao_clientes_controle_menor={str(a):float(C[C.alpha==a].menor.sum()/C[C.alpha==a].n.sum()) for a in [.5,1.]},
    roc_auc_min_max_dobra_ponderacao=[float(perf.groupby(['dobra','alpha']).roc_auc.mean().min()),float(perf.groupby(['dobra','alpha']).roc_auc.mean().max())],
    sha256_base=hashlib.sha256(Path(BASE).read_bytes()).hexdigest())
(DIR/'resumo.json').write_text(json.dumps(resumo,indent=2,ensure_ascii=False))
print(json.dumps(resumo,indent=2))
