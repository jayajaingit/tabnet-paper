"""Permutation importance and manuscript figures 1-9.
Usage: python make_figures.py oasis_longitudinal.csv results_dir figures_dir
(run gnn_tabnet_oasis.py first; the figures read its output files)"""
import sys, os, numpy as np, pandas as pd, torch, networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_tabnet_oasis as G
torch.set_num_threads(1)
RES, O = sys.argv[2].rstrip("/") + "/", sys.argv[3].rstrip("/") + "/"; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
def set_frame(ax, style):
    for s in ax.spines.values(): s.set_visible(style == "boxed")
def panel_letter(ax, l, dx=-.18, dy=1.02): ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
d = G.load(sys.argv[1]); dd = d.dropna(subset=G.FEATURES).reset_index(drop=True)
y = dd.y.values; sj = pd.factorize(dd["Subject ID"])[0]; Rm = dd[G.FEATURES].astype(float).values
R = RES.rstrip("/")
rows=[];K={}
rng=np.random.default_rng(0)
for rep in range(5):
    for k,tr,va,te in G.splits(dd,'patient',rep):
        sc=G.StandardScaler().fit(Rm[tr]);it=np.zeros(len(dd),bool);it[tr]=True
        def pred(m,RR):
            Z=sc.transform(RR).astype(np.float32);P,_=G.build_adj(Z,sj,it,('tau',.8))
            with torch.no_grad(): return torch.sigmoid(m(torch.tensor(Z),P)[0]).numpy()[te]
        Z=sc.transform(Rm).astype(np.float32);X=torch.tensor(Z);P,_=G.build_adj(Z,sj,it,('tau',.8))
        m,p,be,_=G.fit_net('hybrid',X,y,P,tr,va,1000*rep+k)
        b=roc_auc_score(y[te],p[te]);r=dict(rep=rep,fold=k,base=b)
        for j,c in enumerate(G.FEATURES):
            dr=[]
            for _ in range(10):
                R2=Rm.copy();R2[te,j]=rng.permutation(R2[te,j]);dr.append(b-roc_auc_score(y[te],pred(m,R2)))
            r[c]=np.mean(dr)
        rows.append(r)
        if rep==0 and k==0:
            m,p,be,h=G.fit_net('hybrid',X,y,P,tr,va,0,trace=True)
            mg,_,_,_=G.fit_net('gcn',X,y,P,tr,va,0)
            with torch.no_grad(): E=mg.gcn(X,P).numpy()
            K=dict(Z=Z,tr=tr,va=va,te=te,h=h,be=be,E=E)
pm=pd.DataFrame(rows);pm.to_csv(R+'/permutation.csv',index=False)

yy=y
B,Rr='#2F6DA8','#C4502E'
FN=dict(Sex='Sex (male)',Age='Age',EDUC='Education',SES='SES',MMSE='MMSE',eTIV='eTIV',nWBV='nWBV',ASF='ASF')
def save(fig,n,w): fig.savefig(O+n);plt.close(fig)
# 1 correlation
c=dd[G.FEATURES+['CDR','y']].astype(float).corr();lab=[FN.get(i,i) for i in c];lab[-1]='Demented (label)'
fig,ax=plt.subplots(figsize=(5,4.3),layout='constrained');m=np.ma.masked_where(np.triu(np.ones(c.shape),1)>0,c.values)
im=ax.imshow(m,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(10),lab,rotation=45,ha='right');ax.set_yticks(range(10),lab)
for i in range(10):
    for j in range(i): ax.text(j,i,f'{c.values[i,j]:.2f}'.replace('-0.00','0.00').replace('-','−'),ha='center',va='center',fontsize=7.5,color='w' if abs(c.values[i,j])>.6 else 'k')
set_frame(ax,'none');fig.colorbar(im,ax=ax,label='Pearson correlation',shrink=.8);save(fig,'Fig1.png',5)
# 2 MMSE
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.6),layout='constrained',width_ratios=[2,1]);bins=np.arange(3.5,31.5,1)
a.hist([dd.MMSE[yy==0].astype(float),dd.MMSE[yy==1].astype(float)],bins=bins,color=[B,Rr],label=['Nondemented (190 visits)','Demented (127 visits)'],width=.42)
a.set_xlabel('MMSE score');a.set_ylabel('Visits');a.legend(loc='upper left')
bp=b.boxplot([dd.MMSE[yy==0].astype(float),dd.MMSE[yy==1].astype(float)],widths=.5,patch_artist=True,medianprops=dict(color='k',lw=1.5),flierprops=dict(ms=3))
for p_,cc in zip(bp['boxes'],(B,Rr)):p_.set_facecolor(cc);p_.set_alpha(.6)
b.set_xticks([1,2],['Nondemented','Demented']);b.set_ylabel('MMSE score');panel_letter(a,'a',dx=-.1);panel_letter(b,'b',dx=-.25);save(fig,'Fig2.png',6.2)
# 3 graph
tr=K['tr'];Z=K['Z'][tr];o=np.lexsort((dd['Age'].values[tr].astype(float),yy[tr]));S=G.cosine(Z,Z);n0=(yy[tr]==0).sum()
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,3.1),layout='constrained',width_ratios=[1.12,1])
im=a.imshow(S[np.ix_(o,o)],cmap='RdBu_r',vmin=-1,vmax=1);a.axhline(n0-.5,color='k',lw=.8);a.axvline(n0-.5,color='k',lw=.8)
a.set_xticks([n0/2,(n0+len(tr))/2],['Nondemented','Demented']);a.set_yticks([n0/2,(n0+len(tr))/2],['Nondemented','Demented'],rotation=90,va='center');a.tick_params(length=0)
set_frame(a,'boxed');fig.colorbar(im,ax=a,label='Cosine similarity',shrink=.75)
A=(S>.8)&(sj[tr][:,None]!=sj[tr][None]);g=nx.from_numpy_array(np.triu(A,1));pos=nx.spring_layout(g,k=.32,iterations=150,seed=3)
iso=[v for v in g if g.degree(v)==0]
nx.draw_networkx_edges(g,pos,ax=b,width=.3,edge_color='#999999',alpha=.6)
for v,cc,mk,l in((0,B,'o','Nondemented'),(1,Rr,'^','Demented')):
    i=np.where(yy[tr]==v)[0];b.scatter([pos[q][0] for q in i],[pos[q][1] for q in i],s=11,c=cc,marker=mk,lw=.3,edgecolors='w',label=l,zorder=3)
b.axis('off');b.legend(loc='upper center',bbox_to_anchor=(.5,0.02),ncols=2);panel_letter(a,'a',dx=-.12);panel_letter(b,'b',dx=-.02);save(fig,'Fig3.png',6.2)
print('graph fold0:',len(tr),'nodes',g.number_of_edges(),'edges',len(iso),'isolated','same-class edges',np.mean([yy[tr][u]==yy[tr][v] for u,v in g.edges]).round(3), 'expected', ((n0/len(tr))**2+(1-n0/len(tr))**2).round(3))
# 5 training curves
h=np.array(K['h']);fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.5),layout='constrained')
a.plot(h[:,0],h[:,1],color=B,label='Training');a.plot(h[:,0],h[:,2],color=Rr,ls='--',label='Validation');a.axvline(K['be'],color='#6B6B6B',lw=.8,ls=':',label=f"Retained epoch ({K['be']})")
a.set_xlabel('Epoch');a.set_ylabel('Binary cross-entropy');a.set_ylim(0);a.legend(loc='upper center',bbox_to_anchor=(.5,1.3),ncols=2)
b.plot(h[:,0],h[:,3]*100,color=Rr,ls='--');b.set_ylim(40,100);b.set_xlabel('Epoch');b.set_ylabel('Validation accuracy (%)');panel_letter(a,'a');panel_letter(b,'b');save(fig,'Fig5.png',6.2)
print(h[[0,1,9,49,99,299]].round(3))


# 4 architecture
fig,ax=plt.subplots(figsize=(6.2,2.75));ax.set_xlim(-.6,100.6);ax.set_ylim(0,44);ax.axis('off')
def box(x,y0,w,hh,t,fc):
    ax.add_patch(FancyBboxPatch((x,y0),w,hh,boxstyle='round,pad=0,rounding_size=1.2',fc=fc,ec='#444444',lw=.8));ax.text(x+w/2,y0+hh/2,t,ha='center',va='center',fontsize=7.5,linespacing=1.25)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.9,color='#444444',shrinkA=0,shrinkB=0))
box(0,14,15,16,'Clinical table\n8 features\n(z-scored on\ntraining visits)','#EEEEEE')
box(21,28,18,14,'Similarity graph\ncosine > τ = 0.8\nedges from\ntraining visits only','#D6E4F2')
box(45,28,20,14,'GCN encoder\n8 → 32 (ReLU) → 16','#D6E4F2')
box(21,2,18,14,'Batch\nnormalization','#F6DDD2')
box(45,2,20,14,'TabNet encoder\n2 decision steps\nsparsemax masks','#F6DDD2')
box(71,14,11,16,'Concatenate\n16 + 8 = 24','#E8E3F1');box(87,14,13,16,'Linear layer\n+ sigmoid:\nP(demented)','#EEEEEE')
arr(15,25,21,33);arr(15,19,21,11);arr(39,35,45,35);arr(39,9,45,9);arr(65,35,71,26);arr(65,9,71,18);arr(82,22,87,22)
ax.text(68.5,34,'16-d',fontsize=7.5);ax.text(68.5,8.3,'8-d',fontsize=7.5)
fig.subplots_adjust(0,0,1,1);save(fig,'Fig4.png',6.2)
P=pd.read_csv(RES+'main_preds.csv')
# 6 confusion
h=P[(P.model=='hybrid')&(P.rep==0)];C=np.array([[((h.y==i)&((h.p>.5)==j)).sum() for j in(0,1)] for i in(0,1)])
fig,ax=plt.subplots(figsize=(3.3,2.7),layout='constrained');Q=C/C.sum(1,keepdims=True);im=ax.imshow(Q,cmap='Blues',vmin=0,vmax=1)
for i in(0,1):
    for j in(0,1): ax.text(j,i,f'{C[i,j]}\n({Q[i,j]*100:.1f}%)',ha='center',va='center',fontsize=9,color='w' if Q[i,j]>.55 else 'k')
ax.set_xticks([0,1],['Nondemented','Demented']);ax.set_yticks([0,1],['Nondemented','Demented'],rotation=90,va='center');ax.set_xlabel('Predicted label');ax.set_ylabel('True label');ax.tick_params(length=0);set_frame(ax,'none')
fig.colorbar(im,ax=ax,label='Share of true class',shrink=.85);save(fig,'Fig6.png',3.3);print(C)
# 7 ROC
fig,ax=plt.subplots(figsize=(3.6,3.3),layout='constrained');gx=np.linspace(0,1,101)
for n,l,cc,ls,lw in(('LR','Logistic regression','#333333','--',1.4),('hybrid','Hybrid GCN–TabNet',Rr,'-',2),('gcn','GCN only',B,'-.',1.3),('tabnet','TabNet only','#8A6FB0',':',1.7)):
    T=[];U=[]
    for _,gg in P[P.model==n].groupby(['rep','fold']):
        a_,b_,_=roc_curve(gg.y,gg.p);t_=np.interp(gx,a_,b_);t_[0]=0;T.append(t_);U.append(roc_auc_score(gg.y,gg.p))
    T=np.array(T)
    if n=='hybrid': ax.fill_between(gx,np.clip(T.mean(0)-T.std(0,ddof=1),0,1),np.clip(T.mean(0)+T.std(0,ddof=1),0,1),color=Rr,alpha=.15,lw=0,label='Hybrid ± 1 SD')
    ax.plot(gx,T.mean(0),color=cc,ls=ls,lw=lw,label=f'{l} (AUC {np.mean(U):.2f})');print(n,np.mean(U))
ax.plot([0,1],[0,1],color='#AAAAAA',lw=.8);ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate');ax.set_xlim(-.01,1.01);ax.set_ylim(-.01,1.02)
hd,lb=ax.get_legend_handles_labels();fig.legend(hd,lb,loc='outside lower center',ncols=1);save(fig,'Fig7.png',3.6)
# 8 importance
I=pd.read_csv(RES+'main_importance.csv')[G.FEATURES]*100;PM=pd.read_csv(RES+'permutation.csv')[G.FEATURES]*100;od=PM.mean().sort_values().index
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.8),layout='constrained',sharey=True)
r_=np.random.default_rng(1)
for ax,D_,xl,cc in((a,I,'TabNet attention share (%)',Rr),(b,PM,'Fall in AUC when permuted (points)',B)):
    for i,f_ in enumerate(od):
        ax.scatter(D_[f_],i+np.linspace(-.25,.25,25)[r_.permutation(25)],s=6,color=cc,alpha=.35,lw=0);ax.plot([D_[f_].mean()]*2,[i-.34,i+.34],color='k',lw=2)
    ax.set_xlabel(xl);ax.set_yticks(range(8),[FN[q] for q in od]);ax.grid(axis='x',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
a.axvline(12.5,color='#6B6B6B',ls='--',lw=.9);b.axvline(0,color='#6B6B6B',lw=.9);panel_letter(a,'a',dx=-.12);panel_letter(b,'b',dx=-.04);save(fig,'Fig8.png',6.2)
# 9 PCA
E=K['E'];pc=PCA(2).fit(E[K['tr']]);V=pc.transform(E);print(pc.explained_variance_ratio_)
fig,ax=plt.subplots(figsize=(4.4,3.3),layout='constrained')
for ix,fcv,al,s_,w in((K['tr'],0,.45,14,'training'),(K['te'],1,1,20,'test')):
    for v,cc,mk,l in((0,B,'o','Nondemented'),(1,Rr,'^','Demented')):
        q=ix[yy[ix]==v];ax.scatter(V[q,0],V[q,1],s=s_,marker=mk,facecolors=cc if fcv else 'none',edgecolors=cc if not fcv else 'k',lw=.6 if fcv else .7,alpha=al,label=f'{l}, {w} (n = {len(q)})',zorder=2+fcv)
ax.set_xlabel(f'PC1 ({pc.explained_variance_ratio_[0]*100:.1f}% of variance)');ax.set_ylabel(f'PC2 ({pc.explained_variance_ratio_[1]*100:.1f}% of variance)');ax.margins(.05)
fig.legend(loc='outside lower center',ncols=2);save(fig,'Fig9.png',4.4)
