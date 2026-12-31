"""Which generator features make BIC prefer K>4? Factorial ablation of within-regime
autocorrelation (rho) and clipping at physical bounds.
mode 'ref'  : EM started from label-informed solutions (diagnostic, NOT unsupervised):
              K4 = true regimes; K5s = `stable` split into first-step-after-entry / later steps;
              K5f = extra state on rows with error_rate == 0; K6 = both.
mode 'sweep': unsupervised, 10 starts for every K=3..8, full covariance.
Usage (from repo root): python nb07_generator_ablation.py {ref|sweep} OUT.csv N:T:seed ..."""
import sys,os; os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); sys.path.insert(0,os.getcwd())
import warnings,logging,dataclasses; warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
import src.simulation.behavior_profiles as bp
from src.simulation import TelemetryGenerator
from src.hmm import align_and_score
from hmmlearn.hmm import GaussianHMM
LO,HI,PR=bp._FEATURE_LOWER_BOUNDS.copy(),bp._FEATURE_UPPER_BOUNDS.copy(),dict(bp.BEHAVIOR_PROFILES)
def data(N,T,s,ar,clip):
    bp._FEATURE_LOWER_BOUNDS=LO if clip else np.full_like(LO,-np.inf); bp._FEATURE_UPPER_BOUNDS=HI if clip else np.full_like(HI,np.inf)
    for k,v in PR.items(): bp.BEHAVIOR_PROFILES[k]=v if ar else dataclasses.replace(v,autocorr=0.0)
    g=TelemetryGenerator(n_agents=N,n_timesteps=T,seed=s,verbose=False); g.run()
    return g.feature_matrix(z_scored=False),g.feature_matrix(z_scored=True),np.asarray(g.labels())
def bic(m,X,L,cov):
    K,d=int(m.n_components),X.shape[1]; p=K*K+K*d+K*d*(d+1)//2-1 if cov=="full" else K*K+2*K*d-1
    return -2*m.score(X,L)+p*np.log(len(X))
def ref(a):
    N,T,s,ar,clip=a; R,X,y=data(N,T,s,ar,clip); L=[T]*N; d=X.shape[1]; Y=y.reshape(N,T)
    first=np.ones_like(Y,bool); first[:,1:]=Y[:,1:]!=Y[:,:-1]; first=first.ravel()&(y==0); fl=R[:,4]<=1e-12
    o=dict(N=N,T=T,seed=s,ar1=ar,clip=clip)
    for cov in("diag","full"):
        for name in("K4","K5s","K5f","K6"):
            if name in("K5f","K6") and fl.sum()<20: o[cov+"_"+name]=np.nan; continue
            lab=y.astype(int)
            if name in("K5s","K6"): lab[first]=4
            if name in("K5f","K6"): lab[fl]=lab.max()+1
            K=int(lab.max())+1
            m=GaussianHMM(n_components=K,covariance_type=cov,n_iter=300,tol=1e-4,min_covar=1e-3,init_params="",random_state=0)
            Z=lab.reshape(N,T); A=np.ones((K,K)); np.add.at(A,(Z[:,:-1].ravel(),Z[:,1:].ravel()),1); m.transmat_=A/A.sum(1,keepdims=True)
            pi=1+np.bincount(Z[:,0],minlength=K); m.startprob_=pi/pi.sum()
            m.means_=np.array([X[lab==k].mean(0) for k in range(K)])
            m.covars_=np.array([X[lab==k].var(0)+1e-3 if cov=="diag" else np.cov(X[lab==k].T)+1e-3*np.eye(d) for k in range(K)])
            m.fit(X,L); o[cov+"_"+name]=bic(m,X,L,cov)
    return o
def sweep(a):
    N,T,s,ar,clip,K,rs=a; _,X,y=data(N,T,s,ar,clip); L=[T]*N
    m=GaussianHMM(n_components=K,covariance_type="full",n_iter=300,tol=1e-4,min_covar=1e-3,random_state=s+rs).fit(X,L)
    return dict(N=N,T=T,seed=s,ar1=ar,clip=clip,K=K,restart=rs,bic=bic(m,X,L,"full"),accuracy_k4=align_and_score(m,X,L,y)["accuracy"] if K==4 else np.nan)
if __name__=="__main__":
    c=[tuple(map(int,s.split(":"))) for s in sys.argv[3:]]; F=[(True,True),(True,False),(False,True),(False,False)]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        if sys.argv[1]=="ref": r=list(ex.map(ref,[(*k,*f) for k in c for f in F]))
        else: r=list(ex.map(sweep,[(*k,*f,K,q) for k in c for f in F[2:3] for K in range(3,9) for q in range(10)]))
    pd.DataFrame(r).to_csv(sys.argv[2],index=False)
