"""Does a well-separated K=4 optimum exist? EM is started from the ground-truth
regime means/covariances (diagnostic only: this uses labels, so it is NOT an
unsupervised result) and run to convergence at K=4.
Usage (from repo root): python nb07_reference_solution.py OUT.csv N:T:seed ..."""
import sys,os,csv,warnings,logging
sys.path.insert(0,os.getcwd()); warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np
from hmmlearn.hmm import GaussianHMM
from src.simulation import TelemetryGenerator
from src.hmm import align_and_score
with open(sys.argv[1],"w",newline="") as f:
    w=csv.writer(f); w.writerow("N T seed cov K total_ll bic accuracy adaptive_recall".split())
    for s in sys.argv[2:]:
        N,T,seed=map(int,s.split(":")); g=TelemetryGenerator(n_agents=N,n_timesteps=T,seed=seed,verbose=False); g.run()
        X=g.feature_matrix(z_scored=True); y=np.asarray(g.labels()); L=[T]*N; d=X.shape[1]; n=len(X); K=4
        for cov in ("diag","full"):
            m=GaussianHMM(n_components=4,covariance_type=cov,n_iter=300,tol=1e-4,min_covar=1e-3,init_params="st",random_state=0)
            m.means_=np.array([X[y==k].mean(0) for k in range(4)])
            m.covars_=np.array([X[y==k].var(0)+1e-3 if cov=="diag" else np.cov(X[y==k].T)+1e-3*np.eye(d) for k in range(4)])
            m.fit(X,L); ll=float(m.score(X,L)); p=K*K+K*d+K*d*(d+1)//2-1 if cov=="full" else K*K+2*K*d-1
            r=align_and_score(m,X,L,y); c=r["confusion"]
            w.writerow([N,T,seed,cov,K,ll,-2*ll+p*np.log(n),r["accuracy"],c[2,2]/c[2].sum()]); f.flush()
