"""Equal-restart BIC sweep for NB07: every K gets the same number of EM starts.
Usage (from repo root): python nb07_multirestart_bic.py OUT.csv COV RESTARTS N:T:seed [N:T:seed ...]"""
import os,sys,time,csv,warnings,logging
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path.insert(0,os.getcwd()); warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def job(a):
    N,T,seed,K,rs,cov=a
    from hmmlearn.hmm import GaussianHMM
    from src.simulation import TelemetryGenerator
    from src.hmm import align_and_score
    g=TelemetryGenerator(n_agents=N,n_timesteps=T,seed=seed,verbose=False); g.run()
    X=g.feature_matrix(z_scored=True); L=[T]*N; d=X.shape[1]; n=len(X); t=time.time()
    try:
        m=GaussianHMM(n_components=K,covariance_type=cov,n_iter=300,tol=1e-4,min_covar=1e-3,random_state=seed+rs).fit(X,L)
        ll=float(m.score(X,L)); p=K*K+K*d+K*d*(d+1)//2-1 if cov=="full" else K*K+2*K*d-1
        acc=float(align_and_score(m,X,L,g.labels())["accuracy"]) if K==4 else ""
        return [N,T,seed,cov,K,rs,ll,-2*ll+p*np.log(n),acc,round(time.time()-t,2)]
    except Exception as e: return [N,T,seed,cov,K,rs,"","", "",repr(e)[:60]]
if __name__=="__main__":
    out,cov,R=sys.argv[1],sys.argv[2],int(sys.argv[3]); cf=[tuple(map(int,s.split(":"))) for s in sys.argv[4:]]
    J=[(*c,K,r,cov) for c in cf for K in range(3,9) for r in range(R)]
    new=not os.path.exists(out)
    with open(out,"a",newline="") as f, ProcessPoolExecutor(os.cpu_count()) as ex:
        w=csv.writer(f)
        if new: w.writerow("N T seed cov K restart total_ll bic accuracy_k4 seconds".split())
        for r in ex.map(job,J): w.writerow(r); f.flush()
