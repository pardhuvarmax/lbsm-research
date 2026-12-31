"""Diagonal vs full covariance at K=4 with the same 10 starts each.
Usage (from repo root): python nb07_diag_k4_restarts.py OUT.csv N:T:seed ..."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from nb07_multirestart_bic import job
import csv
out=sys.argv[1]
with open(out,"w",newline="") as f:
    w=csv.writer(f); w.writerow("N T seed cov K restart total_ll bic accuracy_k4 seconds".split())
    for s in sys.argv[2:]:
        c=tuple(map(int,s.split(":")))
        for cov in ("diag","full"):
            for r in range(10): w.writerow(job((*c,4,r,cov))); f.flush()
