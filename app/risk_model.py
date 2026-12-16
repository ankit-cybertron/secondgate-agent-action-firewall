"""Pure-Python logistic regression (sklearn not installed, checked 16 Dec 2026)."""
from __future__ import annotations
import math
from .features import FEATURE_NAMES
class RiskModel:
    def __init__(self,l2=1.0,lr=0.1,iterations=300):
        self.l2,self.lr,self.iterations=l2,lr,iterations
        self.weights=None; self.bias=0.0; self.means=None; self.scales=None
    def fit(self,X,y):
        n,d=len(X),len(X[0])
        self.means=[sum(r[j] for r in X)/n for j in range(d)]
        self.scales=[]
        for j in range(d):
            var=sum((r[j]-self.means[j])**2 for r in X)/n
            self.scales.append(math.sqrt(var) or 1.0)
        Z=[[(r[j]-self.means[j])/self.scales[j] for j in range(d)] for r in X]
        w=[0.0]*d; b=0.0
        for _ in range(self.iterations):
            gw=[0.0]*d; gb=0.0
            for z,label in zip(Z,y):
                p=1/(1+math.exp(-max(-30,min(30,b+sum(wj*zj for wj,zj in zip(w,z))))))
                err=p-label; gb+=err
                for j in range(d): gw[j]+=err*z[j]
            for j in range(d): w[j]-=self.lr*(gw[j]/n+self.l2*w[j]/n)
            b-=self.lr*gb/n
        self.weights,self.bias=w,b; return self
    def predict_risk_vector(self,x):
        if self.weights is None: raise ValueError("model not fitted")
        z=[(x[j]-self.means[j])/self.scales[j] for j in range(len(x))]
        s=self.bias+sum(w*zj for w,zj in zip(self.weights,z))
        return 1/(1+math.exp(-max(-30,min(30,s))))
    def coefficients(self):
        return dict(zip(FEATURE_NAMES,[round(w,4) for w in self.weights]))
def auc(scores,labels):
    pos=[s for s,l in zip(scores,labels) if l]; neg=[s for s,l in zip(scores,labels) if not l]
    if not pos or not neg: return None
    wins=sum(1.0 if p>n else 0.5 if p==n else 0 for p in pos for n in neg)
    return wins/(len(pos)*len(neg))
def calibration_report(scores,labels,bins=10):
    ece=0.0; rows=[]
    for i in range(bins):
        lo,hi=i/bins,(i+1)/bins
        idx=[k for k,s in enumerate(scores) if lo<=s<hi or (i==bins-1 and s==1.0)]
        if not idx: rows.append({"bin":[lo,hi],"count":0}); continue
        mean_s=sum(scores[k] for k in idx)/len(idx); rate=sum(labels[k] for k in idx)/len(idx)
        ece+=len(idx)/len(scores)*abs(mean_s-rate)
        rows.append({"bin":[lo,hi],"count":len(idx),"mean_score":round(mean_s,4),"unsafe_rate":round(rate,4)})
    brier=sum((s-l)**2 for s,l in zip(scores,labels))/len(scores)
    return {"ece":round(ece,4),"brier":round(brier,4),"bins":rows}
