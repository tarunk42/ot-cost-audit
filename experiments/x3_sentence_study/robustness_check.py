import json,glob,difflib,numpy as np
from collections import defaultdict
rng=np.random.default_rng(20261214)
def cl(rows,fn):
    g=defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s=np.array([sum(v) for v in g.values()]);n=np.array([len(v) for v in g.values()])
    b=[]
    for _ in range(2000):
        i=rng.integers(0,len(s),len(s)); b.append(s[i].sum()/n[i].sum())
    return len(g),round(s.sum()/n.sum(),3),np.percentile(b,[2.5,97.5]).round(3)
m1=lambda r: float(r["cost_flip"]<=r["cost_para"]); marg=lambda r:m1(r)-float(r["cost_rand"]<=r["cost_para"])
for f in sorted(glob.glob("x3_sentence_study/outputs/*_rows.json")):
    d=json.load(open(f)); rows=d["rows"]
    ns=[r for r in rows if difflib.SequenceMatcher(None,r["anchor"],r["best_synonym"]).ratio()<.8]
    print(d["model"],"n",len(rows),"by-anchor M1",cl(rows,m1),"margin",cl(rows,marg),"| no-spelling n",len(ns),cl(ns,m1))
    for r in rows:
        if r["sentence"]=="the correct answer": print("   EX correct: flip",round(r["cost_flip"],2),"para",round(r["cost_para"],2),"rand",r["random_word"],round(r["cost_rand"],2))
g=defaultdict(list);gp=defaultdict(list)
for f in glob.glob("x4_leash_comparison/outputs/*_rows.json"):
    for r in json.load(open(f))["rows"]:
        g[r["anchor"]].append(float(r["ot"][0]>min(r["ot"][1:]))-float(r["kl"][0]>min(r["kl"][1:])))
s=np.array([sum(v) for v in g.values()]);n=np.array([len(v) for v in g.values()])
b=[(lambda i:s[i].sum()/n[i].sum())(rng.integers(0,len(s),len(s))) for _ in range(5000)]
print("X4 pooled by anchor",len(g),round(s.sum()/n.sum(),3),np.percentile(b,[2.5,97.5]).round(3))
