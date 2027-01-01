"""Dev seeds only. A: does a 10x bigger search help? B: where do crews become scarce?"""
import sys,time
sys.path.insert(0,__file__.rsplit('/evacsim/',1)[0])
import numpy as np
from multiprocessing import Pool
from evacsim import generator as G,policies as P
from evacsim.world import Simulator
B0=dict(G.TIERS);POL=('no_crews','local','broadcast','rule_nearest','rule_clear','rule_value')
def job(a):
    tag,tier,share,crews,s,cand,fut=a
    r=B0[tier];G.TIERS[tier]=r[:4]+((share,share+5) if share else r[4],crews or r[5])
    g=G.generate(s,'fire',tier);n=len(g.building.people);o=[100*g.ceiling_saved/n]
    for p in POL+(('fair',) if fut else ())+('clairvoyant',):
        o.append(100*P.rollout(Simulator(g.building,g.timeline),p,np.random.default_rng([s,5]),P.SearchBudget(cand,fut or 1),continuation='rule_value')['saved']/n)
    if not fut:o.insert(-1,np.nan)
    return a[:4]+(cand,),o
if __name__=='__main__':
    t=time.time();part=sys.argv[1];n=int(sys.argv[2])
    if part=='A':C=[('big',t2,0,0,c,0) for t2 in('medium','hard') for c in(24,240)]
    else:C=[('share','hard',sh,cr,24,4) for sh in(0,20,40) for cr in(3,6)]+[('share','medium',sh,2,24,4) for sh in(20,40)]
    J=[c[:4]+(108000+i,)+c[4:] for c in C for i in range(n)]
    with Pool(7) as p:R=p.map(job,J[::-1],chunksize=1)
    print('setting (tier,share%,crews,candidates) | ceiling',*POL,'fair clairvoyant | fair-best simple | clair-best simple')
    for c in C:
        X=np.array([o for k,o in R if k==c[:4]+(c[4],)]);m=X.mean(0);b=2+int(np.argmax(m[2:7]));q=lambda d:f'{d.mean():+.1f}±{1.96*d.std(ddof=1)/len(d)**.5:.1f}'
        print(*c[1:5],'|',' '.join(f'{v:.1f}' for v in m),'|',q(X[:,7]-X[:,b]),'|',q(X[:,8]-X[:,b]))
    print(part,round(time.time()-t),'s')
