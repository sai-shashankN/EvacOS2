import sys,time,json
sys.path.insert(0,__file__.rsplit('/evacsim/',1)[0])
import numpy as np
from multiprocessing import Pool
from evacsim import hazards as H, generator as G, policies as P
from evacsim.world import Simulator
BASE=(H.FIRE_SPREAD,H.FIRE_UP_SPREAD,H.FLOOD_START,H.FLOOD_GAP,dict(H.BLOCK_PROBABILITY),dict(G.TIERS))
POL=('none','relay','static_split','greedy','fair','clairvoyant')
def setup(sp,bl,cr):
    H.FIRE_SPREAD=min(.9,BASE[0]*sp);H.FIRE_UP_SPREAD=min(.9,BASE[1]*sp)
    H.FLOOD_START=tuple(max(3,round(x/sp)) for x in BASE[2]);H.FLOOD_GAP=tuple(max(2,round(x/sp)) for x in BASE[3])
    H.BLOCK_PROBABILITY.update({k:v*bl for k,v in BASE[4].items()})
    G.TIERS.update({k:v[:3]+((int(v[3][0]*cr),int(v[3][1]*cr)),)+v[4:] for k,v in BASE[5].items()}); H._flood_counts.cache_clear()
def job(a):
    h,sp,bl,cr,s=a; setup(sp,bl,cr); g=G.generate(s,h,'hard',skip_ceiling_filter=True); n=len(g.building.people); o=[100*g.ceiling_saved/n]
    B=P.SearchBudget(16,4,60)
    for p in POL: o.append(100*P.rollout(Simulator(g.building,g.timeline),p,np.random.default_rng([s,7]),B)['saved']/n)
    return a[:4],o
if __name__=='__main__':
    N=int(sys.argv[1]); t=time.time()
    C=[(h,sp,bl,cr) for h in('fire','flood') for sp in((1,2,4) if h=='fire' else (1,1.5,2)) for bl in(1,5,15) for cr in(1,2)]
    with Pool(12) as p: R=p.map(job,[c+(105000+i,) for c in C for i in range(N)],chunksize=2)
    print('hazard speed block crowd | n ceil>=70 | ceiling '+' '.join(POL))
    for c in C:
        X=np.array([o for k,o in R if k==c]); X=X[X[:,0]>=70]
        if len(X): print(*c,'|',len(X),'|',' '.join(f'{v:5.1f}' for v in X.mean(0)))
        else: print(*c,'| 0')
    print(round(time.time()-t),'s')
