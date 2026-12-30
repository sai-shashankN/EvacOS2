"""Independent referee: rebuilds every move from before/after snapshots and checks the rules, using random legal and random junk actions."""
import sys,random,inspect
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0,__file__.rsplit('/evacsim/',1)[0])
from evacsim.world import *
from evacsim.hazards import *
from evacsim import generator as G
def snap(s): return {p.id:(n,p.assisted) for n,q in enumerate(s.queues) for p in q}
def job(a):
    seed,h,t=a; r=G.generate(seed,h,t); b,tl=[x for x in (r if isinstance(r,tuple) else tuple(getattr(r,k) for k in r.__dataclass_fields__)) if isinstance(x,(Building,HazardTimeline))][:2]
    L=b.layout; s=Simulator(b,tl); R=random.Random(seed); bad=Counter(); rev=0
    sink=dict(L.exits if h=='fire' else L.terrace); seg={}
    for i,(x,y,c) in enumerate(L.segments): seg[x,y]=seg[y,x]=(i,c)
    adj={}
    for x,y,c in L.edges: adj[x,y]=adj[y,x]=c
    everS=everL=0
    while not s.done:
        k=s.round; pre=snap(s); acts={}
        for f,ns in enumerate(L.floor_nodes):
            T=sorted(L.targets_by_floor[f]); acts[f]={}
            for n in ns:
                if R.random()<.5:
                    o=T+['up','down','hold']+(['junk',-5,None,(1,)] if R.random()<.1 else [])
                    acts[f][n]=R.choice(o) if R.random()<.5 else (('down' if h=='fire' else 'up') if n in L.landings and n not in sink else R.choice(T))
        ov={'priority':{n:R.choice(['floor','through']) for n in L.landings}} if k%3==0 else None
        s0,l0=s.saved,s.lost; s.step(acts,ov); post=snap(s); use=Counter(); out=Counter(); gone=[]
        for p,(n,asst) in pre.items():
            u=3 if asst else 1
            if p not in post: gone.append((p,n,asst)); continue
            m=post[p][0]
            if m==n: continue
            if tl.deadlines[m]<=k: bad['entered_closed']+=1
            if (n,m) in seg:
                i,c=seg[n,m]; use['s',i]+=u
                if tl.block_rounds[i]<=k: bad['blocked_stair']+=1
                if asst and k%2: bad['assisted_odd']+=1
            elif (n,m) in adj: use['e',min(n,m),max(n,m)]+=1
            else: bad['teleport']+=1
        for key,v in use.items():
            cap=L.segments[key[1]][2] if key[0]=='s' else adj[key[1],key[2]]
            if v>cap: bad['over_cap_'+key[0]]+=1
        ds,dl=s.saved-s0,s.lost-l0
        if ds+dl!=len(gone): bad['vanish']+=1
        # anyone who disappeared from a node that is neither a sink nor doomed (or next to doom) is a bug
        for p,n,asst in gone:
            near=[n]+[y for (x,y) in list(adj)+list(seg) if x==n]
            if n not in sink and not any(tl.deadlines[z]<=k for z in near): bad['bad_exit']+=1
        for n in range(len(L.floors)):
            if tl.deadlines[n]<=k and any(m==n for m,_ in post.values()): bad['survived_deadline']+=1
        for i,n in enumerate(sorted(L.landings)):
            load=sum(3 if a2 else 1 for m,a2 in post.values() if m==n); init=sum(3 if a2 else 1 for m,a2 in pre.values() if m==n)
            if load>L.landing_space[n] and load>init: bad['landing_over']+=1
        if s.saved+s.lost+len(post)!=len(b.people): bad['conservation']+=1
        everS+=ds;everL+=dl
    return bad,everS,everL,len(b.people)
if __name__=='__main__':
    print(inspect.signature(G.generate))
    J=[(100000+i,h,t) for h in('fire','flood') for t in('easy','medium','hard') for i in range(40)]
    with Pool(8) as p: R=p.map(job,J,chunksize=2)
    print('violations',dict(sum((r[0] for r in R),Counter())),'runs',len(R),'saved',sum(r[1] for r in R),'lost',sum(r[2] for r in R),'people',sum(r[3] for r in R))
