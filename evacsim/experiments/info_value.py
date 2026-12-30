# CPU only, dev seeds 108000+. What is knowing the building's true state worth to the floors, before any language model?
import sys; sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from math import inf
import numpy as np
import evacsim.hazards as hz
from evacsim.generator import generate
from evacsim.policies import _balance,_dispatch,_stair_options,DEFAULT_DIRECTIVE,LETHAL
from evacsim.world import Simulator,cached_crew_distances,cached_floor_routes,HOLD
E0=frozenset()
from collections import deque,Counter
def dist_one_way(L,sinks,closed,blocked,h):
    """Real distance to safety, never going back up in a fire or down in a flood."""
    D={n:0 for n in sinks if n not in closed}; q=deque(D)
    while q:
        n=q.popleft()
        for o,_,e in L.passages[n]:
            back=L.floors[o]<L.floors[n] if h=='fire' else L.floors[o]>L.floors[n]
            if e in blocked or o in D or back: continue
            D[o]=D[n]+1
            if o not in closed: q.append(o)
    return D
def informed(sim,floor,people,closed,blocked):
    """balance, but with the true remaining distance to safety through the whole building."""
    L=sim.layout; h=sim.timeline.hazard; sinks=dict(L.sinks(h)); direction='down' if h=='fire' else 'up'
    D=dist_one_way(L,sinks,closed,blocked,h)
    local=closed&L.floor_geometry[floor][0]; opts=[]
    for t,cap,edge in _stair_options(L,h,floor):
        if edge in blocked: continue
        if edge==-1: rest=0
        else:
            nxt=next(o for o,_,e in L.passages[t] if e==edge); rest=1+D.get(nxt,inf)
        if rest<inf: opts.append((t,cap,cached_floor_routes(L,t,local,blocked,sim._routes_cache),rest))
    if not opts: return None
    loads={t:0 for t,*_ in opts}; out={}
    cnt={n:sum(not p.casualty for p in q) for n,q in people.items()}; cnt={n:c for n,c in cnt.items() if c}
    for n in sorted(cnt,key=lambda n:(min(d.get(n,inf) for _,_,d,_ in opts),n)):
        if n in sinks:
            out[n]=n; loads[n]=loads.get(n,0)+cnt[n]; continue
        c,t=min(((d[n]+(loads[t]+cnt[n])/cap+rest,t) for t,cap,d,rest in opts if n in d),default=(inf,None))
        if t is None: out[n]=HOLD
        else: loads[t]+=cnt[n]; out[n]=direction if t==n else t
    return out
def play(c,arm):
    K=Counter(); sim=Simulator(c.building,c.timeline); L=sim.layout; look=5 if arm=='early' else 0
    while not sim.done:
        _dispatch(sim,'local'); closed,blocked=sim.round_conditions(); acts={}
        if look:
            r=sim.round+look
            fb=blocked|{e for e in range(len(sim._block_rounds)) if sim._block_rounds[e]<=r and e not in sim.reopened}
            fc=closed|{n for n,d in enumerate(sim.timeline.deadlines) if d<=r}
        for f,nodes in enumerate(L.floor_nodes):
            people={n:sim.queues[n] for n in nodes if sim.queues[n]}
            if not people: continue
            a=None
            if arm=='early': a=informed(sim,f,people,frozenset(fc),frozenset(fb))
            if arm in('early','true') and a is None: a=informed(sim,f,people,closed,blocked)
            if a is None:
                cl,bl=(E0,E0) if arm=='blind' else (closed&L.floor_geometry[f][0],blocked)
                a=_balance(f,sim.round,sim.timeline.hazard,L,people,cl,bl,DEFAULT_DIRECTIVE,sim._routes_cache)
            if arm=='true':
                b=_balance(f,sim.round,sim.timeline.hazard,L,people,closed&L.floor_geometry[f][0],blocked,DEFAULT_DIRECTIVE,sim._routes_cache)
                K['orders']+=len(b); K['changed']+=sum(a.get(n)!=v for n,v in b.items())
                D=dist_one_way(L,dict(L.sinks(sim.timeline.hazard)),closed,blocked,sim.timeline.hazard); op=[]
                for tt,cap,e in _stair_options(L,sim.timeline.hazard,f):
                    if e==-1 or e in blocked: continue
                    op.append(D.get(next(o for o,_,x in L.passages[tt] if x==e),inf)<inf)
                K['floors']+=1; K['hidden_dead_end']+= (not all(op)) and any(op)
            acts[f]=a
        sim.step(acts,conditions=(closed,blocked))
    r=sim.result(); assert r['saved']<=c.ceiling_saved; return (100*r['saved']/r['total'],K) if arm=='true' else 100*r['saved']/r['total']
ARMS=('blind','local','true')
def run(t):
    s,h,tier,mult=t; hz.STAIR_BLOCK_PROBABILITY=.01*mult; hz.HALLWAY_BLOCK_PROBABILITY=.005*mult
    c=generate(s,h,tier); v=[play(c,a) for a in ARMS]; k=v[2][1]; v[2]=v[2][0]; return (h,tier,mult),v+[100*c.ceiling_saved/len(c.building.people),k['orders'],k['changed'],k['floors'],k['hidden_dead_end']]
if __name__=='__main__':
    n=int(sys.argv[1]); T=[(s,h,t,m) for h,m in(('fire',1),('fire',3),('flood',1)) for t in('medium','hard') for s in range(108000,108000+n)]
    with ProcessPoolExecutor(5) as e: R=list(e.map(run,T,chunksize=4))
    g=np.random.default_rng(3); print('hazard tier block-rate |',*ARMS,'ceiling | gain over local')
    for k in dict.fromkeys(a for a,_ in R):
        x=np.array([v for a,v in R if a==k]); z=x[:,-4:].sum(0); w=x[:,-1]>0; y=x[:,:-4]; m=y.mean(0).round(1); i=g.integers(len(x),size=(5000,len(x))); o=[]
        for name,j in(('own-floor facts vs none',(1,0)),('true facts',(2,1))):
            v=x[:,j[0]]-x[:,j[1]]; q=np.quantile(v[i].mean(1),[.025,.975]); o.append(f'{name} {v.mean():+.2f} [{q[0]:+.2f},{q[1]:+.2f}]')
        print(*k,len(x),'|',*m,'|','; '.join(o),f'| orders changed {z[1]/z[0]:.1%}, floor-rounds with a hidden dead end and another way out {z[3]/z[2]:.1%}; gain in the {w.sum()} buildings that had one {(x[w,2]-x[w,1]).mean() if w.any() else 0:+.2f}')
