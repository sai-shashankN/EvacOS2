"""Clairvoyant hill-climb with room-level control: how much of the gap to the ceiling is reachable by legal floor orders?"""
import sys,time,random
from sweep import *
import networkx as nx
from evacsim.world import HOLD
def tight(b,tl):
    """ceiling + landing space limits (still a relaxation: assisted count as 1 unit)"""
    L=b.layout;T=L.horizon;D=tl.deadlines;g=nx.DiGraph();c0={}
    for n,_ in b.people:c0[n]=c0.get(n,0)+1
    I=lambda t,n:('i',t,n);O=lambda t,n:('o',t,n)
    for n,c in c0.items(): g.add_edge('S',I(0,n),capacity=c)
    for t in range(T):
        for n in range(len(D)):
            g.add_edge(I(t,n),O(t,n),capacity=L.landing_space[n] if n in L.landings else 9999)
            if t<D[n]: g.add_edge(O(t,n),I(t+1,n),capacity=9999)
        E=[(a,x,c) for a,x,c in L.edges]+[(a,x,c) for i,(a,x,c) in enumerate(L.segments) if t<tl.block_rounds[i]]
        for a,x,c in E:
            for p,q in((a,x),(x,a)):
                if t<=D[p] and t<D[q]: g.add_edge(O(t,p),I(t+1,q),capacity=c)
        for n,c in L.sinks(tl.hazard):
            if t<=D[n]: g.add_edge(O(t,n),'K',capacity=c)
    return nx.maximum_flow_value(g,'S','K')
def run(g,x):
    sim=Simulator(g.building,g.timeline);L=sim.layout;h=g.timeline.hazard;d='down' if h=='fire' else 'up';sk=dict(L.sinks(h))
    while not sim.done:
        act={}
        for f,nodes in enumerate(L.floor_nodes):
            if not any(sim.queues[n] for n in nodes): continue
            ob=sim.floor_observation(f);a=P.nearest(ob)
            for n in a:
                if n in x:
                    t,delay=x[n]
                    if sim.round<delay: a[n]=HOLD
                    elif t is not None and t!=n and n not in sk:
                        mv=L.stair_moves.get((t,d))
                        if t in sk or (mv and ob.stair_open.get(mv[1])): a[n]=t
            act[f]=a
        sim.step(act)
    dist=L.safety_distances[h];return sim.saved,-sum(len(q)*dist[n] for n,q in enumerate(sim.queues) if q)
def job2(a):
    h,sp,bl,cr,s,lim=a;setup(sp,bl,cr);g=G.generate(s,h,'hard',skip_ceiling_filter=True);n=len(g.building.people);L=g.building.layout
    if 100*g.ceiling_saved<70*n: return a[:4],None
    R=random.Random(s);keys=[(k,f) for f,ns in enumerate(L.floor_nodes) for k in ns];opt={f:[None]+[t for t,_ in P._stair_options(L,h,f)] for f in range(len(L.floor_nodes))}
    bx={};b0=best=run(g,bx);t0=time.time();it=0
    while time.time()-t0<lim:
        y=dict(bx)
        for _ in range(R.choice((1,1,2,4))):
            k,f=R.choice(keys);y[k]=(R.choice(opt[f]),R.choice((0,0,0,3,6,10,15)))
        v=run(g,y);it+=1
        if v>=best:best,bx=v,y
    cl=P.rollout(Simulator(g.building,g.timeline),'clairvoyant',np.random.default_rng([s,7]),P.SearchBudget(16,4,60))['saved']
    ast=sum(z for _,z in g.building.people)
    return a[:4],[100*g.ceiling_saved/n,100*tight(g.building,g.timeline)/n,100*b0[0]/n,100*cl/n,100*best[0]/n,it,100*ast/n]
if __name__=='__main__':
    t=time.time();C=[('flood',1.5,1,2),('flood',2,5,2),('flood',1,5,2),('fire',4,5,2),('fire',1,15,2)]
    with Pool(12) as p:R=p.map(job2,[c+(105000+i,12) for c in C for i in range(8)],chunksize=1)
    print('cell | n | ceiling tight none clairvoyant-directives clairvoyant-rooms iters assisted%')
    for c in C:
        X=np.array([o for k,o in R if k==c and o]);print(*c,'|',len(X),'|',' '.join(f'{v:.1f}' for v in X.mean(0)))
    print(round(time.time()-t),'s')
