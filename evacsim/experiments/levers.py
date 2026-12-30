"""Is the gain local (a floor could balance its own stairs) or global (needs someone who sees everything)?
Overseer levers: per floor a weight per stair (split) and a start round (stagger). Floor rule: distance + local queue time / weight."""
from room import *
from evacsim.hazards import sample_future
from evacsim.world import shortest_hops
from functools import lru_cache
def dist_to(L,t,closed):
    h=shortest_hops(L,t,closed);D={t:0}
    def d(n):
        c=0;m=n
        while m!=t: m=h[m];c+=1
        return c
    return {n:d(n) for n in h}
def balance(ob,cache,w=None,start=0):
    L,f,h=ob.layout,ob.floor,ob.hazard;d='down' if h=='fire' else 'up';sk=dict(L.sinks(h))
    closed=frozenset(n for n,c in ob.conditions.items() if c in('burning','flooded'));o={}
    for t,c in P._stair_options(L,h,f):
        m=L.stair_moves.get((t,d))
        if t in sk or (m and ob.stair_open.get(m[1])):
            k=(t,closed)
            if k not in cache: cache[k]=dist_to(L,t,closed)
            o[t]=(cache[k],c)
    if not o:return {n:HOLD for n in ob.people}
    load={t:0. for t in o};a={}
    U={n:sum(p.units for p in q) for n,q in ob.people.items()}
    for n in sorted(U,key=lambda n:(min(o[t][0].get(n,99) for t in o),n)):
        if n in sk: a[n]=n;load[n]=load.get(n,0)+U[n];continue
        if ob.round<start and n not in L.landings: a[n]=HOLD;continue
        c=[(o[t][0][n]+(load[t]+U[n])/o[t][1]/((w or {}).get(t,1)),t) for t in o if n in o[t][0]]
        if not c: a[n]=HOLD;continue
        t=min(c)[1];load[t]+=U[n];a[n]=d if t==n else t
    return a
def play(sim,plan,until=999):
    L=sim.layout;ch={}
    while not sim.done and sim.round<until:
        act={}
        for f,nodes in enumerate(L.floor_nodes):
            if any(sim.queues[n] for n in nodes):
                w,s=plan.get(f,(None,0));act[f]=balance(sim.floor_observation(f),ch,w,s)
        sim.step(act)
    return sim
def score(sim):
    D=sim.layout.safety_distances[sim.timeline.hazard];return sim.saved-1e-4*sum(len(q)*D[n] for n,q in enumerate(sim.queues) if q)
def climb(mk,L,h,plan,R,lim,now):
    F=range(len(L.floor_nodes));val=lambda p:sum(score(play(s,p)) for s in mk())
    best,bp=val(plan),plan;t0=time.time()
    while time.time()-t0<lim:
        y=dict(bp)
        for _ in range(R.choice((1,1,2,3))):
            f=R.choice(F);w,s=y.get(f,(None,0));w=dict(w or {})
            if R.random()<.65:
                T=[t for t,_ in P._stair_options(L,h,f)]
                if T:w[R.choice(T)]=R.choice((.1,.25,.5,1,2,4,10))
            else:s=R.choice((0,0,now+2,now+4,now+7,now+11))
            y[f]=(w,s)
        v=val(y)
        if v>best+1e-9:best,bp=v,y
    return bp
def job3(a):
    h,sp,bl,cr,s,lim=a;setup(sp,bl,cr);g=G.generate(s,h,'hard',skip_ceiling_filter=True);n=len(g.building.people);L=g.building.layout
    if 100*g.ceiling_saved<70*n:return a[:4],None
    new=lambda:Simulator(g.building,g.timeline);R=random.Random(s)
    n0=P.rollout(new(),'none',np.random.default_rng(1))['saved'];loc=play(new(),{}).saved
    cp=climb(lambda:[new()],L,h,{},R,lim,0);cl=play(new(),cp).saved
    sim=new();plan={};rng=np.random.default_rng([s,99])
    while not sim.done:
        ob=sim.overseer_observation();fut=[sample_future(ob,rng) for _ in range(5)]
        plan=climb(lambda:[Simulator.from_observation(ob,t) for t in fut],L,h,plan,R,lim/6,sim.round)
        play(sim,plan,sim.round+6)
    return a[:4],[100*x/n for x in(n0,loc,sim.saved,cl)]
if __name__=='__main__':
    t=time.time();C=[('flood',1.5,1,2),('flood',2,5,2),('flood',1,5,2),('fire',4,5,2),('fire',1,15,2)]
    with Pool(12) as p:R=p.map(job3,[c+(105000+i,9) for c in C for i in range(9)],chunksize=1)
    print('cell | n | nearest-floors balancing-floors(no overseer) +fair-overseer +clairvoyant-overseer | fair minus balancing: mean, sd')
    for c in C:
        X=np.array([o for k,o in R if k==c and o]);d=X[:,2]-X[:,1];print(*c,'|',len(X),'|',' '.join(f'{v:.1f}' for v in X.mean(0)),'|',f'{d.mean():+.1f} {d.std(ddof=1):.1f}')
    print(round(time.time()-t),'s')
