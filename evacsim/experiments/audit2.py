"""Independent v1 referee: rebuilds every person/crew move from snapshots, with random legal, junk and random job orders."""
import sys,random
from collections import Counter,defaultdict
from multiprocessing import Pool
sys.path.insert(0,__file__.rsplit('/evacsim/',1)[0])
from evacsim.world import *
from evacsim import generator as G
INF=float('inf')
def job(a):
    seed,h,t=a;g=G.generate(seed,h,t);b,tl=g.building,g.timeline;L=b.layout;s=Simulator(b,tl);R=random.Random(seed);bad=Counter();ev=Counter()
    nseg=len(L.segments);E={}
    for i,(x,y,c) in enumerate(L.segments):E[x,y]=E[y,x]=('s',i,c)
    hall={(x,y):nseg+i for i,(x,y,_) in enumerate(L.hallways)}
    for x,y,c in L.edges:E[x,y]=E[y,x]=('e',hall.get((x,y),hall.get((y,x),-1)),c)
    rounds=list(tl.block_rounds)+list(tl.hallway_rounds);sink=dict(L.exits if h=='fire' else L.terrace)
    work=Counter();opened={}                       # my own repair ledger, from crews standing still beside an edge with a clear job
    def snap():
        P={p.id:(n,p.assisted,p.injured,None) for n,q in enumerate(s.queues) for p in q}
        for c,w in s.crews.items():
            if w.cargo:P[w.cargo.id]=(w.node,w.cargo.assisted,w.cargo.injured,c)
        return P
    hurt=set()
    while not s.done:
        k=s.round;pre=snap();crews={c:(w.node,w.cargo.id if w.cargo else None,w.jobs) for c,w in s.crews.items()}
        isopen=lambda e:e<0 or k<rounds[e] or opened.get(e,INF)<=k
        cas=[n for n,q in enumerate(s.queues) if any(p.casualty for p in q)];blk=[e for e in range(len(rounds)) if not isopen(e)]
        jobs={c:tuple((Job('carry',R.choice(cas)) if cas and (R.random()<.6 or not blk) else Job('clear',R.choice(blk)) if blk else Job('carry',0)) for _ in range(R.randint(0,3))) for c in s.crews if R.random()<.5}
        ov={'jobs':jobs,'priority':{n:R.choice(['floor','through']) for n in L.landings}} if k%3==0 else None
        acts={}
        for f,ns in enumerate(L.floor_nodes):
            T=sorted(L.targets_by_floor[f]);acts[f]={}
            for n in ns:
                if R.random()<.6:acts[f][n]=R.choice(T+['up','down','hold']+(['junk',None] if R.random()<.05 else [])) if R.random()<.35 else (('down' if h=='fire' else 'up') if n in L.landings and n not in sink else (n if n in sink else R.choice(T)))
        s0,l0,x0=s.saved,s.lost,s.crews_lost;s.step(acts,ov);post=snap();use=Counter();exitu=Counter()
        burn=lambda n:tl.deadlines[n]<=k
        def hop(n,m,u,who):
            if n==m:return
            if (n,m) not in E:bad[who+'_teleport']+=1;return
            ty,e,c=E[n,m];use[min(n,m),max(n,m)]+=u if ty=='s' else (2 if u==3 else 1)
            if not isopen(e):bad[who+'_through_blockage']+=1
            if burn(m):bad[who+'_entered_burning']+=1
            if u==3 and ty=='s' and k%2:bad['carry_odd_stair']+=1
        for c,(n,cargo,_) in crews.items():
            if c in s.crews:
                w=s.crews[c];m=w.node;now=w.cargo.id if w.cargo else None
                hop(n,m,3 if cargo is not None else 1,'crew')
                if now!=cargo and n!=m:bad['pickup_or_drop_while_moving']+=1
                if cargo is not None and now is None:
                    ev['delivered']+=1;exitu[n]+=3
                    if n not in sink or cargo in post:bad['bad_delivery']+=1
                if cargo is None and now is not None:
                    ev['picked']+=1
                    if pre[now][0]!=n or not(pre[now][1] or pre[now][2]):bad['bad_pickup']+=1
            elif not any(tl.deadlines[z]<=k for z in [n]+[y for x,y in E if x==n]):bad['crew_vanished']+=1
        for p,(n,asst,inj,c) in pre.items():
            if p in post:
                m,_,inj2,c2=post[p]
                if inj and not inj2:bad['healed']+=1
                if inj2 and not inj:
                    ev['injured']+=1
                    near=[m]+[y for x,y in E if x==m and E[x,y][0]=='e']
                    if not (any(burn(z) for z in near) if h=='fire' else k<tl.deadlines[m]<=k+3):bad['injury_without_hazard']+=1
                if (asst or inj) and c is None and c2 is None and m!=n:bad['casualty_walked']+=1
                if c is None and c2 is None:hop(n,m,1,'person')
            elif c is None:
                if n in sink and not (asst or inj):ev['maybe_exit']+=1
                near=[n]+[y for x,y in E if x==n]
                if (asst or inj) and not burn(n):bad['casualty_vanished']+=1
                elif n not in sink and not any(burn(z) for z in near):bad['person_vanished']+=1
        for (x,y),u in use.items():
            if u>E[x,y][2]:bad['over_capacity']+=1
        if sum(exitu.values()) and any(u>sink[n] for n,u in exitu.items()):bad['exit_over']+=1
        if s.saved-s0>sum(sink.values()):bad['exit_total_over']+=1
        for n in L.landings:
            f=lambda S,C:sum(1 for v in S.values() if v[0]==n and v[3] is None)+sum(3 if w[1] is not None else 1 for w in C.values() if w[0]==n)
            now=f(post,{c:(w.node,w.cargo.id if w.cargo else None) for c,w in s.crews.items()})
            if now>L.landing_space[n] and now>f(pre,crews):bad['landing_over']+=1
        if any(burn(v[0]) for v in post.values()):bad['survived_deadline']+=1
        if s.saved+s.lost+len(post)!=len(b.people) or s.saved<s0 or s.lost<l0:bad['conservation']+=1
        # repair ledger: an edge may reopen only after 4 crew-rounds by crews standing beside it
        for e in s.reopened:
            if e not in opened:
                x,y=L.blockable[e][:2];work[e]+=sum(1 for n,cg,_ in crews.values() if n in(x,y) and cg is None);opened[e]=s.reopened[e];ev['cleared']+=1
                if work[e]<4:bad['cleared_too_fast']+=1
                if s.reopened[e]!=k+1:bad['reopen_round']+=1
        for e in blk:
            if e not in opened:
                x,y=L.blockable[e][:2];work[e]+=sum(1 for n,cg,_ in crews.values() if n in(x,y) and cg is None)
    ev['saved']+=s.saved;ev['lost']+=s.lost;ev['people']+=len(b.people);ev['crews_lost']+=s.crews_lost
    if s.saved>g.ceiling_saved:bad['above_ceiling']+=1
    return bad,ev
if __name__=='__main__':
    N=int(sys.argv[1]) if len(sys.argv)>1 else 40
    J=[(107000+i,h,t) for h in('fire','flood') for t in('easy','medium','hard') for i in range(N)]
    with Pool(8) as p:R=p.map(job,J,chunksize=2)
    print('runs',len(R));print('violations',dict(sum((r[0] for r in R),Counter())));print('events',dict(sum((r[1] for r in R),Counter())))
