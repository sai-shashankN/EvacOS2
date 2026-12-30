# Exploratory, dev seeds only: the real 3B plus (a) a scripted veto, (b) a prompt that only lists usable safe options.
import sys,json,re,random; sys.path.insert(0,'.')
from dataclasses import replace
import evacsim.evaluate_floors as ef
from evacsim.evaluate_floors import _generate_case,_prompts,_result,_scripted,_Replies
from evacsim.floor_agent import _nearest_choices,_parse_choices
from evacsim.policies import _dispatch
from evacsim.world import Simulator
from evacsim.llm import FloorModel
N=int(sys.argv[1]); cases=[_generate_case((s,'fire',t)) for t in('medium','hard') for s in range(107000,107000+N)]
rep=_Replies(FloorModel()); out={}
def usable(p,g,k): o=p.options[k]; return o.toward_safety and not o.blocked and p.groups[g].node in p.distances[o.node]
def safe_only(p):
    keep={k for k,o in p.options.items() if o.toward_safety}; u=[]
    for line in p.messages[1]['content'].split('\n'):
        m=re.match(r'(stair\d+-\w+|exit\d+): \d+ people',line)
        if m and m[1] not in keep: continue
        if re.match(r'g\d+ \(',line):
            h,t=line.split('): ',1); line=h+'): '+', '.join(x for x in t.split(', ') if x.split(':')[0] in keep)
        u.append(line)
    return replace(p,messages=[p.messages[0],{'role':'user','content':'\n'.join(u)}])
orig=ef._order_seed
for arm in('fixed_order','veto','safe_only','safe_only_veto'):
    ef._order_seed=(lambda s,r,f: orig(s,0,f)) if arm=='fixed_order' else orig
    sims=[Simulator(c.building,c.timeline) for c in cases]; tot=fix=0
    while any(not s.done for s in sims):
        batch=[]; acts={}
        for i,s in enumerate(sims):
            if s.done: continue
            _dispatch(s,'local'); acts[i]={}
            batch+=[(i,f,safe_only(p) if arm.startswith('safe') else p) for f,_,p in _prompts(s,cases[i].building.seed)]
        for (i,f,p),r in zip(batch,rep.answer([b[2] for b in batch])):
            ch,_=_parse_choices(r,p)
            if arm.endswith('veto'):
                near=_nearest_choices(p); new={g:(ch[g] if g in ch and ch[g]!='hold' and usable(p,g,ch[g]) else near[g]) for g in p.groups}
                tot+=len(new); fix+=sum(new[g]!=ch.get(g) for g in new); ch=new
            acts[i][f]=p.orders(ch)
        for i in acts: sims[i].step(acts[i])
    out[arm]=[_result(s,c)['saved_percent'] for s,c in zip(sims,cases)]
    print(arm,'medium',round(sum(out[arm][:N])/N,2),'hard',round(sum(out[arm][N:])/N,2),'corrected',round(fix/tot,3) if tot else None,flush=True)
for arm in('nearest','balance'):
    q=[_scripted((c,arm))['saved_percent'] for c in cases]; out[arm]=q; print(arm,'medium',round(sum(q[:N])/N,2),'hard',round(sum(q[N:])/N,2),flush=True)
g=json.load(open('evacsim/gate_v2_fire.json'))['rows']; q=[r['runs']['llm3b']['saved_percent'] for t in('medium','hard') for r in g if r['tier']==t and r['seed']<107000+N]
print('plain 3b, same buildings: medium',round(sum(q[:N])/N,2),'hard',round(sum(q[N:])/N,2)); json.dump(out,open(sys.argv[2],'w'))
