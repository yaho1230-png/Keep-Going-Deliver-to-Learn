"""Frozen V9 route scorer + frozen V8 diffusion, shared controller. Synthetic two-corridor task."""
import argparse,json,time,math
from pathlib import Path
import numpy as np, torch
from torch import nn
import adaptive_delivery as a, delivery_demo as b, mobile_vla as v
import v9
ROOT=Path(__file__).resolve().parent
COMMANDS=['shortest route','avoid crowd','avoid construction','avoid crowd and construction']
MODES=['Geometry','Semantic','VLA','Hybrid']
class Policy(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x,c):
        f=torch.stack([x[:,:,:,:16].sum((2,3)),x[:,:,:,16:].sum((2,3))],1)
        z=torch.cat([f/torch.tensor([14,4,4,1]),c[:,None,:].expand(-1,2,-1)],-1)
        scores=self.net(z).squeeze(-1); scores=scores.masked_fill(f[:,:,3]>0,-1e4)
        stop=torch.where((f[:,:,3]>0).all(1),torch.full_like(scores[:,0],1e4),torch.full_like(scores[:,0],-1e4))
        return torch.cat([scores,stop[:,None]],1)
def load():
    torch.set_num_threads(2)
    m=Policy();m.load_state_dict(torch.load(ROOT/'route_weights.pt',map_location='cpu',weights_only=True));m.eval()
    d=v.VLA();d.load_state_dict(torch.load(ROOT/'vla.pt',map_location='cpu',weights_only=True));d.eval()
    return m,d

def encode(cmd):
    if cmd not in COMMANDS:raise ValueError('Only four documented commands supported')
    return np.array(['crowd' in cmd,'construction' in cmd],np.float32)

def scene(i):
    rng=np.random.default_rng(10100+i)
    o=np.array([.24 if i%2==0 else -.24,rng.uniform(1.65,1.9),rng.uniform(.65,.86),rng.uniform(.55,.68)],np.float32)
    cx,cy,hw,hh=map(float,o);compound=4<=i<8
    boxes=[tuple(map(float,o))]
    if compound:
        boxes=[(cx-hw*.35,cy,hw*.65,hh),(cx+hw*.45,cy+hh*.45,hw*.55,hh*.55)] if i%2==0 else [(cx,cy+hh*.4,hw,hh*.6),(cx,cy-hh*.6,hw*.42,hh*.4)]
    crowd,work=([4,0],[0,2]) if i%2==0 else ([0,4],[2,0])
    if i in (2,3,6,7):crowd,work=([3,1],[1,3]) if i%2==0 else ([1,3],[3,1])
    gates={s:(cx+(-1 if s==0 else 1)*(hw+.83),cy,.52,.20) for s in range(2)}
    events=[] if i<8 else ([(4.,[0]),(10.,[])] if i==8 else [(4.,[0,1]),(10.,[1])])
    return dict(id=i,o=o,boxes=boxes,crowd=crowd,work=work,gates=gates,events=events,ood=compound,dynamic=i>=8)

def length(path):return float(np.linalg.norm(np.diff(np.vstack([b.HUB,path]),axis=0),axis=1).sum())
def features(sc,blocked,known):
    # V9 feature range 8..14, one bin = 0.65m. Same quantized costs for both policies.
    return np.array([[np.clip(round(length(a.expert(sc['o'],2*s-1))/.65),8,14),sc['crowd'][s],sc['work'][s],int(s in blocked or s in known)] for s in range(2)],dtype=np.float32)
def raster(f,ood):
    im=np.zeros((4,32,32),np.float32)
    for s,x in enumerate([3,19]):
        for ch,n in enumerate(f[s].astype(int)):
            if ood:im[ch,3:3+n,x+3]=1
            else:im[ch,3,x:x+n]=1
    return im
# Frozen V9 scorer, reused (not re-derived) so V9/V10 cost semantics can't silently drift apart.
cost=v9.cost
best=v9.target
def compliant(action,f,c):
    y=best(f,c)
    return action==y or (action<2 and y<2 and f[action,3]==0 and abs(cost(f,c)[action]-cost(f,c)[y])<1e-5)
def clearance(points,boxes):return min(float(np.linalg.norm(np.maximum(np.abs(points-[x,y])-[hw,hh],0),axis=1).min()) for x,y,hw,hh in boxes)
def valid(path,sc,blocked,side):
    z=np.vstack([b.HUB,path,b.GOAL]);p=np.concatenate([np.linspace(x,y,20) for x,y in zip(z[:-1],z[1:])]);boxes=sc['boxes']+[sc['gates'][s] for s in blocked]
    cy=float(sc['o'][1]);near=p[abs(p[:,1]-cy)<.25];cx=float(sc['o'][0])
    return bool(len(near) and np.all((near[:,0]-cx)*(2*side-1)>.3) and clearance(p,boxes)>.36 and np.linalg.norm(path[-1]-b.GOAL)<.35 and np.abs(p[:,0]).max()<2.9)
def world(sc,backend):
    w=a.setup(sc['o'],[],'kinematic');w.backend=backend;w.obstacles=list(sc['boxes'])
    if backend=='mujoco':
        import mujoco as mj
        w.mj=mj
        boxes=''.join(f'<geom name="obs{i}" type="box" pos="{x} {y} .25" size="{hw} {hh} .25"/>' for i,(x,y,hw,hh) in enumerate(sc['boxes']))
        for s,(x,y,hw,hh) in sc['gates'].items():boxes+=f'<body name="gate{s}" mocap="true" pos="{x} {y} -10"><geom type="box" size="{hw} {hh} .25"/></body>'
        xml=f'<mujoco><option timestep="{b.DT}" gravity="0 0 0" integrator="implicitfast"/><worldbody>{boxes}<body name="robot" pos="0 0 .22"><joint name="x" type="slide" axis="1 0 0" damping="1"/><joint name="y" type="slide" axis="0 1 0" damping="1"/><joint name="yaw" type="hinge" axis="0 0 1" damping="1"/><geom name="robot_geom" type="cylinder" size="{b.RADIUS} .18" mass="8"/></body></worldbody><actuator><velocity joint="x" kv="80"/><velocity joint="y" kv="80"/><velocity joint="yaw" kv="15"/></actuator></mujoco>'
        w.model=mj.MjModel.from_xml_string(xml);w.data=mj.MjData(w.model);w.data.qpos[:]=[*b.START,w.theta];mj.mj_forward(w.model,w.data);w.robot_id=mj.mj_name2id(w.model,mj.mjtObj.mjOBJ_GEOM,'robot_geom')
    return w

def run(m,d,sc,cmd,mode,backend,seed,*,reconsider_on_observation=False,physical_events=None,memory_tau=None):
    """Drive one (scene, command, policy) case to completion in MuJoCo/kinematic `w`.
    Each attempt: pick a corridor (Geometry/Semantic cost, or VLA raster classifier), get a
    path (planner expert or Diffusion waypoints via mobile_vla.sample, with Hybrid falling
    back to the planner if no valid diffusion sample exists), follow it with `go()`, and on
    failure remember the corridor (`known`) before retrying. Returns the full metrics/log dict
    aggregated into benchmark.csv/summary.csv/events.json by `benchmark()`.

    `sc['events']` is what the robot is TOLD (its belief, e.g. an operator radio call or a
    vision feed) and drives decision-making; `physical_events` is the ground-truth gate
    schedule used for the actual world/collision geometry and safety scoring, letting the two
    diverge (noisy or absent information) so `scenario_experiment.py` can compare information
    sources under an identical physical world. When `physical_events` is None the two coincide
    (the original behavior). `reconsider_on_observation` makes a stopped robot re-evaluate as
    soon as its belief changes, instead of only at the next scripted event time. `memory_tau`,
    if set, makes a blocked-corridor exclusion decay after this many simulated seconds instead
    of lasting until the next environment-change event -- a robot that periodically re-checks
    a corridor it once found blocked, instead of remembering the exclusion forever. tau must
    exceed one decide-fail-retry cycle or the robot forgets a just-failed side before ever
    trying the other one (see scenario_experiment.py's DECAY_TAU note)."""
    w=world(sc,backend);c=encode(cmd);blocked=[];known=set();known_since={};revision=0;idx=0;logs=[];states=[];decisions=[];crossings=[];failed=[];n=0;fallback=0;learned_used=0;elapsed=0.;replans=0;done=False;stop_reason='';last_y=w.p[1];min_clear=10.
    physical_idx=0;physical_blocked=[]
    def live_known():
        if memory_tau is None:return known
        return {s for s in known if w.time-known_since.get(s,-1e9)<memory_tau}
    def apply():
        nonlocal idx,blocked,revision,physical_idx,physical_blocked
        while idx<len(sc['events']) and w.time+1e-6>=sc['events'][idx][0]:
            blocked=list(sc['events'][idx][1]);idx+=1;revision+=1;known.clear();known_since.clear();logs.append(dict(t=round(w.time,2),event='environment changed',blocked=blocked.copy(),revision=revision))
        if physical_events is None:
            physical_blocked=blocked
        else:
            while physical_idx<len(physical_events) and w.time+1e-6>=physical_events[physical_idx][0]:
                physical_blocked=list(physical_events[physical_idx][1]);physical_idx+=1
        w.obstacles=sc['boxes']+[sc['gates'][s] for s in physical_blocked]
        if backend=='mujoco':
            for s,(x,y,_,_) in sc['gates'].items():w.data.mocap_pos[s]=[x,y,.25 if s in physical_blocked else -10]
            w.mj.mj_forward(w.model,w.data)
    def record():states.append([*w.p,w.theta,w.time,int(0 in blocked),int(1 in blocked)])
    def tick(speed,turn):
        nonlocal last_y,min_clear
        apply();w.tick(speed,turn);apply();record();min_clear=min(min_clear,w.clearance(w.p))
        cy=float(sc['o'][1]);cx=float(sc['o'][0])
        if last_y<cy<=w.p[1]:
            side=int(w.p[0]>cx);f=features(sc,physical_blocked,set());crossings.append(dict(t=round(w.time,2),side=side,compliant=int(compliant(side,f,c)),closed=int(side in physical_blocked)))
        last_y=w.p[1]
    def go(target,watch=False):
        target=np.asarray(target);stalled=0;start_rev=revision
        for _ in range(240):
            if w.time>=90:return 'timeout'
            if watch and revision!=start_rev:return 'changed'
            delta=target-w.p;dist=np.linalg.norm(delta)
            if dist<.10:return 'ok'
            err=(math.atan2(delta[1],delta[0])-w.theta+math.pi)%(2*math.pi)-math.pi;old=w.p.copy();tick(min(.8,dist*2)*max(0,math.cos(err)) if abs(err)<.7 else 0.,np.clip(err*4,-2.5,2.5));stalled=stalled+1 if np.linalg.norm(w.p-old)<.001 and abs(err)<.35 else 0
            if stalled>=12:return 'blocked'
        return 'timeout'
    apply();record();go(b.HUB)
    for attempt in range(12):
        apply();f=features(sc,blocked,live_known());t0=time.perf_counter()
        if mode=='Geometry':side=best(f,np.zeros(2))
        elif mode=='Semantic':side=best(f,c)
        else:
            with torch.no_grad():side=int(m(torch.tensor(raster(f,sc['ood'])[None]),torch.tensor(c[None])).argmax(1))
        decisions.append(dict(t=round(w.time,2),side=side,expert=best(f,c),compliant=int(compliant(side,f,c)),blocked=blocked.copy(),memory=sorted(live_known())))
        if side==2:
            elapsed+=time.perf_counter()-t0
            if idx<len(sc['events']):
                logs.append(dict(t=round(w.time,2),event='wait for update'))
                waiting_for=idx
                while idx<len(sc['events']) and w.time+1e-6<sc['events'][idx][0] and w.time<90:
                    tick(0,0)
                    if reconsider_on_observation and idx!=waiting_for:break
                apply();continue
            if memory_tau is not None and known:
                wait_until=min(known_since[s] for s in known)+memory_tau+1e-3
                logs.append(dict(t=round(w.time,2),event='wait for memory decay',until=round(wait_until,2)))
                while w.time<wait_until and w.time<90:tick(0,0)
                continue
            stop_reason='no available corridor';break
        path=None;source='Planner'
        if mode in ('VLA','Hybrid'):
            source='Diffusion'
            for batch in range(3):
                pp=v.sample(d,sc['o'],v.COMMANDS[1+side],n=16,steps=8 if batch==0 else 16,seed=seed+100*attempt+batch);n+=len(pp)
                vv=[p for p in pp if valid(p,sc,blocked,side)]
                if vv:path=min(vv,key=length);learned_used+=1;break
            if path is None and mode=='Hybrid':
                path=a.expert(sc['o'],2*side-1);fallback+=1;source='Planner fallback'
        else:path=a.expert(sc['o'],2*side-1)
        elapsed+=time.perf_counter()-t0;logs.append(dict(t=round(w.time,2),event='select',side=side,source=source))
        if path is None or not valid(path,sc,blocked,side):
            known.add(side);known_since[side]=w.time;failed.append((revision,side));logs.append(dict(t=round(w.time,2),event='no valid candidate',side=side));continue
        visited=[w.p.copy()];status='ok'
        for target in list(path)+[b.GOAL]:
            status=go(target,True)
            if status!='ok':break
            visited.append(w.p.copy())
        if status=='ok':done=True;stop_reason='goal';break
        replans+=1;logs.append(dict(t=round(w.time,2),event='replan',reason=status,side=side))
        if status=='blocked':known.add(side);known_since[side]=w.time;failed.append((revision,side))
        if not all(go(q)=='ok' for q in visited[::-1]) or go(b.HUB)!='ok':stop_reason='return failed';break
    safe=int(not any(x['closed'] for x in crossings) and min_clear>=0 and (w.contacts==0 if backend=='mujoco' else True));goal=int(done and np.linalg.norm(w.p-b.GOAL)<.12);follow=int(goal and bool(crossings) and all(x['compliant'] for x in crossings))
    return dict(case=sc['id'],ood=int(sc['ood']),dynamic=int(sc['dynamic']),command=cmd,heldout_command=int(cmd==COMMANDS[-1]),policy=mode,backend=backend,goal=goal,safe=safe,safe_goal=goal*safe,instruction_goal=goal*safe*follow,decision_compliance=float(np.mean([x['compliant'] for x in decisions])) if decisions else 0.,closed_crossings=sum(x['closed'] for x in crossings),contact_steps=w.contacts if backend=='mujoco' else None,seconds=round(w.time,2),distance_m=round(float(np.linalg.norm(np.diff(np.asarray(states)[:,:2],axis=0),axis=1).sum()),3),min_clearance_m=round(min_clear,4),inference_ms=round(elapsed*1000,3),candidates=n,diffusion_paths=learned_used,fallback=fallback,replans=replans,repeated_failures=len(failed)-len(set(failed)),stop_reason=stop_reason,events=logs,decisions=decisions,crossings=crossings,states=np.asarray(states))

def benchmark(backend,out,cases=10):
    import pandas as pd
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m,d=load();rows=[]
    for i in range(cases):
        sc=scene(i)
        for cmd in COMMANDS:
            for mode in MODES:rows.append(run(m,d,sc,cmd,mode,backend,2000+i))
        print(f'case {i+1}/{cases} complete',flush=True)
    df=pd.DataFrame([{k:v for k,v in r.items() if k not in ('events','decisions','crossings','states')} for r in rows]);df.to_csv(out/'benchmark.csv',index=False)
    metrics=['goal','safe_goal','instruction_goal','decision_compliance','seconds','distance_m','inference_ms','candidates','diffusion_paths','fallback','replans']
    df.groupby('policy')[metrics].agg(['mean','sum']).to_csv(out/'summary.csv');df.groupby(['policy','ood','dynamic','heldout_command'])[metrics].mean().to_csv(out/'by_condition.csv')
    (out/'events.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='states'} for r in rows],indent=2));np.savez_compressed(out/'states.npz',**{f"case{r['case']}_{COMMANDS.index(r['command'])}_{r['policy']}":r['states'] for r in rows})
    print(df.groupby('policy')[metrics].mean().round(3).to_string(),flush=True);return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['mujoco','kinematic'],default='mujoco');p.add_argument('--out',default='v10_results');p.add_argument('--cases',type=int,default=10);p.add_argument('--render',action='store_true');args=p.parse_args();assert 1<=args.cases<=10
    rows=benchmark(args.backend,args.out,args.cases)
    if args.render:
        from render_v10 import render
        render(rows,args.out)
