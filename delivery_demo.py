"""Keep Going: planar delivery robot, local sensing, memory ablation.
Default backend is MuJoCo. Kinematic backend is only a logic smoke test.
Run: python delivery_demo.py --backend mujoco --out results
"""
import argparse, csv, json, math
from pathlib import Path
from collections import deque
import numpy as np

START=np.array([0.,-2.]); HUB=np.array([0.,0.]); GOAL=np.array([0.,4.])
SIDES={'L':-1.6,'R':1.6}
# Center barrier, two bypass gates; obstacle rectangles (x,y,half-width,half-height)
CENTER=(0.,1.8,.8,.65)
GATES={s:(x,1.8,.55,.22) for s,x in SIDES.items()}
RADIUS=.20; DT=.02; CONTROL_STEPS=5; MAX_ATTEMPTS=4

class World:
    def __init__(self, blocked, backend):
        self.backend=backend; self.obstacles=[CENTER]+[GATES[s] for s in blocked]
        self.p=START.copy(); self.theta=math.pi/2; self.contacts=0; self.time=0.; self.trace=[self.p.copy()]; self.buffer=None; self.ticks=0
        if backend=='mujoco':
            import mujoco as mj
            self.mj=mj
            boxes=''.join(f'<geom name="obs{i}" type="box" pos="{x} {y} .25" size="{a} {b} .25" rgba=".6 .4 .2 1"/>' for i,(x,y,a,b) in enumerate(self.obstacles))
            xml=f'''<mujoco model="delivery"><option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="8 8 .1" contype="0" conaffinity="0"/>{boxes}<body name="robot" pos="0 0 .22"><joint name="x" type="slide" axis="1 0 0" damping="1"/><joint name="y" type="slide" axis="0 1 0" damping="1"/><joint name="yaw" type="hinge" axis="0 0 1" damping="1"/><geom name="robot_geom" type="cylinder" size="{RADIUS} .18" mass="8" rgba=".1 .4 .7 1"/></body></worldbody><actuator><velocity joint="x" kv="80"/><velocity joint="y" kv="80"/><velocity joint="yaw" kv="15"/></actuator></mujoco>'''
            self.model=mj.MjModel.from_xml_string(xml); self.data=mj.MjData(self.model)
            self.data.qpos[:]=[*START,self.theta]; mj.mj_forward(self.model,self.data)
            self.robot_id=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_GEOM,'robot_geom')
    def clearance(self,p):
        return min(np.linalg.norm(np.maximum(np.abs(p-np.array([x,y]))-np.array([a,b]),0))-RADIUS for x,y,a,b in self.obstacles)
    def tick(self,v,w):
        # Independent local geometric stop: same for every policy; no global route input.
        direction=np.array([math.cos(self.theta),math.sin(self.theta)])
        if any(self.clearance(self.p+direction*v*h)<.055 for h in (.1,.2,.3)): v=0.
        if self.backend=='mujoco':
            self.data.ctrl[:]=[*(v*direction),w]
            for _ in range(CONTROL_STEPS):
                self.mj.mj_step(self.model,self.data)
                self.contacts+=int(any(self.robot_id in (c.geom1,c.geom2) for c in self.data.contact))
            self.p=self.data.qpos[:2].copy(); self.theta=float(self.data.qpos[2])
        else:
            self.theta+=w*DT*CONTROL_STEPS; self.p+=v*direction*DT*CONTROL_STEPS
        self.time+=DT*CONTROL_STEPS; self.trace.append(self.p.copy()); self.ticks+=1
        if self.buffer is not None and self.ticks%10==0:self.buffer.append(None)
    def go(self,target):
        target=np.asarray(target); stalled=0
        for _ in range(240):
            delta=target-self.p; dist=np.linalg.norm(delta)
            if dist<.10:return True
            error=(math.atan2(delta[1],delta[0])-self.theta+math.pi)%(2*math.pi)-math.pi
            old=self.p.copy(); self.tick(min(.8,dist*2)*max(0,math.cos(error)) if abs(error)<.7 else 0.,np.clip(error*4,-2.5,2.5))
            stalled=stalled+1 if np.linalg.norm(self.p-old)<.001 and abs(error)<.35 else 0
            if stalled>=12:return False
        return False

def run(blocked, preferred, mode, backend='mujoco', k=4):
    w=World(blocked,backend); memory={}; buffer=deque(maxlen=k); events=[]; failures=[]; w.buffer=buffer
    if not w.go(HUB): raise RuntimeError('Cannot reach hub')
    for attempt in range(MAX_ATTEMPTS):
        remembered=set(memory) if mode=='Symbolic' else {e for e in buffer if e} if mode=='Buffer' else set()
        options=[s for s in (preferred,'R' if preferred=='L' else 'L') if s not in remembered]
        if not options: break
        side=options[0]; x=SIDES[side]
        events.append({'time':w.time,'event':'select','side':side,'remembered':sorted(remembered)})
        # Gate is revealed locally by the controller stopping. Identical path follower for all arms.
        ok=w.go([x,0]) and w.go([x,3.0])
        if ok:
            ok=w.go([0,3.0]) and w.go(GOAL)
            if ok: return result(w,mode,blocked,preferred,failures,events,True)
        failures.append(side); memory[side]={'reason':'blocked_or_stalled','time':w.time}; buffer.append(side)
        events.append({'time':w.time,'event':'failed','side':side})
        if not (w.go([x,0]) and w.go(HUB)):break
    return result(w,mode,blocked,preferred,failures,events,False)

def result(w,mode,blocked,preferred,failures,events,success):
    return dict(backend=w.backend,mode=mode,blocked=''.join(blocked),preferred=preferred,success=int(success),
                repeated=len(failures)-len(set(failures)),failed_attempts=len(failures),
                contact_steps=w.contacts if w.backend=='mujoco' else None,intervention=int(not success),seconds=round(w.time,2),
                distance=round(float(np.linalg.norm(np.diff(w.trace,axis=0),axis=1).sum()),3),
                trace=np.asarray(w.trace),events=events)

def benchmark(backend='mujoco',n=24,k=4):
    # balanced paired scenarios: clear, one blocked (preferred or other), both blocked.
    rows=[]
    for i in range(n):
        p='L' if i%2==0 else 'R'; other='R' if p=='L' else 'L'
        blocked=[[],[p],[other],['L','R']][(i//2)%4]
        for mode in ('Memoryless','Buffer','Symbolic'):
            r=run(blocked,p,mode,backend,k); r['case']=i; rows.append(r)
    return rows

def save_outputs(rows,out,backend):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle,Circle
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cols=[k for k in rows[0] if k not in ('trace','events')]
    with (out/'benchmark.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows({k:r[k] for k in cols} for r in rows)
    summary={}
    for mode in ('Memoryless','Buffer','Symbolic'):
        subset=[r for r in rows if r['mode']==mode]; feasible=[r for r in subset if r['blocked']!='LR']
        summary[mode]={'all_success':float(np.mean([r['success'] for r in subset])), 'feasible_success':float(np.mean([r['success'] for r in feasible])), 'mean_repeated':float(np.mean([r['repeated'] for r in subset])), 'intervention_rate':float(np.mean([r['intervention'] for r in subset])), 'contact_steps':sum(r['contact_steps'] for r in subset) if backend=='mujoco' else None,'mean_seconds':float(np.mean([r['seconds'] for r in subset]))}
    (out/'summary.json').write_text(json.dumps({'backend':backend,'metrics':summary},indent=2))
    chosen=[r for r in rows if r['case']==2]; fig,axs=plt.subplots(1,3,figsize=(10,5))
    lines=[];dots=[]
    for ax,r in zip(axs,chosen):
        ax.set(xlim=(-2.5,2.5),ylim=(-2.5,4.6),aspect='equal',title=r['mode']);ax.grid(alpha=.18)
        for x,y,a,b in [CENTER]+[GATES[s] for s in r['blocked']]:ax.add_patch(Rectangle((x-a,y-b),2*a,2*b,color='#a28465'))
        ax.scatter(*GOAL,c='#198754',marker='*',s=140);ax.scatter(*START,c='#666',s=30)
        line,=ax.plot([],[],c='#215e9a');dot=Circle(START,RADIUS,color='#215e9a');ax.add_patch(dot);lines.append(line);dots.append(dot)
    fig.suptitle(f'Keep Going | {backend} | same blocked-left scenario');fig.tight_layout()
    def update(frame):
        for r,l,d in zip(chosen,lines,dots):
            idx=min(frame*5,len(r['trace'])-1);p=r['trace'];l.set_data(p[:idx+1,0],p[:idx+1,1]);d.center=p[idx]
        return lines+dots
    frames=max(len(r['trace']) for r in chosen)//5+2
    update(frames);fig.savefig(out/'trajectories.png',dpi=150)
    FuncAnimation(fig,update,frames=frames,interval=80,blit=False).save(out/'demo.gif',writer=PillowWriter(fps=12));plt.close(fig)
    print(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--backend',choices=['mujoco','kinematic'],default='mujoco');parser.add_argument('--out',default='results');parser.add_argument('--cases',type=int,default=24);parser.add_argument('--buffer',type=int,default=4);args=parser.parse_args()
    if args.cases<3:parser.error('--cases must be >=3')
    save_outputs(benchmark(args.backend,args.cases,args.buffer),args.out,args.backend)
