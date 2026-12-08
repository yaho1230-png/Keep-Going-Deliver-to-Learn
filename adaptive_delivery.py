"""Synthetic state-conditioned diffusion imitation learning. Not VLA or SWM.
MuJoCo default; kinematic backend is an explicitly separate smoke test."""
import argparse,json,csv,time,math
from pathlib import Path
from collections import deque
import numpy as np
import torch
from torch import nn
import delivery_demo as base
H,T=16,40
MODES=['Planner','Planner+Buffer','Planner+Memory','MLP BC','Diffusion','Diffusion+Memory']
def scene(rng,test=False):
    return np.array([rng.uniform(-.32 if test else -.25,.32 if test else .25),rng.uniform(1.55 if test else 1.65,1.95 if test else 1.85),rng.uniform(.53 if test else .60,1.03 if test else .95),rng.uniform(.48 if test else .55,.78 if test else .70)],np.float32)
def expert(o,side,jitter=0):
    cx,cy,a,b=o;x=cx+side*(a+.83+jitter);y=cy+b+.52
    knots=np.array([[0,0],[x,0],[x,y],[0,y],[0,4]],np.float32)
    return np.concatenate([np.linspace(knots[i],knots[i+1],5)[1:] for i in range(4)]).astype(np.float32)
class BC(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(4,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,32))
    def forward(self,o):return self.net(o)
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(52,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,32))
    def forward(self,x,o,t):
        z=t.float()[:,None]/(T-1)*(torch.arange(1,9,device=x.device)*math.pi)
        return self.net(torch.cat([x,o,z.sin(),z.cos()],1))
def schedule(device):
    t=torch.arange(T+1,device=device)/T;a=torch.cos((t+.008)/1.008*math.pi/2)**2;return (a/a[0])[1:].clamp(min=1e-5)
def train(steps=1400,device='cpu'):
    torch.manual_seed(2026);torch.set_num_threads(2);rng=np.random.default_rng(2026);xs=[];ys=[]
    for _ in range(1100):
        o=scene(rng)
        for side in (-1,1):xs.append(o);ys.append(expert(o,side,rng.uniform(-.08,.08)).reshape(-1)/4)
    X=torch.tensor(np.array(xs),device=device);Y=torch.tensor(np.array(ys),device=device);bc=BC().to(device);dp=Denoiser().to(device);opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (bc,dp)];ab=schedule(device);logs=[]
    for i in range(steps):
        ids=torch.randint(len(X),(128,),device=device);o,y=X[ids],Y[ids];bcl=(bc(o)-y).square().mean();opts[0].zero_grad();bcl.backward();opts[0].step()
        t=torch.randint(T,(len(o),),device=device);a=ab[t,None];noisy=a.sqrt()*y+(1-a).sqrt()*torch.randn_like(y);loss=(dp(noisy,o,t)-y).square().mean();opts[1].zero_grad();loss.backward();opts[1].step()
        if i%100==0 or i==steps-1:logs.append(dict(step=i+1,bc_mse=float(bcl.detach()),diffusion_x0_mse=float(loss.detach())))
    return bc.eval(),dp.eval(),logs
@torch.no_grad()
def samples(dp,o,n=16,denoise=8,seed=0):
    dev=next(dp.parameters()).device;gen=torch.Generator(device=dev).manual_seed(seed);x=torch.randn(n,32,device=dev,generator=gen);o=torch.tensor(o,device=dev).repeat(n,1);ab=schedule(dev);ts=np.unique(np.rint(np.linspace(0,T-1,denoise)).astype(int))[::-1]
    for j,t in enumerate(ts):
        t=int(t);clean=dp(x,o,torch.full((n,),t,device=dev,dtype=torch.long));a=ab[t];eps=(x-a.sqrt()*clean)/(1-a).sqrt()
        if j+1<len(ts):
            nxt=ab[int(ts[j+1])];x=nxt.sqrt()*clean+(1-nxt).sqrt()*eps
        else:x=clean
    return x.cpu().numpy().reshape(n,H,2)*4
@torch.no_grad()
def bc_path(bc,o):return bc(torch.tensor(o,device=next(bc.parameters()).device)[None]).cpu().numpy().reshape(H,2)*4
def side_of(p):return 'L' if p[5:10,0].mean()<0 else 'R'
def valid(p,o):
    z=np.vstack([[0,0],p]);q=np.concatenate([np.linspace(a,b,12) for a,b in zip(z[:-1],z[1:])]);cx,cy,a,b=o;d=np.linalg.norm(np.maximum(np.abs(q-[cx,cy])-[a,b],0),axis=1)
    return bool(d.min()>.36 and np.linalg.norm(p[-1]-[0,4])<.35 and np.abs(p[:,0]).max()<3)
def choose(dp,o,pref,excluded,seed):
    pp=[p for p in samples(dp,o,seed=seed) if valid(p,o) and side_of(p) not in excluded]
    return min(pp,key=lambda p:(side_of(p)!=pref,np.linalg.norm(np.diff(np.vstack([[0,0],p]),axis=0),axis=1).sum())) if pp else None
def setup(o,blocked,backend):
    cx,cy,a,b=map(float,o);base.CENTER=(cx,cy,a,b);base.SIDES={'L':cx-a-.83,'R':cx+a+.83};base.GATES={s:(x,cy,.52,.20) for s,x in base.SIDES.items()};return base.World(blocked,backend)
def run_case(o,blocked,pref,mode,bc,dp,backend,seed):
    w=setup(o,blocked,backend);memory={};buffer=deque(maxlen=4);w.buffer=buffer;failures=[];events=[];inference=0.;success=False
    if not w.go(base.HUB):raise RuntimeError('initial approach failed')
    for attempt in range(3):
        excluded=set(memory) if '+Memory' in mode else {e for e in buffer if e} if '+Buffer' in mode else set();allowed=[s for s in (pref,'R' if pref=='L' else 'L') if s not in excluded]
        if not allowed:break
        t=time.perf_counter()
        if mode.startswith('Planner'):p=expert(o,-1 if allowed[0]=='L' else 1)
        elif mode=='MLP BC':p=bc_path(bc,o)
        else:p=choose(dp,o,pref,excluded,seed+attempt)
        inference+=time.perf_counter()-t
        if p is None:events.append(dict(event='no_valid_candidate',time=w.time));break
        side=side_of(p);events.append(dict(event='choose',side=side,time=w.time,memory=list(memory)));visited=[base.HUB.copy()];ok=True
        for target in p:
            if not w.go(target):ok=False;break
            visited.append(w.p.copy())
        if ok and w.go(base.GOAL):success=True;break
        failures.append(side);memory[side]=dict(reason='stalled',time=w.time);buffer.append(side);events.append(dict(event='failed',side=side,time=w.time))
        if not all(w.go(q) for q in visited[::-1]):break
    return dict(mode=mode,success=int(success),repeated=len(failures)-len(set(failures)),attempt_failures=len(failures),intervention=int(not success),seconds=round(w.time,2),inference_s=inference,contact_steps=w.contacts if backend=='mujoco' else None,trace=np.asarray(w.trace),events=events,obs=o.tolist(),blocked=blocked,preferred=pref,backend=backend)
def benchmark(bc,dp,backend,n=16):
    rng=np.random.default_rng(901);rows=[]
    for i in range(n):
        o=scene(rng,True);pref='L' if i%2==0 else 'R';other='R' if pref=='L' else 'L';blocked=[[],[pref],[other],['L','R']][(i//2)%4]
        for mode in MODES:
            r=run_case(o,blocked,pref,mode,bc,dp,backend,1000+i*10);r['case']=i;rows.append(r)
    return rows
def outputs(rows,logs,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    from matplotlib.animation import FuncAnimation,PillowWriter
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cols=[k for k in rows[0] if k not in ('trace','events')]
    with (out/'benchmark.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader();wr.writerows({k:r[k] for k in cols} for r in rows)
    summary={}
    for m in MODES:
        rr=[r for r in rows if r['mode']==m];ff=[r for r in rr if len(r['blocked'])<2]
        summary[m]=dict(success=float(np.mean([r['success'] for r in rr])),feasible_success=float(np.mean([r['success'] for r in ff])),repeated=float(np.mean([r['repeated'] for r in rr])),intervention=float(np.mean([r['intervention'] for r in rr])),mission_seconds=float(np.mean([r['seconds'] for r in rr])),inference_seconds=float(np.mean([r['inference_s'] for r in rr])),contact_steps=sum(r['contact_steps'] for r in rr) if rows[0]['backend']=='mujoco' else None)
    report=dict(backend=rows[0]['backend'],cases_per_policy=len(rows)//len(MODES),metrics=summary,training=logs);(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(7,3.5));ax.plot([l['step'] for l in logs],[l['bc_mse'] for l in logs],label='MLP BC');ax.plot([l['step'] for l in logs],[l['diffusion_x0_mse'] for l in logs],label='Diffusion x0');ax.set(xlabel='Update',ylabel='Training MSE',yscale='log');ax.legend();fig.tight_layout();fig.savefig(out/'training.png',dpi=150);plt.close(fig)
    chosen=[r for r in rows if r['case']==2];fig,axs=plt.subplots(1,len(chosen),figsize=(14,4.5));lines=[];dots=[]
    for ax,r in zip(axs,chosen):
        cx,cy,a,b=r['obs'];ax.add_patch(Rectangle((cx-a,cy-b),2*a,2*b,color='#a28465'))
        for s in r['blocked']:
            x=cx+(-1 if s=='L' else 1)*(a+.83);ax.add_patch(Rectangle((x-.52,cy-.20),1.04,.40,color='#bc5b52'))
        ax.set(xlim=(-2.7,2.7),ylim=(-2.4,4.5),aspect='equal',title=r['mode']);ax.scatter(0,4,c='#198754',marker='*',s=120);ax.grid(alpha=.2);l,=ax.plot([],[],color='#215e9a');d=Circle((0,-2),base.RADIUS,color='#215e9a');ax.add_patch(d);lines.append(l);dots.append(d)
    fig.suptitle(f"Keep Going | {rows[0]['backend']} | held-out case 2");fig.tight_layout()
    def update(frame):
        for r,l,d in zip(chosen,lines,dots):
            p=r['trace'];i=min(frame*10,len(p)-1);l.set_data(p[:i+1,0],p[:i+1,1]);d.center=p[i]
        return lines+dots
    frames=max(len(r['trace']) for r in chosen)//10+2;update(frames);fig.savefig(out/'trajectories.png',dpi=150);FuncAnimation(fig,update,frames=frames,interval=90).save(out/'demo.gif',writer=PillowWriter(fps=11));plt.close(fig)
    return report
def denoising_sweep(bc,dp,out):
    # Pure proposal-quality test; no execution, same held-out scenes and same noise seed.
    import matplotlib.pyplot as plt
    rng=np.random.default_rng(901);oo=[scene(rng,True) for _ in range(16)];rows=[]
    bc_valid=np.mean([valid(bc_path(bc,o),o) for o in oo]);print('Raw BC geometry validity:',bc_valid)
    for steps in (2,5,8,16,25):
        ok=[];both=[];elapsed=[]
        for i,o in enumerate(oo):
            t=time.perf_counter();pp=samples(dp,o,denoise=steps,seed=4000+i);elapsed.append(time.perf_counter()-t)
            vv=[p for p in pp if valid(p,o)];ok.extend(valid(p,o) for p in pp);both.append(len({side_of(p) for p in vv})==2)
        rows.append(dict(denoising_steps=steps,valid_fraction=float(np.mean(ok)),both_sides_fraction=float(np.mean(both)),batch_ms=float(np.mean(elapsed)*1000)))
    report=dict(bc_valid_fraction=float(bc_valid),n_scenes=16,candidates_per_scene=16,results=rows);(Path(out)/'proposal_sweep.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(7,3.6));ax.plot([r['denoising_steps'] for r in rows],[r['valid_fraction']*100 for r in rows],'-o',label='Valid candidates (%)');ax.plot([r['denoising_steps'] for r in rows],[r['both_sides_fraction']*100 for r in rows],'-s',label='Both sides represented (%)');ax.set(xlabel='DDIM denoising steps',ylabel='Rate (%)',ylim=(0,105));ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(Path(out)/'proposal_sweep.png',dpi=150);plt.close(fig)
    return report

def main(backend='mujoco',out='results',steps=1400,cases=16):
    if backend=='mujoco':import mujoco;print('MuJoCo',mujoco.__version__)
    device='cuda' if torch.cuda.is_available() else 'cpu';bc,dp,logs=train(steps,device);out=Path(out);out.mkdir(exist_ok=True,parents=True);torch.save({'bc':bc.state_dict(),'dp':dp.state_dict()},out/'weights.pt');denoising_sweep(bc,dp,out);return outputs(benchmark(bc,dp,backend,cases),logs,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['mujoco','kinematic'],default='mujoco');p.add_argument('--out',default='results');p.add_argument('--steps',type=int,default=1400);p.add_argument('--cases',type=int,default=16);a=p.parse_args();main(a.backend,a.out,a.steps,a.cases)
