import json, numpy as np, torch
from torch import nn
from pathlib import Path
import adaptive_delivery as a
COMMANDS=['go to the goal','go around on the left','go around on the right','wait here']
VOCAB={w:i+1 for i,w in enumerate(sorted(set(' '.join(COMMANDS).split())))}
def rgb(o):
 x,y=np.meshgrid(np.linspace(-3,3,32),np.linspace(4.5,-.5,32));cx,cy,w,h=o;im=np.full((3,32,32),.12,np.float32);im[:,(abs(x-cx)<=w)&(abs(y-cy)<=h)]=np.array([.8,.45,.25])[:,None];im[:,x*x+(y-4)**2<.12]=np.array([.1,.8,.2])[:,None];im[:,x*x+y*y<.12]=np.array([.1,.3,.9])[:,None];return im
def tokens(s):
 if s not in COMMANDS:raise ValueError('Unsupported command')
 v=[VOCAB[w] for w in s.split()];return v+[0]*(6-len(v))
class VLA(nn.Module):
 def __init__(self):
  super().__init__();self.vision=nn.Sequential(nn.Conv2d(3,8,3,2,1),nn.SiLU(),nn.Conv2d(8,16,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(1024,48),nn.SiLU());self.lang=nn.Embedding(len(VOCAB)+1,12,padding_idx=0);self.cond=nn.Sequential(nn.Linear(120,64),nn.SiLU());self.head=nn.Sequential(nn.Linear(112,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,32))
 def encode(self,img,tok):return self.cond(torch.cat([self.vision(img),self.lang(tok).flatten(1)],1))
 def forward(self,x,c,t):
  z=t.float()[:,None]/(a.T-1)*torch.arange(1,9,device=x.device)*torch.pi;return self.head(torch.cat([x,c,z.sin(),z.cos()],1))
def tensors(o,cmd,dev):return torch.tensor(np.stack([rgb(q) for q in o]),device=dev),torch.tensor([tokens(c) for c in cmd],device=dev)
def train(steps=1800,device='cpu'):
 torch.manual_seed(71);torch.set_num_threads(2);rng=np.random.default_rng(71);obs=[];cmd=[];ys=[]
 for i in range(800):
  o=a.scene(rng)
  for k,s in [(0,-1),(0,1),(1,-1),(2,1),(3,0)]:
   obs.append(o);cmd.append(COMMANDS[k]);ys.append((a.expert(o,s,rng.uniform(-.08,.08)) if s else np.zeros((16,2),np.float32)).reshape(-1)/4)
 I,L=tensors(obs,cmd,device);Y=torch.tensor(np.stack(ys),device=device);m=VLA().to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001);ab=a.schedule(device);logs=[]
 for i in range(steps):
  idx=torch.randint(len(Y),(96,),device=device);y=Y[idx];t=torch.randint(a.T,(len(idx),),device=device);al=ab[t,None];x=al.sqrt()*y+(1-al).sqrt()*torch.randn_like(y);pred=m(x,m.encode(I[idx],L[idx]),t);loss=(pred-y).square().mean();opt.zero_grad();loss.backward();opt.step()
  if i%100==0 or i==steps-1:logs.append({'step':i+1,'loss':float(loss.detach())})
 return m.eval(),logs
@torch.no_grad()
def sample(m,o,cmd,n=16,steps=8,seed=0,blank=False):
 dev=next(m.parameters()).device;I,L=tensors([o],[cmd],dev);c=m.encode(I*0 if blank else I,L).repeat(n,1);x=torch.randn(n,32,device=dev,generator=torch.Generator(device=dev).manual_seed(seed));ab=a.schedule(dev);ts=np.unique(np.rint(np.linspace(0,a.T-1,steps)).astype(int))[::-1]
 for j,t in enumerate(ts):
  clean=m(x,c,torch.full((n,),int(t),device=dev,dtype=torch.long));al=ab[t];eps=(x-al.sqrt()*clean)/(1-al).sqrt()
  if j+1<len(ts):nxt=ab[ts[j+1]];x=nxt.sqrt()*clean+(1-nxt).sqrt()*eps
  else:x=clean
 return x.cpu().numpy().reshape(n,16,2)*4
def evaluate(m,out):
 rng=np.random.default_rng(555);rows=[]
 for i in range(32):
  o=a.scene(rng,True)
  for j,cmd in enumerate(COMMANDS):
   for blank in (False,True):
    p=sample(m,o,cmd,seed=700+i,blank=blank);valid=[a.valid(q,o) for q in p];correct=[(a.side_of(q)==('L' if j==1 else 'R')) if j in (1,2) else (np.max(np.linalg.norm(q,axis=1))<.20 if j==3 else True) for q in p];ok=[c and (v if j!=3 else True) for c,v in zip(correct,valid)];rows.append(dict(command=cmd,blank=blank,ok=float(np.mean(ok)),follow=float(np.mean(correct))))
 summary={c:{'rgb':float(np.mean([r['ok'] for r in rows if r['command']==c and not r['blank']])), 'blank':float(np.mean([r['ok'] for r in rows if r['command']==c and r['blank']])), 'follow':float(np.mean([r['follow'] for r in rows if r['command']==c and not r['blank']]))} for c in COMMANDS};print(summary);(Path(out)/'condition_summary.json').write_text(json.dumps(summary,indent=2));return summary
def run_case(m,o,blocked,pref,memory,backend,seed):
 orig=a.choose
 def choose(_dp,obs,preferred,excluded,seed):
  allowed=[s for s in (preferred,'R' if preferred=='L' else 'L') if s not in excluded]
  if not allowed:return None
  cmd=COMMANDS[1 if allowed[0]=='L' else 2];pp=[p for p in sample(m,obs,cmd,seed=seed) if a.valid(p,obs) and a.side_of(p)==allowed[0]]
  return min(pp,key=lambda p:np.linalg.norm(np.diff(np.vstack([[0,0],p]),axis=0),axis=1).sum()) if pp else None
 a.choose=choose
 try:r=a.run_case(o,blocked,pref,'Diffusion+Memory' if memory else 'Diffusion',None,None,backend,seed)
 finally:a.choose=orig
 r['mode']='VLA+Memory' if memory else 'VLA';return r
def demo(m,backend='mujoco',n=16,out='vla_results',scene_override=None):
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle,Circle
 from matplotlib.animation import FuncAnimation,PillowWriter
 import csv
 out=Path(out);out.mkdir(exist_ok=True,parents=True);rng=np.random.default_rng(901);rows=[]
 for i in range(n):
  o=a.scene(rng,True);pref='L' if i%2==0 else 'R';other='R' if pref=='L' else 'L';blocked=[[],[pref],[other],['L','R']][(i//2)%4]
  if scene_override is not None:o,blocked,pref=scene_override
  for mem in (False,True):
   r=run_case(m,o,blocked,pref,mem,backend,1000+i*10);r['case']=i;rows.append(r)
 cols=[k for k in rows[0] if k not in ('trace','events')]
 with (out/'benchmark.csv').open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader();wr.writerows({k:r[k] for k in cols} for r in rows)
 summary={mode:{k:float(np.mean([r[k] for r in rows if r['mode']==mode])) for k in ('success','repeated','intervention','seconds')} for mode in ('VLA','VLA+Memory')};print(summary);(out/'mission_summary.json').write_text(json.dumps({'backend':backend,'metrics':summary},indent=2))
 chosen=[r for r in rows if r['case']==min(2,n-1)];fig,axs=plt.subplots(1,2,figsize=(8,5));lines=[];dots=[]
 for ax,r in zip(axs,chosen):
  cx,cy,w,h=r['obs'];ax.add_patch(Rectangle((cx-w,cy-h),2*w,2*h,color='#a28465'))
  for s in r['blocked']:
   x=cx+(-1 if s=='L' else 1)*(w+.83);ax.add_patch(Rectangle((x-.52,cy-.20),1.04,.40,color='#bc5b52'))
  ax.set(xlim=(-2.7,2.7),ylim=(-2.4,4.5),aspect='equal',title=r['mode']);ax.scatter(0,4,c='green',marker='*');l,=ax.plot([],[],color='#215e9a');d=Circle((0,-2),.2,color='#215e9a');ax.add_patch(d);lines.append(l);dots.append(d)
 def update(f):
  for r,l,d in zip(chosen,lines,dots):
   p=r['trace'];i=min(f*12,len(p)-1);l.set_data(p[:i+1,0],p[:i+1,1]);d.center=p[i]
  return lines+dots
 frames=max(len(r['trace']) for r in chosen)//12+2;fig.suptitle(backend+' | example scenario');fig.tight_layout();update(frames);fig.savefig(out/'trajectories.png',dpi=140);FuncAnimation(fig,update,frames=frames,interval=100).save(out/'demo.gif',writer=PillowWriter(fps=10));plt.close(fig);return summary
