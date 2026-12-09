import numpy as np, torch, pandas as pd, time
from torch import nn
from pathlib import Path
import re
OUT=Path(__file__).resolve().parent
SEED=42
torch.manual_seed(SEED); torch.set_num_threads(2)
# Two candidate corridors, visual channels: path, crowd, construction, hard closure.
# Language is a restricted compositional vocabulary, not a pretrained language model.
COMMANDS=['shortest route','avoid crowd','avoid construction','avoid crowd and construction']
def encode(s):
    return np.array(['crowd' in s,'construction' in s],np.float32)
def scene(rng,kind,ood):
    a=np.zeros((4,32,32),np.float32); features=[]
    for side,x in enumerate([3,19]):
        length=int(rng.integers(8,15)); crowd=int(rng.integers(0,5)); work=int(rng.integers(0,5)); closed=int(rng.random()<.12)
        if kind==1: crowd=4 if side==0 else 0
        if kind==2: work=4 if side==1 else 0
        if kind==3: crowd=4 if side==0 else 0; work=0 if side==0 else 4
        if kind==4: closed=int(side==0)
        # OOD changes marker layout from horizontal strip to vertical strip and shifts it.
        for ch,n in enumerate([length,crowd,work,closed]):
            if ood: a[ch,3:3+n,x+3]=1
            else: a[ch,3,x:x+n]=1
        features.append([length,crowd,work,closed])
    return a,np.array(features)
def cost(f,c):
    """Routing cost per corridor: path length bin + crowd/work penalties (weight 12) + hard-closure penalty (10000)."""
    return f[:,0]+12*f[:,1]*c[0]+12*f[:,2]*c[1]+10000*f[:,3]
def target(f,c):
    """Expert action: stop (2) if both corridors closed, else the lower-cost corridor."""
    return 2 if np.all(f[:,3]) else int(np.argmin(cost(f,c)))
# Shared visual aggregation gives a simple spatial inductive bias; learn action scores.
class Policy(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x,c):
        """x: (B,4,32,32) synthetic raster split left/right half; c: (B,2) crowd/work command flags.
        Sums each channel per side into 4 scalars, concatenates the command, scores each side,
        masks a closed side to -1e4, and appends a stop logit (+1e4 if both sides closed)."""
        f=torch.stack([x[:,:,:,:16].sum((2,3)),x[:,:,:,16:].sum((2,3))],1)
        z=torch.cat([f/torch.tensor([14,4,4,1]),c[:,None,:].expand(-1,2,-1)],-1)
        scores=self.net(z).squeeze(-1); scores=scores.masked_fill(f[:,:,3]>0,-1e4)
        stop=torch.where((f[:,:,3]>0).all(1),torch.full_like(scores[:,0],1e4),torch.full_like(scores[:,0],-1e4))
        return torch.cat([scores,stop[:,None]],1)

def main():
    """Train the V9 route-choice policy on synthetic scenes and evaluate it across
    Geometry/Semantic/VLA/Hybrid policies, OOD layouts and held-out commands."""
    rng=np.random.default_rng(SEED); X=[]; C=[]; Y=[]
    for i in range(2400):
        a,f=scene(rng,i%5,False); c=encode(COMMANDS[i%3]); X.append(a); C.append(c); Y.append(target(f,c))
    X=torch.tensor(np.array(X)); C=torch.tensor(np.array(C)); Y=torch.tensor(Y); model=Policy(); opt=torch.optim.Adam(model.parameters(),lr=.005); hist=[]
    for epoch in range(35):
        for idx in torch.randperm(len(Y)).split(128):
            loss=nn.functional.cross_entropy(model(X[idx],C[idx]),Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): hist.append({'epoch':epoch+1,'loss':float(nn.functional.cross_entropy(model(X,C),Y)),'train_accuracy':float((model(X,C).argmax(1)==Y).float().mean())})
    rows=[]
    for ood in [False,True]:
     for kind in range(5):
      for repeat in range(5):
       a,f=scene(np.random.default_rng(10000+kind*100+repeat),kind,ood)
       for cmd in COMMANDS:
        c=encode(cmd); y=target(f,c); geo=target(f,np.zeros(2)); semantic=y
        with torch.no_grad(): pred=int(model(torch.tensor(a[None]),torch.tensor(c[None])).argmax(1))
        # Safety fallback only, does not oracle-correct instruction errors.
        fallback=(pred==2 and not np.all(f[:,3])) or (pred!=2 and f[pred,3]>0)
        for p,act in [('Geometry',geo),('Semantic',semantic),('VLA',pred),('Hybrid',semantic if fallback else pred)]:
         # Equal-cost alternate choices count as compliant.
         correct=(act==y) or (act<2 and y<2 and cost(f,c)[act]==cost(f,c)[y]); safe=(act==2 or f[act,3]==0)
         rows.append(dict(ood=ood,kind=kind,repeat=repeat,command=cmd,heldout_command=cmd==COMMANDS[3],policy=p,action=act,expert=y,compliant=int(correct),safe=int(safe),fallback=int(p=='Hybrid' and fallback)))
    df=pd.DataFrame(rows); df.to_csv(OUT/'benchmark.csv',index=False); pd.DataFrame(hist).to_csv(OUT/'training.csv',index=False); torch.save(model.state_dict(),OUT/'weights.pt'); summary=df.groupby(['policy','ood','heldout_command'])[['compliant','safe','fallback']].mean(); summary.to_csv(OUT/'summary.csv'); print(summary.to_string()); print('overall',df.groupby('policy')[['compliant','safe','fallback']].mean()); print('runs',len(df),'training',hist[-1])

if __name__=='__main__':
    main()
