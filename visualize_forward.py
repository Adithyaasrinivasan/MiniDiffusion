import argparse
from pathlib import Path
import torch
from minidiffusion.diffusion import DDPM
from minidiffusion.utils import seed_all

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=1000); p.add_argument('--out',default='outputs'); a=p.parse_args()
    from torchvision import datasets, transforms
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seed_all(42)
    ds=datasets.MNIST('data',train=False,download=True,transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.5,),(.5,))]))
    x=ds[0][0].unsqueeze(0); d=DDPM(a.steps); noise=torch.randn_like(x)
    ts=torch.linspace(0,a.steps-1,7).round().long().tolist()
    fig,axes=plt.subplots(1,8,figsize=(12,2))
    for ax,t in zip(axes,[-1]+ts):
        y=x if t==-1 else d.q_sample(x,torch.tensor([t]),noise)
        ax.imshow(y[0,0].clamp(-1,1),cmap='gray',vmin=-1,vmax=1); ax.set_title('Clean' if t==-1 else f't={t+1}'); ax.axis('off')
    out=Path(a.out); out.mkdir(exist_ok=True,parents=True); fig.tight_layout(); fig.savefig(out/'forward.png',dpi=150); plt.close(fig)

if __name__=='__main__': main()
