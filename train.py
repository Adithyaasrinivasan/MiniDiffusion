import argparse
import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from minidiffusion.model import UNet
from minidiffusion.diffusion import DDPM
from minidiffusion.utils import device_for, seed_all

def main():
    p=argparse.ArgumentParser(description='Train MiniDiffusion on MNIST')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--base',type=int,default=32)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--device',default='auto')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-dir',default='data')
    p.add_argument('--out',default='outputs')
    p.add_argument('--limit',type=int,default=0,help='Use only N training examples for a quick smoke run')
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.limit<0: p.error('Invalid training settings')
    from torchvision import datasets, transforms
    seed_all(a.seed); device=device_for(a.device)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,),(0.5,))])
    train=datasets.MNIST(a.data_dir,train=True,download=True,transform=transform)
    test=datasets.MNIST(a.data_dir,train=False,download=True,transform=transform)
    if a.limit: train=Subset(train,range(min(a.limit,len(train))))
    loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=0,pin_memory=device.type=='cuda')
    val=DataLoader(Subset(test,range(min(2048,len(test)))),batch_size=a.batch_size,num_workers=0)
    model=UNet(a.base).to(device); diffusion=DDPM(a.steps).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    print(f'Device: {device}; parameters: {sum(x.numel() for x in model.parameters()):,}',flush=True)
    with (out/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['epoch','train_mse','heldout_mse'])
        for epoch in range(1,a.epochs+1):
            model.train(); total=0; count=0
            for i,(x,_) in enumerate(loader):
                x=x.to(device); opt.zero_grad(set_to_none=True)
                loss=diffusion.loss(model,x); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
                total+=loss.item()*len(x); count+=len(x)
                if i%100==0: print(f'Epoch {epoch} batch {i}/{len(loader)} loss {loss.item():.4f}',flush=True)
            model.eval(); vtotal=0; vn=0
            # Fixed validation noise and timesteps for comparable held-out loss.
            generator=torch.Generator().manual_seed(a.seed+1)
            with torch.no_grad():
                for x,_ in val:
                    t=torch.randint(a.steps,(len(x),),generator=generator).to(device)
                    noise=torch.randn(x.shape,generator=generator).to(device); x=x.to(device)
                    loss=torch.nn.functional.mse_loss(model(diffusion.q_sample(x,t,noise),t),noise)
                    vtotal+=loss.item()*len(x); vn+=len(x)
            writer.writerow([epoch,total/count,vtotal/vn]); f.flush()
            print(f'Epoch {epoch}: train={total/count:.5f}, heldout={vtotal/vn:.5f}',flush=True)
            torch.save({'model':model.state_dict(),'base':a.base,'steps':a.steps,'epoch':epoch},out/'checkpoint.pt')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out/'loss.csv').open() as f: rows=list(csv.DictReader(f))
    for key in ['train_mse','heldout_mse']: plt.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],label=key)
    plt.xlabel('Epoch'); plt.ylabel('Noise prediction MSE'); plt.legend(); plt.tight_layout(); plt.savefig(out/'loss.png',dpi=150); plt.close()

if __name__=='__main__': main()
