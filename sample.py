import argparse
from pathlib import Path
import torch
from minidiffusion.model import UNet
from minidiffusion.diffusion import DDPM
from minidiffusion.utils import device_for, seed_all, save_grid, save_trajectory

def main():
    p=argparse.ArgumentParser(description='Generate new MNIST-like digits from Gaussian noise')
    p.add_argument('--checkpoint',default='outputs/checkpoint.pt'); p.add_argument('--n',type=int,default=16)
    p.add_argument('--device',default='auto'); p.add_argument('--seed',type=int,default=123)
    p.add_argument('--out',default='outputs'); p.add_argument('--snapshots',type=int,default=8)
    a=p.parse_args(); seed_all(a.seed); device=device_for(a.device)
    ckpt=torch.load(a.checkpoint,map_location=device,weights_only=True)
    model=UNet(ckpt['base']).to(device); model.load_state_dict(ckpt['model'])
    diffusion=DDPM(ckpt['steps']).to(device)
    images,frames=diffusion.sample(model,a.n,a.snapshots)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    save_grid(images,out/'generated.png'); save_trajectory(frames,out/'denoising.png')
    print(f'Wrote {out}/generated.png and {out}/denoising.png')

if __name__=='__main__': main()
