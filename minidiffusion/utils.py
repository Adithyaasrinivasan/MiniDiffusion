import random
from pathlib import Path
import torch

def device_for(name='auto'):
    return torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if name=='auto' else name)

def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_grid(images, path, title='Generated samples'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import math
    cols = min(8,len(images)); rows = math.ceil(len(images)/cols)
    fig, axes = plt.subplots(rows,cols,figsize=(cols*1.4,rows*1.4),squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i<len(images): ax.imshow(images[i,0].clamp(-1,1),cmap='gray',vmin=-1,vmax=1)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def save_trajectory(frames,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=len(frames[0][1]); cols=len(frames)
    fig,axes=plt.subplots(rows,cols,figsize=(cols*1.45,rows*1.4),squeeze=False)
    for j,(t,images) in enumerate(frames):
        for i in range(rows):
            ax=axes[i,j]; ax.imshow(images[i,0].clamp(-1,1),cmap='gray',vmin=-1,vmax=1); ax.axis('off')
            if i==0: ax.set_title(f't = {t}')
    fig.suptitle('Reverse diffusion: noise to digits'); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)
