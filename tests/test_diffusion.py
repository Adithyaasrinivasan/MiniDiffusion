import torch
from minidiffusion.model import UNet
from minidiffusion.diffusion import DDPM

torch.set_num_threads(1)

def test_schedule():
    d=DDPM(1000)
    assert torch.all(d.abar[1:]<d.abar[:-1])
    assert d.abar[-1]<0.001
    assert d.posterior_var[0]==0

def test_forward_formula():
    d=DDPM(10); x=torch.ones(2,1,28,28); n=torch.zeros_like(x); t=torch.tensor([0,9])
    assert torch.allclose(d.q_sample(x,t,n),d.abar[t].sqrt()[:,None,None,None]*x)

def test_training_step():
    m=UNet(8); d=DDPM(10); x=torch.randn(2,1,28,28)
    assert m(x,torch.tensor([0,9])).shape==x.shape
    opt=torch.optim.AdamW(m.parameters()); before=m.out.weight.detach().clone()
    loss=d.loss(m,x); assert torch.isfinite(loss); loss.backward(); opt.step()
    assert not torch.equal(before,m.out.weight)

def test_reverse():
    m=UNet(8); d=DDPM(4); x=torch.randn(2,1,28,28); t=torch.zeros(2,dtype=torch.long)
    assert torch.equal(d.p_sample(m,x,t),d.p_sample(m,x,t))
    images,frames=d.sample(m,2,3)
    assert images.shape==(2,1,28,28) and torch.isfinite(images).all()
    assert frames[0][0]==4 and frames[-1][0]==0
    assert images.min()>=-1 and images.max()<=1
