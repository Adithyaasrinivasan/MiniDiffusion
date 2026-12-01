"""DDPM forward marginal and ancestral reverse process, implemented directly."""
import torch
from torch import nn
import torch.nn.functional as F

class DDPM(nn.Module):
    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        if steps < 2 or not 0 < beta_start <= beta_end < 1:
            raise ValueError('Invalid diffusion schedule')
        self.steps = steps
        beta = torch.linspace(beta_start, beta_end, steps)
        alpha = 1 - beta
        abar = torch.cumprod(alpha, 0)
        prev = torch.cat([torch.ones(1), abar[:-1]])
        for name, value in dict(beta=beta, alpha=alpha, abar=abar,
            posterior_var=beta*(1-prev)/(1-abar),
            posterior_x0=beta*prev.sqrt()/(1-abar),
            posterior_xt=(1-prev)*alpha.sqrt()/(1-abar)).items():
            self.register_buffer(name, value)

    @staticmethod
    def extract(values, t, x):
        return values[t].reshape(t.shape[0], *([1]*(x.ndim-1)))

    def q_sample(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        a = self.extract(self.abar, t, x0)
        return a.sqrt()*x0 + (1-a).sqrt()*noise

    def loss(self, model, x0):
        t = torch.randint(self.steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def p_sample(self, model, xt, t):
        a = self.extract(self.abar, t, xt)
        x0 = ((xt - (1-a).sqrt()*model(xt,t))/a.sqrt()).clamp(-1,1)
        mean = self.extract(self.posterior_x0,t,xt)*x0 + self.extract(self.posterior_xt,t,xt)*xt
        var = self.extract(self.posterior_var,t,xt)
        mask = (t > 0).reshape(-1,1,1,1)
        return torch.where(mask, mean + var.sqrt() * torch.randn_like(xt), x0)

    @torch.no_grad()
    def sample(self, model, n=16, snapshots=8):
        if n < 1 or snapshots < 2: raise ValueError('Need n >= 1 and snapshots >= 2')
        x = torch.randn(n,1,28,28,device=self.beta.device)
        frames = [(self.steps, x[:8].cpu().clone())]
        targets = set(torch.linspace(self.steps-1,0,snapshots).round().int().tolist())
        was_training = model.training
        model.eval()
        try:
            for i in reversed(range(self.steps)):
                t = torch.full((n,),i,device=x.device,dtype=torch.long)
                x = self.p_sample(model,x,t)
                if i in targets: frames.append((i,x[:8].cpu().clone()))
        finally:
            model.train(was_training)
        return x.clamp(-1,1).cpu(), frames
