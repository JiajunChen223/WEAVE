"""Frozen observation/phase primitives; shared four-dataset geometry is x4."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .sensor import CircularGaussianDecimation

def phase_pack(x):
 b,c,h,w=x.shape
 if h%4 or w%4:raise ValueError('x4 phase grid required')
 return x.reshape(b,c,h//4,4,w//4,4).permute(0,1,3,5,2,4).reshape(b,16*c,h//4,w//4)

def phase_unpack(x):
 b,c,h,w=x.shape
 if c%16:raise ValueError('sixteen phases required')
 return x.reshape(b,c//16,4,4,h,w).permute(0,1,4,2,5,3).reshape(b,c//16,h*4,w*4)

def image_cells(x):
 b,c,H,W=x.shape;h,w=H//4,W//4
 return phase_pack(x).reshape(b,c,16,h,w).permute(0,3,4,2,1).reshape(b*h*w,16,c)

def cells_to_image(x,y):
 b,c,h,w=y.shape
 return phase_unpack(x.reshape(b,h,w,16,c).permute(0,4,3,1,2).reshape(b,16*c,h,w))

def diagonal_condition(mu,d,n,obs,r):
 matrix=torch.einsum('mc,nc,kc->nmk',r,d,r)[:,None]+torch.diag_embed(n)
 rhs=obs-torch.einsum('npc,mc->npm',mu,r)
 dual=torch.linalg.solve(matrix,rhs.unsqueeze(-1)).squeeze(-1)
 out=mu+torch.einsum('nc,mc,npm->npc',d,r,dual)
 return out,(matrix@dual.unsqueeze(-1)).squeeze(-1)-rhs

def dot(x,y):return (x*y).flatten(1).sum(1)[:,None,None,None]

def pcg(operator,rhs,x,precondition,steps=12):
 residual=rhs-operator(x);z=precondition(residual);direction=z;rz=dot(residual,z);rr0=dot(residual,residual)
 for _ in range(steps):
  ap=operator(direction);active=dot(residual,residual)>1e-12*rr0.clamp_min(1e-30)
  alpha=torch.where(active,rz/dot(direction,ap).clamp_min(1e-30),torch.zeros_like(rz))
  x=x+alpha*direction;residual=residual-alpha*ap;z=precondition(residual);next_rz=dot(residual,z)
  beta=torch.where(active,next_rz/rz.clamp_min(1e-30),torch.zeros_like(rz))
  direction=z+beta*direction;rz=next_rz
 return x

class Observation(nn.Module):
 def __init__(self,spec,response):
  super().__init__();r=torch.as_tensor(response,dtype=torch.float32).clone();c,k=spec['hsi_channels'],spec['msi_channels']
  if r.shape!=(k,c) or not bool(torch.isfinite(r).all()) or bool((r<0).any()) or not torch.allclose(r.sum(1),torch.ones(k),atol=2e-5,rtol=0):raise ValueError('frozen nonnegative row-normalized response required')
  if spec['scale']!=4:raise ValueError('WEAVE paper is x4 only')
  self.register_buffer('response',r);self.register_buffer('bands',torch.arange(c));self.channels=c;self.ms_channels=k;self.scale=4
  conf=spec['observation'];self.kernel=conf['kernel_size'];self.sigma=float(conf['sigma']);self.phase=tuple(conf['phase']);self._operators={}
  if conf['boundary']!='circular' or conf['spatial_decimation']!='point':raise ValueError('frozen circular/point sensor required')
 def operator(self,size):
  key=tuple(size)
  if key not in self._operators:self._operators[key]=CircularGaussianDecimation(*key,scale=4,kernel_size=self.kernel,sigma=self.sigma,phase=self.phase)
  return self._operators[key]
 def h(self,x):return self.operator(tuple(x.shape[-2:])).torch_forward(x)
 def ht(self,y,size):return self.operator(size).torch_adjoint(y)
 def r(self,x):return torch.einsum('mc,bchw->bmhw',self.response,x)
 def rt(self,x):return torch.einsum('mc,bmhw->bchw',self.response,x)
 def check(self,y,m):
  if y.ndim!=4 or m.ndim!=4 or y.shape[0]!=m.shape[0] or y.shape[1]!=self.channels or m.shape[1]!=self.ms_channels:raise ValueError('configured paired NCHW observations required')
  if tuple(m.shape[-2:])!=tuple(4*n for n in y.shape[-2:]) or y.dtype!=m.dtype or y.device!=m.device:raise ValueError('x4 paired native grids and matching precision required')
  if not bool(torch.isfinite(y).all() and torch.isfinite(m).all()):raise ValueError('finite observations required')
