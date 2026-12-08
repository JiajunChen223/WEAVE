"""WEAVE mainline: observed-spectrum transport, graph precision, joint solve.

Only the accepted C5B-05 mechanism is present. Other candidate architectures
are intentionally not registered here. CAVE historical checkpoint mapping is
explicit, while 102/128 bands are a separately identified parameterization.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .operators import Observation,phase_pack,image_cells,cells_to_image,diagonal_condition,pcg

class SpectralTransport(nn.Module):
 def __init__(self):
  super().__init__();self.predict=nn.Sequential(nn.Conv2d(96,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16*9,1))
  with torch.no_grad():
   self.predict[-1].weight.mul_(.1);self.predict[-1].bias.mul_(.1)
   self.predict[-1].bias.reshape(16,9)[:,4].add_(4.)
 def forward(self,y,j):
  b,c,h,w=y.shape;n=b*h*w
  yy=torch.arange(-1,h+1,device=y.device).clamp(0,h-1);xx=torch.arange(-1,w+1,device=y.device).clamp(0,w-1)
  values=F.unfold(y.index_select(-2,yy).index_select(-1,xx),3).reshape(b,c,9,h,w).permute(0,3,4,2,1).reshape(n,9,c)
  hidden=self.predict[:2](j);logits=self.predict[2](hidden).reshape(b,16,9,h,w).permute(0,3,4,1,2).reshape(n,16,9)
  weights=logits.softmax(-1)
  return weights@values,weights

class SpectralGraph(nn.Module):
 def __init__(self,channels):
  super().__init__();edges=[(i,i+1) for i in range(channels-1)]+[(i,i+4) for i in range(0,channels-4,3)]
  incidence=torch.zeros(len(edges),channels)
  for k,(i,j) in enumerate(edges):incidence[k,i]=1;incidence[k,j]=-1
  self.register_buffer('incidence',incidence);self.edge=nn.Conv2d(96,len(edges),1)
  with torch.no_grad():self.edge.weight.mul_(.1);self.edge.bias.fill_(-2.)

class SpatialAnalysis(nn.Module):
 def __init__(self,channels):
  super().__init__();self.filters=nn.Parameter(torch.randn(12,channels,3,3)*.03);self.weight=nn.Conv2d(96,12*16,1)
 def kernel(self):
  kernel=self.filters-self.filters.mean((-2,-1),keepdim=True)
  return kernel/kernel.flatten(1).norm(dim=1).clamp_min(1e-6)[:,None,None,None]
 def weights(self,j):return .05*F.pixel_shuffle(self.weight(j),4).sigmoid()[...,1:-1,1:-1]
 def apply(self,x,weight):
  kernel=self.kernel();return F.conv_transpose2d(weight*F.conv2d(x,kernel),kernel)

def initialize_heads(model):
 """Replay the accepted untrained seed0 mapping, not a trained checkpoint.

 Temporary legacy-sized heads reproduce its RNG ordering, then are discarded.
 Only the retained WEAVE heads are registered and optimized.
 """
 c,k=model.obs.channels,model.obs.ms_channels
 with torch.random.fork_rng(devices=[]):
  torch.random.default_generator.manual_seed(0)
  hs=nn.Sequential(nn.Conv2d(c,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,1),nn.SiLU())
  ms=nn.Sequential(nn.Conv2d(16*k,48,1),nn.SiLU(),nn.Conv2d(48,48,1),nn.SiLU())
  _=nn.Conv2d(144,16*c,1);diag=nn.Conv2d(144,c,1)
  _=nn.Conv2d(144,c*4,1);_=nn.Conv2d(144,16*4,1);noise=nn.Conv2d(144,16*k,1)
  with torch.no_grad():
   model.hs_encoder[0].load_state_dict(hs[0].state_dict());model.ms_encoder[0].load_state_dict(ms[0].state_dict())
   model.diagonal_head.weight.copy_(diag.weight[:,:96]);model.diagonal_head.bias.copy_(diag.bias)
   model.noise_head.weight.copy_(noise.weight[:,:96].reshape(k,16,96,1,1).mean(1));model.noise_head.bias.copy_(noise.bias.reshape(k,16).mean(1))

class WEAVE(nn.Module):
 method_id='WEAVE'
 def __init__(self,spec,response):
  super().__init__();self.obs=Observation(spec,response);c,k=self.obs.channels,self.obs.ms_channels
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(0)
   self.hs_encoder=nn.Sequential(nn.Conv2d(c,48,3,padding=1),nn.SiLU());self.ms_encoder=nn.Sequential(nn.Conv2d(16*k,48,1),nn.SiLU())
   self.diagonal_head=nn.Conv2d(96,c,1);self.noise_head=nn.Conv2d(96,k,1)
  initialize_heads(self)
  self.lambda_logit=nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
  for name,constructor in (('graph',lambda:SpectralGraph(c)),('transport',SpectralTransport),('spatial',lambda:SpatialAnalysis(c))):
   with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(0);setattr(self,name,constructor())
  self.architecture_identity={'model':'WEAVE','historical_architecture':'C5B-05','hsi_channels':c,'msi_channels':k,'scale':4,
   'PCG_steps':12,'parameter_count':sum(p.numel() for p in self.parameters()),'initialization':'fresh_seed0_historical_head_mapping',
   'geometry_status':'CAVE equivalence requires migration gate' if (c,k)==(31,3) else 'explicit_channel_parameterization_pending_real_runtime_gate'}
 def forward(self,y,m):
  self.obs.check(y,m);obs=self.obs;b,c,h,w=y.shape;n=b*h*w;r=obs.response
  j=torch.cat((self.hs_encoder(y),self.ms_encoder(phase_pack(m))),1)
  d=(.05+F.softplus(self.diagonal_head(j))).permute(0,2,3,1).reshape(n,c)
  noise=(.01+F.softplus(self.noise_head(j))).permute(0,2,3,1).reshape(n,1,self.obs.ms_channels).expand(-1,16,-1)
  mu,weights=self.transport(y,j);aux={'local_weight_sum_error':(weights.sum(-1)-1).abs().max()}
  e=self.graph.incidence;w0=.1*F.softplus(self.graph.edge(j)).permute(0,2,3,1).reshape(n,-1)
  muimg=cells_to_image(mu,y);ni=torch.diag_embed(noise[:,0].reciprocal());lam=16*F.softplus(self.lambda_logit)
  spatial_weights=self.spatial.weights(j)
  def prior(x):
   z=image_cells(x);out=z/d[:,None]
   out=out+torch.einsum('npe,ne,ec->npc',torch.einsum('npc,ec->npe',z,e),w0,e)
   return cells_to_image(out,y)
  def like(x):return cells_to_image(torch.einsum('npm,nmk->npk',image_cells(x),ni),y[:,:self.obs.ms_channels])
  def operator(x):
   out=prior(x)+obs.rt(like(obs.r(x)))+lam*obs.ht(obs.h(x),m.shape[-2:])
   return out+self.spatial.apply(x,spatial_weights)
  initial,_=diagonal_condition(mu,d,noise,image_cells(m),r)
  rhs=prior(muimg)+obs.rt(like(m))+lam*obs.ht(y,m.shape[-2:])
  rhs=rhs+self.spatial.apply(muimg,spatial_weights)
  local=torch.diag_embed(d.reciprocal())+torch.einsum('ne,ec,ed->ncd',w0,e,e)+r.T@ni@r
  if torch.is_grad_enabled() or local.shape[0]<=256:
   inverse=torch.linalg.inv(local)
  else:
   # Each pixel has an independent CxC preconditioner. Bound CUDA inverse
   # workspace without tiling the image or changing the global PCG system.
   inverse=torch.empty_like(local)
   for start in range(0,local.shape[0],256):
    inverse[start:start+256].copy_(torch.linalg.inv(local[start:start+256]))
  del local
  def precondition(x):return cells_to_image(torch.einsum('npc,ncd->npd',image_cells(x),inverse),y)
  x=pcg(operator,rhs,cells_to_image(initial,y),precondition,12)
  error=operator(x)-rhs;relative=(error.square().flatten(1).sum(1)/(rhs.square().flatten(1).sum(1)+1e-20)).sqrt().max()
  aux.update(spatial_joint_relative_residual=relative,spatial_joint_steps=y.new_tensor(12.))
  return {'prediction':x,'auxiliary':aux,'method_id':'WEAVE'}
 def training_loss(self,y,m,target):
  out=self(y,m);prediction=out['prediction'];obs=self.obs
  value=F.l1_loss(prediction,target)+.1*(F.l1_loss(obs.h(prediction),y)+F.l1_loss(obs.r(prediction),m))
  return value,out

def build_model(spec,response):return WEAVE(spec,response)

def historical_state_mapping():
 base='route.parent.parent.parent.parent.'
 return {'obs.response':'obs.response','obs.bands':'obs.bands',
  **{base+'hs_canonical.'+s:'hs_encoder.'+s for s in ('0.weight','0.bias')},
  **{base+'ms_canonical.'+s:'ms_encoder.'+s for s in ('0.weight','0.bias')},
  **{base+'diagonal_field.'+s:'diagonal_head.'+s for s in ('weight','bias')},
  **{base+'noise_field.'+s:'noise_head.'+s for s in ('weight','bias')},
  'route.parent.parent.parent.mechanism.lambda_logit':'lambda_logit',
  **{'route.parent.parent.addition.'+s:'graph.'+s for s in ('incidence','edge.weight','edge.bias')},
  **{'route.parent.addition.'+s:'transport.'+s for s in ('predict.0.weight','predict.0.bias','predict.2.weight','predict.2.bias')},
  **{'route.refinement.'+s:'spatial.'+s for s in ('filters','weight.weight','weight.bias')}}
