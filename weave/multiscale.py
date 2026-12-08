"""CAVE-only scale and factorial extensions; the frozen x4 mainline stays intact.

T: complete observed-spectrum transport; G: conditional spectral graph;
S: spatial residual analysis. Off controls retain both observation terms and
conditional diagonal precision. Direct predicts the transported center with the
same training loss and has no reconstruction solver or unused trainable heads.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from weave.model import WEAVE
from weave.operators import Observation, diagonal_condition, pcg
from .sensor import CircularGaussianDecimation


def pack(x, scale):
    if scale == 4:
        from weave.operators import phase_pack
        return phase_pack(x)
    b, c, h, w = x.shape
    if h % scale or w % scale:
        raise ValueError('unaligned phase grid')
    return x.reshape(b, c, h//scale, scale, w//scale, scale).permute(0, 1, 3, 5, 2, 4).reshape(b, scale*scale*c, h//scale, w//scale)


def cells(x, scale):
    if scale == 4:
        from weave.operators import image_cells
        return image_cells(x)
    b, c, h, w = x.shape
    return pack(x, scale).reshape(b, c, scale*scale, h//scale, w//scale).permute(0, 3, 4, 2, 1).reshape(b*(h//scale)*(w//scale), scale*scale, c)


def image(x, y, scale):
    if scale == 4:
        from weave.operators import cells_to_image
        return cells_to_image(x, y)
    b, c, h, w = y.shape
    return x.reshape(b, h, w, scale, scale, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, h*scale, w*scale)


class ScaleObservation(Observation):
    def __init__(self, spec, response):
        base = copy.deepcopy(spec)
        base['scale'] = 4
        super().__init__(base, response)
        self.scale = spec['scale']

    def operator(self, size):
        key = tuple(size)
        if key not in self._operators:
            self._operators[key] = CircularGaussianDecimation(*key, scale=self.scale,
                kernel_size=self.kernel, sigma=self.sigma, phase=self.phase)
        return self._operators[key]

    def check(self, y, m):
        if y.ndim != 4 or m.ndim != 4 or y.shape[:2] != (m.shape[0], self.channels) or m.shape[1] != self.ms_channels:
            raise ValueError('paired CAVE observations required')
        if tuple(m.shape[-2:]) != tuple(self.scale*n for n in y.shape[-2:]) or y.dtype != m.dtype or y.device != m.device:
            raise ValueError('configured scale/device/dtype differ')
        if not bool(torch.isfinite(y).all() and torch.isfinite(m).all()):
            raise ValueError('nonfinite observation')


class CaveWEAVE(WEAVE):
    def __init__(self, spec, response, *, transport=True, graph=True, spatial=True, direct=False):
        s = spec['scale']
        if s not in (2, 4, 8) or (spec['hsi_channels'], spec['msi_channels']) != (31, 3):
            raise ValueError('extension is CAVE31/3 scale2/4/8 only')
        if s != 4 and (not all((transport, graph, spatial)) or direct):
            raise ValueError('factorial controls are x4 only')
        base = copy.deepcopy(spec); base['scale'] = 4
        super().__init__(base, response)
        self.obs = ScaleObservation(spec, response)
        self.scale, self.use_transport, self.use_graph, self.use_spatial, self.direct = s, transport, graph, spatial, direct
        if s != 4:
            # Explicit dimension extension: no interpolation of trained weights.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                self.hs_encoder = nn.Sequential(nn.Conv2d(31, 48, 3, padding=1), nn.SiLU())
                self.ms_encoder = nn.Sequential(nn.Conv2d(s*s*3, 48, 1), nn.SiLU())
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                self.transport.predict = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, s*s*9, 1))
                with torch.no_grad():
                    self.transport.predict[-1].weight.mul_(.1)
                    self.transport.predict[-1].bias.mul_(.1)
                    self.transport.predict[-1].bias.reshape(s*s, 9)[:, 4].add_(4.)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                _ = torch.randn(12, 31, 3, 3)
                self.spatial.weight = nn.Conv2d(96, 12*s*s, 1)
        # Construct first, then remove inactive modules: retained x4 initial
        # tensors exactly match the full model; no dummy parameters are optimized.
        if not transport:
            del self.transport
        if not graph or direct:
            del self.graph
        if not spatial or direct:
            del self.spatial
        if direct:
            del self.diagonal_head, self.noise_head, self.lambda_logit
        self.architecture_identity = {'model': 'WEAVE_CAVE_extension', 'scale': s,
            'transport': transport, 'graph': graph and not direct, 'spatial': spatial and not direct,
            'direct_center': direct, 'PCG_steps': 0 if direct else 12,
            'parameter_count': sum(x.numel() for x in self.parameters()),
            'initialization': 'seed0; retained x4 tensors match full model; fresh scale-dependent heads'}

    def transported(self, y, j):
        b, c, h, w = y.shape; n = b*h*w; p = self.scale**2
        yy = torch.arange(-1, h+1, device=y.device).clamp(0, h-1)
        xx = torch.arange(-1, w+1, device=y.device).clamp(0, w-1)
        values = F.unfold(y.index_select(-2, yy).index_select(-1, xx), 3).reshape(b, c, 9, h, w).permute(0, 3, 4, 2, 1).reshape(n, 9, c)
        logits = self.transport.predict(j).reshape(b, p, 9, h, w).permute(0, 3, 4, 1, 2).reshape(n, p, 9)
        weights = logits.softmax(-1)
        return weights @ values, weights

    def forward(self, y, m):
        if self.scale == 4 and self.use_transport and self.use_graph and self.use_spatial and not self.direct:
            # Preserve the original autograd graph and its accumulation order.
            return WEAVE.forward(self, y, m)
        self.obs.check(y, m)
        s = self.scale; p = s*s; obs = self.obs
        b, c, h, w = y.shape; n = b*h*w; r = obs.response
        j = torch.cat((self.hs_encoder(y), self.ms_encoder(pack(m, s))), 1)
        if self.use_transport:
            mu, weights = self.transported(y, j)
            muimg = image(mu, y, s)
            aux = {'local_weight_sum_error': (weights.sum(-1)-1).abs().max()}
        else:
            muimg = F.interpolate(y, size=m.shape[-2:], mode='bilinear', align_corners=False)
            mu = cells(muimg, s); aux = {}
        if self.direct:
            return {'prediction': muimg, 'auxiliary': aux, 'method_id': 'WEAVE'}
        d = (.05+F.softplus(self.diagonal_head(j))).permute(0, 2, 3, 1).reshape(n, c)
        noise = (.01+F.softplus(self.noise_head(j))).permute(0, 2, 3, 1).reshape(n, 1, obs.ms_channels).expand(-1, p, -1)
        ni = torch.diag_embed(noise[:, 0].reciprocal()); lam = p*F.softplus(self.lambda_logit)
        if self.use_graph:
            e = self.graph.incidence
            w0 = .1*F.softplus(self.graph.edge(j)).permute(0, 2, 3, 1).reshape(n, -1)
        spatial_weights = .05*F.pixel_shuffle(self.spatial.weight(j), s).sigmoid()[..., 1:-1, 1:-1] if self.use_spatial else None

        def prior(x):
            z = cells(x, s); out = z/d[:, None]
            if self.use_graph:
                out = out+torch.einsum('npe,ne,ec->npc', torch.einsum('npc,ec->npe', z, e), w0, e)
            return image(out, y, s)

        def like(x):
            return image(torch.einsum('npm,nmk->npk', cells(x, s), ni), y[:, :obs.ms_channels], s)

        def operator(x):
            out = prior(x)+obs.rt(like(obs.r(x)))+lam*obs.ht(obs.h(x), m.shape[-2:])
            return out+self.spatial.apply(x, spatial_weights) if self.use_spatial else out

        initial, _ = diagonal_condition(mu, d, noise, cells(m, s), r)
        rhs = prior(muimg)+obs.rt(like(m))+lam*obs.ht(y, m.shape[-2:])
        if self.use_spatial:
            rhs = rhs+self.spatial.apply(muimg, spatial_weights)
        local = torch.diag_embed(d.reciprocal())+r.T@ni@r
        if self.use_graph:
            # Keep the original x4 summation order for numerical regression.
            local = torch.diag_embed(d.reciprocal())+torch.einsum('ne,ec,ed->ncd', w0, e, e)+r.T@ni@r
        if torch.is_grad_enabled() or n <= 256:
            inverse = torch.linalg.inv(local)
        else:
            inverse = torch.empty_like(local)
            for start in range(0, n, 256):
                inverse[start:start+256].copy_(torch.linalg.inv(local[start:start+256]))
        def precondition(x):
            return image(torch.einsum('npc,ncd->npd', cells(x, s), inverse), y, s)
        x = pcg(operator, rhs, image(initial, y, s), precondition, 12)
        error = operator(x)-rhs
        aux['spatial_joint_relative_residual'] = (error.square().flatten(1).sum(1)/(rhs.square().flatten(1).sum(1)+1e-20)).sqrt().max()
        return {'prediction': x, 'auxiliary': aux, 'method_id': 'WEAVE'}


def build(spec, response, variant='T1G1S1'):
    if variant == 'T1G1S1' and spec['scale'] == 4:
        return WEAVE(spec, response)
    if variant == 'direct':
        return CaveWEAVE(spec, response, direct=True)
    if len(variant) != 6 or variant[::2] != 'TGS' or any(x not in '01' for x in variant[1::2]):
        raise ValueError('explicit factorial variant required')
    t, g, s = (x == '1' for x in variant[1::2])
    return CaveWEAVE(spec, response, transport=t, graph=g, spatial=s)
