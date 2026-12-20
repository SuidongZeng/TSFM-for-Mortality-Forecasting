import numpy as np
from scipy.interpolate import BSpline

D = 1280

def initialize(country_names, seed=42):
    vocab = sorted(set(country_names))
    assert len(vocab) > 0
    rng = np.random.Generator(np.random.PCG64(seed))
    def weight(n):
        return rng.normal(0.0, 0.02, (n, D)).astype(np.float32)
    WA, WR, WG = weight(13), weight(len(vocab)), weight(2)
    knots = [0]*4 + list(range(10, 100, 10)) + [100]*4
    A = BSpline.design_matrix(
        np.arange(101), knots, 3, extrapolate=False
    ).toarray().astype(np.float32)
    omega = 10000.0 ** (-2.0 * np.arange(640, dtype=np.float64) / D)
    phase = np.arange(-299, 31, dtype=np.float64)[:, None] * omega
    P = np.empty((330, D), dtype=np.float32)
    P[:, 0::2] = np.sin(phase)
    P[:, 1::2] = np.cos(phase)
    return vocab, (A, WA, WR, WG, P)


import torch
from torch import nn
from contextlib import contextmanager

class DemographicSupplement(nn.Module):
    def __init__(self, n_countries, scale=0.01):
        super().__init__()
        self.scale = scale
        for name, rows in [('A',101), ('WA',13), ('WR',n_countries),
                           ('WG',2), ('P',330)]:
            cols = 13 if name == 'A' else 1280
            if name in ('WA','WR','WG'):
                self.register_parameter(name, nn.Parameter(torch.zeros(rows, cols)))
            else:
                self.register_buffer(name, torch.zeros(rows, cols))
        self.ready = False

    def restore(self, state):
        self.load_state_dict(state, strict=True)
        self.ready = True
        return self

    def forward(self, z, *, ages, country, sex, lengths, horizons, years_rel):
        if self.scale == 0:
            return z
        if not self.ready or z.ndim != 4 or z.shape[-1] != 1280:
            raise ValueError('Load tables and check [B,V,N,1280]')
        B, V, N, _ = z.shape
        if self.P.device != z.device:
            raise ValueError('Move supplement to the embedding device')
        def ids(a, shape, low, high):
            t = torch.as_tensor(a, device=z.device)
            if (tuple(t.shape) != shape or t.dtype not in (torch.int32, torch.int64)
                    or bool(((t < low) | (t > high)).any())):
                raise ValueError('Invalid metadata or batch layout')
            return t.long()
        x = ids(ages, (B,V), -1, 100)  # -1 is a non-target variable
        r = ids(country, (B,), 0, len(self.WR)-1)
        g = ids(sex, (B,), 0, 1)
        L = ids(lengths, (B,), 1, 200)[:,None]
        H = ids(horizons, (B,), 1, 30)[:,None]
        u = ids(years_rel, (B,N), -1000000, 1000000)
        valid = (u >= 1-L) & (u <= H)
        safe_u = torch.where(valid, u, 0)
        def rms(a):
            return a.square().mean(-1, keepdim=True).sqrt()
        def norm(a):
            return a / rms(a).clamp_min(1e-8)
        with torch.autocast(device_type=z.device.type, enabled=False):
            idx = safe_u[:,None,:] - x.clamp_min(0)[:,:,None] + 299
            cohort = self.P[idx].float()
            age = (self.A.float() @ self.WA.float())[x.clamp_min(0)]
            static = (norm(age) + norm(self.WR[r].float())[:,None,:]
                      + norm(self.WG[g].float())[:,None,:])
            U = (static[:,:,None,:] + norm(cohort)) * 0.25
            active = (x[:,:,None] >= 0) & valid[:,None,:]
            z32 = z.float()
            delta = self.scale * rms(z32) * norm(U)
            return torch.where(active[...,None], (z32+delta).to(z.dtype), z)

@contextmanager
def attach_after(original_layer, supplement, metadata_for_call):
    # original_layer remains the same object. No extra model input arguments.
    def after(layer, args, output):
        return supplement(output, **metadata_for_call(output))
    handle = original_layer.register_forward_hook(after)
    try:
        yield
    finally:
        handle.remove()

def create_supplement(countries, device, seed=42):
    vocab, arrays = initialize(countries, seed)
    state = dict(zip(('A','WA','WR','WG','P'), map(torch.from_numpy, arrays)))
    supplement = DemographicSupplement(len(vocab)).restore(state).to(device)
    return vocab, supplement

def run_with_supplement(core, run_original, supplement, metadata_for_call):
    with attach_after(core.pre_transformer_resblock, supplement, metadata_for_call):
        return run_original()

# One sample, three age channels, 71 annual tokens.
meta = dict(ages=[[0,50,80]], country=[0], sex=[1],
            lengths=[71], horizons=[30], years_rel=[list(range(-70,1))])
# result = run_with_supplement(core, run_original, supplement, lambda z: meta)
# torch.save(dict(vocab=vocab, state=supplement.state_dict()), path)
# ckpt = torch.load(path, map_location='cpu', weights_only=True)
# supplement = DemographicSupplement(len(ckpt['vocab'])).restore(ckpt['state']).to(device)

