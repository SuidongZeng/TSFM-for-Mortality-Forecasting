import math

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn


REPEATS = 10
BATCH = 32


def clusters(panels, first, cutoff):
    """Use training-only changes in the two paper life-table statistics."""
    changes = []
    for panel, begin in zip(panels, first, strict=True):
        endpoints = panel[[max(first) - begin, cutoff - begin]]
        q = endpoints / (1 + endpoints / 2)
        survival = np.cumprod(1 - q, axis=1)
        before = np.column_stack((np.ones(2), survival[:, :-1]))
        lifetime = (before * (1 - q / 2)).sum(axis=1)
        age = np.arange(panel.shape[1])
        sd = np.sqrt((before * q * (age - lifetime[:, None]) ** 2).sum(axis=1)
                     + survival[:, -1] * (len(age) - lifetime) ** 2)
        changes.append([lifetime[1] - lifetime[0], sd[1] - sd[0]])
    labels = KMeans(n_clusters=3, n_init=50, random_state=0).fit_predict(changes)
    assert len(set(labels)) == 3
    return labels, changes


class MT3(nn.Module):
    """Independent initializations on axis 0, country-specific branches on axis 1."""

    def __init__(self, ages, labels, device):
        super().__init__()
        self.p = len(labels)
        self.register_buffer("cluster", torch.as_tensor(labels, dtype=torch.long))
        self.register_buffer("repeat", torch.arange(REPEATS)[:, None])
        rows = []
        for i in range(REPEATS):
            generator = torch.Generator().manual_seed(23001 + i)
            row = []
            for shape in [(ages, self.p, 5), (self.p, 10),
                          (16*self.p,128),(128,), (128,128),(128,),
                          (3,128,64),(3,1,64), (self.p,64,32),(self.p,1,32),
                          (self.p,32,1),(self.p,1,1)]:
                bound = math.sqrt(6 / sum(shape[-2:])) if len(row) > 1 and len(row) % 2 == 0 else .05
                x = torch.empty(shape)
                if len(row) > 1 and len(row) % 2 == 1:
                    x.zero_()
                else:
                    x.uniform_(-bound, bound, generator=generator)
                row.append(x)
            rows.append(row)
        self.params = nn.ParameterList(nn.Parameter(torch.stack(param)) for param in zip(*rows))
        self.to(device)

    def forward(self, age, year):
        age_e, fixed, w1,b1,w2,b2,w3,b3,w4,b4,w5,b5 = self.params
        embedded = age_e[self.repeat, age]
        batch = age.shape[-1]
        year = year.expand(REPEATS, batch)[:, :, None, None].expand(-1,-1,self.p,-1)
        fixed = fixed[:, None].expand(-1,batch,-1,-1)
        x = torch.cat((year,embedded,fixed), dim=-1).flatten(2)
        x = torch.tanh(torch.bmm(x,w1) + b1[:,None])
        x = torch.tanh(torch.bmm(x,w2) + b2[:,None])
        x = torch.tanh(torch.matmul(x[:,None],w3) + b3)
        x = torch.tanh(torch.matmul(x.index_select(1,self.cluster),w4) + b4)
        return torch.sigmoid((torch.matmul(x,w5) + b5).squeeze(-1)).transpose(1,2)


def fit(panels, first, cutoff, stop, lower, labels, checkpoint):
    device = torch.device("cuda")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    ages = panels[0].shape[1]
    first_year = min(first)
    span = cutoff - first_year
    observed = np.zeros((span+1, ages, len(first)), dtype=np.float32)
    mask = np.zeros_like(observed)
    for country, (begin, panel) in enumerate(zip(first, panels, strict=True)):
        observed[begin-first_year:,:,country] = panel
        mask[begin-first_year:,:,country] = 1
    y = torch.tensor(observed.reshape(-1,len(first)), device=device)
    m = torch.tensor(mask.reshape(-1,len(first)), device=device)
    weight = m / (m.sum(dim=0) / len(y)) / torch.where(m > 0,y,1)
    net = MT3(ages, labels, device)
    adam = torch.optim.Adam(net.parameters(), lr=.0005, fused=True, capturable=True)
    generator = torch.Generator(device=device).manual_seed(23000)
    index = torch.zeros((REPEATS,BATCH), dtype=torch.long, device=device)
    valid = torch.ones((1,BATCH,1), device=device)

    def step():
        adam.zero_grad(set_to_none=True)
        prediction = net(index % ages, (index // ages).float() / span)
        obj = (valid * weight[index] * (prediction-y[index]).square()).sum() / BATCH
        obj.backward()
        adam.step()
        return obj

    # Warm up CUDA libraries and optimizer state without changing initial weights.
    initial = [p.detach().clone() for p in net.parameters()]
    prep = torch.cuda.Stream()
    prep.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(prep):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(prep)
    with torch.no_grad():
        for p, start in zip(net.parameters(),initial,strict=True):
            p.copy_(start)
            for value in adam.state[p].values():
                value.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        objective = step()

    epochs = 250 if lower == 20 else 150
    total = len(y)
    remainder = total % BATCH
    for epoch in range(epochs):
        shuffled = torch.rand((REPEATS,total), generator=generator,device=device).argsort(dim=-1)
        for batch in shuffled[:,:total-remainder].split(BATCH,dim=-1):
            index.copy_(batch)
            graph.replay()
        if remainder:
            index[:,:remainder].copy_(shuffled[:,-remainder:])
            valid[:,remainder:] = 0
            graph.replay()
            valid[:,remainder:] = 1
        if (epoch+1) % 50 == 0:
            print(f"epoch {epoch+1}/{epochs}, loss {objective.item():.6g}", flush=True)
    with torch.no_grad():
        net.eval()
        torch.save(net.state_dict(), checkpoint)
        points = torch.arange(ages*(stop-cutoff),device=device)
        year = (points // ages + span + 1).float() / span
        predictions = net(points.expand(REPEATS,-1) % ages, year).cpu().numpy().astype(np.float64)
    predictions = predictions.reshape(REPEATS,stop-cutoff,ages,len(first))
    assert (predictions > 0).all() and np.isfinite(predictions).all()
    return predictions.mean(axis=0).transpose(2,0,1)

