import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from 实验数据 import lifetables as lt


class AnnualInput(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, x):
        assert x.shape[-1] == 6
        return self.source(x.repeat_interleave(32, dim=-1))


class Middle(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, x):
        return self.source(x).unflatten(-1, (64, 9))[..., [15, 47], :].flatten(-2)


@torch.inference_mode()
def predict(net, x, extra_tokens=0):
    stack, layers, checks = [], [], []
    n = (x.shape[1]+31)//32 + 2 if net.input_patch_len == 32 else x.shape[1]+15

    n+=extra_tokens
    def trace(module, args):
        stack.append(tuple(args[0].shape))

    def inspect_layer(index):
        def inspect(module, args, result):
            assert args[0].shape == (n, 81, 1280)
            mask = result[2]
            assert mask.shape == (n, 1, 1, 81) and not module.causal_attention
            checks.append(mask.all())
            layers.append(index)
        return inspect

    handles = [net.transformer_stack.register_forward_pre_hook(trace)]
    for i, layer in enumerate(net.transformer_stack.layers):
        handles.append(layer.var_attn.register_forward_hook(inspect_layer(i)))
    try:
        raw = net.decode(torch.as_tensor(x[None], device='cuda', dtype=torch.float32), horizon=15)
    finally:
        for handle in handles:
            handle.remove()
    assert stack == [(1, 81, n, 1280)] and layers == list(range(20))
    assert torch.stack(checks).all() and raw.shape == (1, 81, 15, 9)
    assert torch.isfinite(raw).all()
    return raw[0].double().cpu().numpy(), dict(stack_calls=len(stack), variates=stack[0][1],
            tokens=n, full_attention_layers=len(layers), all_pairs_allowed=True)


def main(run):
    cfg = json.loads((run/'config.json').read_text())
    assert cfg['context']==[1950,2004] and cfg['forecast']==[2005,2019]
    record = json.loads((run/'run.json').read_text(encoding='utf8'))
    base = record['base']
    cfg['excluded_pops'] = record['excluded_pops']
    cfg['output_schema'] = record['output_schema']
    excluded = set(cfg['excluded_pops'])
    sys.path.insert(0, str(Path(base['runtime']).parent))
    from timesfm3_runtime import load_model, CHECKPOINT
    with (CHECKPOINT/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == base['weights_sha256']
    torch.manual_seed(cfg['seed'])
    net = load_model().model.requires_grad_(False).eval()
    assert net.use_linear_detrending and net.use_stitching and net.use_variate_attention
    assert list(net.quantiles) == cfg['quantiles']
    if cfg['input']=='native':
        assert (net.input_patch_len, net.output_patch_len, net._stitching_extract_len)==(32,64,64)
    else:
        assert cfg['input']=='repeat_interleave(32)'
        net.input_patch_len, net.output_patch_len, net._stitching_extract_len = 1, 2, 2
        net.pre_transformer_resblock = AnnualInput(net.pre_transformer_resblock)
        net.output_head = Middle(net.output_head)
    data = lt.load(years=(1950, 2004), ages=(20, 100))
    data = data[data.sex.isin(cfg['sex'])]
    if 'test_pops' in cfg:
        data=data[data['pop'].isin(cfg['test_pops'])]
    groups = data.loc[~data['pop'].isin(excluded)].groupby(['pop', 'sex'])
    catalog = lt.catalog()
    catalog = catalog[catalog.sex.isin(cfg['sex'])]
    eligible = catalog.loc[~catalog['pop'].isin(excluded), ['pop','sex']]
    if 'test_pops' in cfg:
        eligible=eligible[eligible['pop'].isin(cfg['test_pops'])]
        assert sorted(eligible['pop'].unique())==cfg['test_pops']
    assert set(groups.groups) == set(eligible.itertuples(index=False, name=None))
    cfg['population_codes'] = sorted(eligible['pop'].unique().tolist())
    records, audits = [], []
    for (pop, sex), g in groups:
        start = int(g.year.min())
        matrix = g.pivot(index='age', columns='year', values='mx').reindex(
            index=range(20,101), columns=range(start,2005))
        hist = matrix.loc[:, :2004]
        logs = np.log(hist.where(hist > 0))
        x = logs.interpolate(axis=1, limit_direction='both').to_numpy()
        assert np.isfinite(x).all() and x.shape == (81, 2005-start)
        raw, trace = predict(net, x)
        audits.append(dict(pop=pop, sex=sex, start=start, end=2004,
                           imputed=int(logs.isna().sum().sum()), **trace))
        records.append(raw)
        print(len(records), pop, sex, trace['variates'], flush=True)
    out = run/'logs'/'prediction'/'base'/cfg['protocol']
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/'raw_log_quantiles.npy', np.stack(records))
    pd.DataFrame(audits).to_csv(out/'attention.csv',index=False)
    shutil.copyfile(__file__,out/'baseline.py')
    (out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf8')


    from .evaluate import evaluate
    evaluate(out)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
