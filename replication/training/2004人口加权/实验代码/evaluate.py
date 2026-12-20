"""Export annual forecasts from the internal prediction log. No test targets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from .verify import SCHEMA, expected_keys, validate, verify


def evaluate(out):
    # run/logs/prediction/<slot>/<protocol>
    if out.parents[1].name != 'prediction' or out.parents[2].name != 'logs':
        raise ValueError('请指定 logs/prediction/<权重版本>/<方案> 目录')
    cfg = json.loads((out/'config.json').read_text(encoding='utf8'))
    audit = pd.read_csv(out/'attention.csv')
    pops = SCHEMA['population_codes']
    if (cfg['output_schema'] != SCHEMA['version'] or cfg['forecast'] != SCHEMA['forecast']
            or cfg['population_codes'] != pops or cfg.get('test_pops', pops) != pops
            or set(pops).intersection(cfg['excluded_pops'])):
        raise ValueError('运行配置与正式预测范围不符')
    keys = expected_keys()
    groups = keys.droplevel(['age', 'year']).unique()
    if not pd.MultiIndex.from_frame(audit[['pop','sex']]).equals(groups):
        raise ValueError('人口或性别顺序错误')
    if not audit.end.eq(2004).all():
        raise ValueError('预测历史必须截止于 2004 年')
    if 'stack_calls' in audit and not (audit.stack_calls.eq(1) & audit.variates.eq(81)
            & audit.full_attention_layers.eq(20) & audit.all_pairs_allowed.eq(True)).all():
        raise ValueError('注意力检查失败')
    shape = (len(groups), 81, 15)
    point_file = out/'raw_point_mx.npy'
    quantile_file = out/'raw_log_quantiles.npy'
    pred = None
    if quantile_file.exists():
        np.testing.assert_allclose(cfg['quantiles'], SCHEMA['quantiles'], rtol=0, atol=1e-8)
        raw = np.load(quantile_file, allow_pickle=False)
        if raw.shape != shape + (9,):
            raise ValueError('预测分位数形状错误')
        pred = np.sort(raw.reshape(-1, 9).astype(float), axis=1)
    if point_file.exists():
        point = np.load(point_file, allow_pickle=False)
        if point.shape != shape:
            raise ValueError('点预测形状错误')
        point = point.ravel()
    elif pred is not None:
        # The existing TimesFM runners define their point as the sorted median.
        point = np.exp(pred[:, 4])
    else:
        raise ValueError('缺少点预测')
    d = keys.to_frame(index=False)
    d['pred_mx'] = point
    if pred is not None:
        d[SCHEMA['optional_quantiles']] = pred
    validate(d)
    delivery = out.parents[3]/'evaluation'/out.parent.name/out.name
    delivery.mkdir(parents=True, exist_ok=False)
    d.to_csv(delivery/'predictions.csv', index=False, encoding='utf-8-sig', mode='x')
    verify(delivery)
    return delivery


if __name__ == '__main__':
    print(evaluate(Path(sys.argv[1])))
