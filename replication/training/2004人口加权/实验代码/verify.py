"""Validate a prediction delivery without loading observations or scoring."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / '实验配置/输出格式_v2.json').read_text(encoding='utf8'))


def expected_keys():
    a, b = SCHEMA['ages']
    first, last = SCHEMA['forecast']
    return pd.MultiIndex.from_product(
        [SCHEMA['population_codes'], SCHEMA['sex'], range(a, b+1), range(first, last+1)],
        names=['pop', 'sex', 'age', 'year'])


def validate(d):
    required = SCHEMA['required']
    if list(d.columns) not in (required, required + SCHEMA['optional_quantiles']):
        raise ValueError('预测字段不符合 annual_v2')
    keys = expected_keys()
    if not pd.MultiIndex.from_frame(d[keys.names]).equals(keys):
        raise ValueError('预测键缺失、重复、越界或顺序错误')
    values = d.iloc[:, 4:].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, 0] <= 0).any():
        raise ValueError('无效预测值')
    if (np.diff(values[:, 1:], axis=1) < 0).any():
        raise ValueError('分位数未排序')


def verify(out):
    if {p.name for p in out.iterdir()} != {'predictions.csv'}:
        raise ValueError('交付目录只能包含 predictions.csv')
    validate(pd.read_csv(out/'predictions.csv', float_precision='round_trip'))


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
    print('PASS')
