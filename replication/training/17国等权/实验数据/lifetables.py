"""第三次大规模实验 | 女性、男性及双性合计时期生命表只读接口（Python 3.10+，依赖 pandas）

实验接口统一排除 EXCLUDED_POPS 中的人口，显式请求会报错。
从项目根目录直接复制运行（若在实验数据目录内，用 import lifetables as lt）
    from 实验数据 import lifetables as lt
    print(lt.catalog().to_string(index=False))  # 各人口代码、性别的实际覆盖范围
    df = lt.load("USA", "female", years=(1980, 2020), ages=(0, 99))
    panel = df.pivot(index="age", columns="year", values="mx")  # 行为年龄，列为年份
    s = lt.annual("USA", "female", 65, 1980, 2020, metric="mx")
    train = s.loc[:2010].to_numpy(dtype="float32")  # 31 个年度观测，按时间升序
    test = s.loc[2011:].to_numpy(dtype="float32")
    grouped = lt.load("AUS", "male", grid="5x10", years=(1921, 1959))
    total = lt.annual("USA", "both", 65, 1980, 2020)  # 原表双性合计
    all_pops = lt.load(sex="male", years=(2020, 2020))  # pop 省略取全部，sex 同理

grid 为 年龄宽度 x 时期宽度，默认 1x1。每行唯一键为 grid, sex, pop, year, age。
pop 对应原表 PopName，sex 为 female/male/both。省略 sex 返回三组，合计与分性别数据不可重复加总。year、age 为组起点，year_end 为实际末年。
year_label、age_label 保留原标签，如 1921-1929、1-4、110+。age=110 代表 110 岁及以上。
mx 中心死亡率，qx 死亡概率，ax 区间内死亡者平均生存年数，lx 存活人数，dx 死亡人数，
Lx 区间生存人年，Tx 累计剩余生存人年，ex 期望余寿。注意 lx 和 Lx 大小写不同。
保留原始量纲和缺失值，不做插补、对数变换或标准化。不同人口的覆盖年份可能不同。
直接运行 python 实验数据/lifetables.py 查看库存。更新原始 txt 后运行 python 实验数据/build_lifetables.py。
"""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import pandas as pd

DB = Path(__file__).resolve().with_name("lifetables.sqlite3")
EXCLUDED_POPS = tuple(json.loads((DB.parent.parent / "实验配置/排除人口.json").read_text(encoding="utf-8")))
_ALLOWED = "pop NOT IN (" + ",".join("?" for _ in EXCLUDED_POPS) + ")"
GRIDS = ("1x1", "1x5", "1x10", "5x1", "5x5", "5x10")
METRICS = ("mx", "qx", "ax", "lx", "dx", "Lx", "Tx", "ex")


def _read(sql, params=()):
    if not DB.exists():
        import lzma, shutil, tempfile
        packed = DB.parents[3] / "data" / "life.sqlite3.xz"
        with lzma.open(packed,"rb") as src, tempfile.NamedTemporaryFile(dir=DB.parent,delete=False) as out:
            shutil.copyfileobj(src,out)
        Path(out.name).replace(DB)
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        return pd.read_sql_query(sql, db, params=params)


def _check_grid(grid):
    if grid not in GRIDS:
        raise ValueError(f"grid 可选 {GRIDS}")


def catalog(grid="1x1"):
    """每个人口和性别一行。n_periods 含缺失期，missing_rows 为 mx 缺失行数。"""
    _check_grid(grid)
    return _read(f"""
        SELECT pop, sex, min(year) AS first_year, max(year_end) AS last_year,
               count(distinct year) AS n_periods, count(*) AS n_rows,
               sum(mx IS NULL) AS missing_rows
        FROM life WHERE grid=? AND {_ALLOWED} GROUP BY pop, sex ORDER BY pop, sex
    """, (grid, *EXCLUDED_POPS))


def load(pop=None, sex=None, *, years=None, ages=None, grid="1x1"):
    """返回长表 DataFrame。年份闭区间只取完整落入的时期，年龄闭区间按组起点筛选。
    无匹配时返回空表。load() 读取全部三组 1x1 数据，建议按需筛选。
    """
    _check_grid(grid)
    where, args = ["grid=?", _ALLOWED], [grid, *EXCLUDED_POPS]
    if sex is not None:
        if sex not in ("female", "male", "both"):
            raise ValueError("sex 应为 female、male 或 both")
        where.append("sex=?")
        args.append(sex)
    if pop is not None:
        pop = pop.strip().upper()
        if pop in EXCLUDED_POPS:
            raise ValueError(f"{pop} 已排除出本次实验")
        where.append("pop=?")
        args.append(pop)
    for bounds, clause in ((years, "year>=? AND year_end<=?"), (ages, "age>=? AND age<=?")):
        if bounds is not None:
            lo, hi = bounds
            if int(lo) != lo or int(hi) != hi or lo > hi:
                raise ValueError(f"需要升序整数范围，收到 {bounds}")
            where.append(clause)
            args.extend((int(lo), int(hi)))
    return _read("""
        SELECT grid,sex,pop,year,year_end,age,year_label,age_label,
               mx,qx,ax,survivors AS lx,dx,person_years AS Lx,Tx,ex
        FROM life WHERE """ + " AND ".join(where) + " ORDER BY sex,pop,year,age", args)


def annual(pop, sex, age, start, end, metric="mx", *, strict=True):
    """单人口、单性别、单年龄的逐年 Series，含首尾。strict=False 时缺年以 NaN 占位。"""
    if not pop or not sex or metric not in METRICS:
        raise ValueError(f"请指定 pop、sex 和有效指标 {METRICS}")
    data = load(pop, sex, years=(start, end), ages=(age, age))
    if data.empty:
        raise ValueError("没有匹配记录，请用 catalog() 检查人口和年份，年龄范围为 0–110")
    series = data.set_index("year")[metric].astype(float).reindex(
        pd.RangeIndex(int(start), int(end) + 1, name="year"))
    if strict and series.isna().any():
        raise ValueError(f"{pop} {sex} age={age} {metric} 缺失年份 {series.index[series.isna()].tolist()}")
    return series


if __name__ == "__main__":
    print(_read(f"SELECT grid,sex,count(*) AS n FROM life WHERE {_ALLOWED} GROUP BY grid,sex ORDER BY grid,sex", EXCLUDED_POPS).to_string(index=False))
    print(catalog().to_string(index=False))
