# -*- coding: utf-8 -*-
"""
@File    :   data.py
@Time    :   2026-12-01
@Desc    :   读取 Caravan 分区和中国库，逐行组核查字段及日期，分离气象与径流有效性，冻结空间簇与时间窗口。
@Notice  :   使用天地窥奥（3.11）环境。写入仅限本工程的结果目录。
"""

import ast
import builtins
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

import config as cfg


class ProtocolError(ValueError):
    """证据或数据不满足研究协议。"""


def days(start, end):
    return pd.date_range(start, end, freq="D").to_numpy(dtype="datetime64[D]")


def valid_flow(values):
    return np.isfinite(values) & (values >= 0)


@lru_cache(maxsize=1)
def quality_function():
    """只加载提取端纯统计函数，训练和提取共用同一阈值及缺日语义。"""
    tree = ast.parse(cfg.SPATIAL_ALGORITHM_SOURCE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "runoff_quality")
    scope = dict(np=np, pd=pd)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(cfg.SPATIAL_ALGORITHM_SOURCE), "exec"), scope)
    return scope["runoff_quality"]


def check_runoff_quality(station, axis, q, source):
    if station in source:
        return
    result = quality_function()(axis, q)
    if not result["valid_runoff_days"] or result["exclude_zero_fraction"] or result["exclude_long_low"]:
        raise ProtocolError(f"{station} 用途时段径流质控失败 zero_fraction={result['zero_runoff_fraction']:.6g}, "
                            f"longest_low_days={result['longest_low_runoff_days']}")


@dataclass
class Basin:
    station: str
    dates: np.ndarray
    x: np.ndarray
    q: np.ndarray
    static: np.ndarray
    cover: float


class Store:
    def __init__(self, path, assets):
        self.path = path
        self.assets = assets
        self.row_group = lru_cache(maxsize=cfg.CACHE_WINDOWS)(self.row_group)
        self.pq = pq.ParquetFile(path)
        schema = self.pq.schema_arrow
        self.meta = {k.decode(): v.decode() for k, v in (schema.metadata or {}).items() if k != b"pandas"}
        self.columns = ["Station_ID", "Date", *assets.dynamics, "Runoff", *assets.static]
        if (not set(self.columns) <= set(schema.names) or not pa.types.is_string(schema.field("Station_ID").type)
                or not (pa.types.is_timestamp(schema.field("Date").type) or pa.types.is_date(schema.field("Date").type))):
            raise ProtocolError(f"字段或主键类型不兼容 {path.name}")
        if "FAO_PENMAN_MONTEITH" not in self.meta.get("pet_source", ""):
            raise ProtocolError(f"未确认 FAO Penman–Monteith PET {path.name}")
        self.index = defaultdict(list)
        limits = []
        for i in range(self.pq.num_row_groups):
            group = self.pq.metadata.row_group(i)
            s, d = (group.column(schema.get_field_index(c)).statistics for c in ("Station_ID", "Date"))
            if s and s.has_min_max and s.min == s.max and s.null_count == 0:
                ids = [s.min]
            else:
                col = self.pq.read_row_group(i, columns=["Station_ID"])["Station_ID"]
                ids = col.unique().to_pylist()
                if any(not sid or sid != sid.strip() for sid in ids):
                    raise ProtocolError(f"无效站号 {path.name} row_group={i}")
            for sid in ids:
                self.index[sid].append(i)
            if d and d.has_min_max and not d.null_count:
                limits.append((str(d.min)[:10], str(d.max)[:10]))
            else:
                col = self.pq.read_row_group(i, columns=["Date"])["Date"]
                if col.null_count:
                    raise ProtocolError(f"日期存在空值 {path.name} row_group={i}")
                span = pc.min_max(col).as_py()
                limits.append((str(span["min"])[:10], str(span["max"])[:10]))
        self.limits = np.asarray(limits, dtype=str)

    def audit(self):
        return dict(stations=len(self.index), rows=self.pq.metadata.num_rows, columns=self.pq.schema_arrow.names,
                    row_groups=self.pq.num_row_groups, schema=str(self.pq.schema_arrow.remove_metadata()),
                    start=str(min(self.limits[:, 0])), end=str(max(self.limits[:, 1])), metadata=self.meta)

    def row_group(self, group, columns):
        # 美国历史的每个行组可含多个站，避免每站重读同一个压缩行组。
        return self.pq.read_row_group(group, columns=list(columns))

    def read(self, station, start=None, end=None, columns=None):
        columns = tuple(dict.fromkeys(("Station_ID", "Date", *(columns or self.columns))))
        parts = []
        for group in self.index.get(station, ()):
            lo, hi = self.limits[group]
            if (start and hi < start) or (end and lo > end):
                continue
            a = self.row_group(group, columns)
            d = a["Date"]
            mask = pc.equal(a["Station_ID"], station)
            for bound, compare in ((start, pc.greater_equal), (end, pc.less_equal)):
                if bound:
                    mask = pc.and_(mask, compare(d, pa.scalar(pd.Timestamp(str(bound)).to_pydatetime()).cast(d.type)))
            parts.append(a.filter(mask))
        if not parts:
            return pd.DataFrame(columns=columns)
        out = pa.concat_tables(parts).to_pandas().sort_values("Date", ignore_index=True)
        if out.Date.duplicated().any():
            raise ProtocolError(f"日期重复 {self.path.name} {station}")
        return out

    def basin(self, station, start, end, climate, required_obs=None, frame=None):
        frame = self.read(station, start, end) if frame is None else frame
        axis = days(start, end)
        if not np.array_equal(frame.Date.to_numpy(dtype="datetime64[D]"), axis):
            raise ProtocolError(f"{station} 日期轴不连续 {start}—{end}")
        x = frame.loc[:, self.assets.dynamics].to_numpy(np.float32)
        names = list(self.assets.static)
        static = frame.loc[:, names].to_numpy(np.float64)
        if (not np.isfinite(x).all() or (x[:, [0, 2, 3]] < 0).any() or (x[:, 3] > 1).any()):
            raise ProtocolError(f"{station} 气象强迫无效")
        if not np.isfinite(static).all() or not (static == static[:1]).all() or static[0, names.index("Area")] <= 0:
            raise ProtocolError(f"{station} 所需合法静态属性缺失、变化或面积无效")
        c = static[0, [names.index(n) for n in self.assets.k.COVER_COLUMNS]]
        if ((c < 0) | (c > 1)).any():
            raise ProtocolError(f"{station} 冠层覆盖率不合法")
        cover = float(np.max(c * [1, .5, .3]))
        q = frame.Runoff.to_numpy(np.float32, copy=True)
        q[~valid_flow(q)] = np.nan
        if required_obs is not None:
            lo, hi = required_obs
            valid = np.isfinite(q[(axis >= np.datetime64(lo)) & (axis <= np.datetime64(hi))])
            if len(valid) != len(days(lo, hi)) or not valid.all():
                raise ProtocolError(f"{station} {lo}—{hi} 评价径流缺日")
            take = (axis >= np.datetime64(lo)) & (axis <= np.datetime64(hi))
            check_runoff_quality(station, axis[take], q[take], self.assets.cohort)
        return Basin(station, axis, x, q, np.r_[static[0], climate], cover)


def station_table():
    columns = ["Station_ID", "original_station_id", "original_gauge_number", "source_dataset",
               "country", "continent", "koppen_type", "koppen_group",
               "polygon_available", "spatial_relation_status", "nested_cluster_id", "duplicate_group_id",
               "duplicate_confirmed", "suspected_duplicate", "source_polygon_coverage_complete",
               "independent_global_test_candidate", "original_us1599_member", "original_us1599_duplicate",
               "original_us1599_spatial_associated", "original_us1599_suspected_duplicate",
               "original_us1599_confirmed_nested", "original_us1599_suspected_nested",
               "pre2008_longest_valid_days", "pre2008_longest_valid_start", "pre2008_longest_valid_end",
               "Lat", "Lon", "Area", "Degree_Regulation"]
    return pd.read_csv(cfg.STATIONS, usecols=columns,
        dtype={n: str for n in ("Station_ID", "original_station_id", "original_gauge_number")}, encoding="utf-8-sig").set_index(
        "Station_ID", verify_integrity=True)


def yes(series):
    return series.astype(str).str.lower().eq("true")


def spatial_proof(table, source, override=None):
    # 源域正式清单优先。全球统计缺行仍保留，供可信空间补充清单填写。
    s = table.reindex(table.index.union(pd.Index(source))).copy()
    s["cluster"] = s.nested_cluster_id
    s["spatial_verified"] = (s.spatial_relation_status.eq("checked") & yes(s.polygon_available)
                             & s.cluster.notna() & ~yes(s.suspected_duplicate))
    s["eligible_target"] = (s.spatial_verified & yes(s.source_polygon_coverage_complete)
                            & yes(s.independent_global_test_candidate))
    if override:
        v = pd.read_csv(override, dtype=str, encoding="utf-8-sig").set_index("Station_ID", verify_integrity=True)
        required = {"cluster", "spatial_verified", "eligible_target", "evidence"}
        if not required <= set(v) or not set(source) <= set(v.index):
            raise ProtocolError("补充空间清单必须含完整正式美国站、簇、资格及证据")
        common = s.index.intersection(v.index)
        for field in ("cluster", "evidence", "country", "continent", "koppen_type", "koppen_group"):
            if field not in v:
                continue
            s.loc[common, field] = v.loc[common, field]
        confirmed = v.loc[common, "evidence"].fillna("").str.strip().ne("") & v.loc[common, "cluster"].notna()
        for field in ("spatial_verified", "eligible_target"):
            s.loc[common, field] = yes(v.loc[common, field]) & confirmed
    source_clusters = s.reindex(source).cluster.dropna()
    hazards = [c for c in s if c.startswith("original_us1599_") and c != "original_us1599_member"]
    excluded = s.index.isin(source) | s.cluster.isin(source_clusters) | s[hazards].apply(yes).any(axis=1)
    s["eligible_target"] &= s.spatial_verified & ~excluded
    s["spatial_status"] = np.select([s.index.isin(source), excluded, s.eligible_target],
                                    ["source", "excluded_overlap_or_duplicate", "independent"], "unverified")
    s["is_us"] = s.country.fillna("").str.lower().isin(["united states", "united states of america", "usa"])
    return s


def raw_boundaries():
    return next((p for p in (cfg.RAW, cfg.RAW_ALTERNATE) if (p/"shapefiles").is_dir()), None)


def boundary_inputs():
    raw = raw_boundaries()
    files = [cfg.HYSETS_BOUNDARY_REFERENCE, cfg.SPATIAL_ALGORITHM_SOURCE]
    if raw and cfg.HYSETS_BOUNDARY_REFERENCE.is_file():
        files.extend(sorted(p for p in (raw/"shapefiles").glob("*/*") if p.suffix in {".shp", ".shx", ".prj", ".dbf", ".cpg"}))
        files.append(raw/"attributes/hysets/attributes_other_hysets.csv")
    return files


def rebuild_spatial(table, source, progress=print):
    """先与发布方原始图形逐站核对，再以同版旧工程阈值与关联算法重算。"""
    import geopandas as gpd
    import shapely
    from pyproj import CRS

    raw = raw_boundaries()
    ref = cfg.HYSETS_BOUNDARY_REFERENCE
    if raw is None or not ref.is_file():
        raise ProtocolError("HYSETS 发布方参考档案或本地 Caravan 边界不可用")
    content = hashlib.sha256()
    with ref.open("rb") as f:
        for part in iter(lambda: f.read(4*1024**2), b""):
            content.update(hashlib.sha256(part).digest())
    if content.hexdigest() != cfg.HYSETS_REFERENCE_DROPBOX_HASH:
        raise ProtocolError("HYSETS 发布方参考档案内容哈希不一致")
    reference = gpd.read_file(f"zip://{ref.as_posix()}", engine="pyogrio")
    declared = CRS.from_epsg(4326)
    west, south, east, north = reference.total_bounds
    if not (-180 <= west < east <= -45 and 10 <= south < north <= 90):
        raise ProtocolError("与 HYSETS 发布说明的北美经纬度域不符")
    if reference.crs is not None and not CRS.from_user_input(reference.crs).equals(declared, ignore_axis_order=True):
        raise ProtocolError(f"发布方参考投影无法确认为 WGS84 经纬度 {reference.crs}")
    # 官方修订包也无 PRJ。发布论文声明 WGS84，压缩包哈希和几何对照绑定该声明。
    if reference.crs is None:
        reference = reference.set_crs(declared)
    gauge = next((c for c in reference if "".join(x for x in c.lower() if x.isalnum()) == "officialid"), None)
    if gauge is None:
        raise ProtocolError("发布方边界缺少正式测站标识")
    local_path = raw/"shapefiles/hysets/hysets_basin_shapes.shp"
    local = gpd.read_file(local_path, engine="pyogrio")
    local_index = local.set_index(local.gauge_id.str.lower(), verify_integrity=True)
    official_keys = reference[gauge].astype(str).str.strip().str.lower()
    ref_groups = {str(k): group.geometry.to_numpy() for k, group in reference.groupby(official_keys)}
    ids = table.original_station_id.dropna().str.lower().tolist()
    missing_rows = sorted(set(source)-set(table.index))
    archived_members = set(table.index[yes(table.original_us1599_member)])
    bridges = [s.lower() for s in source if s.lower().startswith("hysets_") and s not in archived_members]
    common = sorted(set(ids).intersection(local_index.index))
    rng = np.random.default_rng(cfg.SEED)
    sample = sorted(set(bridges) | set(rng.choice(common, min(len(common), 128), replace=False)))
    checks = []
    for station in sample:
        geometry = local_index.loc[station, "geometry"]
        code = station.partition("_")[2]
        candidates = ref_groups.get(code, ref_groups.get(code.lstrip("0"), []))
        overlaps = []
        for candidate in candidates:
            if candidate is None or candidate.is_empty:
                continue
            c = shapely.make_valid(candidate)
            union = geometry.union(c).area
            if union > 0:
                overlaps.append(float(geometry.intersection(c).area/union))
        checks.append(dict(station_id=station, best_reference_iou=max(overlaps, default=0.),
                           bridge=station in bridges, reference_crs=str(declared), crs_documentation=cfg.HYSETS_CRS_REFERENCE))
    overlap = pd.DataFrame(checks)
    if (len(overlap) < 20 or (overlap.best_reference_iou >= .80).mean() < .90
            or (overlap.loc[overlap.bridge, "best_reference_iou"] < .80).any()):
        raise ProtocolError("本地 HYSETS 几何与有 CRS 的官方档案空间核对不足")

    attrs = pd.read_csv(raw/"attributes/hysets/attributes_other_hysets.csv").set_index("gauge_id")
    records = {}
    for sid, row in table.iterrows():
        name = str(row.original_station_id).strip().lower()
        if not name or name in records:
            raise ProtocolError(f"全球空间关系原始站号重复或无效 {name}")
        records[name] = dict(Station_ID=sid, source_dataset=row.source_dataset, country=row.country,
                             original_gauge_number=str(row.original_gauge_number), Lat=row.Lat, Lon=row.Lon, Area=row.Area)
    for sid in missing_rows:
        if sid not in attrs.index or sid.lower() not in local_index.index:
            raise ProtocolError(f"正式源站缺少待补充的站号或边界 {sid}")
        row = attrs.loc[sid]
        name = sid.lower()
        records[name] = dict(Station_ID=sid, source_dataset="hysets", country=row.country,
                             original_gauge_number=sid.partition("_")[2], Lat=row.gauge_lat, Lon=row.gauge_lon, Area=row.area)

    # 仅加载已存在的关联算法、并查集与阈值。替换单一图层的只读打开方法。
    def read_shape(path):
        frame = gpd.read_file(path)
        if Path(path) == local_path and frame.crs is None:
            frame = frame.set_crs(reference.crs)
        return frame

    def module_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "geopandas" and not level:
            return SimpleNamespace(read_file=read_shape)
        return builtins.__import__(name, globals, locals, fromlist, level)

    source_path = cfg.SPATIAL_ALGORITHM_SOURCE
    tree = ast.parse(source_path.read_bytes())
    names = {"POLYGON_IOU", "POLYGON_AREA_RATIO", "OVERLAP_THRESHOLD", "SUSPECT_DISTANCE_M", "SUSPECT_AREA_DIFFERENCE"}
    functions = {"spatial_relations", "UnionFind", "json_text"}
    relevant = [n for n in tree.body if
        (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in functions)
        or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    scope = dict(np=np, json=json, defaultdict=defaultdict, CARAVAN_ROOT=raw, log=progress, Path=Path,
                 __builtins__=dict(vars(builtins), __import__=module_import))
    exec(compile(ast.Module(body=relevant, type_ignores=[]), str(source_path), "exec"), scope)
    stats = scope["spatial_relations"](records, set(source))
    kept = {"polygon_available", "polygon_area_km2", "duplicate_confirmed", "duplicate_group_id",
            "suspected_duplicate", "spatial_relation_status", "nested_cluster_id", "nested_cluster_size",
            "source_polygon_coverage_complete", "independent_global_test_candidate"}
    rows = [dict(station_id=records[k]["Station_ID"], **{
        f: value for f, value in v.items() if f in kept or f.startswith("original_us1599_")}) for k, v in stats.items()]
    return pd.DataFrame(rows), overlap


def climate_from_weather(frame, start, end, complete=True):
    f = frame.loc[frame.Date.between(start, end), ["Date", "P", "T", "PET"]]
    if len(f) < 365 or (complete and len(f) != len(days(start, end))):
        raise ProtocolError(f"合法气候参考期不足 {start}—{end}")
    month = pd.DatetimeIndex(f.Date).month.to_numpy() - 1
    weather = f[["P", "T", "PET"]].to_numpy(np.float64)
    if not np.isfinite(weather).all() or (weather[:, [0, 2]] < 0).any() or not weather[:, 0].sum() > 0:
        raise ProtocolError("气候参考期气象无效")
    p, t, pet = weather.T
    count = np.bincount(month, minlength=12)
    if np.any(count == 0):
        raise ProtocolError("气候参考期缺月份")
    mp, mt, me = (np.bincount(month, weights=v, minlength=12) / count for v in (p, t, pet))
    denominator = np.maximum(mp, me)
    moisture = np.divide(mp-me, denominator, out=np.zeros(12), where=denominator > 0)

    def events(flag):
        starts = np.count_nonzero(flag & ~np.r_[False, flag[:-1]])
        return (float(flag.sum()/starts) if starts else 0., float(flag.mean()))

    return np.asarray([pet.mean()/p.mean(), moisture.mean(), mp[mt < 0].sum()/mp.sum(), p.mean(),
                       np.ptp(moisture), *events(p >= 5*p.mean()), *events(p < 1), t.mean()])


def static_transform(assets, x):
    p = np.asarray(x, dtype=np.float64).copy()
    for name, factor in assets.k.STATIC_UNIT_SCALES.items():
        p[:, assets.features.index(name)] *= factor
    for name in assets.k.STATIC_LOG1P:
        i = assets.features.index(name)
        if (p[:, i] < 0).any():
            raise ProtocolError(f"{name} 有负值")
        p[:, i] = np.log1p(p[:, i])
    if not np.isfinite(p).all():
        raise ProtocolError("静态特征包含无效值")
    return p


def load_source(assets,folder):
    """一次读取全部源站；气候属性只从源训练期真实气象计算。"""
    store = Store(cfg.SOURCE, assets)
    if not set(assets.cohort) <= set(store.index):
        raise ProtocolError('正式美国源名单与全球源库身份不符')
    exemptions = set(cfg.SOURCE_ZERO_FRACTION_EXEMPTIONS)
    if not exemptions <= set(assets.cohort):
        raise ProtocolError('训练期零流豁免站必须属于已核验的原美国正式源名单')
    end = cfg.VALIDATION[1] if cfg.RUN_MODE == 'development' else cfg.COMMON_HISTORY[1]
    expected = len(days(cfg.COMMON_HISTORY[0], end))
    basins, rows = [], []
    for sid in tqdm(sorted(store.index), desc='Source audit/load', unit='basin', mininterval=5):
        row = dict(station_id=sid, original_us1599=sid in assets.cohort,
                   original_source_evaluation_exemption=sid in assets.cohort,
                   source_zero_fraction_exemption_authorized=sid in exemptions,
                   source_zero_fraction_exemption_applied=False)
        try:
            frame = store.read(sid, cfg.COMMON_HISTORY[0], end)
            weather_climate = climate_from_weather(frame, *cfg.TRAIN)[:-1]
            b = store.basin(sid, cfg.COMMON_HISTORY[0], end, weather_climate, frame=frame)
            score_dates = b.dates >= np.datetime64(cfg.TRAIN[0])
            if len(b.dates) != expected or not np.isfinite(b.q[score_dates]).all():
                raise ProtocolError('源域训练及评价期连续有效径流验收失败')
            mask = score_dates & (b.dates <= np.datetime64(cfg.TRAIN[1]))
            qc = quality_function()(b.dates[mask], b.q[mask])
            exempt = sid in exemptions and qc['exclude_zero_fraction'] and not qc['exclude_long_low']
            passed = not qc['exclude_long_low'] and (not qc['exclude_zero_fraction'] or exempt)
            row.update(qc, quality_pass=passed, source_zero_fraction_exemption_applied=exempt,
                       exclusion_reason='' if passed else 'strict_source_training_runoff_qc')
            basins.append(b)
        except (ProtocolError, ValueError, OSError) as exc:
            row.update(quality_pass=False, exclusion_reason=str(exc))
        rows.append(row)
    source = pd.DataFrame(rows)
    source.to_csv(folder / 'source_quality.csv', index=False, encoding='utf-8-sig')
    return store, basins, source.loc[~source.quality_pass]


def development_split(basins, spatial, folder):
    from models import digest
    if digest(cfg.DEVELOPMENT_SPLIT) != cfg.DEVELOPMENT_SPLIT_SHA256:
        raise ProtocolError('固定开发划分的哈希不符')
    frame = pd.read_csv(cfg.DEVELOPMENT_SPLIT, dtype={'station_id': str}).set_index('station_id')
    by_id = {basin.station: basin for basin in basins}
    if not frame.index.is_unique or set(frame.index) != set(by_id):
        raise ProtocolError('当前合规源站与固定开发名单不符')
    train = frame.loc[frame.allocation.eq('development_training')]
    holdout = frame.loc[frame.allocation.eq('spatial_development')]
    if (len(train), len(holdout)) != (2918, 324):
        raise ProtocolError('固定开发站数不符')
    if not frame.cluster.equals(spatial.loc[frame.index, 'cluster']) or set(train.cluster) & set(holdout.cluster):
        raise ProtocolError('固定空间簇身份不符')
    for column, value in zip(('supervision_start', 'supervision_end'), cfg.TRAIN):
        if not train[column].eq(value).all() or not holdout[column].isna().all():
            raise ProtocolError('固定监督日期不符')
    intervals = {'history_start': cfg.COMMON_HISTORY[0], 'validation_start': cfg.VALIDATION[0],
                 'validation_end': cfg.VALIDATION[1]}
    if any(not frame[key].eq(value).all() for key, value in intervals.items()):
        raise ProtocolError('固定验证日期不符')
    (folder / 'development_split.csv').write_bytes(cfg.DEVELOPMENT_SPLIT.read_bytes())
    return [by_id[sid] for sid in train.index], [by_id[sid] for sid in holdout.index], frame


class WindowSampler:
    """每轮遍历全站，逐站随机轮转互不重叠完整水文窗口。采样由全局窗口偏移重建。"""

    def __init__(self, dates, station_count):
        if not np.array_equal(dates, days(str(dates[0]), str(dates[-1]))):
            raise ProtocolError('训练时间轴存在缺日')
        self.first = int(np.searchsorted(dates, np.datetime64(cfg.TRAIN[0])))
        self.stop = int(np.searchsorted(dates, np.datetime64(cfg.TRAIN[1]), side='right'))
        if self.first < cfg.WARMUP_DAYS or dates[self.stop - 1] != np.datetime64(cfg.TRAIN[1]):
            raise ProtocolError('训练窗口缺少合法365天前置气象或训练日期')
        self.count = station_count
        self.windows, self.slack = divmod(self.stop - self.first, cfg.SUPERVISION_DAYS)

    def plan(self, offset, count):
        ids, starts = [], []
        while count:
            visit, skip = divmod(offset, self.count)
            block, year = divmod(visit, self.windows)
            rng = np.random.default_rng(np.random.SeedSequence([cfg.SEED, block, 0]))
            order = rng.random((self.count, self.windows)).argsort(axis=1)
            gaps = np.sort(rng.integers(0, self.slack + 1, (self.count, self.windows)), axis=1)
            gaps[:, 0], gaps[:, -1] = 0, self.slack
            permutation = np.random.default_rng(np.random.SeedSequence([cfg.SEED, visit, 1])).permutation(self.count)
            take = min(count, self.count - skip)
            stations = permutation[skip:skip + take]
            strata = order[stations, year]
            ids.append(stations)
            starts.append(self.first + strata * cfg.SUPERVISION_DAYS + gaps[stations, strata])
            offset += take
            count -= take
        return np.concatenate(ids), np.concatenate(starts)


def audit_independence(assets,source,folder):
    from models import digest
    target=Store(cfg.TARGET,assets)
    manifest=json.loads(cfg.TARGET_MANIFEST.read_text(encoding='utf-8-sig'))
    for path,key in ((cfg.SPATIAL,'spatial_sha256'),(cfg.TARGET_WINDOWS,'window_sha256')):
        if digest(path)!=manifest[key]: raise ProtocolError(f'空间或窗口清单签名改变 {path}')
    if (len(target.index)!=manifest['migration_station_count'] or
            target.path.name!=f'Caravan({len(target.index)}).parquet' or
            min(target.limits[:, 0])<cfg.TARGET_DATA_START or
            manifest['minimum_data_date']!=cfg.TARGET_DATA_START or set(target.index)&set(source.index) or
            manifest['training_sha256']!=cfg.DATA_SELECTION['five_sha256']):
        raise ProtocolError('源目标站号或发布身份冲突')
    spatial=pd.read_csv(cfg.SPATIAL,dtype={'station_id':str}).set_index('station_id',verify_integrity=True)
    src=spatial.reindex(sorted(source.index));dst=spatial.reindex(sorted(target.index))
    # 发布源站中有16个仅存在于冻结美国库，不能伪称已有边界证据。
    source_missing=src.index[src.cluster.isna()].tolist()
    overlap=dst.cluster.dropna().isin(src.cluster.dropna())
    invalid=(~yes(dst.eligible_target)|~yes(dst.polygon_available)|overlap.reindex(dst.index,fill_value=False))
    hazards=['training_duplicate','training_spatial_associated','training_suspected_duplicate']
    invalid|=dst[hazards].apply(yes).any(axis=1)
    dst.assign(invalid=invalid).to_csv(folder/'target_spatial_evidence.csv',encoding='utf-8-sig')
    if invalid.any(): raise ProtocolError(f'目标空间隔离失败 {dst.index[invalid].tolist()}')
    windows=pd.read_csv(cfg.TARGET_WINDOWS,dtype={'station_id':str})
    windows=windows.loc[windows.status.eq('qualified')].set_index('station_id',verify_integrity=True)
    if (set(windows.index)!=set(target.index) or
            not windows.weather_start.ge(cfg.TARGET_DATA_START).all() or
            not windows.weather_warmup_days.ge(cfg.WARMUP_DAYS).all()):
        raise ProtocolError('逐站五年窗口、预热日期或站号与迁移库不符')
    windows.to_csv(folder/'locked_target_windows.csv',encoding='utf-8-sig')
    return target,windows,spatial,source_missing


def representatives(basins,count=None):
    if count is None:
        count = cfg.REPRESENTATIVE_COUNT
    # 在源域按寒冷、干旱度和径流变率极值及分位分层固定，选择不接触目标性能。
    features=np.array([[b.static[-9],b.static[-7],float(np.nanstd(b.q[365:6347])/max(np.nanmean(b.q[365:6347]),1e-8))]
                       for b in basins])
    chosen=[]
    for axis in range(3):
        order=np.argsort(features[:,axis],kind='stable')
        for i in np.linspace(0,len(order)-1,5,dtype=int):
            if int(order[i]) not in chosen: chosen.append(int(order[i]))
    for i in np.argsort(features[:,0],kind='stable'):
        if len(chosen)>=count: break
        if int(i) not in chosen: chosen.append(int(i))
    return [basins[i] for i in chosen[:count]]


def target_basin(store,sid,window,assets,weather_store=None):
    start,end=window['test_start'],window['test_end']
    lower_bound = window.get('weather_start')
    raw=(weather_store or store).read(sid,start=lower_bound if pd.notna(lower_bound) else None,end=end)
    if raw.empty: raise ProtocolError('无合法历史气象')
    dates=raw.Date.to_numpy(dtype='datetime64[D]')
    met=np.isfinite(raw.loc[:,assets.dynamics].to_numpy()).all(1)
    first=int(np.searchsorted(dates,np.datetime64(start)))
    if first==len(dates) or str(dates[first])!=start: raise ProtocolError('评价日期不在气象轴')
    left=first
    while left>0 and dates[left]-dates[left-1]==np.timedelta64(1,'D') and met[left-1]: left-=1
    earliest=str(dates[left]);protocol='continuous_available_prehistory'
    if earliest<=cfg.COMMON_HISTORY[0]<start:
        earliest=cfg.COMMON_HISTORY[0];protocol='long_real_weather_1986'
    climate_end=min(cfg.TRAIN[1],str(np.datetime64(start)-np.timedelta64(1,'D')))
    climate_start=max(earliest,cfg.TRAIN[0])
    if len(days(climate_start,climate_end))<365:
        # 无共同源域年代的目标站用实际评分窗前气象计算单站静态量，模型尺度保持冻结。
        climate_start, climate_end = earliest, str(np.datetime64(start) - 1)
    if len(days(climate_start,climate_end))<365:
        raise ProtocolError('评价前合法静态气候参考期不足一年')
    climate=climate_from_weather(raw,climate_start,climate_end)[:-1]
    replay = raw.loc[raw.Date.between(earliest, end)].copy()
    if weather_store is not None:
        observation = store.read(sid, start, end, ['Runoff']).set_index('Date').Runoff
        replay['Runoff'] = replay.Date.map(observation)
    b = store.basin(sid, earliest, end, climate, required_obs=(start, end), frame=replay)
    warm=int(np.searchsorted(b.dates,np.datetime64(start)))
    if warm<365: raise ProtocolError('连续前置真实气象不足365天，隔离')
    return b,dict(initialization_protocol=protocol,weather_start=earliest,
                  warmup_end=str(np.datetime64(start)-1),warmup_days=warm,
                  strict_long_warmup=protocol=='long_real_weather_1986',
                  climate_start=climate_start,climate_end=climate_end,
                  temporal_class='future_temporal_extrapolation' if start>cfg.TRAIN[1] else 'historical_zero_shot')
