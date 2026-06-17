from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.special import fresnel as _fresnel

# 检查 rasterio 库是否安装，如果未安装，则抛出 ImportError 异常
try:
    import rasterio
    from rasterio.transform import from_origin

    HAVE_RASTERIO = True
except Exception:  # pragma: no cover - 可选依赖
    HAVE_RASTERIO = False

# 检查 shapely 库是否安装，如果未安装，则抛出 ImportError 异常
try:
    from shapely.geometry import LineString as ShapelyLineString, Polygon as ShapelyPolygon, Point as ShapelyPoint
    from shapely.prepared import prep as shapely_prep

    HAVE_SHAPELY_GEOM = True
except Exception:  # pragma: no cover - 可选依赖
    HAVE_SHAPELY_GEOM = False
    ShapelyLineString = None
    ShapelyPolygon = None
    ShapelyPoint = None
    shapely_prep = None

c0 = 343.0  # m/s 声速
AIR_DENSITY = 1.21  # kg/m^3 空气密度
AIR_IMPEDANCE = AIR_DENSITY * c0  # ρc ≈ 415 Pa·s/m 空气声阻抗
P_REF = 20e-6  # Pa （参考声压）
W_REF = 1e-12  # W （参考声功率）

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Environment:
    """
    环境参数集合，默认值参考 ISO-9613-1。
    """

    temperature_K: float = 293.15  # 20℃ 环境温度
    relative_humidity: float = 50.0  # 50% 相对湿度
    pressure_Pa: float = 101325.0  # 101325.0 Pa气压

    # ISO 9613‑2 相关附加参数
    ground_G: Optional[float] = None  # 地面 G 值（0=硬地，1=软地），None 表示使用 ground_type 自动查找
    ground_type: Optional[str] = None  # ISO 9613-2 标准地面类型（如 "hard_surface", "urban_mix", "short_grass" 等）
    c_met: float = 0.0  # 气象修正 C_met（dB），正值代表有利传播（声级增加）

@dataclass
class SimulationResult:
    """
    等效源仿真结果，包含三分之一倍频程中心频率、每个接收点在每个频带的线性幅度和每个接收点的 A 权重等效声压级。
    """

    band_centers: np.ndarray # shape = (nbands,)，三分之一倍频程中心频率
    lp_bands: np.ndarray  # shape = (nbands, nreceivers)，每个接收点在每个频带的线性幅度
    laeq: np.ndarray  # shape = (nreceivers,)，每个接收点的 A 权重等效声压级

# ---------------------------------------------------------------------------
# 频带与权重
# ---------------------------------------------------------------------------
def third_octave_centers(fmin: float = 63.0, fmax: float = 8000.0) -> np.ndarray:
    """
    生成三分之一倍频程中心频率，范围在 fmin 和 fmax 之间。
    返回值为 shape = (nbands,)。
    """

    kmin = int(np.floor(3 * np.log2(fmin / 1000.0)))
    kmax = int(np.ceil(3 * np.log2(fmax / 1000.0)))
    freqs = 1000.0 * 2.0 ** (np.arange(kmin, kmax + 1) / 3.0)
    return freqs[(freqs >= fmin) & (freqs <= fmax)]

def octave_centers(fmin: float = 63.0, fmax: float = 8000.0) -> np.ndarray:
    """
    生成 1 倍频程中心频率，范围在 fmin 和 fmax 之间。
    返回值为 shape = (nbands,)。
    """

    kmin = int(np.floor(np.log2(fmin / 1000.0)))
    kmax = int(np.ceil(np.log2(fmax / 1000.0)))
    freqs = 1000.0 * 2.0 ** np.arange(kmin, kmax + 1)
    return freqs[(freqs >= fmin) & (freqs <= fmax)]

def a_weighting(freq: Sequence[float]) -> np.ndarray:
    """
    IEC 61672 A 加权曲线（分贝），输入频率序列 freq，输出 A 加权曲线，返回值为 shape = (nfreqs,)。
    """

    f = np.asarray(freq, dtype=float)
    numerator = (12194.0**2) * (f**4)
    denominator = (
        (f**2 + 20.6**2)
        * np.sqrt((f**2 + 107.7**2) * (f**2 + 737.9**2))
        * (f**2 + 12194.0**2)
    )
    denominator = np.maximum(denominator, np.finfo(float).tiny)
    ra = numerator / denominator
    ra = np.maximum(ra, np.finfo(float).tiny)
    return 20.0 * np.log10(ra) + 2.0

# ---------------------------------------------------------------------------
# 衰减模型：大气吸收、地面效应、屏障衍射等衰减模型的计算。
# 大气吸收：iso_atmospheric_absorption 实现 ISO-9613-1 气体吸收系数 α (dB/m)。
# 地面效应：iso_ground_attenuation 用“镜像源 + 反射系数”复合干涉模型计算地面衰减（dB）。
# 屏障衍射：iso_barrier_loss 用 knife-edge Fresnel 参数 v 做工程近似 knife_edge_diffraction_loss 并在 iso_barrier_loss 中按多个棱边取最大值作为插入损失。更精确可引入多棱边 Kirchhoff 或 BEM。
# ---------------------------------------------------------------------------
def iso_atmospheric_absorption(
    freq: Sequence[float],
    *,
    environment: Environment | None = None,
) -> np.ndarray:
    """
    ISO-9613-1 气体吸收系数 α (dB/m)，输入频率序列 freq，输出气体吸收系数 α (dB/m)，返回值为 shape = (nfreqs,)。
    """
    env = environment or Environment()
    f = np.asarray(freq, dtype=float)
    T = env.temperature_K
    RH = env.relative_humidity
    p_atm = env.pressure_Pa

    T0 = 293.15
    p0 = 101325.0

    Tc = T - 273.15
    es = 6.1078 * 100.0 * 10 ** ((7.5 * Tc) / (Tc + 237.3))
    h = RH / 100.0 * es / p_atm

    frO = (p_atm / p0) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = (p_atm / p0) * (T0 / T) ** 0.5 * (
        9.0 + 280.0 * h * np.exp(-4.170 * ((T0 / T) ** (1 / 3.0) - 1.0))
    )

    term1 = 1.84e-11 * (p0 / p_atm) * (T0 / T) ** 0.5
    term2 = (T / T0) ** (-2.5) * (
        0.01275 * np.exp(-2239.1 / T) / (frO + (f**2) / frO)
        + 0.1068 * np.exp(-3352.0 / T) / (frN + (f**2) / frN)
    )

    alpha = 8.686 * (f**2) * (term1 + term2)
    return alpha


def iso9613_ground_G_value(ground_type: str, freq: float) -> float:
    """
    ISO 9613-2 地面 G 值查找表（按地面类型和频率）。

    参数：
        ground_type: 地面类型字符串（见下方支持列表）
        freq: 频率 (Hz)

    返回：
        G 值（0.0 = 硬地，1.0 = 软地）

    支持的地面类型：
        - "hard" / "hard_surface": 硬表面（混凝土、沥青、水面），G≈0
        - "urban_mix": 城市混合（铺装+小植被/建筑），典型工程默认值
        - "short_grass" / "lawn": 短草/草坪
        - "tall_grass" / "pasture": 高草/牧场
        - "wet_marsh" / "soft_soil": 湿沼泽/软土
        - "forest" / "dense_vegetation": 森林/密植被
        - "water": 水面（平静开放水面），G≈0
    """
    gt = str(ground_type).lower().strip()
    f = float(freq)

    # ISO 9613-2 标准 G 值表（按频率插值）
    # 基准频率点（Hz）
    freq_points = np.array([31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0], dtype=float)

    # 各地面类型的 G 值表（对应上述频率点）
    G_tables = {
        "hard": np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=float),
        "hard_surface": np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=float),
        "urban_mix": np.array([0.15, 0.20, 0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65], dtype=float),
        "short_grass": np.array([0.30, 0.35, 0.40, 0.60, 0.80, 0.90, 0.95, 1.00, 1.00], dtype=float),
        "lawn": np.array([0.30, 0.35, 0.40, 0.60, 0.80, 0.90, 0.95, 1.00, 1.00], dtype=float),
        "tall_grass": np.array([0.40, 0.50, 0.65, 0.85, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "pasture": np.array([0.40, 0.50, 0.65, 0.85, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "wet_marsh": np.array([0.45, 0.60, 0.80, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "soft_soil": np.array([0.45, 0.60, 0.80, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "forest": np.array([0.25, 0.40, 0.70, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "dense_vegetation": np.array([0.25, 0.40, 0.70, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=float),
        "water": np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=float),
    }

    # 兼容旧的地面类型名称（映射到新标准）
    legacy_map = {
        "soft": "short_grass",  # 旧"soft"映射为短草
        "porous": "wet_marsh",  # 旧"porous"映射为湿沼泽
        "mixed": "urban_mix",   # 旧"mixed"映射为城市混合
    }

    if gt in legacy_map:
        gt = legacy_map[gt]

    if gt not in G_tables:
        # 未知类型，默认使用城市混合
        gt = "urban_mix"

    G_values = G_tables[gt]

    # 线性插值到目标频率
    if f <= freq_points[0]:
        return float(G_values[0])
    if f >= freq_points[-1]:
        return float(G_values[-1])

    G_interp = float(np.interp(f, freq_points, G_values))
    return float(np.clip(G_interp, 0.0, 1.0))


def ground_reflection_coefficient(ground_type: str, inc_angle: float) -> float:
    """
    地面反射系数模型，根据地面类型和入射角计算地面反射系数，返回值为 0 到 1 之间的地面反射系数。
    目前支持：
        hard   - 近似刚性地面
        soft   - 软/吸声地面
        porous - 高吸声多孔地面
        mixed  - 分段混合模型（低入射角偏硬，高入射角偏软）
    """

    gt = ground_type.lower()
    if gt == "hard":
        return 1.0
    if gt == "soft":
        return 0.25
    if gt == "porous":
        return 0.05
    if gt == "mixed":
        # 分段混合：接近掠射入射时更像硬地，接近垂直入射时更像软地
        angle_deg = float(np.degrees(inc_angle))
        if angle_deg < 30.0:
            return 1.0
        if angle_deg < 60.0:
            return 0.6
        return 0.25
    return 0.25

def iso_ground_attenuation(
    freq: float,
    src_pos: np.ndarray,
    rec_pos: np.ndarray,
    ground_type: str = "hard",
) -> float:
    """
    镜像源 + 反射系数干涉模型求取地面衰减（dB），输入频率 freq，源位置 src_pos，接收点位置 rec_pos，地面类型 ground_type，返回值为地面衰减（dB）。
    """
    src = np.asarray(src_pos, dtype=float)
    rec = np.asarray(rec_pos, dtype=float)
    rd = float(np.linalg.norm(rec - src))
    rd = max(rd, 1e-6)

    src_ref = src.copy()
    src_ref[2] = -src_ref[2]
    rr = float(np.linalg.norm(rec - src_ref))
    delta = rr - rd

    k = 2.0 * np.pi * freq / c0
    cos_theta = abs(rec[2] - src[2]) / (rd + 1e-12)
    inc_angle = float(np.arccos(np.clip(cos_theta, 0.0, 1.0)))
    R = ground_reflection_coefficient(ground_type, inc_angle)

    amp = abs((1.0 / rd) + R * (1.0 / rr) * np.exp(-1j * k * delta))
    amp_ff = 1.0 / rd
    amp = max(amp, 1e-12)
    amp_ff = max(amp_ff, 1e-12)
    attenuation = -20.0 * np.log10(amp / amp_ff)
    return float(np.clip(attenuation, -20.0, 20.0))


def iso9613_ground_attenuation(
    freq: float,
    src_pos: np.ndarray,
    rec_pos: np.ndarray,
    G_or_ground_type: float | str,
    *,
    mode: str = "approx",
) -> float:
    """
    ISO 9613‑2 风格的三段 Agr 近似实现（参数化地面 G 值或地面类型）。

    参数：
        freq: 频率 (Hz)
        src_pos: 源位置 (shape = (3,))
        rec_pos: 接收点位置 (shape = (3,))
        G_or_ground_type: 
            - 如果为 float，则视为 G 值（0.0 = 硬地，1.0 = 软地）
            - 如果为 str，则视为地面类型名称，将自动通过 iso9613_ground_G_value 查找对应频率的 G 值
        mode: 计算模式
            - "approx": 硬地/软地插值近似（默认）
            - "strict": 严格 ISO 9613-2 三段公式（待实现）
    """

    # 自动判断输入是 G 值还是地面类型字符串
    if isinstance(G_or_ground_type, str):
        G = iso9613_ground_G_value(G_or_ground_type, freq)
    else:
        G = float(G_or_ground_type)

    G = float(np.clip(G, 0.0, 1.0))

    m = str(mode).lower()
    # 目前仅实现“硬地/软地插值”的近似模式，严格条款公式可在此处补充：
    #   if m == "strict": 使用 ISO 9613‑2 中 Agr,src/Agr,mid/Agr,rec 的显式表达式。
    # 这样可以在不破坏现有调用的前提下，引入更精细的标准实现。
    # 占位：strict 先退化为 approx。
    if m not in ("approx", "default", "") and m != "strict":
        m = "approx"
    if G <= 0.0:
        return iso_ground_attenuation(freq, src_pos, rec_pos, ground_type="hard")
    if G >= 1.0:
        return iso_ground_attenuation(freq, src_pos, rec_pos, ground_type="soft")

    a_hard = iso_ground_attenuation(freq, src_pos, rec_pos, ground_type="hard")
    a_soft = iso_ground_attenuation(freq, src_pos, rec_pos, ground_type="soft")
    return float((1.0 - G) * a_hard + G * a_soft)


def _knife_edge_v_parameter(
    freq: float,
    src_pos: np.ndarray,
    rec_pos: np.ndarray,
    edge_pos: np.ndarray,
    edge_height: float,
) -> Tuple[float, float, float]:
    """
    计算经典单刀口几何参数 v：
        v = h * sqrt(2 (d1 + d2) / (λ d1 d2))
    返回 (v, d1, d2) 便于后续模型复用。
    """

    src = np.asarray(src_pos, dtype=float)
    rec = np.asarray(rec_pos, dtype=float)
    edge = np.asarray(edge_pos, dtype=float)

    d1 = float(np.linalg.norm(src - edge))
    d2 = float(np.linalg.norm(edge - rec))
    if d1 < 1e-6 or d2 < 1e-6:
        return 0.0, d1, d2

    total = d1 + d2
    if total == 0.0:
        los_z = 0.5 * (src[2] + rec[2])
    else:
        los_z = (d2 * src[2] + d1 * rec[2]) / total

    # 净超高：刀口顶点相对于直视线的高度（含附加 edge_height）
    h = float(edge[2] - los_z + edge_height)
    lam = c0 / float(freq)
    v = h * np.sqrt(2.0 * (d1 + d2) / (lam * d1 * d2 + 1e-12))
    return float(v), d1, d2


def knife_edge_diffraction_loss(
    freq: float,
    src_pos: np.ndarray,
    rec_pos: np.ndarray,
    edge_pos: np.ndarray,
    edge_height: float,
    *,
    model: str = "fresnel",
) -> float:
    """
    单刀口衍射损失（dB）。

    支持两种模型（通过 model 参数选择）：
        - "fresnel"：基于 Fresnel 积分的严格单刀口模型（推荐，默认）
        - "approx" ：旧的分段多项式近似（向后兼容）
    """

    v, d1, d2 = _knife_edge_v_parameter(freq, src_pos, rec_pos, edge_pos, edge_height)
    if d1 < 1e-6 or d2 < 1e-6:
        return 0.0

    m = str(model).lower()

    if m == "approx":
        # 保留原有的工程近似公式（用于向后兼容或性能优先场景）
        if v <= -0.78:
            D = 0.0
        elif v <= 0.0:
            D = 5.0 + 20.0 * v**2
        elif v <= 2.0:
            D = 6.0 + 9.0 * v + 1.0 * v**2
        else:
            D = 20.0 * np.log10(v) + 5.0
        return float(max(0.0, D))

    # Fresnel 积分模型：
    # 参照经典单刀口解：归一化参数 u 与 Fresnel C(u), S(u) 计算场强，
    # 然后取 20·log10(|E/E0|^-1) 得到插入损失。
    # 这里使用 u = v * sqrt(2/π) 的常见定义。
    
    # 如果 v < 0（屏障在直视线以下），理论上不应该有屏障损失
    # 但为了数值稳定性，仍然计算 Fresnel 积分，但确保结果 >= 0
    u = float(v) * np.sqrt(2.0 / np.pi)
    C, S = _fresnel(u)
    # 经典形式：E/E0 = 0.5 + C + j(0.5 + S)
    F = (0.5 + C) + 1j * (0.5 + S)
    amp = np.abs(F)
    # 当 v < 0 时，amp 可能 > 1.0，表示声音被增强而不是衰减
    # 在这种情况下，屏障实际上没有起到遮挡作用，应该返回 0 损失
    if amp > 1.0:
        # 屏障在直视线以下或高度不足，没有遮挡效果
        return 0.0
    amp = float(max(amp, 1e-6))
    D = -20.0 * np.log10(amp)
    # 确保损失 >= 0（屏障不应该增强声音）
    return float(max(0.0, D))


def iso_barrier_loss(
    freq: float,
    src_pos: np.ndarray,
    rec_pos: np.ndarray,
    barrier_info: Optional[Mapping] = None,
) -> float:
    """
    屏障插入损失（dB）。
    输入：
    freq: 频率 (Hz)
    src_pos: 源位置 (shape = (3,))
    rec_pos: 接收点位置 (shape = (3,))
    barrier_info: 屏障信息，可选值为 loss_dB 和 edges，其中 edges 为刀口位置 (shape = (3,)) 和刀口高度 (m) 的列表
    输出：
    loss: 插入损失 (dB)
    """

    if not barrier_info:
        return 0.0

    mode = str(barrier_info.get("barrier_mode", "simple")).lower()
    diff_model = str(barrier_info.get("diffraction_model", "fresnel")).lower()
    combine_mode = str(barrier_info.get("combine_mode", "max")).lower()
    losses: List[float] = []

    edges = barrier_info.get("edges", []) or []
    for edge in edges:
        edge_pos = np.asarray(edge["pos"])
        edge_height = float(edge.get("height", 0.0))
        losses.append(
            knife_edge_diffraction_loss(
                freq,
                src_pos,
                rec_pos,
                edge_pos,
                edge_height,
                model=diff_model,
            )
        )

    polygons = barrier_info.get("polygons")
    loss_list = barrier_info.get("polygon_loss_list")
    polygon_height = float(barrier_info.get("polygon_edge_height", 5.0))  # 默认高度（向后兼容）
    polygon_height_list = barrier_info.get("polygon_height_list")  # 每个建筑的实际高度列表
    polygon_absorption_list = barrier_info.get("polygon_absorption_list")  # 每个建筑的吸收系数列表
    polygon_reflection_list = barrier_info.get("polygon_reflection_list")  # 每个建筑的反射系数列表

    if HAVE_SHAPELY_GEOM and polygons:
        src_xy = np.asarray(src_pos[:2], dtype=float)
        rec_xy = np.asarray(rec_pos[:2], dtype=float)
        line = ShapelyLineString([src_xy, rec_xy])
        prepared = barrier_info.get("_prepared_polygons")
        raw_polys = barrier_info.get("_raw_polygons")
        if prepared is None:
            prepared = []
            raw_polys = []
            for poly_data in polygons:
                if isinstance(poly_data, ShapelyPolygon):
                    poly = poly_data
                else:
                    poly = ShapelyPolygon(poly_data)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                prepared.append(shapely_prep(poly))
                raw_polys.append(poly)
            barrier_info["_prepared_polygons"] = prepared
            barrier_info["_raw_polygons"] = raw_polys
        src_point = ShapelyPoint(src_xy)
        rec_point = ShapelyPoint(rec_xy)
        for idx, prep_poly in enumerate(prepared):
            raw_poly = raw_polys[idx]
            # 如果源在建筑内部，跳过该屏障（源在建筑内部时应该使用室内损失，而不是屏障衍射损失）
            if raw_poly.contains(src_point):
                continue
            # 注意：即使接收点在建筑内部，如果源在建筑外部，声音仍需要穿过建筑墙体，
            # 所以仍然需要计算屏障损失。只有源和接收点都在建筑内部时，才应该跳过屏障损失。
            # 但这里我们只检查源是否在建筑内部，因为如果源在建筑内部，已经 continue 了。
            # 如果接收点在建筑内部但源在建筑外部，仍然需要计算屏障损失。
            if prep_poly.intersects(line):
                if mode in ("knife_edge", "iso", "iso9613_2"):
                    # ISO 风格：优先取"直线路径与屏障边界的交点"作为等效绕射点；
                    # 若几何上无法可靠获得交点，则退化为多边形质心。
                    try:
                        inter = raw_poly.boundary.intersection(line)
                    except Exception:
                        inter = None

                    if mode in ("iso", "iso9613_2") and inter is not None and not inter.is_empty:
                        # 处理 Point / MultiPoint / LineString 等情况
                        if hasattr(inter, "geoms"):
                            # Multi-geometry：取距离源最近的点
                            pts = [g for g in inter.geoms if hasattr(g, "x")]
                            if pts:
                                pt = min(
                                    pts,
                                    key=lambda p_: (p_.x - src_xy[0]) ** 2 + (p_.y - src_xy[1]) ** 2,
                                )
                                edge_xy = (pt.x, pt.y)
                            else:
                                centroid = raw_poly.centroid
                                edge_xy = (centroid.x, centroid.y)
                        elif hasattr(inter, "x"):
                            edge_xy = (inter.x, inter.y)
                        else:
                            centroid = raw_poly.centroid
                            edge_xy = (centroid.x, centroid.y)
                    else:
                        # 传统刀口近似：使用多边形质心作为等效屏障顶点
                        centroid = raw_poly.centroid
                        edge_xy = (centroid.x, centroid.y)

                    # 使用该建筑的实际高度，如果列表存在且索引有效
                    current_height = polygon_height  # 默认值
                    if polygon_height_list and isinstance(polygon_height_list, (list, tuple)) and idx < len(polygon_height_list):
                        current_height = float(polygon_height_list[idx])
                        if current_height <= 0.0:
                            current_height = polygon_height  # 如果高度无效，使用默认值

                    edge_pos = np.array(
                        [edge_xy[0], edge_xy[1], current_height],
                        dtype=float,
                    )
                    # 计算屏障损失
                    loss_val = knife_edge_diffraction_loss(
                        freq,
                        src_pos,
                        rec_pos,
                        edge_pos,
                        0.0,
                        model=diff_model,
                    )
                    # 验证屏障损失：如果屏障高度不足，损失应该为 0
                    # 这里 loss_val 已经由 knife_edge_diffraction_loss 确保 >= 0
                    
                    # 添加建筑表面的吸收损失
                    # 当声音穿过建筑表面时，部分能量被吸收
                    # 吸收系数和反射系数的关系：absorption + reflection ≈ 1（理想情况下）
                    # 但实际中，absorption + reflection + transmission < 1（可能有透射）
                    absorption = 0.2  # 默认吸收系数
                    reflection = 0.8  # 默认反射系数
                    
                    if polygon_absorption_list and isinstance(polygon_absorption_list, (list, tuple)) and idx < len(polygon_absorption_list):
                        absorption = float(polygon_absorption_list[idx])
                        absorption = max(0.0, min(1.0, absorption))  # 限制在 0-1 范围内
                    
                    if polygon_reflection_list and isinstance(polygon_reflection_list, (list, tuple)) and idx < len(polygon_reflection_list):
                        reflection = float(polygon_reflection_list[idx])
                        reflection = max(0.0, min(1.0, reflection))  # 限制在 0-1 范围内
                    
                    # 计算吸收损失（dB）
                    # 当声音穿过建筑表面时，能量损失 = 1 - reflection（假设透射可忽略）
                    # 吸收损失 = -10 * log10(1 - absorption)
                    # 或者，基于反射系数：损失 = -10 * log10(reflection)，表示反射后的能量损失
                    # 这里我们使用吸收系数，因为它更直接地表示能量损失
                    if absorption > 0.0:
                        # 当 absorption = 0 时，损失 = 0 dB（完全反射，无吸收）
                        # 当 absorption = 1 时，损失 = ∞（完全吸收）
                        # 使用 -10 * log10(1 - absorption) 计算吸收损失
                        absorption_loss = -10.0 * np.log10(max(1.0 - absorption, 1e-6))
                        # 将吸收损失叠加到屏障损失上
                        loss_val = loss_val + absorption_loss
                    
                    # 注意：反射系数主要用于多路径传播（声音从建筑表面反射），
                    # 这在当前的 ISO 9613-2 框架下比较复杂，暂时不考虑反射路径的贡献
                else:
                    if loss_list and idx < len(loss_list):
                        loss_val = float(loss_list[idx])
                    else:
                        loss_val = float(barrier_info.get("polygon_loss_dB", barrier_info.get("loss_dB", 10.0)))
                if barrier_info.get("debug"):
                    barrier_info["debug"].append({
                        "类型": "建筑遮挡",
                        "模式": "刀口" if mode == "knife_edge" else "简单",
                        "插入损失_dB": loss_val,
                        "多边形索引": idx,
                    })
                losses.append(loss_val)
                break
    # 注意：如果 polygons 存在但没有找到相交的屏障（即 losses 为空），
    # 应该返回 0.0，而不是默认的 loss_dB 值。
    # 只有在明确找到屏障遮挡时，才应该应用屏障损失。
    # 如果 HAVE_SHAPELY_GEOM 为 False 但 polygons 存在，无法判断屏障遮挡，
    # 应该返回 0.0，而不是应用默认损失值。

    if losses:
        if combine_mode in ("sum", "series", "cascaded"):
            # 串联多屏障：在能量域上相乘传输系数，相当于 dB 域上近似相加
            total_loss = float(sum(max(l, 0.0) for l in losses))
            return total_loss
        # 默认：取最大插入损失（与原实现兼容）
        return float(max(losses))
    # 如果没有找到任何屏障遮挡，返回 0.0（没有屏障损失）
    return 0.0


# ---------------------------------------------------------------------------
# 声功率与声压换算
# ---------------------------------------------------------------------------
def lw_db_to_power_watts(Lw_db: float) -> float:
    """将声功率级（dB re 1 pW）转换为声功率 W。"""

    return W_REF * (10.0 ** (float(Lw_db) / 10.0))


def point_source_pressure_rms_from_power(
    W: float,
    r: float,
    *,
    Q: float = 1.0,
    air_impedance: float = AIR_IMPEDANCE,
) -> float:
    """
    对自由场点声源，根据声功率 W、距离 r、指向因子 Q 计算 RMS 声压：
        p_rms = sqrt(ρc · W · Q / (4πr²))
    """

    r = float(max(r, 1e-6))
    return float(np.sqrt((air_impedance * W * Q) / (4.0 * np.pi * r * r)))


def lw_to_lp_point_source(
    Lw_db: float,
    r: float,
    *,
    Q: float = 1.0,
    A_excess_db: float = 0.0,
    air_impedance: float = AIR_IMPEDANCE,
) -> float:
    """
    将点声源声功率级 Lw（dB re 1 pW）转换为在距离 r 处的声压级 Lp（dB re 20 µPa）。

    标准物理关系：
        1. Lw → W：       W = 10^(Lw/10) · 1e-12  (W)
        2. 自由场点源：   p_rms,free = sqrt(ρc · W · Q / (4π r²))
        3. 叠加附加衰减： p_rms = p_rms,free · 10^(-A_excess_db/20)
        4. 声压级：       Lp = 20 log10(p_rms / 20µPa)

    这里 A_excess_db 可以包含大气吸收、地面效应、屏障等所有“除几何扩散之外”的额外衰减：
        A_excess_db = A_atm + A_ground + A_barrier + ...
    """

    # 1) 声功率级 → 声功率（W）
    W = lw_db_to_power_watts(Lw_db)

    # 2) 自由场点声源（仅包含几何扩散 + 指向因子 Q）
    p_free = point_source_pressure_rms_from_power(W, r, Q=Q, air_impedance=air_impedance)

    # 3) 叠加额外衰减（大气、地面、屏障等）
    amp_factor = 10.0 ** (-float(A_excess_db) / 20.0)
    p_rms = p_free * amp_factor

    # 4) 声压级
    p_rms = max(p_rms, 1e-20)
    return float(20.0 * np.log10(p_rms / P_REF))


# ---------------------------------------------------------------------------
# 主计算流程
# ---------------------------------------------------------------------------
def compute_transfer_matrix(
    sources: Sequence[Mapping],
    receivers: Sequence[np.ndarray],
    freq: float,
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
) -> np.ndarray:
    """
    计算传递矩阵 G（线性幅度）。
    输入：
    sources: 源位置 (shape = (nsources,))
    receivers: 接收点位置 (shape = (nreceivers,))
    freq: 频率 (Hz)
    ground: 地面类型，可选值为 hard/soft/porous，默认值为 hard
    barriers: 屏障信息，可选值为 loss_dB 和 edges
    environment: 环境参数
    输出：
    G: 传递矩阵 (shape = (nreceivers, nsources))
    """
    alpha = float(iso_atmospheric_absorption([freq], environment=environment)[0])
    c_met = float(getattr(environment, "c_met", 0.0)) if environment is not None else 0.0
    G = np.zeros((len(receivers), len(sources)), dtype=float)
    for j, rec in enumerate(receivers):
        rec_pos = np.asarray(rec, dtype=float)
        for i, src in enumerate(sources):
            src_pos = np.asarray(src["pos"], dtype=float)
            rd = float(np.linalg.norm(rec_pos - src_pos))
            rd = max(rd, 1e-3)
            A_div = 20.0 * np.log10(rd)
            A_atm = alpha * rd
            if environment is not None:
                # 优先使用 ISO 9613-2 标准地面类型（自动查找频率相关的 G 值）
                if environment.ground_type is not None:
                    A_ground = iso9613_ground_attenuation(freq, src_pos, rec_pos, environment.ground_type)
                elif environment.ground_G is not None:
                    A_ground = iso9613_ground_attenuation(freq, src_pos, rec_pos, environment.ground_G)
                else:
                    A_ground = iso_ground_attenuation(freq, src_pos, rec_pos, ground)
            else:
                A_ground = iso_ground_attenuation(freq, src_pos, rec_pos, ground)
            A_barrier = iso_barrier_loss(freq, src_pos, rec_pos, barriers)
            # ISO 9613‑2：Lp = Lw - A_div - A_atm - A_gr - A_bar + C_met
            # 等价到总衰减：A_total = A_div + A_atm + A_gr + A_bar - C_met
            A_total = A_div + A_atm + A_ground + A_barrier - c_met
            G[j, i] = 10.0 ** (-A_total / 20.0)
    return G


def ensure_spectrum(
    source: Mapping,
    band_centers: np.ndarray,
) -> np.ndarray:
    """
    确保源包含与频带长度匹配的谱值。
    输入：
    source: 源信息，可选值为 spectrum 和 Lw
    band_centers: 频带中心频率 (shape = (nbands,))
    输出：
    spec: 谱值 (shape = (nbands,))
    """

    if "spectrum" in source:
        spec = np.asarray(source["spectrum"], dtype=float)
        if spec.shape[0] != band_centers.shape[0]:
            raise ValueError("source spectrum length does not match band centers")
        return spec
    if "Lw" in source:
        return np.full_like(band_centers, float(source["Lw"]), dtype=float)
    raise KeyError("source must provide 'spectrum' or 'Lw'")


def compute_transfer_matrix_G(
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    band_centers: np.ndarray,
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
) -> np.ndarray:
    """
    计算能量域传递矩阵 G（按频带），满足：
        10^(Lp_ji(b)/10) = Σ_k G[b, j, k] * 10^(Lw_k(b)/10)

    G 仅由几何、大气、地面和屏障决定，与 Lw 大小无关。
    返回形状 (nbands, nreceivers, nsources)。
    """

    recs = [np.asarray(r, dtype=float) for r in receivers]
    band_centers = np.asarray(band_centers, dtype=float)
    nb = band_centers.shape[0]
    nrec = len(recs)
    ns = len(sources)
    G_energy = np.zeros((nb, nrec, ns), dtype=float)

    # 关键修正：G 矩阵应该独立于源的 Lw 值
    # 使用 Lw = 0 dB 作为参考值来计算 G 矩阵
    # 这样 G 矩阵只依赖于几何、大气、地面和屏障，与源的 Lw 值无关
    # G 矩阵的定义：G = 10^(Lp_0/10)，其中 Lp_0 是使用 Lw = 0 dB 时的声压级
    # 当使用真实的 Lw 时：p = G * 10^(Lw/10)，然后使用 lw_to_lp_point_source 验证

    for ib, freq in enumerate(band_centers):
        alpha = float(iso_atmospheric_absorption([freq], environment=environment)[0])
        c_met = float(getattr(environment, "c_met", 0.0)) if environment is not None else 0.0
        for j, rec in enumerate(recs):
            rec_pos = np.asarray(rec, dtype=float)
            for i, src in enumerate(sources):
                src_pos = np.asarray(src["pos"], dtype=float)
                rd = float(np.linalg.norm(rec_pos - src_pos))
                rd = max(rd, 1e-6)

                # 使用源的 Q 值（指向因子），但不使用源的 Lw 值
                Q = float(src.get("Q", 1.0))

                # 仅将"大气吸收 + 地面效应 + 屏障"等作为附加衰减，
                # 几何扩散（1/r²）由点声源物理公式内部统一处理，避免重复计算 A_div。
                A_atm = alpha * rd
                if environment is not None:
                    # 优先使用 ISO 9613-2 标准地面类型（自动查找频率相关的 G 值）
                    if environment.ground_type is not None:
                        A_ground = iso9613_ground_attenuation(freq, src_pos, rec_pos, environment.ground_type)
                    elif environment.ground_G is not None:
                        A_ground = iso9613_ground_attenuation(freq, src_pos, rec_pos, environment.ground_G)
                    else:
                        A_ground = iso_ground_attenuation(freq, src_pos, rec_pos, ground)
                else:
                    A_ground = iso_ground_attenuation(freq, src_pos, rec_pos, ground)
                A_barrier = iso_barrier_loss(freq, src_pos, rec_pos, barriers)
                # ISO 9613‑2：A_excess = A_atm + A_gr + A_bar - C_met
                A_excess = A_atm + A_ground + A_barrier - c_met

                # 关键修正：G 矩阵应该直接等于使用单位 Lw (0 dB) 时的能量传递系数
                # 而不是使用参考 Lw 值计算。
                # 
                # G 矩阵的物理意义：当源强为 Lw 时，接收点的能量为 p = G * 10^(Lw/10)
                # 这意味着 G 应该等于使用 Lw = 0 dB 时的能量值（即 10^(Lp_0/10)）
                # 其中 Lp_0 是使用 Lw = 0 dB 时的声压级
                # 
                # 但是，由于 lw_to_lp_point_source 函数内部已经包含了完整的物理换算，
                # 我们需要使用一个固定的参考值来计算 G。
                # 
                # 实际上，G 矩阵应该满足：p = G * q，其中 p = 10^(Lp/10), q = 10^(Lw/10)
                # 如果 G = 10^(Lp_ref/10) / 10^(Lw_ref/10)，那么：
                # p = (10^(Lp_ref/10) / 10^(Lw_ref/10)) * 10^(Lw/10) = 10^(Lp_ref/10) * 10^((Lw - Lw_ref)/10)
                # 这意味着 Lp = Lp_ref + (Lw - Lw_ref)
                # 
                # 但是，从物理上看，Lp 和 Lw 的关系不是简单的线性关系，因为存在几何扩散等非线性因素。
                # 
                # 正确的做法是：G 应该直接等于使用 Lw = 0 dB 时的能量值
                # 即：G = 10^(Lp_0/10)，其中 Lp_0 = lw_to_lp_point_source(0, rd, Q, A_excess)
                Lw_for_G = 0.0  # 使用 0 dB 作为参考值来计算 G 矩阵
                Lp_for_G = lw_to_lp_point_source(Lw_for_G, rd, Q=Q, A_excess_db=A_excess)
                G_energy[ib, j, i] = 10.0 ** (Lp_for_G / 10.0)
                
                # 调试信息：验证 G 矩阵计算（仅对第一个频带、第一个接收点、第一个源输出）
                if DEBUG_ITERATIVE and ib == 0 and j == 0 and i == 0:
                    print(f"[ESM] G 矩阵计算验证:")
                    print(f"  Lw_for_G = {Lw_for_G:.2f} dB (使用 0 dB 作为参考值)")
                    print(f"  Lp_for_G = {Lp_for_G:.2f} dB (使用 Lw = 0 dB 时的声压级)")
                    print(f"  G = {G_energy[ib, j, i]:.2e} = 10^({Lp_for_G:.2f}/10)")
                    print(f"  验证：如果使用 Lw = 90.0 dB，那么:")
                    test_lw = 90.0
                    test_q = 10.0 ** (test_lw / 10.0)
                    test_p = G_energy[ib, j, i] * test_q
                    test_lp = 10.0 * np.log10(max(test_p, 1e-20))
                    expected_lp = lw_to_lp_point_source(test_lw, rd, Q=Q, A_excess_db=A_excess)
                    print(f"    p = G * 10^({test_lw:.2f}/10) = {G_energy[ib, j, i]:.2e} * {test_q:.2e} = {test_p:.2e}")
                    print(f"    Lp = 10*log10(p) = {test_lp:.2f} dB")
                    print(f"    应该等于使用 lw_to_lp_point_source({test_lw:.2f}, ...) 计算的值 = {expected_lp:.2f} dB")
                    if abs(test_lp - expected_lp) < 0.1:
                        print(f"    ✓ 验证通过：G 矩阵计算正确")
                    else:
                        print(f"    ✗ 验证失败：G 矩阵计算错误，差异 = {abs(test_lp - expected_lp):.2f} dB")

    return G_energy


def apply_source_spectrum(
    G_energy: np.ndarray,
    spectra_per_source: Sequence[np.ndarray],
    band_centers: np.ndarray,
) -> SimulationResult:
    """
    在已知能量传递矩阵 G_energy 的情况下，将各源频谱应用到接收点：
        10^(Lp_j(b)/10) = Σ_k G[b, j, k] * 10^(Lw_k(b)/10)
    """

    band_centers = np.asarray(band_centers, dtype=float)
    G = np.asarray(G_energy, dtype=float)
    nb, nrec, ns = G.shape

    specs = [np.asarray(spec, dtype=float) for spec in spectra_per_source]
    if any(spec.shape[0] != nb for spec in specs):
        raise ValueError("All source spectra must have length equal to band_centers")

    Lw_lin = np.stack([10.0 ** (spec / 10.0) for spec in specs], axis=0)  # (ns, nb)
    all_lp = np.zeros((nb, nrec), dtype=float)
    for ib in range(nb):
        G_b = G[ib, :, :]  # (nrec, ns)
        Lw_lin_b = Lw_lin[:, ib]  # (ns,)
        E_b = G_b @ Lw_lin_b  # (nrec,)
        all_lp[ib, :] = 10.0 * np.log10(np.maximum(E_b, 1e-20))

    A_db = a_weighting(band_centers)
    A_lin = 10.0 ** (A_db / 10.0)
    laeq = 10.0 * np.log10(np.sum(A_lin[:, None] * 10.0 ** (all_lp / 10.0), axis=0) + 1e-12)

    return SimulationResult(band_centers=band_centers, lp_bands=all_lp, laeq=laeq)


def run_esm_iso(
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
    band_centers: Optional[np.ndarray] = None,
    coherent: bool = False,
) -> SimulationResult:
    """
    运行 ISO 9613‑2 等效源模拟（Lw→Lp 计算）。

    说明：
        - 为向后兼容保留函数名 `run_esm_iso`，其内部实现已与 `run_esm_iso9613_2` 完全一致，
          即默认采用 ISO 9613‑2 风格的传播模型。
        - coherent 参数目前保留以兼容旧接口，内部仍采用能量叠加（非相干）。
    """

    return run_esm_iso9613_2(
        sources,
        receivers,
        ground=ground,
        barriers=barriers,
        environment=environment,
        band_centers=band_centers,
        coherent=coherent,
    )


def run_esm_iso9613_2(
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
    band_centers: Optional[np.ndarray] = None,
    coherent: bool = False,
) -> SimulationResult:
    """
    按 ISO 9613‑2 思路计算的等效源传播模式。

    说明：
        - 在当前实现中，采用与 `run_esm_iso` 相同的物理内核（大气吸收 + 地面效应 + 屏障损失），
          但该接口预留用于逐步替换为“严格条款级”的 ISO 9613‑2 A_div/A_atm/A_gr/A_bar 公式。
        - 频带处理、能量叠加和 A 加权与现有等效源框架完全一致，仅传播核的标定与参数
          将在后续版本中收紧到标准条款。
    """

    recs = [np.asarray(r, dtype=float) for r in receivers]
    band_centers = band_centers if band_centers is not None else third_octave_centers()
    spectra_per_source = [ensure_spectrum(src, band_centers) for src in sources]

    # 当前阶段：调用与 ISO 风格等效源相同的传递矩阵计算，
    # 后续可在此处替换为严格 ISO 9613‑2 版本的 A_div/A_atm/A_gr/A_bar。
    G_energy = compute_transfer_matrix_G(
        sources,
        recs,
        band_centers,
        ground=ground,
        barriers=barriers,
        environment=environment,
    )
    return apply_source_spectrum(G_energy, spectra_per_source, band_centers)


# 调试标志：是否输出迭代优化信息
DEBUG_ITERATIVE = True


def solve_sources_least_squares(
    G: np.ndarray,
    p_meas: np.ndarray,
    alpha: float = 0.0,
    *,
    use_iterative: bool = True,
    max_iterations: int = 20,
    tolerance: float = 1e-3,
    huber_threshold: float = 2.0,
) -> np.ndarray:
    """
    带 Tikhonov 正则的最小二乘求解（默认使用迭代加权优化，Huber 方法）。

    如果 use_iterative=True（默认），使用迭代加权优化（Huber 方法）：
        - 自动降低异常值权重
        - 逐步优化，收敛到更稳健的解
        - 自适应调整正则化系数

    如果 use_iterative=False，使用传统一次性最小二乘：
        min ||G q - p_meas||^2 + α ||q||^2

    参数：
    - G: 传递矩阵，形状 (nrec, nsources)
    - p_meas: 测量声压级（线性幅度），形状 (nrec,)
    - alpha: Tikhonov 正则化系数
    - use_iterative: 是否使用迭代加权优化（默认 True）
    - max_iterations: 最大迭代次数（仅当 use_iterative=True 时有效）
    - tolerance: 收敛容差（仅当 use_iterative=True 时有效）
    - huber_threshold: Huber 权重阈值（标准差倍数，仅当 use_iterative=True 时有效）

    返回：
    - q: 源强向量，形状 (nsources,)
    """

    G = np.asarray(G, dtype=float)
    p = np.asarray(p_meas, dtype=float).reshape(-1)
    nrec, ns = G.shape
    if p.shape[0] != nrec:
        raise ValueError("p_meas length must match number of rows of G")

    # 默认使用迭代加权优化（Huber 方法）
    if use_iterative:
        if DEBUG_ITERATIVE:
            print(f"[ESM] 使用迭代加权优化（Huber 方法）：{nrec} 个测量点，{ns} 个源，α={alpha:.4f}")
        return _solve_weighted_least_squares_huber(
            G, p, alpha=alpha, max_iterations=max_iterations, tolerance=tolerance, huber_threshold=huber_threshold
        )

    # 传统一次性最小二乘（向后兼容）
    if DEBUG_ITERATIVE:
        print(f"[ESM] 使用传统最小二乘（等权重）：{nrec} 个测量点，{ns} 个源，α={alpha:.4f}")
    A = G.T @ G
    if alpha > 0.0:
        A = A + alpha * np.eye(ns, dtype=float)
    b = G.T @ p
    q = np.linalg.solve(A, b)
    return q


def _solve_weighted_least_squares_huber(
    G: np.ndarray,
    p_meas: np.ndarray,
    alpha: float = 0.01,
    max_iterations: int = 20,
    tolerance: float = 1e-3,
    huber_threshold: float = 2.0,
) -> np.ndarray:
    """
    使用 Huber 迭代加权最小二乘求解源强。

    算法流程：
    1. 初始化：q = 小值，W = I（单位权重矩阵）
    2. 迭代：
       a. 计算残差 r = G @ q - p_meas
       b. 使用 Huber 方法更新权重 W（异常值降权）
       c. 求解加权最小二乘：min ||W^(1/2)(G q - p_meas)||^2 + α ||q||^2
       d. 检查收敛（残差相对变化 < tolerance）
    3. 返回优化后的 q

    参数：
    - G: 传递矩阵，形状 (nrec, nsources)
    - p_meas: 测量声压级（线性幅度），形状 (nrec,)
    - alpha: Tikhonov 正则化系数（默认 0.01）
    - max_iterations: 最大迭代次数（默认 20）
    - tolerance: 收敛容差（默认 1e-3）
    - huber_threshold: Huber 权重阈值，标准差倍数（默认 2.0）

    返回：
    - q: 优化后的源强向量，形状 (nsources,)
    """
    G = np.asarray(G, dtype=float)
    p = np.asarray(p_meas, dtype=float).reshape(-1)
    nrec, ns = G.shape

    # 初始化
    q = np.ones(ns, dtype=float) * 1e-6  # 初始源强（小值避免数值问题）
    W = np.eye(nrec, dtype=float)  # 初始权重矩阵（单位阵）
    residuals: List[float] = []
    current_alpha = alpha

    if DEBUG_ITERATIVE:
        print(f"[ESM] Huber 迭代优化开始：最大迭代 {max_iterations}，容差 {tolerance:.6f}，阈值 {huber_threshold:.2f}σ")

    for iter_idx in range(max_iterations):
        # 计算当前预测值和残差
        p_pred = G @ q
        residual = p_pred - p_meas
        residual_norm = float(np.linalg.norm(residual))
        residuals.append(residual_norm)

        # Huber 权重更新：对异常值降权
        std_residual = float(np.std(residual))
        threshold = huber_threshold * std_residual
        w_diag = np.ones(nrec, dtype=float)
        mask = np.abs(residual) > threshold
        n_outliers = int(np.sum(mask))
        if np.any(mask):
            # 异常点权重降低：w = threshold / |residual|
            w_diag[mask] = threshold / np.maximum(np.abs(residual[mask]), 1e-12)
        W = np.diag(w_diag)

        # 加权最小二乘求解
        # min ||W^(1/2)(G q - p_meas)||^2 + α ||q||^2
        W_sqrt = np.sqrt(W)
        G_weighted = W_sqrt @ G
        p_weighted = W_sqrt @ p
        A = G_weighted.T @ G_weighted
        if current_alpha > 0.0:
            A = A + current_alpha * np.eye(ns, dtype=float)
        b = G_weighted.T @ p_weighted

        try:
            q_new = np.linalg.solve(A, b)
            # 非负约束（源强不能为负）
            q_new = np.maximum(q_new, 1e-12)
            q = q_new
        except np.linalg.LinAlgError:
            # 矩阵奇异，停止迭代
            break

        # 自适应调整 alpha
        if iter_idx > 2 and len(residuals) >= 2:
            residual_change = abs(residuals[-2] - residuals[-1]) / max(residuals[-2], 1e-12)
            if residual_change < tolerance * 0.1:
                # 收敛太快 → 可能过拟合 → 降低 alpha
                current_alpha = max(current_alpha * 0.9, alpha * 0.1)
            elif residual_change > tolerance * 10:
                # 收敛太慢 → 可能欠拟合 → 提高 alpha
                current_alpha = min(current_alpha * 1.1, alpha * 10.0)

        # 检查收敛
        if iter_idx > 0 and len(residuals) >= 2:
            residual_change = abs(residuals[-2] - residuals[-1]) / max(residuals[-2], 1e-12)
            if DEBUG_ITERATIVE and (iter_idx % 5 == 0 or iter_idx < 3):
                print(f"[ESM] 迭代 {iter_idx + 1}/{max_iterations}：残差={residual_norm:.4f}，变化={residual_change:.6f}，异常点={n_outliers}，α={current_alpha:.4f}")
            if residual_change < tolerance:
                # 收敛，返回结果
                if DEBUG_ITERATIVE:
                    print(f"[ESM] Huber 迭代优化收敛：{iter_idx + 1} 次迭代，最终残差={residual_norm:.4f}")
                return q

    # 达到最大迭代次数，返回当前结果
    if DEBUG_ITERATIVE:
        print(f"[ESM] Huber 迭代优化完成（达到最大迭代次数）：{max_iterations} 次迭代，最终残差={residuals[-1] if residuals else float('inf'):.4f}")
    return q


@dataclass
class IterativeOptimizationResult:
    """迭代优化结果"""

    q_optimized: np.ndarray  # 优化后的源强向量
    residuals: List[float]  # 每轮残差
    weights: List[np.ndarray]  # 每轮权重
    converged: bool  # 是否收敛
    iterations: int  # 迭代次数
    final_residual: float  # 最终残差
    q_history: Optional[List[np.ndarray]] = None  # 每轮源强历史（可选）
    p_pred_final: Optional[np.ndarray] = None  # 最终预测值（可选）
    p_meas: Optional[np.ndarray] = None  # 测量值（可选）
    alpha_history: Optional[List[float]] = None  # 正则化系数历史（可选）


def iterative_weighted_esm_optimization(
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    p_meas: np.ndarray,
    band_centers: np.ndarray,
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
    max_iterations: int = 20,
    tolerance: float = 1e-3,
    weight_method: str = "huber",
    huber_threshold: float = 2.0,
    callback: Optional[callable] = None,
) -> IterativeOptimizationResult:
    """
    迭代加权等效源优化算法（IWES），用于从测量数据反推源强。

    算法流程：
    1. 初始化：计算初始 G 矩阵，使用 (Lw_min + Lw_max) / 2 作为初始值
    2. 迭代：
       a. 计算残差 r = G @ q - p_meas
       b. 根据残差更新权重 W（Huber 或 IRLS）
       c. 求解加权最小二乘：min ||W^(1/2)(G q - p_meas)||^2
       d. 应用 Lw_min/Lw_max 硬约束投影
       e. 检查收敛（残差变化 < tolerance）
    3. 返回优化后的 q 和迭代历史

    参数：
    - sources: 源位置和参数（用于计算 G），每个源应包含 meta["Lw_min"] 和 meta["Lw_max"]
    - receivers: 接收点位置
    - p_meas: 测量声压级（线性幅度，10^(Lp/10)），形状 (nrec,)
    - band_centers: 频带中心频率
    - max_iterations: 最大迭代次数
    - tolerance: 收敛容差（残差相对变化）
    - weight_method: 权重更新方法，"huber" 或 "irls"
    - huber_threshold: Huber 权重阈值（标准差倍数）
    - callback: 每轮迭代回调函数 callback(iter, q, residual, weights)

    返回：
    - IterativeOptimizationResult
    """
    p_meas = np.asarray(p_meas, dtype=float).reshape(-1)
    nrec = len(receivers)
    ns = len(sources)
    if p_meas.shape[0] != nrec:
        raise ValueError(f"p_meas length {p_meas.shape[0]} must match receivers {nrec}")

    # 为每个声源准备 Lw_min/Lw_max（dB）硬约束，用于迭代后的投影
    lw_min_db = np.full(ns, -np.inf, dtype=float)
    lw_max_db = np.full(ns, +np.inf, dtype=float)
    for i, src in enumerate(sources):
        try:
            meta = src.get("meta", {})
            if "Lw_min" in meta:
                lw_min_db[i] = float(meta["Lw_min"])
            elif "Lw_min" in src:
                lw_min_db[i] = float(src["Lw_min"])
        except Exception:
            pass
        try:
            meta = src.get("meta", {})
            if "Lw_max" in meta:
                lw_max_db[i] = float(meta["Lw_max"])
            elif "Lw_max" in src:
                lw_max_db[i] = float(src["Lw_max"])
        except Exception:
            pass
    # 确保下限不大于上限
    for i in range(ns):
        if lw_min_db[i] > lw_max_db[i]:
            tmp = lw_min_db[i]
            lw_min_db[i] = lw_max_db[i]
            lw_max_db[i] = tmp

    # 计算能量域 G 矩阵（按频带）
    G_energy = compute_transfer_matrix_G(
        sources,
        receivers,
        band_centers,
        ground=ground,
        barriers=barriers,
        environment=environment,
    )
    # 使用 A 加权后的等效 G（使用未归一化的 A_lin，与 apply_source_spectrum 一致）
    A_weights = a_weighting(band_centers)
    A_lin = 10.0 ** (A_weights / 10.0)  # 未归一化，与 apply_source_spectrum 一致
    G_single = np.sum(G_energy * A_lin[:, None, None], axis=0)  # (nrec, ns)

    # 初始化：只使用 (Lw_min + Lw_max) / 2 作为初始值
    # 这是唯一允许的初始值设置方式，确保优化算法的稳定性和可预测性
    q = np.ones(ns, dtype=float) * 1e-6  # 默认小值（仅用于没有范围信息的情况）
    missing_ranges = []  # 记录缺少范围信息的声源
    
    for i in range(ns):
        if np.isfinite(lw_min_db[i]) and np.isfinite(lw_max_db[i]):
            # 使用允许范围的中点作为初始值（唯一允许的方式）
            lw_midpoint = (lw_min_db[i] + lw_max_db[i]) / 2.0
            q[i] = 10.0 ** (lw_midpoint / 10.0)
        else:
            # 缺少范围信息，记录警告
            src = sources[i]
            src_name = src.get("name", f"声源{i+1}")
            missing_ranges.append((i+1, src_name))
            # 如果没有完整的范围信息，使用默认小值（这会导致优化失败）
            # 用户必须在GUI中设置允许范围
            q[i] = 1e-6
            if DEBUG_ITERATIVE:
                if np.isfinite(lw_min_db[i]):
                    print(f"[ESM] 警告：声源 {i+1} ({src_name}) 只有 Lw_min = {lw_min_db[i]:.1f} dB，缺少 Lw_max。需要设置完整的允许范围！")
                elif np.isfinite(lw_max_db[i]):
                    print(f"[ESM] 警告：声源 {i+1} ({src_name}) 只有 Lw_max = {lw_max_db[i]:.1f} dB，缺少 Lw_min。需要设置完整的允许范围！")
                else:
                    print(f"[ESM] 严重警告：声源 {i+1} ({src_name}) 未设置 Lw_min/Lw_max。优化算法要求必须设置完整的允许范围！")
    
    # 如果有声源缺少范围信息，在调试输出中给出明确提示
    if missing_ranges and DEBUG_ITERATIVE:
        print(f"[ESM] 错误：以下 {len(missing_ranges)} 个声源缺少允许范围（Lw_min/Lw_max）：")
        for idx, name in missing_ranges:
            print(f"  - 声源 {idx} ({name})")
        print(f"[ESM] 请为这些声源设置允许范围，或选择正确的声源类型（如变压器类型）以自动设置范围。")
    
    if DEBUG_ITERATIVE:
        q_lw_db = 10.0 * np.log10(np.maximum(q, 1e-12))
        print(f"[ESM] 使用 Lw_min/Lw_max 中点作为初始值: {q_lw_db.tolist()} dB")
    
    W = np.eye(nrec, dtype=float)  # 初始权重矩阵（单位阵）
    residuals: List[float] = []
    weights_history: List[np.ndarray] = []
    q_history: List[np.ndarray] = []

    for iter_idx in range(max_iterations):
        # 计算当前预测值
        p_pred = G_single @ q
        residual = p_pred - p_meas
        residual_norm = float(np.linalg.norm(residual))
        residuals.append(residual_norm)
        
        # 调试信息：每步迭代的详细状态
        if DEBUG_ITERATIVE and (iter_idx < 3 or iter_idx % 5 == 0 or iter_idx == max_iterations - 1):
            q_lw_db = 10.0 * np.log10(np.maximum(q, 1e-12))
            p_pred_db = 10.0 * np.log10(np.maximum(p_pred, 1e-12))
            p_meas_db = 10.0 * np.log10(np.maximum(p_meas, 1e-12))
            mae_db = float(np.mean(np.abs(p_pred_db - p_meas_db)))
            print(f"[ESM] 迭代 {iter_idx + 1}/{max_iterations}:")
            print(f"  q (Lw): {q_lw_db.tolist()} dB")
            print(f"  预测值范围: {p_pred_db.min():.2f} 到 {p_pred_db.max():.2f} dB")
            print(f"  实测值范围: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
            print(f"  残差范数: {residual_norm:.4e}")
            print(f"  MAE: {mae_db:.2f} dB")

        # 更新权重
        if weight_method == "huber":
            # Huber 权重：对异常值降权
            std_residual = float(np.std(residual))
            threshold = huber_threshold * std_residual
            w_diag = np.ones(nrec, dtype=float)
            mask = np.abs(residual) > threshold
            if np.any(mask):
                w_diag[mask] = threshold / np.maximum(np.abs(residual[mask]), 1e-12)
            W = np.diag(w_diag)
        elif weight_method == "irls":
            # IRLS (Iteratively Reweighted Least Squares)
            eps = 1e-6
            w_diag = 1.0 / np.maximum(np.abs(residual), eps)
            w_diag = w_diag / np.max(w_diag)  # 归一化
            W = np.diag(w_diag)
        else:
            W = np.eye(nrec, dtype=float)

        weights_history.append(np.diag(W).copy())
        q_history.append(q.copy())

        # 加权最小二乘求解（无正则化）
        # min ||W^(1/2)(G q - p_meas)||^2
        W_sqrt = np.sqrt(W)
        G_weighted = W_sqrt @ G_single
        p_weighted = W_sqrt @ p_meas
        A = G_weighted.T @ G_weighted
        b = G_weighted.T @ p_weighted
        
        # 求解加权最小二乘问题
        try:
            q_new = np.linalg.solve(A, b)
            # 非负约束（源强不能为负）
            q_new = np.maximum(q_new, 1e-12)

            # Lw_min/Lw_max 硬约束投影：
            # 1. 将 q_new 转为 Lw（dB）
            # 2. 在每个源的允许范围内进行裁剪
            # 3. 再转换回线性域，作为新的 q
            if np.any(np.isfinite(lw_min_db)) or np.any(np.isfinite(lw_max_db)):
                q_new_lw_db = 10.0 * np.log10(np.maximum(q_new, 1e-12))
                # 仅对有限的上下限进行裁剪，其余保持原值
                if np.any(np.isfinite(lw_min_db)):
                    q_new_lw_db = np.maximum(q_new_lw_db, lw_min_db)
                if np.any(np.isfinite(lw_max_db)):
                    q_new_lw_db = np.minimum(q_new_lw_db, lw_max_db)
                q_new = 10.0 ** (q_new_lw_db / 10.0)
            
            # 调试信息：求解后的变化
            if DEBUG_ITERATIVE and (iter_idx < 3 or iter_idx % 5 == 0):
                q_new_lw_db = 10.0 * np.log10(np.maximum(q_new, 1e-12))
                q_old_lw_db = 10.0 * np.log10(np.maximum(q, 1e-12))
                q_change_db = q_new_lw_db - q_old_lw_db
                print(f"  求解后变化:")
                print(f"    旧 q (Lw): {q_old_lw_db.tolist()} dB")
                print(f"    新 q (Lw): {q_new_lw_db.tolist()} dB")
                print(f"    变化: {q_change_db.tolist()} dB")
            
            q = q_new
        except np.linalg.LinAlgError:
            # 矩阵奇异，停止迭代
            if DEBUG_ITERATIVE:
                print(f"[ESM] 警告：矩阵奇异，停止迭代（迭代 {iter_idx + 1}）")
            break

        # 回调
        if callback:
            try:
                callback(iter_idx, q, residual_norm, np.diag(W))
            except Exception:
                pass

        # 检查收敛
        if iter_idx > 0:
            if len(residuals) >= 2:
                residual_change = abs(residuals[-2] - residuals[-1]) / max(residuals[-2], 1e-12)
                if residual_change < tolerance:
                    p_pred_final = G_single @ q
                    return IterativeOptimizationResult(
                        q_optimized=q,
                        residuals=residuals,
                        weights=weights_history,
                        converged=True,
                        iterations=iter_idx + 1,
                        final_residual=residual_norm,
                        q_history=q_history,
                        p_pred_final=p_pred_final,
                        p_meas=p_meas,
                        alpha_history=None,
                    )

    # 达到最大迭代次数
    p_pred_final = G_single @ q if len(residuals) > 0 else None
    return IterativeOptimizationResult(
        q_optimized=q,
        residuals=residuals,
        weights=weights_history,
        converged=len(residuals) >= 2 and abs(residuals[-2] - residuals[-1]) / max(residuals[-2], 1e-12) < tolerance * 10,
        iterations=max_iterations,
        final_residual=residuals[-1] if residuals else float("inf"),
        q_history=q_history,
        p_pred_final=p_pred_final,
        p_meas=p_meas,
        alpha_history=None,
    )


def adaptive_weight_method_selection(
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    p_meas: np.ndarray,
    band_centers: np.ndarray,
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
    max_iterations: int = 20,
    tolerance: float = 1e-3,
    huber_threshold: float = 2.0,
    callback: Optional[callable] = None,
) -> Tuple[IterativeOptimizationResult, str]:
    """
    自适应选择权重方法（Huber 或 IRLS），自动选择效果更好的方法。
    
    策略：
    1. 同时运行 Huber 和 IRLS 两种方法
    2. 比较最终残差、MAE、收敛速度等指标
    3. 选择综合效果更好的方法
    
    参数：
    - 与 iterative_weighted_esm_optimization 相同
    
    返回：
    - (result, selected_method): 优化结果和选择的方法名称
    """
    if DEBUG_ITERATIVE:
        print(f"[ESM] 自适应权重方法选择：同时运行 Huber 和 IRLS 方法...")
    
    # 运行 Huber 方法
    if DEBUG_ITERATIVE:
        print(f"[ESM] 运行 Huber 方法（阈值={huber_threshold}）...")
    result_huber = iterative_weighted_esm_optimization(
        sources=sources,
        receivers=receivers,
        p_meas=p_meas,
        band_centers=band_centers,
        ground=ground,
        barriers=barriers,
        environment=environment,
        max_iterations=max_iterations,
        tolerance=tolerance,
        weight_method="huber",
        huber_threshold=huber_threshold,
        callback=None,  # 禁用回调，避免重复输出
    )
    
    # 运行 IRLS 方法
    if DEBUG_ITERATIVE:
        print(f"[ESM] 运行 IRLS 方法...")
    result_irls = iterative_weighted_esm_optimization(
        sources=sources,
        receivers=receivers,
        p_meas=p_meas,
        band_centers=band_centers,
        ground=ground,
        barriers=barriers,
        environment=environment,
        max_iterations=max_iterations,
        tolerance=tolerance,
        weight_method="irls",
        huber_threshold=huber_threshold,  # IRLS 不使用此参数，但保持接口一致
        callback=None,  # 禁用回调，避免重复输出
    )
    
    # 计算评估指标
    def evaluate_result(result: IterativeOptimizationResult) -> Dict[str, float]:
        """评估优化结果"""
        metrics = {}
        
        # 1. 最终残差（越小越好）
        metrics["final_residual"] = result.final_residual
        
        # 2. 平均绝对误差 MAE（越小越好）
        if result.p_pred_final is not None and result.p_meas is not None:
            p_pred_db = 10.0 * np.log10(np.maximum(result.p_pred_final, 1e-12))
            p_meas_db = 10.0 * np.log10(np.maximum(result.p_meas, 1e-12))
            mae = float(np.mean(np.abs(p_pred_db - p_meas_db)))
            metrics["mae"] = mae
        else:
            metrics["mae"] = float("inf")
        
        # 3. 收敛速度（迭代次数，越小越好）
        metrics["iterations"] = float(result.iterations)
        
        # 4. 是否收敛（收敛更好）
        metrics["converged"] = 1.0 if result.converged else 0.0
        
        # 5. 残差改善幅度（从初始到最终，越大越好）
        if len(result.residuals) >= 2:
            initial_residual = result.residuals[0]
            final_residual = result.residuals[-1]
            improvement = (initial_residual - final_residual) / max(initial_residual, 1e-12)
            metrics["improvement"] = improvement
        else:
            metrics["improvement"] = 0.0
        
        # 6. 综合得分（加权平均，越小越好）
        # 权重：残差 40%，MAE 30%，迭代次数 20%，收敛 10%
        # 归一化处理：使用相对值
        metrics["score"] = (
            0.4 * metrics["final_residual"] / max(metrics["final_residual"], 1e-12) +
            0.3 * metrics["mae"] / max(metrics["mae"], 1e-12) +
            0.2 * metrics["iterations"] / max(metrics["iterations"], 1.0) -
            0.1 * metrics["converged"]  # 收敛是加分项
        )
        
        return metrics
    
    # 评估两种方法
    metrics_huber = evaluate_result(result_huber)
    metrics_irls = evaluate_result(result_irls)
    
    if DEBUG_ITERATIVE:
        print(f"\n[ESM] 方法比较结果：")
        print(f"  Huber: 残差={metrics_huber['final_residual']:.4e}, MAE={metrics_huber['mae']:.2f} dB, "
              f"迭代={metrics_huber['iterations']:.0f}, 收敛={metrics_huber['converged']:.0f}, "
              f"得分={metrics_huber['score']:.4f}")
        print(f"  IRLS:  残差={metrics_irls['final_residual']:.4e}, MAE={metrics_irls['mae']:.2f} dB, "
              f"迭代={metrics_irls['iterations']:.0f}, 收敛={metrics_irls['converged']:.0f}, "
              f"得分={metrics_irls['score']:.4f}")
    
    # 选择更好的方法（得分越小越好）
    if metrics_huber["score"] <= metrics_irls["score"]:
        selected_method = "huber"
        selected_result = result_huber
        if DEBUG_ITERATIVE:
            print(f"[ESM] 选择 Huber 方法（得分更优：{metrics_huber['score']:.4f} vs {metrics_irls['score']:.4f}）")
    else:
        selected_method = "irls"
        selected_result = result_irls
        if DEBUG_ITERATIVE:
            print(f"[ESM] 选择 IRLS 方法（得分更优：{metrics_irls['score']:.4f} vs {metrics_huber['score']:.4f}）")
    
    # 如果用户提供了回调函数，使用选择的方法的结果调用一次
    if callback is not None:
        callback(
            selected_result.iterations - 1,
            selected_result.q_optimized,
            selected_result.residuals[-1] if selected_result.residuals else 0.0,
            selected_result.weights[-1] if selected_result.weights else np.ones(len(receivers)),
        )
    
    return selected_result, selected_method


# ---------------------------------------------------------------------------
# 数据与后处理工具
# ---------------------------------------------------------------------------
def load_spectrum_csv(path: str, band_centers: np.ndarray) -> np.ndarray:
    """读取 CSV 并插值到目标频带。"""

    df = pd.read_csv(path)
    if "freq" not in df.columns:
        df = df.dropna(axis=1, how="all")
        df = df.iloc[:, :2]
        df.columns = ["freq", "Lw"]
    if "Lw" not in df.columns:
        if "Lw_dB" in df.columns:
            df = df.rename(columns={"Lw_dB": "Lw"})
        else:
            raise ValueError("CSV must contain columns 'freq' and 'Lw' (or 'Lw_dB').")
    freqs = df["freq"].to_numpy(dtype=float)
    Lw = df["Lw"].to_numpy(dtype=float)
    return np.interp(band_centers, freqs, Lw, left=Lw[0], right=Lw[-1])


def flat_spectrum_from_overall(Lw_overall: float, band_centers: np.ndarray) -> np.ndarray:
    """根据总体 Lw 生成平坦频谱。"""

    return np.full_like(band_centers, float(Lw_overall), dtype=float)


def laeq_dataframe(
    receivers: Sequence[Sequence[float]],
    laeq: Sequence[float],
    *,
    include_height: bool = False,
) -> pd.DataFrame:
    """构造包含接收点坐标与 LAeq 的 DataFrame。"""

    recs = np.asarray(receivers, dtype=float)
    data = {"x": recs[:, 0], "y": recs[:, 1], "LAeq_dB": laeq}
    if include_height and recs.shape[1] >= 3:
        data["z"] = recs[:, 2]
    return pd.DataFrame(data)


def interpolate_noise_field(
    receiver_positions: np.ndarray,
    values: np.ndarray,
    *,
    grid_points: int = 160,
    padding: float = 1.0,
    methods: Sequence[str] = ("cubic", "linear", "nearest"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将离散接收点值插值到规则网格。"""

    pts = np.asarray(receiver_positions, dtype=float)
    vals = np.asarray(values, dtype=float)
    if pts.shape[0] == 0:
        raise ValueError("receiver_positions must not be empty")

    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    span_x = x_max - x_min
    span_y = y_max - y_min

    if span_x < 1e-9:
        span_x = max(1.0, padding)
        x_min = pts[:, 0].mean() - span_x / 2.0
        x_max = pts[:, 0].mean() + span_x / 2.0
    else:
        x_min -= padding
        x_max += padding

    if span_y < 1e-9:
        span_y = max(1.0, padding)
        y_min = pts[:, 1].mean() - span_y / 2.0
        y_max = pts[:, 1].mean() + span_y / 2.0
    else:
        y_min -= padding
        y_max += padding

    xi = np.linspace(x_min, x_max, grid_points)
    yi = np.linspace(y_min, y_max, grid_points)
    Xi, Yi = np.meshgrid(xi, yi)

    points = pts[:, :2]
    rank = np.linalg.matrix_rank(points - points.mean(axis=0))

    if rank < 2:
        order = np.argsort(points[:, 0])
        zi_line = np.interp(xi, points[order, 0], vals[order])
        Zi = np.tile(zi_line, (grid_points, 1))
    else:
        Zi = None
        for method in methods:
            Zi = griddata((points[:, 0], points[:, 1]), vals, (Xi, Yi), method=method)
            if Zi is not None and not np.all(np.isnan(Zi)):
                break
        if Zi is None:
            Zi = np.full_like(Xi, np.nanmean(vals))
    Zi = np.nan_to_num(Zi, nan=np.nanmean(vals))
    return Xi, Yi, Zi


def save_outputs(
    result: SimulationResult,
    receivers: Sequence[Sequence[float]],
    *,
    output_dir: str,
    basename: str = "LAeq",
    save_tif: bool = True,
    cmap: str = "jet",
) -> Tuple[str, str, Optional[str]]:
    """保存 CSV/PNG/GeoTIFF，返回生成文件路径。"""

    recs = np.asarray(receivers, dtype=float)
    df = laeq_dataframe(recs, result.laeq)

    csv_path = f"{output_dir}/Lp_results.csv"
    png_path = f"{output_dir}/map_{basename}.png"
    tif_path = f"{output_dir}/map_{basename}.tif" if save_tif and HAVE_RASTERIO else None

    df.to_csv(csv_path, index=False)

    Xi, Yi, Zi = interpolate_noise_field(recs, result.laeq, grid_points=160, padding=1.0)

    import matplotlib.pyplot as plt  # 延迟导入避免非交互环境开销
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Songti SC",
        "STHeiti",
        "Heiti SC",
        "Arial Unicode MS",
    ]

    plt.figure(figsize=(8, 4))
    # 12 个固定色阶，对应 20–85 dB 之间的典型噪声等级
    # 浅绿（20）、绿（35）、深绿（40）、黄（45）、灰（50）、
    # 橙（55）、红（60）、深红（65）、紫（70）、蓝（75）、
    # 深蓝（80）、黑（85）
    levels = np.array([20, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85], dtype=float)
    # 依次为：浅绿、绿、深绿、黄、灰、橙、红、深红、紫、蓝、深蓝、黑
    sample_colors = [
        "#CCFF33",  # 20 dB  左右，浅绿
        "#33CC33",  # 35 dB  左右，绿
        "#006633",  # 40 dB  左右，深绿
        "#FFFF33",  # 45 dB  左右，黄
        "#B0B0B0",  # 50 dB  左右，灰
        "#FF9900",  # 55 dB  左右，橙
        "#FF3333",  # 60 dB  左右，红
        "#990000",  # 65 dB  左右，深红
        "#9933FF",  # 70 dB  左右，紫
        "#3366FF",  # 75 dB  左右，蓝
        "#0000CC",  # 80 dB  左右，深蓝
        "#000000",  # 85 dB  左右，黑
    ]
    gradient = LinearSegmentedColormap.from_list("sample_gradient_core", sample_colors)
    cmap_obj = ListedColormap(gradient(np.linspace(0, 1, len(levels) - 1)))
    norm = BoundaryNorm(levels, cmap_obj.N, clip=False)
    contour = plt.contourf(
        Xi,
        Yi,
        Zi,
        levels=levels,
        cmap=cmap_obj,
        norm=norm,
        extend="max",
    )
    plt.scatter(recs[:, 0], recs[:, 1], c="white", edgecolors="black")
    plt.colorbar(
        contour,
        boundaries=levels,
        ticks=levels,
        spacing="proportional",
        label="LAeq（分贝）",
    )
    plt.title("工厂边界噪声等值线图（A 加权）")
    plt.xlabel("X 方向（米）")
    plt.ylabel("Y 方向（米）")
    plt.savefig(png_path, dpi=200)
    plt.close()

    if tif_path and HAVE_RASTERIO:
        dx = Xi[0, 1] - Xi[0, 0]
        dy = Yi[1, 0] - Yi[0, 0]
        transform = from_origin(Xi.min(), Yi.max(), dx, dy)
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=Zi.shape[0],
            width=Zi.shape[1],
            count=1,
            dtype=Zi.dtype,
            crs="+proj=latlong",
            transform=transform,
        ) as dataset:
            dataset.write(Zi, 1)

    return csv_path, png_path, tif_path

# 导出所有函数
__all__ = [
    "Environment",
    "SimulationResult",
    "IterativeOptimizationResult",
    "third_octave_centers",
    "octave_centers",
    "a_weighting",
    "iso_atmospheric_absorption",
    "ground_reflection_coefficient",
    "iso_ground_attenuation",
    "iso9613_ground_G_value",
    "iso9613_ground_attenuation",
    "knife_edge_diffraction_loss",
    "iso_barrier_loss",
    "lw_db_to_power_watts",
    "point_source_pressure_rms_from_power",
    "lw_to_lp_point_source",
    "compute_transfer_matrix",
    "ensure_spectrum",
    "run_esm_iso",
    "run_esm_iso9613_2",
    "load_spectrum_csv",
    "flat_spectrum_from_overall",
    "laeq_dataframe",
    "interpolate_noise_field",
    "save_outputs",
    "HAVE_RASTERIO",
    "dependency_report",
    "compute_transfer_matrix_G",
    "apply_source_spectrum",
    "solve_sources_least_squares",
    "iterative_weighted_esm_optimization",
    "run_esm",
]


def dependency_report() -> dict:
    return {
        "shapely": HAVE_SHAPELY_GEOM,
        "rasterio": HAVE_RASTERIO,
    }


def run_esm(
    mode: str,
    sources: Sequence[Mapping],
    receivers: Sequence[Sequence[float]],
    *,
    ground: str = "hard",
    barriers: Optional[Mapping] = None,
    environment: Optional[Environment] = None,
    band_centers: Optional[np.ndarray] = None,
    coherent: bool = False,
) -> SimulationResult:
    """
    统一仿真接口：
        mode="iso"       - 当前实现的 ISO 等效源模型
        mode="ray"       - 预留射线追踪接口（NotImplemented）
        mode="fem_proxy" - 预留 FEM/BEM 代理接口（NotImplemented）
    """

    m = str(mode).lower()
    # 统一：所有 ISO 模式（含旧 "iso" 默认）都走 ISO 9613‑2 等效源实现
    if m in ("iso", "", "default", "iso9613_2", "iso-9613-2", "iso9613", "iso-9613"):
        return run_esm_iso9613_2(
            sources,
            receivers,
            ground=ground,
            barriers=barriers,
            environment=environment,
            band_centers=band_centers,
            coherent=coherent,
        )
    if m == "ray":
        raise NotImplementedError("run_esm(mode='ray') 尚未实现，可在此挂接射线追踪模块。")
    if m == "fem_proxy":
        raise NotImplementedError("run_esm(mode='fem_proxy') 尚未实现，可在此挂接 FEM/BEM 代理模块。")
    raise ValueError(f"未知的仿真模式：{mode!r}")

