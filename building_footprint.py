from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# 检查 trimesh 库是否安装，如果未安装，则抛出 ImportError 异常
try:
    import trimesh

    HAVE_TRIMESH = True
except ImportError as exc:  # pragma: no cover
    HAVE_TRIMESH = False
    TRIMESH_IMPORT_ERROR = exc

# 检查 shapely 库是否安装，如果未安装，则抛出 ImportError 异常
try:
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union

    HAVE_SHAPELY = True
except ImportError as exc:  # pragma: no cover
    HAVE_SHAPELY = False
    SHAPELY_IMPORT_ERROR = exc

# 缺失依赖的提示信息
MISSING_HINT = (
    "请先安装必需依赖：pip install trimesh shapely --extra-index-url https://pypi.org/simple"
)


def dependency_report() -> Dict[str, object]:
    # 返回依赖库的安装状态
    return {
        "trimesh": HAVE_TRIMESH,
        "shapely": HAVE_SHAPELY,
        "trimesh_error": str(TRIMESH_IMPORT_ERROR) if not HAVE_TRIMESH else "",
        "shapely_error": str(SHAPELY_IMPORT_ERROR) if not HAVE_SHAPELY else "",
    }


def _ensure_dependencies() -> None:
    # 检查依赖库的安装状态，如果未安装，则抛出 ImportError 异常
    missing: List[str] = []
    if not HAVE_TRIMESH:
        missing.append(f"trimesh（{TRIMESH_IMPORT_ERROR}）")
    if not HAVE_SHAPELY:
        missing.append(f"shapely（{SHAPELY_IMPORT_ERROR}）")
    if missing:
        detail = "、".join(missing)
        raise ImportError(f"建筑轮廓提取依赖缺失：{detail}。\n{MISSING_HINT}")


def _faces_near_ground(mesh: trimesh.Trimesh, *, ground_tolerance: float) -> Iterable[np.ndarray]:
    """
    返回接近地面的三角面索引集合
    输入：mesh - 三角网格，ground_tolerance - 地面容差
    输出：接近地面的三角面索引集合
    """
    z_min = float(mesh.vertices[:, 2].min())
    tol = ground_tolerance
    for face in mesh.faces:
        z_face_min = float(mesh.vertices[face][:, 2].min())
        if z_face_min <= z_min + tol:
            yield face


def _project_faces_to_polygons(
    mesh: trimesh.Trimesh, faces: Iterable[np.ndarray], *, min_area: float
) -> Tuple[List[Polygon], List[float]]:
    """
    把三角面投影到 XY 平面并转换为 Shapely 多边形列表，同时计算每个多边形对应的高度
    输入：mesh - 三角网格，faces - 三角面索引集合，min_area - 最小面积阈值
    输出：Shapely 多边形列表，每个多边形对应的高度列表（Z方向范围）
    """
    polygons: List[Polygon] = []
    heights: List[float] = []
    for face in faces:
        xy = mesh.vertices[face][:, :2]
        z_coords = mesh.vertices[face][:, 2]
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area < min_area:
            continue
        polygons.append(poly)
        # 计算该面片对应顶点在 Z 方向的范围（高度）
        z_min = float(z_coords.min())
        z_max = float(z_coords.max())
        height = z_max - z_min
        heights.append(height)
    return polygons, heights


UNIT_SCALES = {
    "m": 1.0,
    "meter": 1.0,
    "metre": 1.0,
    "meters": 1.0,
    "metres": 1.0,
    "mm": 1e-3,
    "millimeter": 1e-3,
    "millimetre": 1e-3,
    "millimeters": 1e-3,
    "millimetres": 1e-3,
    "cm": 1e-2,
    "centimeter": 1e-2,
    "centimetre": 1e-2,
    "centimeters": 1e-2,
    "centimetres": 1e-2,
    "km": 1e3,
    "kilometer": 1e3,
    "kilometre": 1e3,
    "kilometers": 1e3,
    "kilometres": 1e3,
}


def _decode_unit(unit: str) -> Optional[float]:
    """
    根据单位字符串返回“转换为米”的比例。
    输入：unit - 单位字符串
    输出：转换为米的比例
    """
    unit_norm = unit.strip().lower()
    return UNIT_SCALES.get(unit_norm)


def _infer_unit_scale(mesh: trimesh.Trimesh, unit_override: Optional[str] = None) -> Tuple[float, str, str]:
    """
    尝试推断 mesh 的单位并返回缩放系数（乘以该系数即可得到“米”单位）
    同时返回解释性字符串和模式（override/metadata/heuristic），便于 GUI 显示
    输入：mesh - 三角网格，unit_override - 单位覆盖
    输出：转换为米的比例，单位字符串，模式
    """
    if unit_override:
        scale = _decode_unit(unit_override)
        if scale is None:
            raise ValueError(f"无法识别的单位：{unit_override}")
        return scale, unit_override, "override"

    candidates = []

    if mesh.metadata:
        for key in ("unit", "units", "scale", "distance_unit"):
            if key in mesh.metadata:
                candidates.append(str(mesh.metadata[key]))
                break
    if getattr(mesh, "units", None):
        candidates.append(str(mesh.units))

    for unit in candidates:
        scale = _decode_unit(unit)
        if scale is not None:
            return scale, unit, "metadata"

    # 无明确单位时，以包围盒尺寸进行简单推断（启发式）
    max_extent = float(np.max(mesh.extents))
    if max_extent > 200.0:
        return 1e-3, "heuristic_mm", "heuristic"
    if 20.0 < max_extent <= 200.0:
        return 1e-2, "heuristic_cm", "heuristic"
    return 1.0, "unknown", "heuristic"


def load_building_footprints(
    path: str | Path,
    *,
    ground_tolerance: float = 0.5,
    min_area: float = 0.0001,
    return_info: bool = False,
    unit_override: Optional[str] = None,
) -> List[np.ndarray] | Tuple[List[np.ndarray], Dict[str, object]]:
    """
    读取 3D 模型（推荐 Wavefront OBJ），提取建筑底部轮廓，返回若干二维坐标数组。
    输入：path - 模型文件路径，ground_tolerance - 地面容差，min_area - 最小面积阈值，return_info - 是否返回信息，unit_override - 单位覆盖
    输出：二维坐标数组列表，信息字典
    """
    _ensure_dependencies()
    mesh = trimesh.load(path, force="mesh")
    if mesh.is_empty:
        raise ValueError(f"无法从模型 {path} 读取三角网格数据。")

    scale_to_m, unit_tag, unit_mode = _infer_unit_scale(mesh, unit_override=unit_override)
    if not np.isclose(scale_to_m, 1.0):
        mesh = mesh.copy()
        mesh.apply_scale(scale_to_m)

    faces = list(_faces_near_ground(mesh, ground_tolerance=ground_tolerance))
    if not faces:
        faces = list(mesh.faces)  # 兜底：使用全部面片

    polygons, _ = _project_faces_to_polygons(mesh, faces, min_area=min_area)
    info: Dict[str, object] = {
        "scale_to_m": float(scale_to_m),
        "unit_raw": unit_tag,
        "unit_mode": unit_mode,
        "bbox_m": tuple(float(x) for x in mesh.bounding_box.extents),
    }
    if not polygons:
        return ([], info) if return_info else []

    union = unary_union(polygons)
    if union.is_empty:
        return ([], info) if return_info else []

    polygons_union: List[Polygon]
    if isinstance(union, Polygon):
        polygons_union = [union]
    else:
        polygons_union = [geom for geom in union.geoms if geom.area >= min_area]

    # 为每个合并后的多边形计算其对应的建筑高度
    # 方法：找到该多边形边界框内的所有 mesh 顶点，计算 Z 方向范围
    footprints: List[np.ndarray] = []
    building_heights: List[float] = []
    
    for poly_union in polygons_union:
        coords = np.array(poly_union.exterior.coords)
        footprints.append(coords)
        
        # 找到该多边形边界框内的所有顶点
        bounds = poly_union.bounds  # (minx, miny, maxx, maxy)
        z_values = []
        for vert in mesh.vertices:
            # 检查顶点是否在多边形边界框内（粗略检查）
            if bounds[0] <= vert[0] <= bounds[2] and bounds[1] <= vert[1] <= bounds[3]:
                # 进一步检查顶点是否在多边形内部或边界上（使用 Shapely 的 contains 或 touches）
                point = Point(vert[0], vert[1])
                if poly_union.contains(point) or poly_union.touches(point) or poly_union.boundary.contains(point):
                    z_values.append(vert[2])
        
        if z_values:
            z_min = float(min(z_values))
            z_max = float(max(z_values))
            building_height = z_max - z_min
            # 调试信息：如果高度为0或异常，记录警告
            if building_height < 0.1:
                import warnings
                warnings.warn(
                    f"建筑 {len(building_heights)+1} 提取的高度异常小：{building_height:.3f} m "
                    f"(Z范围: {z_min:.3f} 到 {z_max:.3f} m, 匹配顶点数: {len(z_values)})"
                )
        else:
            # 如果无法找到匹配的顶点，使用整个 mesh 的 Z 范围作为默认值
            z_all = mesh.vertices[:, 2]
            building_height = float(z_all.max() - z_all.min())
            # 调试信息：记录使用了整个mesh的范围
            import warnings
            warnings.warn(
                f"建筑 {len(building_heights)+1} 无法找到匹配顶点，使用整个mesh的Z范围：{building_height:.3f} m "
                f"(mesh Z范围: {z_all.min():.3f} 到 {z_all.max():.3f} m)"
            )
        
        building_heights.append(building_height)

    if return_info:
        info["building_heights"] = building_heights
        return footprints, info
    return footprints

# 导出模块函数和依赖报告
__all__ = ["load_building_footprints", "dependency_report"]


