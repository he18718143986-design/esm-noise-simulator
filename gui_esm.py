
import copy
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path as PathlibPath
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

try:
    from esm_iso_core import (
        Environment,
        SimulationResult,
        IterativeOptimizationResult,
        third_octave_centers,
        octave_centers,
        iterative_weighted_esm_optimization,
        flat_spectrum_from_overall,
        laeq_dataframe,
        interpolate_noise_field,
        load_spectrum_csv,
        run_esm_iso,
    )
    from esm_iso_core import adaptive_weight_method_selection
except ImportError as e:

    Environment = None
    SimulationResult = None
    IterativeOptimizationResult = None
    third_octave_centers = None
    octave_centers = None
    iterative_weighted_esm_optimization = None
    adaptive_weight_method_selection = None
    flat_spectrum_from_overall = None 
    laeq_dataframe = None
    interpolate_noise_field = None  
    load_spectrum_csv = None 
    run_esm_iso = None  
    print(f"警告：esm_iso_core 导入失败：{e}")

try:
    from building_footprint import load_building_footprints
except ImportError as e:
    load_building_footprints = None  # type: ignore
    print(f"警告：building_footprint 导入失败：{e}")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    from scipy.stats import linregress
except ImportError:
    linregress = None
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QComboBox,
    QLineEdit,
    QDoubleSpinBox,
    QGroupBox,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.path import Path

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang SC",
    "Hiragino Sans GB",
    "Songti SC",
    "STHeiti",
    "Heiti SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

DEBUG_GUI = True

try:
    from shapely.geometry import Polygon as ShapelyPolygon, Point
    from shapely.prepared import prep as shapely_prep

    HAVE_SHAPELY = True
except Exception:
    HAVE_SHAPELY = False
    ShapelyPolygon = None
    LineString = None
    shapely_prep = None
# -------------------
# 图形界面主程序
# -------------------
class ESMGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ESM 工厂界面噪声 - ISO 等效源原型")
        self.setGeometry(50,50,1200,760)
        self.sources = []
        self.barrier = {"loss_dB": 10.0}
        self.ground = 'short_grass'
        self.environment = Environment()
        
        self.environment.ground_type = 'short_grass'
        self.band_type = "third"
        self.band_fmin = 63.0
        self.band_fmax = 8000.0
        self.band_centers = third_octave_centers(self.band_fmin, self.band_fmax)
        self.last_state: Optional[Dict[str, object]] = None
        self.building_polygons: List[np.ndarray] = []
        self.last_grid_extent: Optional[Tuple[float, float, float, float]] = None
        self.building_polygons_geom: List = []
        self.prepared_buildings: List = []
        self.building_paths: List[Path] = []
        self.building_polygon_loss_dB: float = 20.0
        self.barrier_model: str = "iso"
        self.barrier_height_m: float = 5.0

        self.grid_points = 320
        self.contour_line_count = 24
        self.export_show_receivers = False
        self.uniform_field = False
        self.auto_grid_point_count = 1600
        self.auto_grid_margin_ratio = 0.5 
        self.auto_grid_height = 1.5
        self.auto_grid_enabled = True
        
        self.base_levels = np.array([20, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85], dtype=float)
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
        self.base_gradient = LinearSegmentedColormap.from_list("sample_gradient", sample_colors)
        self.current_levels = self.base_levels.copy()
        self.cmap = ListedColormap(self.base_gradient(np.linspace(0, 1, len(self.current_levels) - 1)))
        self.current_norm = BoundaryNorm(self.current_levels, self.cmap.N, clip=False)
        self.source_presets: Dict[str, Dict[str, object]] = {}
        self.material_presets: Dict[str, Dict[str, float]] = {}
        self._load_presets()
        self.building_objects: List[Dict[str, object]] = []
        self.source_id_counter = 1
        self.drawing_mode: Optional[str] = None
        self.drawing_points: List[Tuple[float, float]] = []
        self.drawing_artist = None
        # 敏感点相关状态
        self.sensitive_scatter = None
        self.sensitive_points_coords: Optional[np.ndarray] = None
        self.sensitive_enabled: bool = False
        self.sensitive_mode: str = "auto"
        self.manual_sensitive_points: List[Tuple[float, float]] = []
        self.csv_sensitive_points: List[Tuple[float, float]] = []
        self.area_templates = self._default_area_templates()
        self.current_area_template = "自动包络"
        self.template_sensitive_points: List[Tuple[float, float]] = []
        self.max_batch_receivers = 2000
        self._simulation_cache: Dict[str, SimulationResult] = {}
        self._last_cache_key: Optional[str] = None
        self.show_sensitive_overlay = True
        self.show_building_labels = True
        self.show_factory_boundary = True
        self.reference_measurements: Optional[pd.DataFrame] = None
        self.reference_stats: Optional[Dict[str, float]] = None
        self.reference_file: Optional[str] = None
        self.calibration_offset_dB = 0.0

        self.source_filter_text = ""
        self.building_filter_text = ""
        self._filtered_source_indexes: List[int] = []
        self._filtered_building_indexes: List[int] = []
        self.undo_stack: List[Tuple[str, object]] = []
        self.max_undo_actions = 30
        self.last_outputs: Dict[str, Optional[str]] = {}
        self.env_template_name: str = "自定义"
        self.init_ui()

    def _load_presets(self) -> None:
        preset_path = PathlibPath(__file__).with_name("presets.json")
        data: Dict[str, object] = {}
        try:
            with preset_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            self._debug("未找到 presets.json，使用内置默认参数")
        except Exception as exc:
            self._debug("读取 presets.json 失败：", exc)

        source_items = data.get("sources") if isinstance(data, dict) else None
        material_items = data.get("materials") if isinstance(data, dict) else None

        if isinstance(source_items, list) and source_items:
            
            source_presets: Dict[str, Dict[str, object]] = {}
            for i, item in enumerate(source_items, 1):
                category = str(item.get("category", "")).lower()
                if category == "transformer":
                    v = item.get("voltage_kv")
                    c = item.get("capacity_mva")
                    if v is not None and c is not None:
                        key = f"主变_{v}kV_{c}MVA"
                    else:
                        key = str(item.get("default_name") or f"主变_{i}")
                else:
                    key = str(item.get("type") or f"声源{i}")
                source_presets[key] = item
            self.source_presets = source_presets
        else:
            self.source_presets = {
                "主变_默认": {"type": "主变", "Lw": 95.0, "height": 6.0, "Q": 1.0, "indoor_loss_dB": 0.0, "category": "transformer"},
                "风扇": {"type": "风扇", "Lw": 88.0, "height": 3.0, "Q": 1.5, "indoor_loss_dB": 0.0},
                "开关柜": {"type": "开关柜", "Lw": 80.0, "height": 2.0, "Q": 1.0, "indoor_loss_dB": 8.0},
                "自定义": {"type": "自定义", "Lw": 90.0, "height": 1.5, "Q": 1.0, "indoor_loss_dB": 0.0},
            }

        if isinstance(material_items, list) and material_items:
            self.material_presets = {item.get("name", f"材料{i}"): item for i, item in enumerate(material_items, 1)}
        else:
            self.material_presets = {
                "混凝土围墙": {"name": "混凝土围墙", "loss_dB": 20.0, "absorption": 0.1, "reflection": 0.9},
                "彩钢板": {"name": "彩钢板", "loss_dB": 12.0, "absorption": 0.3, "reflection": 0.7},
                "玻璃幕墙": {"name": "玻璃幕墙", "loss_dB": 8.0, "absorption": 0.1, "reflection": 0.9},
                "吸声屏": {"name": "吸声屏", "loss_dB": 25.0, "absorption": 0.6, "reflection": 0.4},
            }

    def _debug(self, *args):
        if DEBUG_GUI:
            print("[GUI]", *args)

    def _update_colormap(self, min_val: Optional[float] = None, max_val: Optional[float] = None):

        self.current_levels = self.base_levels.copy()
        colors = self.base_gradient(np.linspace(0, 1, len(self.current_levels) - 1))
        self.cmap = ListedColormap(colors)
        self.current_norm = BoundaryNorm(self.current_levels, self.cmap.N, clip=False)
        self.uniform_field = False
        self._debug("色带等级（固定12档）：", self.current_levels)

    def _show_busy_dialog(self, message: str) -> QtWidgets.QProgressDialog:
        dialog = QtWidgets.QProgressDialog(message, "", 0, 0, self)
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        dialog.setCancelButton(None)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.show()
        QtWidgets.QApplication.processEvents()
        return dialog

    def _push_undo(self, action: str, payload: object) -> None:
        self.undo_stack.append((action, payload))
        if len(self.undo_stack) > self.max_undo_actions:
            self.undo_stack.pop(0)
        if hasattr(self, "btn_undo"):
            self.btn_undo.setEnabled(True)

    def _rebuild_band_centers(self) -> None:
        if self.band_type == "octave":
            self.band_centers = octave_centers(self.band_fmin, self.band_fmax)
        else:
            self.band_centers = third_octave_centers(self.band_fmin, self.band_fmax)
        self._debug("频带设置更新：", self.band_type, "fmin=", self.band_fmin, "fmax=", self.band_fmax)

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout()
        central.setLayout(layout)

        self.fig = Figure(figsize=(7,7))
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("单击画布左键添加声源，可加载三分之一倍频程 CSV")
        self.ax.set_xlabel("X 方向（米）"); self.ax.set_ylabel("Y 方向（米）")
        if self.building_polygons or self.sources:
            self._fit_axes_to_content()
        else:
            self.ax.set_xlim(-10,100); self.ax.set_ylim(-50,50)
        layout.addWidget(self.canvas, 3)

        right_container = QWidget()
        right_layout = QVBoxLayout()
        right_container.setLayout(right_layout)
        layout.addWidget(right_container, 1)
        row1 = QHBoxLayout()
        row1.setSpacing(10) 
        self.btn_run = QPushButton("运行噪声仿真")
        self.btn_run.clicked.connect(self.run_sim)
        row1.addWidget(self.btn_run)
        self.btn_iterative_optimize = QPushButton("迭代优化源强")
        self.btn_iterative_optimize.clicked.connect(self._show_iterative_optimization_dialog)
        row1.addWidget(self.btn_iterative_optimize)
        right_layout.addLayout(row1)
        right_layout.addSpacing(8)  
        row2 = QHBoxLayout()
        row2.setSpacing(10) 
        self.btn_load_building = QPushButton("加载建筑模型(obj)")
        self.btn_load_building.clicked.connect(self.load_building_model)
        row2.addWidget(self.btn_load_building)
        self.btn_load_measurement = QPushButton("加载测量数据(csv)")
        self.btn_load_measurement.clicked.connect(self._load_sensitive_for_inversion)
        row2.addWidget(self.btn_load_measurement)
        right_layout.addLayout(row2)
        right_layout.addSpacing(8)  
        row3 = QHBoxLayout()
        row3.setSpacing(10) 
        self.btn_export_config = QPushButton("导出仿真参数(json)")
        self.btn_export_config.clicked.connect(self._export_simulation_config)
        row3.addWidget(self.btn_export_config)
        self.btn_load_config = QPushButton("加载仿真参数(json)")
        self.btn_load_config.clicked.connect(self._load_simulation_config)
        row3.addWidget(self.btn_load_config)
        right_layout.addLayout(row3)
        right_layout.addSpacing(8) 
        row4 = QHBoxLayout()
        row4.setSpacing(10) 
        self.btn_export = QPushButton("导出噪声分贝图(png)")
        self.btn_export.clicked.connect(self.export_noise_map)
        row4.addWidget(self.btn_export)
        self.btn_export_sensitive = QPushButton("导出敏感点数据(csv)")
        self.btn_export_sensitive.clicked.connect(self._export_sensitive_points)
        row4.addWidget(self.btn_export_sensitive)
        right_layout.addLayout(row4)
        right_layout.addSpacing(8)  
        row5 = QHBoxLayout()
        row5.setSpacing(10)  
        self.btn_undo = QPushButton("撤销上一步")
        self.btn_undo.clicked.connect(self._undo_last_action)
        self.btn_undo.setEnabled(False)
        row5.addWidget(self.btn_undo)
        self.btn_clear = QPushButton("清除全部内容")
        self.btn_clear.clicked.connect(self.clear_all)
        row5.addWidget(self.btn_clear)
        right_layout.addLayout(row5)

        self.tab_widget = QtWidgets.QTabWidget()
        right_layout.addWidget(self.tab_widget, 1)

        tab_sources = QWidget()
        tab_sources_layout = QVBoxLayout()
        tab_sources.setLayout(tab_sources_layout)
        self._init_source_panel(tab_sources_layout)
        self.tab_widget.addTab(tab_sources, "声源")

        tab_buildings = QWidget()
        tab_buildings_layout = QVBoxLayout()
        tab_buildings.setLayout(tab_buildings_layout)
        self._init_building_panel(tab_buildings_layout)
        self.tab_widget.addTab(tab_buildings, "建筑")

        tab_environment = QWidget()
        tab_environment_layout = QVBoxLayout()
        tab_environment.setLayout(tab_environment_layout)
        self._init_environment_panel(tab_environment_layout)
        self.tab_widget.addTab(tab_environment, "环境")

        tab_output = QWidget()
        tab_output_layout = QVBoxLayout()
        tab_output.setLayout(tab_output_layout)
        self._init_sensitive_panel(tab_output_layout)
        self.tab_widget.addTab(tab_output, "其他")

        self.lbl_grid_points = QLabel("")
        self.lbl_grid_points.setWordWrap(True)  
        self.lbl_grid_points.setMinimumHeight(40) 
        self.lbl_grid_points.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.MinimumExpanding)
        right_layout.addWidget(self.lbl_grid_points)
        self._update_grid_label()
        self.lbl_info = QLabel("状态：就绪")
        self.lbl_info.setWordWrap(True)  
        self.lbl_info.setMinimumHeight(50) 
        self.lbl_info.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.MinimumExpanding)
        right_layout.addWidget(self.lbl_info)
        right_layout.addStretch()
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.last_state = None
        self.redraw()

    def on_click(self, event):
        if event.inaxes != self.ax:
            return
        if self.drawing_mode == "polygon":
            self._handle_polygon_click(event)
            return
        if self.drawing_mode == "sensitive":
            x, y = event.xdata, event.ydata
            if x is None or y is None:
                return
            self.manual_sensitive_points.append((float(x), float(y)))
            self.template_sensitive_points = self._get_sensitive_points()
            self.lbl_info.setText(f"已添加第 {len(self.manual_sensitive_points)} 个敏感点：({x:.1f}, {y:.1f})")
            self._refresh_sensitive_points_list() 
            self.redraw()
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        clicked_sensitive_point = None
        if hasattr(self, 'sensitive_points_coords') and self.sensitive_points_coords is not None:
            click_pos = np.array([x, y])
            distances = np.linalg.norm(self.sensitive_points_coords - click_pos, axis=1)
            min_dist_idx = np.argmin(distances)
            min_dist = distances[min_dist_idx]

            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_range = ylim[1] - ylim[0]

            threshold = max(x_range, y_range) * 0.02
            
            if min_dist < threshold:
                clicked_sensitive_point = tuple(self.sensitive_points_coords[min_dist_idx])

                sensitive_state = self.last_state.get("sensitive") if self.last_state else None
                if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
                    points = sensitive_state["points"]
                    values = sensitive_state["values"]

                    for pt, val in zip(points, values):
                        if abs(pt[0] - clicked_sensitive_point[0]) < 0.1 and \
                           abs(pt[1] - clicked_sensitive_point[1]) < 0.1:
                            laeq_val = float(val)
                            self.lbl_info.setText(
                                f"敏感点 ({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}): "
                                f"LAeq = {laeq_val:.2f} dB"
                            )

                            QMessageBox.information(
                                self,
                                "敏感点信息",
                                f"位置：({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}) m\n"
                                f"LAeq：{laeq_val:.2f} dB\n"
                                f"限值：60.0 dB\n"
                                f"超标值：{laeq_val - 60.0:.2f} dB"
                            )
                            return

                    self.lbl_info.setText(
                        f"敏感点 ({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}): "
                        f"尚未运行仿真，无数据"
                    )
                    QMessageBox.information(
                        self,
                        "敏感点信息",
                        f"位置：({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}) m\n"
                        f"状态：尚未运行仿真，请先运行仿真以查看该点的 LAeq 值"
                    )
                    return
                else:
                    # 没有仿真结果
                    self.lbl_info.setText(
                        f"敏感点 ({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}): "
                        f"尚未运行仿真，无数据"
                    )
                    QMessageBox.information(
                        self,
                        "敏感点信息",
                        f"位置：({clicked_sensitive_point[0]:.1f}, {clicked_sensitive_point[1]:.1f}) m\n"
                        f"状态：尚未运行仿真，请先运行仿真以查看该点的 LAeq 值"
                    )
                    return
        
        dialog = SourcePropertyDialog(
            self,
            presets=self.source_presets,
            band_centers=self.band_centers,
            position=(x, y),
            default_name=f"声源{self.source_id_counter}",
        )
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            data = dialog.get_source_data()
            source = {
                "name": data["name"],
                "type": data["type"],
                "pos": np.array([x, y, data["height"]], dtype=float),
                "spectrum": data["spectrum"],
                "Q": data["Q"],
                "meta": data.get("meta", {}), 
            }

            if "Lw_min" in source["meta"] and "Lw_max" in source["meta"]:
                self._debug(f"[添加声源] {source['name']}: 已设置 Lw_min={source['meta']['Lw_min']:.1f} dB, Lw_max={source['meta']['Lw_max']:.1f} dB")
            else:
                self._debug(f"[添加声源] {source['name']}: 警告 - 未找到 Lw_min/Lw_max，meta 键 = {list(source['meta'].keys())}")
            self.sources.append(source)
            self._push_undo("add_source", source)
            self._refresh_source_list()
            self.template_sensitive_points = self._get_sensitive_points()
            self.source_id_counter += 1
            self.redraw()

    def load_building_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择三维建筑模型（OBJ）",
            "",
            "Wavefront OBJ 文件 (*.obj);;所有文件 (*)",
        )
        if not path:
            self._debug("已取消加载建筑模型")
            return
        progress = self._show_busy_dialog("正在解析建筑模型…")
        try:
            polygons, info = load_building_footprints(path, return_info=True)
        except Exception as exc:  # pragma: no cover
            progress.close()
            QMessageBox.critical(self, "模型加载失败", f"无法解析模型：\n{exc}")
            self._debug("建筑模型加载失败：", exc)
            return
        finally:
            progress.close()

        unit_mode = info.get("unit_mode")
        if unit_mode == "heuristic":
            override = self._prompt_unit_override(info)
            if override:
                progress = self._show_busy_dialog("正在按指定单位重新解析…")
                try:
                    polygons, info = load_building_footprints(path, return_info=True, unit_override=override)
                except Exception as exc:  # pragma: no cover
                    progress.close()
                    QMessageBox.critical(self, "模型加载失败", f"无法应用指定单位：\n{exc}")
                    self._debug("应用手动单位失败：", exc)
                    return
                finally:
                    progress.close()
        if not polygons:
            QMessageBox.information(self, "未提取轮廓", "未识别到有效的建筑底部轮廓。")
            self._debug("未从模型中提取到轮廓：", path)
            return


        building_heights = info.get("building_heights", [])
        self._debug(f"从OBJ提取的建筑高度：{building_heights}")

        if len(building_heights) < len(polygons):
            default_height = self.barrier_height_m  
            self._debug(f"高度列表长度不匹配（提取到 {len(building_heights)} 个，需要 {len(polygons)} 个），使用默认高度 {default_height} 米填充")
            building_heights.extend([default_height] * (len(polygons) - len(building_heights)))
        elif len(building_heights) == 0:
            self._debug(f"未提取到建筑高度，使用默认高度 {self.barrier_height_m} 米")
            building_heights = [self.barrier_height_m] * len(polygons)
        
        self._register_buildings(polygons, source_label=os.path.basename(path), building_heights=building_heights)

        scale_msg = info.get("scale_to_m", 1.0)
        unit_msg = info.get("unit_raw", "unknown")
        self._debug("载入建筑底面轮廓数量：", len(polygons))
        self._debug("模型单位模式：", info.get("unit_mode"))
        self._debug("模型单位推断：", unit_msg, " => 缩放至米的系数：", scale_msg)
        scale_desc = "米"
        if isinstance(scale_msg, (float, int)):
            if np.isclose(scale_msg, 1e-3):
                scale_desc = "原始单位推断为毫米，已自动换算米"
            elif np.isclose(scale_msg, 1e-2):
                scale_desc = "原始单位推断为厘米，已自动换算米"
            elif np.isclose(scale_msg, 1.0):
                scale_desc = "原始单位推断为米"
        self.lbl_info.setText(f"已加载 {len(polygons)} 组建筑轮廓（{scale_desc}）")
        self.redraw()

    def _prompt_unit_override(self, info: Dict[str, object]) -> Optional[str]:
        suggestion = info.get("unit_raw", "unknown")
        msg = "未在 OBJ 中找到明确的单位，可手动指定："
        if suggestion == "heuristic_mm":
            msg += "\n当前推断为：毫米 (mm)"
        elif suggestion == "heuristic_cm":
            msg += "\n当前推断为：厘米 (cm)"
        elif suggestion == "unknown":
            msg += "\n当前推断为：米 (m)"
        choices = ["保持推断", "米 (m)", "厘米 (cm)", "毫米 (mm)"]
        choice, ok = QtWidgets.QInputDialog.getItem(
            self,
            "指定模型单位",
            msg,
            choices,
            0,
            False,
        )
        if not ok or choice == "保持推断":
            return None
        mapping = {
            "米 (m)": "m",
            "厘米 (cm)": "cm",
            "毫米 (mm)": "mm",
        }
        return mapping.get(choice)

    def _ensure_material_entry(self, name: str, preset: Optional[Dict[str, float]] = None) -> None:
        if name in self.material_presets:
            return
        if preset is None:
            preset = {"name": name, "loss_dB": self.building_polygon_loss_dB, "absorption": 0.2, "reflection": 0.8}
        self.material_presets[name] = preset
        if hasattr(self, "cmb_material"):
            self.cmb_material.addItem(name)

    def _register_buildings(
        self,
        polygons: List[np.ndarray],
        source_label: Optional[str] = None,
        *,
        building_heights: Optional[List[float]] = None,
        record_undo: bool = True,
    ) -> List[Dict[str, object]]:
        if not self.material_presets:
            self.material_presets = {
                "默认屏障": {"name": "默认屏障", "loss_dB": 15.0, "absorption": 0.2, "reflection": 0.8}
            }
            if hasattr(self, "cmb_material"):
                self.cmb_material.clear()
                self.cmb_material.addItems(self.material_presets.keys())
        added_objects: List[Dict[str, object]] = []
        for idx, poly in enumerate(polygons):
            name = f"建筑{len(self.building_objects) + 1}"
            material = next(iter(self.material_presets.keys()))
            preset = self.material_presets[material]

            height = self.barrier_height_m 
            if building_heights and idx < len(building_heights):
                height = float(building_heights[idx])
                if height <= 0.0:
                    height = self.barrier_height_m  
            obj = {
                "name": name,
                "material": material,
                "loss_dB": preset["loss_dB"],
                "absorption": preset["absorption"],
                "reflection": preset["reflection"],
                "polygon": np.asarray(poly, dtype=float),
                "source": source_label,
                "height_m": height,  
            }
            self.building_objects.append(obj)
            added_objects.append(obj)
        self._sync_building_geometry()
        self._refresh_building_list()

        if added_objects and hasattr(self, "list_buildings") and self.list_buildings.count() > 0:
            self.list_buildings.setCurrentRow(0)
            self._on_building_selected(0)
        self._fit_axes_to_content()
        self.template_sensitive_points = self._get_sensitive_points()
        if record_undo and added_objects:
            self._push_undo("add_building", added_objects)
        return added_objects

    def _default_area_templates(self) -> Dict[str, Dict[str, object]]:
        return {
            "自动包络": {"mode": "auto"},
            "厂界 200m×200m": {
                "mode": "rect",
                "width": 200.0,
                "height": 200.0,
                "center": "auto",
                "include_boundary_points": True,
            },
            "厂界 120m×80m": {
                "mode": "rect",
                "width": 120.0,
                "height": 80.0,
                "center": "auto",
                "include_boundary_points": True,
            },
        }

    def _sync_building_geometry(self) -> None:
        self.building_polygons = [np.asarray(obj["polygon"], dtype=float) for obj in self.building_objects]
        self.building_paths = [Path(poly[:, :2], closed=True) for poly in self.building_polygons]
        if HAVE_SHAPELY:
            self.building_polygons_geom = []
            self.prepared_buildings = []
            for obj in self.building_objects:
                poly = np.asarray(obj["polygon"], dtype=float)
                sp = ShapelyPolygon(poly[:, :2])
                if not sp.is_valid:
                    sp = sp.buffer(0)
                self.building_polygons_geom.append(sp)
                self.prepared_buildings.append(shapely_prep(sp))
            self._debug("已准备 Shapely 多边形数量：", len(self.prepared_buildings))
        else:
            self.building_polygons_geom = []
            self.prepared_buildings = []

    def _refresh_sensitive_points_list(self) -> None:
        if not hasattr(self, "list_sensitive_points"):
            return
        self.list_sensitive_points.clear()

        all_points = self._get_sensitive_points()
        
        if not all_points:
            self.list_sensitive_points.addItem("（无敏感点）")
            return

        mode = getattr(self, "sensitive_mode", "auto")
        if mode == "manual":

            for idx, (x, y) in enumerate(self.manual_sensitive_points, start=1):
                item_text = f"敏感点{idx}，X：{x:.1f}，Y：{y:.1f}"
                self.list_sensitive_points.addItem(item_text)
        elif mode == "csv":

            for idx, (x, y) in enumerate(self.csv_sensitive_points, start=1):
                item_text = f"敏感点{idx}，X：{x:.1f}，Y：{y:.1f}"
                self.list_sensitive_points.addItem(item_text)
        else:

            for idx, (x, y) in enumerate(all_points, start=1):
                item_text = f"敏感点{idx}，X：{x:.1f}，Y：{y:.1f}"
                self.list_sensitive_points.addItem(item_text)

    def _refresh_source_list(self) -> None:
        if not hasattr(self, "list_sources"):
            return
        self.list_sources.clear()
        filtered_indexes: List[int] = []
        keyword = self.source_filter_text.lower()
        for idx, src in enumerate(self.sources, start=1):
            name = str(src.get("name", "声源"))
            src_type = str(src.get("type", "自定义"))
            if keyword and keyword not in name.lower() and keyword not in src_type.lower():
                continue
            filtered_indexes.append(idx - 1)
            # 不在列表中显示优化标记，优化信息在下方表格中显示
            label = f"{idx}. {name}（{src_type}）"
            self.list_sources.addItem(label)
        self._filtered_source_indexes = filtered_indexes
        if not filtered_indexes:
            self.list_sources.addItem("（无匹配声源）")
        
        # 同时刷新优化结果显示
        self._refresh_optimization_results()

    def _refresh_optimization_results(self) -> None:

        if not hasattr(self, "list_optimized_results"):
            return
        
        self.list_optimized_results.clear()
        
        optimized_sources = []

        for idx, src in enumerate(self.sources, start=1):

            if "meta" not in src:
                src["meta"] = {}
            meta = src.get("meta", {})
            is_optimized = meta.get("optimized", False)

            src_name = str(src.get("name", f"声源{idx}"))
            self._debug(f"[刷新优化结果] 检查声源 {idx} ({src_name}): optimized={is_optimized}, meta keys={list(meta.keys())}")
            
            if is_optimized:
                name = str(src.get("name", f"声源{idx}"))
                src_type = str(src.get("type", "自定义"))
                old_lw = meta.get("original_Lw") 
                new_lw = float(meta.get("Lw", 0.0))
                lw_change = float(meta.get("lw_change_db", 0.0))
                residual = float(meta.get("optimization_residual", 0.0))
                
                self._debug(f"[刷新优化结果] 找到已优化声源 {idx}: name={name}, old_lw={old_lw}, new_lw={new_lw}, change={lw_change}")
                optimized_sources.append({
                    "index": idx,
                    "name": name,
                    "type": src_type,
                    "old_lw": old_lw,
                    "new_lw": new_lw,
                    "lw_change": lw_change,
                    "residual": residual,
                })
        
        self._debug(f"[刷新优化结果] 总共找到 {len(optimized_sources)} 个已优化的声源")
        
        if not optimized_sources:

            self.list_optimized_results.addItem("尚未进行迭代优化，或当前声源未被优化")
            return

        for opt_src in optimized_sources:
            idx = opt_src['index']
            name = opt_src['name']
            new_lw = opt_src['new_lw']
            
            # 构建显示文本：简化格式，只显示名称、优化后的Lw值和优化标记
            label = f"{idx}. {name}  Lw= {new_lw:.1f} dB [已优化]"
            
            self.list_optimized_results.addItem(label)
            self._debug(f"[刷新优化结果] 已添加声源 {idx} 到列表: {label}")

    def _clear_optimization_marks(self) -> None:

        reply = QMessageBox.question(
            self,
            "确认清除",
            "确定要清除所有声源的优化标记吗？\n\n注意：这不会改变声源的当前 Lw 值，只是清除优化标记。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        cleared_count = 0
        for src in self.sources:
            meta = src.get("meta", {})
            if meta.get("optimized", False):

                meta.pop("optimized", None)
                meta.pop("optimization_residual", None)
                meta.pop("lw_change_db", None)
                meta.pop("original_Lw", None)
                cleared_count += 1
        
        self._refresh_source_list()
        self._refresh_optimization_results()
        self.lbl_info.setText(f"已清除 {cleared_count} 个声源的优化标记")

    def _on_source_filter_changed(self, text: str) -> None:
        self.source_filter_text = text.strip()
        self._refresh_source_list()

    def _get_selected_source_index(self) -> Optional[int]:
        if not hasattr(self, "list_sources"):
            return None
        row = self.list_sources.currentRow()
        if row < 0 or row >= len(self._filtered_source_indexes):
            return None
        return self._filtered_source_indexes[row]

    def _refresh_building_list(self) -> None:
        if not hasattr(self, "list_buildings"):
            return
        self.list_buildings.clear()
        filtered_indexes: List[int] = []
        keyword = self.building_filter_text.lower()
        for idx, obj in enumerate(self.building_objects):
            name = str(obj["name"])
            material = str(obj["material"])
            if keyword and keyword not in name.lower() and keyword not in material.lower():
                continue
            filtered_indexes.append(idx)
            label = f"{name}（{material}）"
            self.list_buildings.addItem(label)
        self._filtered_building_indexes = filtered_indexes
        if not filtered_indexes:
            self.list_buildings.addItem("（无匹配建筑）")

    def _on_building_filter_changed(self, text: str) -> None:
        self.building_filter_text = text.strip()
        self._refresh_building_list()

    def _get_selected_building_index(self) -> Optional[int]:
        if not hasattr(self, "list_buildings"):
            return None
        row = self.list_buildings.currentRow()
        if row < 0 or row >= len(self._filtered_building_indexes):
            return None
        return self._filtered_building_indexes[row]

    def _on_building_selected(self, _: int) -> None:
        index = self._get_selected_building_index()
        if index is None or index >= len(self.building_objects):
            return
        obj = self.building_objects[index]
        self._updating_building_fields = True

        self.cmb_material.setCurrentText(obj["material"])

        height = float(obj.get("height_m", self.barrier_height_m))
        self.spin_barrier_height.setValue(height)

        self.spin_loss.setValue(float(obj["loss_dB"]))
        self.spin_absorption.setValue(float(obj["absorption"]))
        self.spin_reflection.setValue(float(obj["reflection"]))
        self._updating_building_fields = False

    def _on_material_changed(self, material_name: str) -> None:

        if self._updating_building_fields:
            return
        if not material_name or material_name not in self.material_presets:
            return
        preset = self.material_presets[material_name]
        self._updating_building_fields = True
        self.spin_loss.setValue(float(preset.get("loss_dB", 20.0)))
        self.spin_absorption.setValue(float(preset.get("absorption", 0.2)))
        self.spin_reflection.setValue(float(preset.get("reflection", 0.8)))
        self._updating_building_fields = False

        self.lbl_info.setText(f"材料 '{material_name}' 的参数已自动更新")

    def _apply_building_properties(self) -> None:
        index = self._get_selected_building_index()
        if index is None or index < 0 or index >= len(self.building_objects):
            return
        obj = self.building_objects[index]

        obj["material"] = self.cmb_material.currentText()

        obj["height_m"] = float(self.spin_barrier_height.value())

        obj["loss_dB"] = float(self.spin_loss.value())
        obj["absorption"] = float(self.spin_absorption.value())
        obj["reflection"] = float(self.spin_reflection.value())
        self._ensure_material_entry(
            obj["material"],
            {
                "name": obj["material"],
                "loss_dB": obj["loss_dB"],
                "absorption": obj["absorption"],
                "reflection": obj["reflection"],
            },
        )
        self._refresh_building_list()
        self.template_sensitive_points = self._get_sensitive_points()
        self.lbl_info.setText(f"{obj['name']} 属性已更新（高度：{obj['height_m']:.1f} m）")

    def _focus_selected_source(self) -> None:
        idx = self._get_selected_source_index()
        if idx is None:
            self.lbl_info.setText("请选择需要定位的声源")
            return
        src = self.sources[idx]
        x, y = float(src["pos"][0]), float(src["pos"][1])
        span = 20.0
        self.ax.set_xlim(x - span, x + span)
        self.ax.set_ylim(y - span, y + span)
        self.lbl_info.setText(f"已定位声源：{src.get('name', '声源')}")
        self.canvas.draw_idle()

    def _clone_selected_source(self) -> None:
        idx = self._get_selected_source_index()
        if idx is None:
            self.lbl_info.setText("请选择需要复制的声源")
            return
        src = self.sources[idx]
        new_source = copy.deepcopy(src)
        base_name = src.get("name", "声源")
        new_source["name"] = f"{base_name}_复制"
        new_source["pos"] = np.array(src["pos"], dtype=float)
        new_source["pos"][0] += 5.0
        new_source["pos"][1] += 5.0
        meta = dict(new_source.get("meta", {}))
        meta["name"] = new_source["name"]
        new_source["meta"] = meta
        self.sources.append(new_source)
        self._push_undo("clone_source", new_source)
        self._refresh_source_list()
        self.template_sensitive_points = self._get_sensitive_points()
        self.redraw()
        self.lbl_info.setText(f"已复制声源：{new_source['name']}")

    def _focus_selected_building(self) -> None:
        idx = self._get_selected_building_index()
        if idx is None:
            self.lbl_info.setText("请选择需要定位的建筑")
            return
        poly = np.asarray(self.building_objects[idx]["polygon"], dtype=float)
        x_min, x_max = float(np.min(poly[:, 0])), float(np.max(poly[:, 0]))
        y_min, y_max = float(np.min(poly[:, 1])), float(np.max(poly[:, 1]))
        margin_x = max(5.0, (x_max - x_min) * 0.2)
        margin_y = max(5.0, (y_max - y_min) * 0.2)
        self.ax.set_xlim(x_min - margin_x, x_max + margin_x)
        self.ax.set_ylim(y_min - margin_y, y_max + margin_y)
        self.lbl_info.setText(f"已定位建筑：{self.building_objects[idx]['name']}")
        self.canvas.draw_idle()

    def _clone_selected_building(self) -> None:
        idx = self._get_selected_building_index()
        if idx is None:
            self.lbl_info.setText("请选择需要复制的建筑")
            return
        obj = self.building_objects[idx]
        new_obj = copy.deepcopy(obj)
        new_obj["name"] = f"{obj['name']}_复制"
        poly = np.asarray(obj["polygon"], dtype=float)
        shifted = poly.copy()
        if shifted.shape[1] >= 2:
            shifted[:, 0] += 5.0
            shifted[:, 1] += 5.0
        new_obj["polygon"] = shifted
        self.building_objects.append(new_obj)
        self._push_undo("clone_building", [new_obj])
        self._sync_building_geometry()
        self._refresh_building_list()
        self.template_sensitive_points = self._get_sensitive_points()
        self.redraw()
        self.lbl_info.setText(f"已复制建筑：{new_obj['name']}")

    def _init_source_panel(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("声源配置")
        layout = QVBoxLayout()
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("搜索："))
        self.edit_source_filter = QLineEdit()
        self.edit_source_filter.setPlaceholderText("根据名称/类型过滤")
        self.edit_source_filter.textChanged.connect(self._on_source_filter_changed)
        filter_row.addWidget(self.edit_source_filter)
        layout.addLayout(filter_row)
        self.list_sources = QListWidget()
        self.list_sources.itemDoubleClicked.connect(self._edit_selected_source)
        layout.addWidget(self.list_sources)
        action_row = QHBoxLayout()
        btn_edit = QPushButton("编辑选中声源")
        btn_edit.clicked.connect(self._edit_selected_source)
        action_row.addWidget(btn_edit)
        btn_remove = QPushButton("删除选中声源")
        btn_remove.clicked.connect(self._remove_selected_source)
        action_row.addWidget(btn_remove)
        layout.addLayout(action_row)
        shortcut_row = QHBoxLayout()
        btn_focus = QPushButton("定位到画布")
        btn_focus.clicked.connect(self._focus_selected_source)
        shortcut_row.addWidget(btn_focus)
        btn_clone = QPushButton("复制声源")
        btn_clone.clicked.connect(self._clone_selected_source)
        shortcut_row.addWidget(btn_clone)
        layout.addLayout(shortcut_row)
        hint = QLabel("提示：在画布点击位置，弹出对话框可配置声源类型与参数。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        group.setLayout(layout)
        parent_layout.addWidget(group)
        
        # 添加迭代优化结果面板
        group_optimized = QGroupBox("迭代优化结果")
        layout_optimized = QVBoxLayout()
        
        # 使用列表显示优化结果（与声源配置相同的显示方式）
        self.list_optimized_results = QListWidget()
        self.list_optimized_results.setMaximumHeight(250)
        layout_optimized.addWidget(self.list_optimized_results)
        
        # 按钮行
        btn_row = QHBoxLayout()
        btn_clear_optimization = QPushButton("清除优化标记")
        btn_clear_optimization.clicked.connect(self._clear_optimization_marks)
        btn_row.addWidget(btn_clear_optimization)
        btn_row.addStretch()
        layout_optimized.addLayout(btn_row)
        
        group_optimized.setLayout(layout_optimized)
        parent_layout.addWidget(group_optimized)
        
        self._refresh_source_list()
        self._refresh_optimization_results()

    def _init_building_panel(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("建筑 / 屏障")
        layout = QVBoxLayout()

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("搜索："))
        self.edit_building_filter = QLineEdit()
        self.edit_building_filter.setPlaceholderText("根据名称/材料过滤")
        self.edit_building_filter.textChanged.connect(self._on_building_filter_changed)
        filter_row.addWidget(self.edit_building_filter)
        layout.addLayout(filter_row)
        self.list_buildings = QListWidget()
        self.list_buildings.currentRowChanged.connect(self._on_building_selected)
        layout.addWidget(self.list_buildings)

        height_row = QHBoxLayout()
        height_row.addWidget(QLabel("屏障等效高度 (m)："))
        self.spin_barrier_height = QDoubleSpinBox()
        self.spin_barrier_height.setRange(0.5, 50.0)
        self.spin_barrier_height.setSingleStep(0.5)
        self.spin_barrier_height.setValue(self.barrier_height_m)
        self.spin_barrier_height.valueChanged.connect(self._on_barrier_height_changed)
        height_row.addWidget(self.spin_barrier_height)
        layout.addLayout(height_row)

        material_row = QHBoxLayout()
        material_row.addWidget(QLabel("材质："))
        self.cmb_material = QComboBox()
        self.cmb_material.addItems(self.material_presets.keys())

        self.cmb_material.currentTextChanged.connect(self._on_material_changed)
        material_row.addWidget(self.cmb_material)
        layout.addLayout(material_row)

        self.spin_loss = QDoubleSpinBox()
        self.spin_loss.setRange(0.0, 60.0)
        self.spin_loss.setSuffix(" dB")
        self.spin_loss.setSingleStep(1.0)
        layout.addWidget(QLabel("屏障插入损失："))
        layout.addWidget(self.spin_loss)

        self.spin_absorption = QDoubleSpinBox()
        self.spin_absorption.setRange(0.0, 1.0)
        self.spin_absorption.setSingleStep(0.05)
        layout.addWidget(QLabel("吸声系数："))
        layout.addWidget(self.spin_absorption)

        self.spin_reflection = QDoubleSpinBox()
        self.spin_reflection.setRange(0.0, 1.0)
        self.spin_reflection.setSingleStep(0.05)
        layout.addWidget(QLabel("反射系数："))
        layout.addWidget(self.spin_reflection)

        btn_apply = QPushButton("应用属性")
        btn_apply.clicked.connect(self._apply_building_properties)
        layout.addWidget(btn_apply)

        group.setLayout(layout)
        parent_layout.addWidget(group)
        self._updating_building_fields = False

    def _init_environment_panel(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("环境与地面")
        layout = QVBoxLayout()
        layout.addWidget(QLabel("地面类型（ISO 9613-2）："))
        self.cmb_ground = QComboBox()
        self.cmb_ground.addItem("硬表面（混凝土/沥青/水面）", "hard_surface")
        self.cmb_ground.addItem("城市混合（铺装+小植被）", "urban_mix")
        self.cmb_ground.addItem("短草/草坪", "short_grass")
        self.cmb_ground.addItem("高草/牧场", "tall_grass")
        self.cmb_ground.addItem("湿沼泽/软土", "wet_marsh")
        self.cmb_ground.addItem("森林/密植被", "forest")
        self.cmb_ground.addItem("水面（平静开放）", "water")
        self.cmb_ground.currentIndexChanged.connect(self._on_ground_changed)
        current_idx = self.cmb_ground.findData(self.ground)
        if current_idx >= 0:
            self.cmb_ground.setCurrentIndex(current_idx)
        else:
            self.cmb_ground.setCurrentIndex(0)
        layout.addWidget(self.cmb_ground)

        layout.addWidget(QLabel("环境温度 (°C)："))
        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(-40.0, 60.0)
        self.spin_temp.setSingleStep(1.0)
        self.spin_temp.setValue(self.environment.temperature_K - 273.15)
        self.spin_temp.valueChanged.connect(self._on_temperature_changed)
        layout.addWidget(self.spin_temp)

        layout.addWidget(QLabel("相对湿度 (%)："))
        self.spin_humidity = QDoubleSpinBox()
        self.spin_humidity.setRange(0.0, 100.0)
        self.spin_humidity.setSingleStep(1.0)
        self.spin_humidity.setValue(self.environment.relative_humidity)
        self.spin_humidity.valueChanged.connect(self._on_humidity_changed)
        layout.addWidget(self.spin_humidity)

        layout.addWidget(QLabel("大气压 (Pa)："))
        self.spin_pressure = QDoubleSpinBox()
        self.spin_pressure.setRange(80000.0, 110000.0)
        self.spin_pressure.setSingleStep(100.0)
        self.spin_pressure.setValue(self.environment.pressure_Pa)
        self.spin_pressure.valueChanged.connect(self._on_pressure_changed)
        layout.addWidget(self.spin_pressure)

        layout.addWidget(QLabel("气象修正 Cmet (dB)："))
        self.spin_cmet = QDoubleSpinBox()
        self.spin_cmet.setRange(-10.0, 10.0)
        self.spin_cmet.setSingleStep(0.5)
        self.spin_cmet.setValue(self.environment.c_met)
        self.spin_cmet.valueChanged.connect(self._on_cmet_changed)
        layout.addWidget(self.spin_cmet)

        template_row = QHBoxLayout()
        template_row.addWidget(QLabel("环境模板："))
        self.cmb_env_template = QComboBox()
        self.cmb_env_template.addItem("自定义", "自定义")
        self.cmb_env_template.addItem("标准日", "标准日")
        self.cmb_env_template.addItem("夏季高温", "夏季高温")
        self.cmb_env_template.addItem("冬季干燥", "冬季干燥")
        template_row.addWidget(self.cmb_env_template)
        self.cmb_env_template.currentTextChanged.connect(self._on_env_template_changed)
        layout.addLayout(template_row)

        band_group = QGroupBox("频带设置")
        band_layout = QVBoxLayout()
        row_type = QHBoxLayout()
        row_type.addWidget(QLabel("类型："))
        self.cmb_band_type = QComboBox()
        self.cmb_band_type.addItem("1/3 倍频程", "third")
        self.cmb_band_type.addItem("1 倍频程", "octave")
        current_idx = self.cmb_band_type.findData(self.band_type)
        if current_idx >= 0:
            self.cmb_band_type.setCurrentIndex(current_idx)
        row_type.addWidget(self.cmb_band_type)
        band_layout.addLayout(row_type)

        row_range = QHBoxLayout()
        row_range.addWidget(QLabel("最低频 (Hz)："))
        self.spin_band_fmin = QDoubleSpinBox()
        self.spin_band_fmin.setRange(10.0, 10000.0)
        self.spin_band_fmin.setSingleStep(10.0)
        self.spin_band_fmin.setValue(self.band_fmin)
        row_range.addWidget(self.spin_band_fmin)
        row_range.addWidget(QLabel("最高频 (Hz)："))
        self.spin_band_fmax = QDoubleSpinBox()
        self.spin_band_fmax.setRange(10.0, 20000.0)
        self.spin_band_fmax.setSingleStep(10.0)
        self.spin_band_fmax.setValue(self.band_fmax)
        row_range.addWidget(self.spin_band_fmax)
        band_layout.addLayout(row_range)

        btn_apply_band = QPushButton("应用频带设置")
        btn_apply_band.clicked.connect(self._apply_band_settings)
        band_layout.addWidget(btn_apply_band)
        band_group.setLayout(band_layout)
        layout.addWidget(band_group)

        group.setLayout(layout)
        parent_layout.addWidget(group)
        self._update_environment_controls()

    def _init_sensitive_panel(self, parent_layout: QVBoxLayout) -> None:

        sensitive_group = QGroupBox("敏感点选择")
        s_layout = QVBoxLayout()

        row_enable = QHBoxLayout()
        self.chk_enable_sensitive = QtWidgets.QCheckBox("启用敏感点")
        self.chk_enable_sensitive.setChecked(self.sensitive_enabled)
        self.chk_enable_sensitive.stateChanged.connect(self._on_sensitive_enabled_changed)
        row_enable.addWidget(self.chk_enable_sensitive)

        row_enable.addWidget(QLabel("模式："))
        self.cmb_sensitive_mode = QComboBox()
        self.cmb_sensitive_mode.addItem("自动(模版)", "auto")
        self.cmb_sensitive_mode.addItem("手动选择", "manual")
        self.cmb_sensitive_mode.addItem("从csv加载", "csv")

        current_mode_idx = self.cmb_sensitive_mode.findData(self.sensitive_mode)
        if current_mode_idx >= 0:
            self.cmb_sensitive_mode.setCurrentIndex(current_mode_idx)
        self.cmb_sensitive_mode.currentIndexChanged.connect(self._on_sensitive_mode_changed)
        row_enable.addWidget(self.cmb_sensitive_mode)
        s_layout.addLayout(row_enable)

        row_buttons = QHBoxLayout()
        self.btn_sensitive_add = QPushButton("手动添加")
        self.btn_sensitive_add.clicked.connect(self._start_manual_sensitive_selection)
        self.btn_sensitive_add.clicked.connect(lambda: self._debug("按钮点击：手动添加"))
        row_buttons.addWidget(self.btn_sensitive_add)

        self.btn_sensitive_load_csv = QPushButton("从csv文件加载")
        self.btn_sensitive_load_csv.clicked.connect(self._load_sensitive_points_csv)
        self.btn_sensitive_load_csv.clicked.connect(lambda: self._debug("按钮点击：从csv文件加载"))
        row_buttons.addWidget(self.btn_sensitive_load_csv)

        self.btn_sensitive_clear = QPushButton("清除敏感点")
        self.btn_sensitive_clear.clicked.connect(self._clear_sensitive_points)
        self.btn_sensitive_clear.clicked.connect(lambda: self._debug("按钮点击：清除敏感点"))
        row_buttons.addWidget(self.btn_sensitive_clear)
        s_layout.addLayout(row_buttons)

        self.list_sensitive_points = QListWidget()
        self.list_sensitive_points.setMinimumHeight(200)
        s_layout.addWidget(self.list_sensitive_points)

        sensitive_group.setLayout(s_layout)
        sensitive_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Expanding)
        parent_layout.addWidget(sensitive_group, 1)

        def _init_debug_and_update():
            self._debug("[其他页签] 初始化完成，开始更新敏感点控件状态")
            self._update_sensitive_controls()
            self._refresh_sensitive_points_list()  
            if hasattr(self, "btn_sensitive_add"):
                self._debug(f"[其他页签] 初始化后 - 手动添加按钮：{'可用' if self.btn_sensitive_add.isEnabled() else '禁用'}")
            if hasattr(self, "btn_sensitive_load_csv"):
                self._debug(f"[其他页签] 初始化后 - 从CSV加载按钮：{'可用' if self.btn_sensitive_load_csv.isEnabled() else '禁用'}")
            if hasattr(self, "btn_sensitive_clear"):
                self._debug(f"[其他页签] 初始化后 - 清除敏感点按钮：{'可用' if self.btn_sensitive_clear.isEnabled() else '禁用'}")
        QtCore.QTimer.singleShot(0, _init_debug_and_update)


    def _on_ground_changed(self) -> None:
        data = self.cmb_ground.currentData()
        if data:
            self.ground = data

            self.environment.ground_type = self.ground
            self.environment.ground_G = None

    def _on_temperature_changed(self, value: float) -> None:
        self.environment.temperature_K = value + 273.15

    def _on_humidity_changed(self, value: float) -> None:
        self.environment.relative_humidity = value

    def _on_pressure_changed(self, value: float) -> None:
        self.environment.pressure_Pa = value

    def _on_cmet_changed(self, value: float) -> None:
        self.environment.c_met = float(value)

    def _on_barrier_model_changed(self, _: int) -> None:
        self.barrier_model = "iso"

    def _on_barrier_height_changed(self, value: float) -> None:

        self.barrier_height_m = float(value)

        index = self._get_selected_building_index()
        if index is not None and index < len(self.building_objects):
            self.building_objects[index]["height_m"] = float(value)
            self._refresh_building_list()
            self.lbl_info.setText(f"屏障等效高度已更新为：{self.barrier_height_m:.1f} m（已应用到当前建筑）")
        else:
            self.lbl_info.setText(f"屏障等效高度已更新为：{self.barrier_height_m:.1f} m")

    def _on_env_template_changed(self, name: str) -> None:
        if not name:
            return
        self.env_template_name = name
        if name == "标准日":
            temp_c, rh, p = 20.0, 50.0, 101325.0
        elif name == "夏季高温":
            temp_c, rh, p = 30.0, 70.0, 100000.0
        elif name == "冬季干燥":
            temp_c, rh, p = 5.0, 40.0, 102000.0
        else:
            self.lbl_info.setText("环境模板：自定义")
            return
        self.environment.temperature_K = temp_c + 273.15
        self.environment.relative_humidity = rh
        self.environment.pressure_Pa = p
        self._update_environment_controls()
        self.lbl_info.setText(f"环境模板已应用：{name}")

    def _apply_band_settings(self) -> None:
        if not hasattr(self, "cmb_band_type"):
            return
        band_type_data = self.cmb_band_type.currentData()
        if band_type_data in ("third", "octave"):
            self.band_type = band_type_data
        self.band_fmin = float(self.spin_band_fmin.value())
        self.band_fmax = float(self.spin_band_fmax.value())
        if self.band_fmax <= self.band_fmin:
            self.band_fmax = self.band_fmin * 2.0
            self.spin_band_fmax.setValue(self.band_fmax)
        old_centers = self.band_centers
        self._rebuild_band_centers()

        for src in self.sources:
            meta = src.get("meta", {})
            Lw_overall = float(meta.get("Lw", meta.get("overall_Lw", 90.0)))
            spectrum = flat_spectrum_from_overall(Lw_overall, self.band_centers)
            src["spectrum"] = spectrum
            meta["spectrum"] = spectrum.tolist()
            src["meta"] = meta
        self._debug("频带设置已应用，原中心频率数量：", len(old_centers), "新数量：", len(self.band_centers))
        self.lbl_info.setText("频带设置已应用，将在下一次仿真中生效")

    def _start_polygon_drawing(self) -> None:
        self.drawing_mode = "polygon"
        self.drawing_points = []
        self._remove_drawing_artist()
        self.lbl_info.setText("绘制模式：左键添加顶点，点击“完成绘制”结束")

    def _finish_polygon_drawing(self) -> None:
        if self.drawing_mode != "polygon":
            return
        if len(self.drawing_points) < 3:
            self.lbl_info.setText("至少需要三个顶点才能生成多边形")
            return
        points = np.array(self.drawing_points + [self.drawing_points[0]], dtype=float)
        self._register_buildings([points])
        self._cancel_drawing_artist_state()
        self.lbl_info.setText("已添加手动画建筑")
        self.redraw()

    def _cancel_polygon_drawing(self) -> None:
        if self.drawing_mode:
            self._cancel_drawing_artist_state()
            self.lbl_info.setText("绘制已取消")

    def _cancel_drawing_artist_state(self) -> None:
        self.drawing_mode = None
        self.drawing_points = []
        self._remove_drawing_artist()

    def _remove_drawing_artist(self) -> None:
        if self.drawing_artist is not None:
            try:
                self.drawing_artist.remove()
            except ValueError:
                pass
            self.drawing_artist = None
        self.canvas.draw_idle()

    def _update_grid_label(self) -> None:
        if hasattr(self, "lbl_grid_points"):
            self.lbl_grid_points.setText(
                f"自动网格点数：{self.auto_grid_point_count}（接收高度 {self.auto_grid_height:.1f} m）"
            )

    def _update_environment_controls(self) -> None:
        if not hasattr(self, "spin_temp"):
            return
        self.spin_temp.blockSignals(True)
        self.spin_humidity.blockSignals(True)
        self.spin_pressure.blockSignals(True)
        self.spin_temp.setValue(self.environment.temperature_K - 273.15)
        self.spin_humidity.setValue(self.environment.relative_humidity)
        self.spin_pressure.setValue(self.environment.pressure_Pa)
        self.spin_temp.blockSignals(False)
        self.spin_humidity.blockSignals(False)
        self.spin_pressure.blockSignals(False)
        if hasattr(self, "spin_cmet"):
            self.spin_cmet.blockSignals(True)
            self.spin_cmet.setValue(self.environment.c_met)
            self.spin_cmet.blockSignals(False)
        idx = self.cmb_ground.findData(self.ground)
        if idx >= 0:
            self.cmb_ground.blockSignals(True)
            self.cmb_ground.setCurrentIndex(idx)
            self.cmb_ground.blockSignals(False)

        if hasattr(self, "cmb_env_template"):
            idx_env = self.cmb_env_template.findData(self.env_template_name)
            if idx_env >= 0:
                self.cmb_env_template.blockSignals(True)
                self.cmb_env_template.setCurrentIndex(idx_env)
                self.cmb_env_template.blockSignals(False)

    def _on_area_template_changed(self, name: str) -> None:
        if not name:
            return
        if name not in self.area_templates:
            self.current_area_template = next(iter(self.area_templates.keys()))
        else:
            self.current_area_template = name
        template = self.area_templates.get(self.current_area_template, {})
        mode = template.get("mode", "auto")
        if mode == "rect":
            w = template.get("width", 0)
            h = template.get("height", 0)
            self.lbl_area_hint.setText(f"矩形评估区：{w:.0f} m × {h:.0f} m")
        elif mode == "points":
            pts = template.get("points", [])
            self.lbl_area_hint.setText(f"敏感点模板：{len(pts)} 个特定点位")
        else:
            self.lbl_area_hint.setText("自动根据声源与建筑包络生成评估范围。")
        self.template_sensitive_points = self._get_sensitive_points()
        self._update_grid_label()
        self.redraw()

    def _update_sensitive_controls(self) -> None:

        enabled = getattr(self, 'sensitive_enabled', False)
        mode = getattr(self, 'sensitive_mode', 'auto')
        
        if hasattr(self, "cmb_sensitive_mode") and self.cmb_sensitive_mode is not None:
            current_data = self.cmb_sensitive_mode.currentData()
            if current_data in ("auto", "manual", "csv"):
                mode = current_data
                self.sensitive_mode = mode

        if hasattr(self, "chk_enable_sensitive") and self.chk_enable_sensitive is not None:
            was_blocked = self.chk_enable_sensitive.signalsBlocked()
            self.chk_enable_sensitive.blockSignals(True)
            self.chk_enable_sensitive.setChecked(enabled)
            self.chk_enable_sensitive.blockSignals(was_blocked)

        if hasattr(self, "cmb_sensitive_mode") and self.cmb_sensitive_mode is not None:
            idx = self.cmb_sensitive_mode.findData(mode)
            if idx >= 0:
                was_blocked = self.cmb_sensitive_mode.signalsBlocked()
                self.cmb_sensitive_mode.blockSignals(True)
                self.cmb_sensitive_mode.setCurrentIndex(idx)
                self.cmb_sensitive_mode.blockSignals(was_blocked)

        if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
            should_enable_add = enabled and (mode == "manual")
            self.btn_sensitive_add.setEnabled(should_enable_add)

            self.btn_sensitive_add.update()
            self.btn_sensitive_add.repaint()
            actual_state = self.btn_sensitive_add.isEnabled()
            self._debug(f"[其他页签] 手动添加敏感点按钮状态：{'可用' if should_enable_add else '禁用'} (enabled={enabled}, mode={mode}, 实际状态={actual_state})")
        
        if hasattr(self, "btn_sensitive_load_csv") and self.btn_sensitive_load_csv is not None:
            should_enable_csv = enabled and (mode == "csv")
            self.btn_sensitive_load_csv.setEnabled(should_enable_csv)

            self.btn_sensitive_load_csv.update()
            self.btn_sensitive_load_csv.repaint()
            actual_state = self.btn_sensitive_load_csv.isEnabled()
            self._debug(f"[其他页签] 从CSV加载敏感点按钮状态：{'可用' if should_enable_csv else '禁用'} (enabled={enabled}, mode={mode}, 实际状态={actual_state})")
        
        if hasattr(self, "btn_sensitive_clear") and self.btn_sensitive_clear is not None:
            self.btn_sensitive_clear.setEnabled(enabled)
 
            self.btn_sensitive_clear.update()
            self.btn_sensitive_clear.repaint()
            actual_state = self.btn_sensitive_clear.isEnabled()
            self._debug(f"[其他页签] 清除敏感点按钮状态：{'可用' if enabled else '禁用'} (enabled={enabled}, 实际状态={actual_state})")

        self._refresh_sensitive_points_list()

    def _on_sensitive_enabled_changed(self, state: int) -> None:
        if hasattr(self, "chk_enable_sensitive") and self.chk_enable_sensitive is not None:
            new_enabled = self.chk_enable_sensitive.isChecked()
            is_checked_method = self.chk_enable_sensitive.isChecked()
        else:
            new_enabled = (state == QtCore.Qt.CheckState.Checked.value) or (state == 2) or (state == QtCore.Qt.CheckState.Checked)
            is_checked_method = 'N/A'
        self.sensitive_enabled = new_enabled
        self._debug(f"[其他页签] 敏感点启用状态已更新：{new_enabled} (state={state}, isChecked={is_checked_method}), 当前模式：{self.sensitive_mode}")
        
        if not new_enabled and self.drawing_mode == "sensitive":
            self.drawing_mode = None
            if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
                self.btn_sensitive_add.setText("手动添加")
            self._debug(f"[其他页签] 敏感点已禁用，已取消敏感点绘制模式")
        
        self.template_sensitive_points = self._get_sensitive_points()
        self._update_sensitive_controls()

        if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
            should_enable = new_enabled and (self.sensitive_mode == "manual")
            self.btn_sensitive_add.setEnabled(should_enable)
            self.btn_sensitive_add.update()
            self.btn_sensitive_add.repaint()
            actual_state = self.btn_sensitive_add.isEnabled()
            self._debug(f"[其他页签] 手动添加按钮状态（二次更新）：{'可用' if should_enable else '禁用'} (enabled={new_enabled}, mode={self.sensitive_mode}, 实际状态={actual_state})")
        if hasattr(self, "btn_sensitive_load_csv") and self.btn_sensitive_load_csv is not None:
            should_enable = new_enabled and (self.sensitive_mode == "csv")
            self.btn_sensitive_load_csv.setEnabled(should_enable)
            self.btn_sensitive_load_csv.update()
            self.btn_sensitive_load_csv.repaint()
            actual_state = self.btn_sensitive_load_csv.isEnabled()
            self._debug(f"[其他页签] 从CSV加载按钮状态（二次更新）：{'可用' if should_enable else '禁用'} (enabled={new_enabled}, mode={self.sensitive_mode}, 实际状态={actual_state})")
        if hasattr(self, "btn_sensitive_clear") and self.btn_sensitive_clear is not None:
            self.btn_sensitive_clear.setEnabled(new_enabled)
            self.btn_sensitive_clear.update()
            self.btn_sensitive_clear.repaint()
            actual_state = self.btn_sensitive_clear.isEnabled()
            self._debug(f"[其他页签] 清除敏感点按钮状态（二次更新）：{'可用' if new_enabled else '禁用'} (enabled={new_enabled}, 实际状态={actual_state})")
        self.redraw()

    def _on_sensitive_mode_changed(self, _: int) -> None:
        if not hasattr(self, "cmb_sensitive_mode"):
            return
        data = self.cmb_sensitive_mode.currentData()
        if data in ("auto", "manual", "csv"):
            self.sensitive_mode = data
        else:
            self.sensitive_mode = "auto"
        self._debug(f"[其他页签] 敏感点模式已更新：{self.sensitive_mode}, 启用状态：{self.sensitive_enabled}")
        
        if self.sensitive_mode != "manual" and self.drawing_mode == "sensitive":
            self.drawing_mode = None
            if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
                self.btn_sensitive_add.setText("手动添加")
            self._debug(f"[其他页签] 模式切换为非手动模式，已取消敏感点绘制模式")
        
        self.template_sensitive_points = self._get_sensitive_points()
        self._update_sensitive_controls()

        if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
            should_enable = self.sensitive_enabled and (self.sensitive_mode == "manual")
            self.btn_sensitive_add.setEnabled(should_enable)
            self.btn_sensitive_add.update()
            self.btn_sensitive_add.repaint()
            actual_state = self.btn_sensitive_add.isEnabled()
            self._debug(f"[其他页签] 手动添加按钮状态（模式切换后）：{'可用' if should_enable else '禁用'} (enabled={self.sensitive_enabled}, mode={self.sensitive_mode}, 实际状态={actual_state})")
        if hasattr(self, "btn_sensitive_load_csv") and self.btn_sensitive_load_csv is not None:
            should_enable = self.sensitive_enabled and (self.sensitive_mode == "csv")
            self.btn_sensitive_load_csv.setEnabled(should_enable)
            self.btn_sensitive_load_csv.update()
            self.btn_sensitive_load_csv.repaint()
            actual_state = self.btn_sensitive_load_csv.isEnabled()
            self._debug(f"[其他页签] 从CSV加载按钮状态（模式切换后）：{'可用' if should_enable else '禁用'} (enabled={self.sensitive_enabled}, mode={self.sensitive_mode}, 实际状态={actual_state})")
        if hasattr(self, "btn_sensitive_clear") and self.btn_sensitive_clear is not None:
            self.btn_sensitive_clear.setEnabled(self.sensitive_enabled)
            self.btn_sensitive_clear.update()
            self.btn_sensitive_clear.repaint()
            actual_state = self.btn_sensitive_clear.isEnabled()
            self._debug(f"[其他页签] 清除敏感点按钮状态（模式切换后）：{'可用' if self.sensitive_enabled else '禁用'} (enabled={self.sensitive_enabled}, 实际状态={actual_state})")
        self.redraw()

    def _start_manual_sensitive_selection(self) -> None:
        if self.drawing_mode == "sensitive":
            self._debug("[其他页签] 按钮点击：取消手动添加敏感点模式")
            self.drawing_mode = None

            if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
                self.btn_sensitive_add.setText("手动添加")
            self.lbl_info.setText("已退出手动敏感点模式，现在可以正常添加声源。")
            self._debug(f"[其他页签] 手动添加模式已取消，当前状态：drawing_mode={self.drawing_mode}")
        else:

            self._debug("[其他页签] 按钮点击：开始手动添加敏感点模式")
            self.sensitive_enabled = True
            self.sensitive_mode = "manual"
            self.drawing_mode = "sensitive"

            if hasattr(self, "chk_enable_sensitive") and self.chk_enable_sensitive is not None:
                self.chk_enable_sensitive.setChecked(True)

            if hasattr(self, "cmb_sensitive_mode") and self.cmb_sensitive_mode is not None:
                idx = self.cmb_sensitive_mode.findData("manual")
                if idx >= 0:
                    self.cmb_sensitive_mode.setCurrentIndex(idx)

            if hasattr(self, "btn_sensitive_add") and self.btn_sensitive_add is not None:
                self.btn_sensitive_add.setText("取消手动添加")
            self.lbl_info.setText("手动敏感点模式：在画布单击添加敏感点（再次点击按钮可取消）。")
            self._update_sensitive_controls()
            self._debug(f"[其他页签] 手动添加模式已激活，当前状态：enabled={self.sensitive_enabled}, mode={self.sensitive_mode}, drawing_mode={self.drawing_mode}")

    def _load_sensitive_points_csv(self) -> None:

        self._debug("[其他页签] 按钮点击：从 CSV 加载敏感点")
        path, _ = QFileDialog.getOpenFileName(
            self,
            "加载敏感点 CSV",
            "",
            "CSV 文件 (*.csv);;所有文件 (*)",
        )
        if not path:
            self._debug("[其他页签] 用户取消了 CSV 文件选择")
            return
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", f"无法读取 CSV：\n{exc}")
            return

        def _find_col(df_, names):
            for name in names:
                for col in df_.columns:
                    if col.lower() == name.lower():
                        return col
            return None

        col_x = _find_col(df, ["x", "X"])
        col_y = _find_col(df, ["y", "Y"])
        if col_x is None or col_y is None:
            QMessageBox.warning(self, "列缺失", "敏感点 CSV 需包含 X、Y 列。")
            return
        df = df[[col_x, col_y]].dropna()
        if df.empty:
            QMessageBox.warning(self, "数据为空", "敏感点 CSV 未包含有效数据行。")
            return
        self.csv_sensitive_points = [(float(x), float(y)) for x, y in df.to_numpy()]
        self.sensitive_enabled = True
        self.sensitive_mode = "csv"

        if hasattr(self, "chk_enable_sensitive") and self.chk_enable_sensitive is not None:
            self.chk_enable_sensitive.setChecked(True)

        if hasattr(self, "cmb_sensitive_mode") and self.cmb_sensitive_mode is not None:
            idx = self.cmb_sensitive_mode.findData("csv")
            if idx >= 0:
                self.cmb_sensitive_mode.setCurrentIndex(idx)
        self.template_sensitive_points = self._get_sensitive_points()
        self._update_sensitive_controls()
        self._refresh_sensitive_points_list() 
        self.lbl_info.setText(f"已从 CSV 加载 {len(self.csv_sensitive_points)} 个敏感点。")
        self._debug(f"[其他页签] CSV 加载完成：{len(self.csv_sensitive_points)} 个敏感点，状态：enabled={self.sensitive_enabled}, mode={self.sensitive_mode}")
        self.redraw()

    def _clear_sensitive_points(self) -> None:
        """清除所有敏感点定义。"""
        self._debug("[其他页签] 按钮点击：清除敏感点")
        manual_count = len(self.manual_sensitive_points)
        csv_count = len(self.csv_sensitive_points)
        self.manual_sensitive_points.clear()
        self.csv_sensitive_points.clear()

        if self.last_state and isinstance(self.last_state, dict):
            if "sensitive" in self.last_state:
                self.last_state["sensitive"] = None
        self.template_sensitive_points = self._get_sensitive_points()
        self._update_sensitive_controls()
        self._refresh_sensitive_points_list()
        self._debug(f"[其他页签] 已清除敏感点：手动点 {manual_count} 个，CSV点 {csv_count} 个")
        self.lbl_info.setText(f"已清除敏感点（手动：{manual_count} 个，CSV：{csv_count} 个）")
        self.redraw()

    def _toggle_sensitive_overlay(self, state: int) -> None:
        self.show_sensitive_overlay = state == QtCore.Qt.CheckState.Checked
        self.redraw()

    def _toggle_building_labels(self, state: int) -> None:
        self.show_building_labels = state == QtCore.Qt.CheckState.Checked
        self.redraw()

    def _toggle_factory_boundary(self, state: int) -> None:
        self.show_factory_boundary = state == QtCore.Qt.CheckState.Checked
        self.redraw()

    def _on_calibration_changed(self, value: float) -> None:
        self.calibration_offset_dB = float(value)
        self._simulation_cache.clear()
        self._debug("全局校准偏移更新：", self.calibration_offset_dB, "dB，缓存已清空")

    def _load_reference_results(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择参考结果 CSV",
            "",
            "CSV 文件 (*.csv);;所有文件 (*)",
        )
        if not path:
            return
        progress = self._show_busy_dialog("正在加载参考结果…")
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            progress.close()
            QMessageBox.critical(self, "加载失败", f"无法读取 CSV：\n{exc}")
            return
        finally:
            progress.close()
        if not any(col.lower() == "x" for col in df.columns) or not any(col.lower() == "y" for col in df.columns):
            QMessageBox.warning(self, "列缺失", "参考文件需包含 X、Y 列")
            return
        value_col = None
        for cand in ("LAeq", "LAeq_dB", "LAeq_db", "value", "Lp", "Lp_dB"):
            if cand in df.columns:
                value_col = cand
                break
        if value_col is None:
            QMessageBox.warning(self, "列缺失", "参考文件需包含 LAeq 或 Lp 列")
            return
        df_ref = pd.DataFrame(
            {
                "x": df[[c for c in df.columns if c.lower() == "x"][0]],
                "y": df[[c for c in df.columns if c.lower() == "y"][0]],
                "laeq": df[value_col],
            }
        ).dropna()
        if df_ref.empty:
            QMessageBox.warning(self, "数据为空", "参考文件未包含有效数据行")
            return
        self.reference_measurements = df_ref
        self.reference_file = path
        self.reference_stats = None
        self._debug("已加载参考结果，用于对标分析。")

    def _show_reference_stats_dialog(self) -> None:
        if self.reference_measurements is None or self.reference_measurements.empty:
            QMessageBox.information(self, "提示", "尚未加载参考结果。")
            return
        if not self.reference_stats:
            QMessageBox.information(self, "提示", "请先运行仿真以生成对标结果。")
            return
        stats = self.reference_stats
        msg = (
            f"参考点数量：{stats['count']}\n"
            f"平均差值 (模型-实测)：{stats['mean']:.2f} dB\n"
            f"绝对误差均值：{stats['mae']:.2f} dB\n"
            f"RMSE：{stats['rmse']:.2f} dB\n"
            f"最大绝对误差：{stats['max_abs']:.2f} dB"
        )
        QMessageBox.information(self, "对标统计", msg)

    def _show_source_contrib_dialog(self) -> None:
        if not self.last_state:
            QMessageBox.information(self, "提示", "请先运行仿真并生成敏感点结果。")
            return
        sensitive_state = self.last_state.get("sensitive")
        if not sensitive_state or not sensitive_state.get("points"):
            QMessageBox.information(self, "提示", "当前无敏感点可用于源贡献分析。")
            return
        points = sensitive_state["points"]
        items = [f"{i}: ({pt[0]:.1f}, {pt[1]:.1f})" for i, pt in enumerate(points)]
        item, ok = QtWidgets.QInputDialog.getItem(
            self,
            "选择敏感点",
            "请选择用于源贡献分析的敏感点：",
            items,
            0,
            False,
        )
        if not ok or not item:
            return
        try:
            idx = int(item.split(":", 1)[0])
        except ValueError:
            idx = 0
        idx = max(0, min(idx, len(points) - 1))
        pt = points[idx]
        contrib = self._compute_source_contributions_at_point(pt)
        if not contrib:
            QMessageBox.information(self, "提示", "源贡献分析结果为空。")
            return
        df = pd.DataFrame(contrib)
        csv_path = os.path.join(os.getcwd(), f"source_contrib_point_{idx}.csv")
        try:
            df.to_csv(csv_path, index=False)
            self._debug("已写出源贡献 CSV：", csv_path)
        except Exception as exc:  # pragma: no cover
            self._debug("写出源贡献 CSV 失败：", exc)
        try:
            names = df["名称"].astype(str).tolist()
            values = df["LAeq_dB"].astype(float).tolist()
            plt.figure(figsize=(6, 4))
            plt.bar(names, values)
            plt.xticks(rotation=45, ha="right")
            plt.ylabel("LAeq (dB)")
            plt.title(f"敏感点 {idx} 源贡献分析")
            plt.tight_layout()
            plt.show()
        except Exception as exc:
            self._debug("显示源贡献柱状图失败：", exc)

    def _show_iterative_optimization_dialog(self) -> None:
        """显示迭代优化源强对话框"""
        if not self.sources:
            QMessageBox.information(self, "提示", "请先添加至少一个声源。")
            return
        if self.reference_measurements is None or self.reference_measurements.empty:
            msg = ('请先加载测量数据 CSV（使用上半部分的"加载测量数据"按钮）。\n\n'
                   '测量数据 CSV 需包含列：X, Y, LAeq（或 LAeq_dB, Lp_dB）')
            QMessageBox.information(self, "提示", msg)
            return

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("迭代加权等效源优化")
        layout = QVBoxLayout()

        layout.addWidget(QLabel("优化参数设置："))
        layout.addWidget(QLabel(f"声源数量：{len(self.sources)}"))
        layout.addWidget(QLabel(f"测量点数：{len(self.reference_measurements)}"))

        row_max_iter = QHBoxLayout()
        row_max_iter.addWidget(QLabel("最大迭代次数："))
        spin_max_iter = QDoubleSpinBox()
        spin_max_iter.setRange(5, 100)
        spin_max_iter.setValue(20)
        spin_max_iter.setDecimals(0)
        row_max_iter.addWidget(spin_max_iter)
        layout.addLayout(row_max_iter)

        row_tolerance = QHBoxLayout()
        row_tolerance.addWidget(QLabel("收敛容差："))
        spin_tolerance = QDoubleSpinBox()
        spin_tolerance.setRange(1e-6, 1e-1)
        spin_tolerance.setValue(1e-3)
        spin_tolerance.setDecimals(6)
        row_tolerance.addWidget(spin_tolerance)
        layout.addLayout(row_tolerance)

        row_method = QHBoxLayout()
        row_method.addWidget(QLabel("权重方法："))
        cmb_method = QComboBox()
        cmb_method.addItems(["自适应", "huber", "irls"])
        cmb_method.setCurrentText("自适应")
        cmb_method.setToolTip("自适应：自动选择效果更好的方法（Huber 或 IRLS）")
        row_method.addWidget(cmb_method)
        layout.addLayout(row_method)

        row_huber = QHBoxLayout()
        row_huber.addWidget(QLabel("Huber 阈值（标准差倍数）："))
        spin_huber = QDoubleSpinBox()
        spin_huber.setRange(0.5, 5.0)
        spin_huber.setValue(2.0)
        spin_huber.setSingleStep(0.1)
        spin_huber.setDecimals(1)
        row_huber.addWidget(spin_huber)
        layout.addLayout(row_huber)

        hint = QLabel(
            "说明：\n"
            "1. 使用测量数据反演各声源的真实声功率级\n"
            "2. 优化后的源强将更新到当前声源配置中\n"
            "3. 建议在优化后重新运行仿真以查看效果"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
        dialog.setLayout(layout)

        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        max_iter = int(spin_max_iter.value())
        tolerance = float(spin_tolerance.value())
        weight_method = cmb_method.currentText()
        huber_threshold = float(spin_huber.value())

        progress = QtWidgets.QProgressDialog("正在执行迭代优化...", "取消", 0, max_iter, self)
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        try:
            ref_xy = self.reference_measurements[["x", "y"]].to_numpy(dtype=float)
            ref_laeq = self.reference_measurements["laeq"].to_numpy(dtype=float)
            p_meas = 10.0 ** (ref_laeq / 10.0)
            meas_receivers = [
                np.array([x, y, self.auto_grid_height], dtype=float) for x, y in ref_xy
            ]

            prepared_sources = self._prepare_sources_for_run()
            barrier_info = self._build_barrier_info()

            from esm_iso_core import compute_transfer_matrix_G, a_weighting, run_esm_iso
            n_sources_for_G = len(prepared_sources)
            G_energy = compute_transfer_matrix_G(
                prepared_sources,
                meas_receivers,
                self.band_centers,
                ground=self.ground,
                barriers=barrier_info,
                environment=self.environment,
            )

            if n_sources_for_G == 1:
                self._debug("\n" + "=" * 60)
                self._debug("关键验证：使用实际仿真验证 G 矩阵计算")
                self._debug("=" * 60)

                sources_lw_test = float(self.sources[0].get("meta", {}).get("Lw", 90.0))
                sources_q_test = 10.0 ** (sources_lw_test / 10.0)

                from esm_iso_core import apply_source_spectrum
                test_spectrum_array = np.full(len(self.band_centers), sources_lw_test, dtype=float)
                p_from_G_result = apply_source_spectrum(
                    G_energy,
                    [test_spectrum_array],
                    self.band_centers,
                )
                p_from_G_db = p_from_G_result.laeq

                test_source = {
                    "pos": prepared_sources[0]["pos"],
                    "spectrum": np.full(len(self.band_centers), sources_lw_test, dtype=float),
                    "Q": prepared_sources[0].get("Q", 1.0),
                }
                try:
                    sim_result = run_esm_iso(
                        [test_source],
                        meas_receivers,
                        ground=self.ground,
                        barriers=barrier_info,
                        environment=self.environment,
                        band_centers=self.band_centers,
                    )
                    p_from_sim_db = sim_result.laeq
                except Exception as e:
                    self._debug(f"  实际仿真失败: {e}")
                    p_from_sim_db = None
                
                self._debug(f"\n【G 矩阵验证：使用 sources 中的 Lw ({sources_lw_test:.2f} dB)】")
                self._debug(f"  使用 G 矩阵计算预测值: {p_from_G_db.min():.2f} 到 {p_from_G_db.max():.2f} dB")
                if p_from_sim_db is not None:
                    self._debug(f"  使用实际仿真计算预测值: {p_from_sim_db.min():.2f} 到 {p_from_sim_db.max():.2f} dB")
                    diff = p_from_G_db - p_from_sim_db
                    self._debug(f"  差异: {diff.min():.2f} 到 {diff.max():.2f} dB")
                    if np.allclose(p_from_G_db, p_from_sim_db, atol=0.1):
                        self._debug(f"  ✓ G 矩阵计算正确：与实际仿真结果一致")
                    else:
                        self._debug(f"  ✗ G 矩阵计算错误：与实际仿真结果不一致")
                        self._debug(f"  → 可能原因：G 矩阵计算时使用了错误的参考 Lw 值")
                

                self._debug(f"\n【反推验证：如果测量数据来自使用 {sources_lw_test:.2f} dB 源强的仿真】")
                self._debug(f"  那么实测值应该等于使用 {sources_lw_test:.2f} dB 源强的预测值")
                if p_from_sim_db is not None:
                    p_meas_db = 10.0 * np.log10(np.maximum(p_meas, 1e-12))
                    diff_meas_sim = p_meas_db - p_from_sim_db
                    self._debug(f"  实测值: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                    self._debug(f"  仿真预测值: {p_from_sim_db.min():.2f} 到 {p_from_sim_db.max():.2f} dB")
                    self._debug(f"  差异: {diff_meas_sim.min():.2f} 到 {diff_meas_sim.max():.2f} dB")
                    if np.allclose(p_meas_db, p_from_sim_db, atol=0.1):
                        self._debug(f"  ✓ 测量数据与仿真预测值一致")
                        self._debug(f"  → 说明测量数据来自使用 {sources_lw_test:.2f} dB 源强的仿真")
                        self._debug(f"  → 反推应该得到 {sources_lw_test:.2f} dB")
                    else:
                        self._debug(f"  ✗ 测量数据与仿真预测值不一致")
                        self._debug(f"  → 说明测量数据不是来自使用 {sources_lw_test:.2f} dB 源强的仿真")
                        self._debug(f"  → 或者测量数据有噪声/误差")
                
                self._debug("=" * 60 + "\n")
            else:

                self._debug("\n" + "=" * 60)
                self._debug("多声源场景：跳过单源 G 矩阵详细验证，直接进入迭代优化前检查")
                self._debug("=" * 60)

            self._debug("=" * 60)
            self._debug("迭代优化前验证信息")
            self._debug("=" * 60)
            
            A_weights = a_weighting(self.band_centers)
            A_lin_for_inversion = 10.0 ** (A_weights / 10.0)  # 未归一化
            G_single_for_inversion = np.sum(G_energy * A_lin_for_inversion[:, None, None], axis=0)
            
            try:
                G_pinv = np.linalg.pinv(G_single_for_inversion)
                q_init_estimated = G_pinv @ p_meas
                q_init_estimated = np.maximum(q_init_estimated, 1e-6)
                initial_lw_estimated_db = 10.0 * np.log10(np.maximum(q_init_estimated, 1e-12))
            except Exception:

                try:
                    q_init_estimated = np.linalg.lstsq(G_single_for_inversion, p_meas, rcond=None)[0]
                    q_init_estimated = np.maximum(q_init_estimated, 1e-6)
                    initial_lw_estimated_db = 10.0 * np.log10(np.maximum(q_init_estimated, 1e-12))
                except Exception:
                    q_init_estimated = np.ones(len(self.sources)) * 1e-6
                    initial_lw_estimated_db = np.array([90.0] * len(self.sources))

            sources_lw_linear = np.array([10.0 ** (src.get("meta", {}).get("Lw", 90.0) / 10.0) for src in self.sources])
            from esm_iso_core import apply_source_spectrum
            sources_spectra = [np.full(len(self.band_centers), 10.0 * np.log10(max(q, 1e-12)), dtype=float) for q in sources_lw_linear]
            p_sources_pred_result = apply_source_spectrum(
                G_energy,
                sources_spectra,
                self.band_centers,
            )
            p_sources_pred_db = p_sources_pred_result.laeq
            
            p_meas_db = 10.0 * np.log10(np.maximum(p_meas, 1e-12))
            errors_db = p_sources_pred_db - p_meas_db

            self._debug(f"\n【从测量数据反推的初始估计值（仅用于对比）】")
            self._debug(f"  从测量数据反推的初始 Lw 线性值: {q_init_estimated.tolist()}")
            self._debug(f"  对应的初始 Lw (dB): {initial_lw_estimated_db.tolist()}")
            self._debug(f"  说明: 这是从测量数据反推的参考值，仅用于对比和评估数据一致性")
            self._debug(f"  注意: 优化算法实际使用的初始值是 (Lw_min + Lw_max) / 2，见下方【声源强度信息】")

            self._debug(f"\n【sources 中的 Lw 值（仅用于对比，不参与算法）】")
            self._debug(f"  sources 中的 Lw 线性值: {sources_lw_linear.tolist()}")
            self._debug(f"  对应的 Lw (dB): {[10.0 * np.log10(max(v, 1e-12)) for v in sources_lw_linear]}")
            self._debug(f"  说明: 这些值是未知的，需要通过优化反演得到，这里仅用于显示对比")
            
            if n_sources_for_G == 1:
                self._debug(f"\n【关键诊断：G 矩阵计算验证】")
                self._debug(f"  步骤1：验证 G 矩阵的定义是否正确")
                self._debug(f"    G 矩阵应该满足：p = G @ q，其中 p = 10^(Lp/10), q = 10^(Lw/10)")
                self._debug(f"    如果使用 Lw_ref = 0 dB 计算 G，那么 G = 10^(Lp_ref/10) / 10^(0/10) = 10^(Lp_ref/10)")

                self._debug(f"\n  步骤2：使用 sources 中的 Lw 值（90.0 dB）验证 G 矩阵")
                sources_lw_test = 90.0 
                sources_q_test = 10.0 ** (sources_lw_test / 10.0)

                from esm_iso_core import apply_source_spectrum
                test_spectrum_90db = np.full(len(self.band_centers), sources_lw_test, dtype=float)
                p_test_from_90db_result = apply_source_spectrum(
                    G_energy,
                    [test_spectrum_90db],
                    self.band_centers,
                )
                p_test_from_90db_db = p_test_from_90db_result.laeq
                p_test_from_90db = 10.0 ** (p_test_from_90db_db / 10.0)  # 用于比例计算
                self._debug(f"    使用 Lw = 90.0 dB (q = {sources_q_test:.2e}) 计算预测值:")
                self._debug(f"      预测值范围: {p_test_from_90db_db.min():.2f} 到 {p_test_from_90db_db.max():.2f} dB")
                self._debug(f"      实测值范围: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                self._debug(f"      差值: {p_test_from_90db_db.min() - p_meas_db.min():.2f} 到 {p_test_from_90db_db.max() - p_meas_db.max():.2f} dB")
                
                # 验证：使用反推的 Lw 值计算预测值
                self._debug(f"\n  步骤3：使用反推的 Lw 值验证 G 矩阵")
                estimated_lw_test = initial_lw_estimated_db[0] if len(initial_lw_estimated_db) > 0 else 90.0
                estimated_q_test = 10.0 ** (estimated_lw_test / 10.0)
                test_spectrum_estimated = np.full(len(self.band_centers), estimated_lw_test, dtype=float)
                p_test_from_estimated_result = apply_source_spectrum(
                    G_energy,
                    [test_spectrum_estimated],
                    self.band_centers,
                )
                p_test_from_estimated_db = p_test_from_estimated_result.laeq
                p_test_from_estimated = 10.0 ** (p_test_from_estimated_db / 10.0)  # 用于比例计算
                self._debug(f"    使用 Lw = {estimated_lw_test:.2f} dB (q = {estimated_q_test:.2e}) 计算预测值:")
                self._debug(f"      预测值范围: {p_test_from_estimated_db.min():.2f} 到 {p_test_from_estimated_db.max():.2f} dB")
                self._debug(f"      实测值范围: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                self._debug(f"      差值: {p_test_from_estimated_db.min() - p_meas_db.min():.2f} 到 {p_test_from_estimated_db.max() - p_meas_db.max():.2f} dB")
                
                # 计算比例关系
                ratio_90db = p_test_from_90db / np.maximum(p_meas, 1e-12)
                ratio_estimated = p_test_from_estimated / np.maximum(p_meas, 1e-12)
                self._debug(f"\n  步骤4：计算比例关系")
                self._debug(f"    使用 90.0 dB 源强：预测值/实测值 = {ratio_90db.min():.4f} 到 {ratio_90db.max():.4f}")
                self._debug(f"    使用 {estimated_lw_test:.2f} dB 源强：预测值/实测值 = {ratio_estimated.min():.4f} 到 {ratio_estimated.max():.4f}")
                self._debug(f"    如果比例 = 1.0，说明 G 矩阵计算正确")

                self._debug(f"\n  步骤5：诊断测量数据来源")
                if np.allclose(ratio_90db, 1.0, rtol=0.01):
                    self._debug(f"    ✓ 测量数据与使用 90.0 dB 源强的预测值一致")
                    self._debug(f"    → 说明测量数据来自使用 90.0 dB 源强的仿真")
                    self._debug(f"    → 反推应该得到 90.0 dB，但实际得到 {estimated_lw_test:.2f} dB")
                    self._debug(f"    → 可能原因：G 矩阵计算时使用了错误的参考 Lw 值")
                elif np.allclose(ratio_estimated, 1.0, rtol=0.01):
                    self._debug(f"    ✓ 测量数据与使用 {estimated_lw_test:.2f} dB 源强的预测值一致")
                    self._debug(f"    → 说明测量数据来自使用 {estimated_lw_test:.2f} dB 源强的仿真")
                    self._debug(f"    → 反推得到 {estimated_lw_test:.2f} dB 是正确的")
                    self._debug(f"    → sources 中的 Lw = 90.0 dB 可能不是真实的源强")
                else:
                    self._debug(f"    ✗ 测量数据与任何预测值都不一致")
                    self._debug(f"    → 可能原因：")
                    self._debug(f"       1. 测量数据有噪声")
                    self._debug(f"       2. 测量点位置与仿真敏感点位置不一致")
                    self._debug(f"       3. 接收高度不一致")
                    self._debug(f"       4. 环境参数（地面类型、屏障等）不一致")
            else:
                self._debug(f"\n【关键诊断：G 矩阵计算验证】（多声源场景下跳过单源形式的数值诊断）")

            if hasattr(self, 'last_state') and self.last_state:
                sensitive_state = self.last_state.get("sensitive")
                if sensitive_state and sensitive_state.get("points"):
                    sens_points = np.array(sensitive_state["points"])
                    self._debug(f"\n【位置匹配检查】")
                    self._debug(f"  敏感点数量: {len(sens_points)}")
                    self._debug(f"  测量点数量: {len(ref_xy)}")
                    
                    if len(sens_points) == len(ref_xy):
                        # 计算位置差异
                        distances = []
                        for i, (meas_xy, sens_pt) in enumerate(zip(ref_xy, sens_points)):
                            dist = np.linalg.norm(meas_xy - np.array([sens_pt[0], sens_pt[1]]))
                            distances.append(dist)
                            if dist > 1.0:  # 如果距离超过1米，给出警告
                                self._debug(f"  警告：测量点 {i+1} 位置不匹配")
                                self._debug(f"    测量点位置: ({meas_xy[0]:.2f}, {meas_xy[1]:.2f})")
                                self._debug(f"    敏感点位置: ({sens_pt[0]:.2f}, {sens_pt[1]:.2f})")
                                self._debug(f"    距离差异: {dist:.2f} m")
                        
                        if distances:
                            max_dist = max(distances)
                            mean_dist = np.mean(distances)
                            self._debug(f"  平均位置差异: {mean_dist:.2f} m")
                            self._debug(f"  最大位置差异: {max_dist:.2f} m")
                            
                            if max_dist > 5.0:
                                QMessageBox.warning(
                                    self,
                                    "位置不匹配警告",
                                    f"测量点位置与敏感点位置差异较大（最大 {max_dist:.2f} m）。\n\n"
                                    "这可能导致优化结果不准确。\n"
                                    "请确保测量数据 CSV 中的坐标与仿真时的敏感点坐标一致。"
                                )
                    else:
                        self._debug(f"  警告：敏感点数量 ({len(sens_points)}) 与测量点数量 ({len(ref_xy)}) 不一致")

            self._debug(f"\n【接收高度检查】")
            self._debug(f"  测量点接收高度: {self.auto_grid_height:.2f} m")
            if hasattr(self, 'last_state') and self.last_state:
                sensitive_state = self.last_state.get("sensitive")
                if sensitive_state:
                    sens_height = sensitive_state.get("height", self.auto_grid_height)
                    self._debug(f"  敏感点高度: {sens_height:.2f} m")
                    if abs(sens_height - self.auto_grid_height) > 0.1:
                        self._debug(f"  警告：接收高度不一致（差异 {abs(sens_height - self.auto_grid_height):.2f} m）")

            self._debug(f"\n【sources 中的 Lw 预测值 vs 实测值检查（仅用于对比）】")
            self._debug(f"  实测值范围: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
            self._debug(f"  sources 中的 Lw 预测值范围: {p_sources_pred_db.min():.2f} 到 {p_sources_pred_db.max():.2f} dB")
            self._debug(f"  平均误差: {np.mean(errors_db):.2f} dB")
            self._debug(f"  误差标准差: {np.std(errors_db):.2f} dB")
            self._debug(f"  最大绝对误差: {np.max(np.abs(errors_db)):.2f} dB")
            self._debug(f"  说明: 这些误差仅用于对比，sources 中的 Lw 值是未知的，需要通过优化反演得到真实值")

            mean_error = float(np.mean(errors_db))
            std_error = float(np.std(errors_db))
            
            if abs(mean_error) > 10.0:
                warning_msg = (
                    f"警告：初始预测值与实测值存在较大系统性偏差！\n\n"
                    f"平均误差: {mean_error:.2f} dB\n"
                    f"误差标准差: {std_error:.2f} dB\n\n"
                    f"可能原因：\n"
                    f"1. 初始声源强度设置不准确\n"
                    f"2. 测量点位置与仿真敏感点位置不一致\n"
                    f"3. 接收高度不一致\n"
                    f"4. 环境参数（地面类型、屏障等）设置不正确\n\n"
                    f"是否继续优化？"
                )
                reply = QMessageBox.warning(
                    self,
                    "预测值偏差警告",
                    warning_msg,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return

            self._debug(f"\n【声源强度信息】")
            # 计算优化算法实际使用的初始值（Lw_min/Lw_max 中点）
            actual_initial_values = []
            for idx, src in enumerate(self.sources):
                sources_lw = float(src.get("meta", {}).get("Lw", 90.0))
                sources_lw_lin = sources_lw_linear[idx]
                src_meta = src.get("meta", {})
                lw_min = src_meta.get("Lw_min")
                lw_max = src_meta.get("Lw_max")
                self._debug(f"  声源 {idx+1} ({src.get('name', '未知')}):")
                self._debug(f"    sources 中的 Lw = {sources_lw:.2f} dB (线性值 = {sources_lw_lin:.2e}) - 未知值，需要通过优化反演")
                if lw_min is not None and lw_max is not None:
                    lw_midpoint = (float(lw_min) + float(lw_max)) / 2.0
                    actual_initial_values.append(lw_midpoint)
                    self._debug(f"    允许范围: [{float(lw_min):.1f}, {float(lw_max):.1f}] dB")
                    self._debug(f"    ✓ 优化算法初始值: {lw_midpoint:.1f} dB（使用中点 (Lw_min + Lw_max) / 2）")
                elif lw_min is not None:
                    actual_initial_values.append(float(lw_min) + 2.5)
                    self._debug(f"    允许范围: Lw_min = {float(lw_min):.1f} dB，初始值使用: {float(lw_min) + 2.5:.1f} dB")
                elif lw_max is not None:
                    actual_initial_values.append(float(lw_max) - 2.5)
                    self._debug(f"    允许范围: Lw_max = {float(lw_max):.1f} dB，初始值使用: {float(lw_max) - 2.5:.1f} dB")
                else:
                    actual_initial_values.append(-60.0)  # 默认小值对应的 dB
                    self._debug(f"    未设置允许范围，初始值使用默认小值 (-60.0 dB)")

            if actual_initial_values:
                actual_initial_linear = [10.0 ** (lw / 10.0) for lw in actual_initial_values]
                self._debug(f"\n【优化算法实际使用的初始值】")
                self._debug(f"  初始 Lw 线性值: {actual_initial_linear}")
                self._debug(f"  对应的初始 Lw (dB): {actual_initial_values}")
                self._debug(f"  说明: 这是优化算法实际使用的初始值，来自 (Lw_min + Lw_max) / 2 或允许范围的合理估计")
            
            # 5. G 矩阵信息
            self._debug(f"\n【传递矩阵 G 信息】")
            self._debug(f"  G_energy 形状: {G_energy.shape}")
            self._debug(f"  G_energy 范围: {G_energy.min():.2e} 到 {G_energy.max():.2e}")
            # 计算 G 矩阵的条件数，用于判断问题的病态程度
            cond_G = None
            try:
                cond_G = np.linalg.cond(G_single_for_inversion)
                self._debug(f"  G 矩阵条件数（用于反演）: {cond_G:.2e}")
                if cond_G > 1e12:
                    self._debug(f"  警告：G 矩阵条件数很大，问题可能病态，这可能导致源强误差较大")
            except:
                pass

            if cond_G is not None and len(self.sources) > 1:

                if cond_G > 15.0:
                    warning_msg = (
                        f"检测到多声源反演存在病态性问题！\n\n"
                        f"G 矩阵条件数: {cond_G:.2f} ，问题严重病态\n"
                        f"声源数量: {len(self.sources)} ，声源数量过多\n"
                        f"测量点数量: {len(meas_receivers)} ，数据不足\n\n"
                        f"病态问题会导致优化结果不稳定、误差较大，是否继续优化？"
                    )
                    reply = QMessageBox.warning(
                        self,
                        "测量数据不足警告",
                        warning_msg,
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No  # 默认选择"否"
                    )
                    if reply != QMessageBox.StandardButton.Yes:
                        return
                elif cond_G > 10.0:
                    info_msg = (
                        f"提示：G 矩阵条件数 = {cond_G:.2f}，问题存在一定病态性。\n\n"
                        f"建议增加测量点数量以提高反演精度。\n"
                        f"当前测量点数量: {len(meas_receivers)} 个"
                    )
                    QMessageBox.information(
                        self,
                        "优化提示",
                        info_msg
                    )
            
            self._debug(f"  说明：使用迭代加权最小二乘求解（无正则化），初始值来自 Lw_min/Lw_max 的中点")
            
            # 调试：检查 prepared_sources 中是否包含 Lw_min/Lw_max
            self._debug(f"\n[调试] 检查 prepared_sources 中的 Lw_min/Lw_max:")
            # 注意：prepared_sources 已经在前面（行1935）创建了
            for idx, src in enumerate(prepared_sources):
                src_meta = src.get("meta", {})
                src_name = src.get("name", f"声源{idx+1}")
                lw_min = src_meta.get("Lw_min")
                lw_max = src_meta.get("Lw_max")
                self._debug(f"  prepared_sources[{idx}] ({src_name}): meta 键 = {list(src_meta.keys())}")
                if lw_min is not None:
                    self._debug(f"    ✓ Lw_min = {float(lw_min):.1f} dB")
                else:
                    self._debug(f"    ✗ Lw_min 未找到")
                if lw_max is not None:
                    self._debug(f"    ✓ Lw_max = {float(lw_max):.1f} dB")
                else:
                    self._debug(f"    ✗ Lw_max 未找到")
                # 对比原始 sources
                if idx < len(self.sources):
                    original_meta = self.sources[idx].get("meta", {})
                    original_lw_min = original_meta.get("Lw_min")
                    original_lw_max = original_meta.get("Lw_max")
                    if (original_lw_min is not None or original_lw_max is not None) and (lw_min is None or lw_max is None):
                        self._debug(f"    [错误] 原始 sources[{idx}]['meta'] 中有 Lw_min={original_lw_min}, Lw_max={original_lw_max}，但 prepared_sources 中丢失！")
            
            self._debug("=" * 60 + "\n")

            # 定义回调以更新进度
            def opt_callback(iter_idx, q, residual, weights):
                progress.setValue(min(iter_idx + 1, max_iter))
                progress.setLabelText(f"迭代 {iter_idx + 1}/{max_iter}，残差：{residual:.4f}")
                QtWidgets.QApplication.processEvents()
                if progress.wasCanceled():
                    raise RuntimeError("优化已取消")

            # ========== 在优化前保存 original_Lw（修复 meta['Lw'] 读取错误）==========
            # 在优化前，保存每个声源的原始 Lw 值到 original_Lw，避免在保存优化结果时读取错误
            for idx, src in enumerate(self.sources):
                if "meta" not in src:
                    src["meta"] = {}
                meta = src["meta"]
                # 如果 original_Lw 不存在，从 meta["Lw"] 保存（这是优化前的原始值）
                if "original_Lw" not in meta:
                    original_lw = float(meta.get("Lw", 90.0))
                    meta["original_Lw"] = original_lw
                    self._debug(f"[优化前保存] 声源 {idx+1} ({src.get('name', '未知')}): 保存 original_Lw = {original_lw:.2f} dB")
                else:
                    self._debug(f"[优化前保存] 声源 {idx+1} ({src.get('name', '未知')}): original_Lw 已存在 = {meta.get('original_Lw'):.2f} dB，不覆盖")

            # 执行优化（只使用迭代加权最小二乘，无正则化）
            if weight_method == "自适应":
                # 使用自适应选择方法
                self._debug("\n[GUI] 使用自适应权重方法选择...")
                result, selected_method = adaptive_weight_method_selection(
                    sources=prepared_sources,
                    receivers=meas_receivers,
                    p_meas=p_meas,
                    band_centers=self.band_centers,
                    ground=self.ground,
                    barriers=barrier_info,
                    environment=self.environment,
                    max_iterations=max_iter,
                    tolerance=tolerance,
                    huber_threshold=huber_threshold,
                    callback=opt_callback,
                )
                self._debug(f"[GUI] 自适应选择结果：选择了 {selected_method.upper()} 方法")
            else:
                # 使用指定的方法
                result = iterative_weighted_esm_optimization(
                    prepared_sources,
                    meas_receivers,
                    p_meas,
                    self.band_centers,
                    ground=self.ground,
                    barriers=barrier_info,
                    environment=self.environment,
                    max_iterations=max_iter,
                    tolerance=tolerance,
                    weight_method=weight_method,
                    huber_threshold=huber_threshold,
                    callback=opt_callback,
                )

            progress.close()

            # ========== 优化后验证信息 ==========
            self._debug("\n" + "=" * 60)
            self._debug("迭代优化后验证信息")
            self._debug("=" * 60)
            
            # ========== 关键诊断：验证优化结果的正确性 ==========
            self._debug(f"\n【关键诊断：优化结果验证】")
            if result.q_optimized is not None and n_sources_for_G == 1:
                q_opt = result.q_optimized
                q_opt_lw_db = 10.0 * np.log10(np.maximum(q_opt, 1e-12))
                
                # 验证：使用优化后的源强计算预测值（使用 apply_source_spectrum 和 G_energy，正确方式）
                from esm_iso_core import apply_source_spectrum
                # 单源场景：使用唯一源的 Lw 构建频谱
                test_spectrum_opt = np.full(len(self.band_centers), q_opt_lw_db[0], dtype=float)
                p_opt_pred_result = apply_source_spectrum(
                    G_energy,
                    [test_spectrum_opt],
                    self.band_centers,
                )
                p_opt_pred_db = p_opt_pred_result.laeq
                
                # 验证：使用 sources 中的 Lw 值（90.0 dB）计算预测值（使用 apply_source_spectrum 和 G_energy，正确方式）
                sources_lw_90 = 90.0
                sources_q_90 = 10.0 ** (sources_lw_90 / 10.0)
                test_spectrum_90 = np.full(len(self.band_centers), sources_lw_90, dtype=float)
                p_90_pred_result = apply_source_spectrum(
                    G_energy,
                    [test_spectrum_90],
                    self.band_centers,
                )
                p_90_pred_db = p_90_pred_result.laeq
                
                self._debug(f"  步骤1：验证优化后的源强")
                self._debug(f"    优化后的 Lw: {q_opt_lw_db[0]:.2f} dB (q = {q_opt[0]:.2e})")
                self._debug(f"    使用优化后的源强预测值: {p_opt_pred_db.min():.2f} 到 {p_opt_pred_db.max():.2f} dB")
                self._debug(f"    实测值: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                self._debug(f"    预测误差: {np.mean(np.abs(p_opt_pred_db - p_meas_db)):.2f} dB")
                
                self._debug(f"\n  步骤2：验证 sources 中的 Lw 值（90.0 dB）")
                self._debug(f"    sources 中的 Lw: {sources_lw_90:.2f} dB (q = {sources_q_90:.2e})")
                self._debug(f"    使用 sources 中的 Lw 预测值: {p_90_pred_db.min():.2f} 到 {p_90_pred_db.max():.2f} dB")
                self._debug(f"    实测值: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                self._debug(f"    预测误差: {np.mean(np.abs(p_90_pred_db - p_meas_db)):.2f} dB")
                
                # 计算源强差异
                lw_diff = q_opt_lw_db[0] - sources_lw_90
                self._debug(f"\n  步骤3：分析源强差异")
                self._debug(f"    优化后的 Lw - sources 中的 Lw = {lw_diff:.2f} dB")
                self._debug(f"    如果测量数据来自使用 90.0 dB 源强的仿真，那么：")
                self._debug(f"      - 使用 90.0 dB 源强的预测值应该等于实测值")
                self._debug(f"      - 反推应该得到 90.0 dB")
                self._debug(f"      - 但实际反推得到 {q_opt_lw_db[0]:.2f} dB")
                self._debug(f"      - 差异 = {lw_diff:.2f} dB")
                
                # 验证：如果源强增加 lw_diff dB，预测值应该增加多少
                if abs(lw_diff) > 0.1:
                    p_diff_pred = p_90_pred_db + lw_diff
                    p_diff_error = np.mean(np.abs(p_diff_pred - p_meas_db))
                    self._debug(f"\n  步骤4：验证源强差异的传播")
                    self._debug(f"    如果源强从 90.0 dB 增加到 {q_opt_lw_db[0]:.2f} dB（增加 {lw_diff:.2f} dB）")
                    self._debug(f"    那么预测值应该增加 {lw_diff:.2f} dB")
                    self._debug(f"    调整后的预测值: {(p_90_pred_db + lw_diff).min():.2f} 到 {(p_90_pred_db + lw_diff).max():.2f} dB")
                    self._debug(f"    实测值: {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                    self._debug(f"    调整后的预测误差: {p_diff_error:.2f} dB")
                    if p_diff_error < 0.1:
                        self._debug(f"    ✓ 验证通过：源强差异 {lw_diff:.2f} dB 正好对应预测值差异")
                        self._debug(f"    → 这说明 G 矩阵计算是正确的")
                        self._debug(f"    → 问题在于：测量数据不是来自使用 90.0 dB 源强的仿真")
                    else:
                        self._debug(f"    ✗ 验证失败：源强差异 {lw_diff:.2f} dB 不能完全解释预测值差异")
                        self._debug(f"    → 可能原因：G 矩阵计算有问题，或者测量数据有噪声")
            elif result.q_optimized is not None and n_sources_for_G > 1:
                # 多声源场景：仅在综合图中展示结果，详细的“单源 Lw 验证”在多源下
                # 需要更复杂的分解，这里暂时跳过，避免形状不匹配。
                self._debug("多声源场景：跳过基于单源假设的优化结果数值验证，仅展示综合指标和图形。")
                
            # 计算源强变化（优化后的源强与优化算法实际使用的初始值的差异）
            # 注意：应该使用优化算法实际使用的初始值（Lw_min/Lw_max 的中点），而不是从测量数据反推的估计值
            source_changes = []
            for idx, src in enumerate(self.sources):
                if idx < len(result.q_optimized) if result.q_optimized is not None else 0:
                    new_q = result.q_optimized[idx]
                    new_lw = 10.0 * np.log10(max(new_q, 1e-12))
                    # 使用优化算法实际使用的初始值（Lw_min/Lw_max 的中点）
                    src_meta = src.get("meta", {})
                    lw_min = src_meta.get("Lw_min")
                    lw_max = src_meta.get("Lw_max")
                    if lw_min is not None and lw_max is not None:
                        initial_lw = (float(lw_min) + float(lw_max)) / 2.0  # 使用中点作为初始值
                    elif lw_min is not None:
                        initial_lw = float(lw_min) + 2.5
                    elif lw_max is not None:
                        initial_lw = float(lw_max) - 2.5
                    else:
                        # 如果没有范围，使用从测量数据反推的估计值作为降级方案
                        initial_lw = initial_lw_estimated_db[idx] if idx < len(initial_lw_estimated_db) else 90.0
                    source_changes.append(abs(new_lw - initial_lw))
            
            if source_changes:
                max_source_change = max(source_changes)
                mean_source_change = np.mean(source_changes)
                self._debug(f"\n【源强变化分析（优化结果 vs 初始估计值）】")
                self._debug(f"  平均源强变化: {mean_source_change:.2f} dB")
                self._debug(f"  最大源强变化: {max_source_change:.2f} dB")
                self._debug(f"  说明: 这是优化结果相对于初始估计值的变化，用于评估优化的稳定性")
                if max_source_change > 20.0:
                    self._debug(f"  警告：源强变化较大（>{max_source_change:.1f} dB），可能表示问题病态或测量数据噪声较大")
                    self._debug(f"  建议：检查测量数据质量，或调整权重方法（Huber/IRLS）参数以提高稳定性")
            
            # 计算优化后的预测值（使用 apply_source_spectrum 和 G_energy，正确方式）
            if result.q_optimized is not None:
                # 为了在多声源场景下避免维度不匹配，这里直接使用迭代算法返回的 p_pred_final
                # 它等价于 G_single @ q_optimized 的宽带线性能量预测结果。
                if result.p_pred_final is not None:
                    p_optimized_pred = np.asarray(result.p_pred_final, dtype=float).reshape(-1)
                else:
                    # 退化情况：如果未提供 p_pred_final，则使用 G_single @ q_optimized 近似
                    p_optimized_pred = G_single_for_inversion @ np.asarray(result.q_optimized, dtype=float).reshape(-1)
                p_optimized_pred_db = 10.0 * np.log10(np.maximum(p_optimized_pred, 1e-12))
                p_optimized_pred = 10.0 ** (p_optimized_pred_db / 10.0)  # 用于比例计算
                errors_after_db = p_optimized_pred_db - p_meas_db
                
                self._debug(f"\n【优化后预测值 vs 实测值】")
                self._debug(f"  优化后预测值范围: {p_optimized_pred_db.min():.2f} 到 {p_optimized_pred_db.max():.2f} dB")
                self._debug(f"  平均误差: {np.mean(errors_after_db):.2f} dB")
                self._debug(f"  误差标准差: {np.std(errors_after_db):.2f} dB")
                self._debug(f"  最大绝对误差: {np.max(np.abs(errors_after_db)):.2f} dB")
                
                # 详细诊断信息
                self._debug(f"\n【详细诊断】")
                q_opt_array = np.array(result.q_optimized).flatten()
                q_opt_lw_db = 10.0 * np.log10(np.maximum(q_opt_array, 1e-12))
                self._debug(f"  q_optimized 线性值: {q_opt_array.tolist()}")
                self._debug(f"  如果 q_optimized = 10^(Lw/10)，则 Lw = {q_opt_lw_db.tolist()} dB")
                
                # 计算期望的 q 值（从实测值反推）
                # 如果 p_meas = G @ q，那么 q ≈ (G^T @ p_meas) / (G^T @ G)（最小二乘解）
                # 或者更简单：如果 G 是标量，q = p_meas / G
                # 但 G 是矩阵，我们需要用伪逆
                # 使用未归一化的 A_lin 计算等效传递矩阵（与反推初始 Lw 时一致）
                try:
                    # 使用未归一化的 A_lin 计算 G_single_for_inversion（与反推初始 Lw 时一致）
                    A_weights = a_weighting(self.band_centers)
                    A_lin_for_inversion = 10.0 ** (A_weights / 10.0)  # 未归一化
                    G_single_for_inversion = np.sum(G_energy * A_lin_for_inversion[:, None, None], axis=0)
                    G_pinv = np.linalg.pinv(G_single_for_inversion)
                    q_expected = G_pinv @ p_meas
                    q_expected_lw_db = 10.0 * np.log10(np.maximum(q_expected, 1e-12))
                    self._debug(f"  从实测值反推的期望 q 值: {q_expected.tolist()}")
                    self._debug(f"  期望的 Lw 值: {q_expected_lw_db.tolist()} dB")
                    self._debug(f"  q_optimized / q_expected 比值: {(q_opt_array / np.maximum(q_expected, 1e-12)).tolist()}")
                    
                    # 检查反推值的合理性
                    invalid_sources = []
                    for idx, (q_exp, lw_exp) in enumerate(zip(q_expected, q_expected_lw_db)):
                        if q_exp < 0 or lw_exp < 40.0 or lw_exp > 150.0:
                            invalid_sources.append((idx + 1, q_exp, lw_exp))
                    
                    if invalid_sources:
                        self._debug(f"\n【严重警告：测量数据异常】")
                        for src_idx, q_exp, lw_exp in invalid_sources:
                            src_name = self.sources[src_idx - 1].get("name", f"声源{src_idx}") if src_idx <= len(self.sources) else f"声源{src_idx}"
                            self._debug(f"  声源 {src_idx} ({src_name}): 从实测值反推的期望值异常")
                            self._debug(f"    q_expected = {q_exp:.2e}（{'负数' if q_exp < 0 else '异常'}）")
                            self._debug(f"    Lw_expected = {lw_exp:.1f} dB（{'超出合理范围 [40, 150] dB' if lw_exp < 40.0 or lw_exp > 150.0 else '异常'}）")
                        self._debug(f"  可能原因：")
                        self._debug(f"    1. 测量数据与当前声源配置不匹配")
                        self._debug(f"    2. 测量数据存在系统误差或噪声")
                        self._debug(f"    3. 多声源反演病态性导致反推失败")
                        self._debug(f"    4. 声源位置过于接近，G矩阵列向量高度相关")
                except Exception as e:
                    self._debug(f"  无法计算期望 q 值: {e}")
                
                self._debug(f"  G @ q_optimized (线性): {p_optimized_pred.min():.2e} 到 {p_optimized_pred.max():.2e}")
                self._debug(f"  G @ q_optimized (dB): {p_optimized_pred_db.min():.2f} 到 {p_optimized_pred_db.max():.2f} dB")
                self._debug(f"  实测值 (线性): {p_meas.min():.2e} 到 {p_meas.max():.2e}")
                self._debug(f"  实测值 (dB): {p_meas_db.min():.2f} 到 {p_meas_db.max():.2f} dB")
                
                # 计算比例关系
                ratio_linear = p_optimized_pred / np.maximum(p_meas, 1e-12)
                ratio_db = p_optimized_pred_db - p_meas_db
                self._debug(f"  预测值/实测值 (线性比例): {ratio_linear.min():.2e} 到 {ratio_linear.max():.2e}")
                self._debug(f"  预测值/实测值 (dB 差值): {ratio_db.min():.2f} 到 {ratio_db.max():.2f} dB")
                
                # 计算改进程度
                mae_before = float(np.mean(np.abs(errors_db)))
                mae_after = float(np.mean(np.abs(errors_after_db)))
                improvement = mae_before - mae_after
                improvement_pct = (improvement / mae_before * 100) if mae_before > 0 else 0.0
                
                self._debug(f"\n【优化效果评估】")
                self._debug(f"  优化前 MAE: {mae_before:.2f} dB")
                self._debug(f"  优化后 MAE: {mae_after:.2f} dB")
                self._debug(f"  改进幅度: {improvement:.2f} dB ({improvement_pct:.1f}%)")
                
                # 检查病态性问题
                if cond_G is not None and len(self.sources) > 1:
                    if cond_G > 15.0:
                        self._debug(f"\n【病态性问题警告】")
                        self._debug(f"  G 矩阵条件数: {cond_G:.2f}（严重病态）")
                        self._debug(f"  声源数量: {len(self.sources)}，测量点数量: {len(meas_receivers)}")
                        self._debug(f"  问题：测量数据不足，导致反演问题严重病态")
                        self._debug(f"  影响：优化结果可能不稳定、误差较大")
                        self._debug(f"  建议：增加测量点数量，确保测量点分布均匀")
                
                # 只有当改进为负且误差明显增大时才显示警告（避免在完美匹配时误报）
                if improvement < -0.01 and mae_after > mae_before + 0.01:
                    self._debug(f"  严重警告：优化后误差反而增大了！")
                    self._debug(f"  可能原因：")
                    self._debug(f"    1. 硬约束过严，限制了优化空间（当前结果接近边界）")
                    self._debug(f"    2. 测量数据与声源配置不匹配（反推值异常）")
                    cond_str = f"{cond_G:.2f}" if cond_G is not None else "未知"
                    self._debug(f"    3. 多声源反演病态性（条件数 = {cond_str}）")
                    self._debug(f"    4. 优化算法收敛到约束边界解，而非全局最优解")
                    # 检查是否结果都在边界
                    boundary_sources = []
                    for idx, src in enumerate(self.sources):
                        if idx < len(q_opt_lw_db):
                            opt_lw = q_opt_lw_db[idx]
                            src_meta = src.get("meta", {})
                            lw_min = src_meta.get("Lw_min")
                            lw_max = src_meta.get("Lw_max")
                            if lw_min is not None and lw_max is not None:
                                lw_min = float(lw_min)
                                lw_max = float(lw_max)
                                if abs(opt_lw - lw_max) < 0.1:
                                    boundary_sources.append((idx + 1, src.get("name", f"声源{idx+1}"), "上限", lw_max))
                                elif abs(opt_lw - lw_min) < 0.1:
                                    boundary_sources.append((idx + 1, src.get("name", f"声源{idx+1}"), "下限", lw_min))
                    if boundary_sources:
                        self._debug(f"  边界约束影响：")
                        for src_idx, src_name, boundary_type, boundary_value in boundary_sources:
                            self._debug(f"    声源 {src_idx} ({src_name}) 达到{boundary_type} {boundary_value:.1f} dB，硬约束限制了进一步优化")
                        self._debug(f"  建议：考虑适当放宽允许范围，给优化算法更大的搜索空间")
                elif improvement < 1.0:
                    self._debug(f"  提示：优化效果不明显（改进 < 1 dB）")
                    # 检查是否结果都在边界（即使改进不明显，也可能是因为边界约束）
                    boundary_sources = []
                    for idx, src in enumerate(self.sources):
                        if idx < len(q_opt_lw_db):
                            opt_lw = q_opt_lw_db[idx]
                            src_meta = src.get("meta", {})
                            lw_min = src_meta.get("Lw_min")
                            lw_max = src_meta.get("Lw_max")
                            if lw_min is not None and lw_max is not None:
                                lw_min = float(lw_min)
                                lw_max = float(lw_max)
                                if abs(opt_lw - lw_max) < 0.1:
                                    boundary_sources.append((idx + 1, src.get("name", f"声源{idx+1}"), "上限", lw_max, opt_lw))
                                elif abs(opt_lw - lw_min) < 0.1:
                                    boundary_sources.append((idx + 1, src.get("name", f"声源{idx+1}"), "下限", lw_min, opt_lw))
                    if boundary_sources:
                        self._debug(f"  边界约束影响分析：")
                        for src_idx, src_name, boundary_type, boundary_value, opt_value in boundary_sources:
                            self._debug(f"    声源 {src_idx} ({src_name}) 达到{boundary_type} {boundary_value:.1f} dB（优化值 = {opt_value:.1f} dB）")
                        self._debug(f"  可能原因：硬约束限制了优化算法的搜索空间")
                        self._debug(f"  建议：")
                        self._debug(f"    1. 考虑适当放宽允许范围（当前范围可能过窄）")
                        self._debug(f"    2. 检查测量数据是否与声源配置匹配")
                        self._debug(f"    3. 如果声源位置接近，考虑调整位置或合并声源")
                else:
                    self._debug(f"  优化效果良好")
            
            self._debug("=" * 60 + "\n")

            # 显示结果
            msg_parts = [
                "优化完成！",
                "",
                f"迭代次数：{result.iterations}",
                f"是否收敛：{'是' if result.converged else '否'}",
                f"最终残差：{result.final_residual:.4f}",
            ]
            
            # 如果存在病态性问题，添加警告信息
            if cond_G is not None and len(self.sources) > 1:
                if cond_G > 15.0:
                    msg_parts.extend([
                        "",
                        f"声源数量：{len(self.sources)}，测量点数量：{len(meas_receivers)}"
                        f"G 矩阵条件数：{cond_G:.2f}（> 15，严重病态）",
                        "⚠️ 警告：测量数据不足，导致反演问题严重病态",
                    ])
                elif cond_G > 10.0:
                    msg_parts.extend([
                        "",
                        "提示：G 矩阵条件数 = {:.2f}，问题存在一定病态性".format(cond_G),
                        "建议增加测量点数量以提高反演精度",
                    ])
            
            msg_parts.append("")
            msg_parts.append("优化误差较大，是否更新声源配置？")
            msg = "\n".join(msg_parts)
            
            # 根据病态性程度选择不同的消息框类型
            if cond_G is not None and len(self.sources) > 1 and cond_G > 15.0:
                reply = QMessageBox.warning(
                    self, 
                    "优化结果（病态性警告）", 
                    msg, 
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
            else:
                reply = QMessageBox.question(
                    self, 
                    "优化结果", 
                    msg, 
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
            if reply == QMessageBox.StandardButton.Yes:
                # 将优化后的源强更新到声源配置
                # 关键理解：q_optimized 满足 p_meas = G @ q_optimized（其中 G 是等效传递矩阵）
                # q_optimized[i] 的单位是 10^(Lw_i/10) 的绝对值
                # 但是，由于 G 矩阵计算时使用了初始 Lw，q_optimized 实际上是相对于初始值的倍数
                
                # 计算 sources 中的 Lw 预测值用于对比（仅用于显示，不参与算法）
                # 使用 apply_source_spectrum 和 G_energy 计算（正确方式）
                from esm_iso_core import apply_source_spectrum
                sources_spectra_for_analysis = [np.full(len(self.band_centers), 10.0 * np.log10(max(10.0 ** (src.get("meta", {}).get("Lw", 90.0) / 10.0), 1e-12)), dtype=float) for src in self.sources]
                p_sources_pred_result_for_analysis = apply_source_spectrum(
                    G_energy,
                    sources_spectra_for_analysis,
                    self.band_centers,
                )
                p_sources_pred_for_analysis = 10.0 ** (p_sources_pred_result_for_analysis.laeq / 10.0)
                
                self._debug(f"\n【反演结果详情】")
                self._debug(f"  p_meas 范围: {p_meas.min():.2e} 到 {p_meas.max():.2e}")
                self._debug(f"  p_sources_pred 范围（使用 sources 中的 Lw，仅用于对比）: {p_sources_pred_for_analysis.min():.2e} 到 {p_sources_pred_for_analysis.max():.2e}")
                self._debug(f"  q_optimized 范围: {result.q_optimized.min():.2e} 到 {result.q_optimized.max():.2e}")
                self._debug(f"  G_energy 范围: {G_energy.min():.2e} 到 {G_energy.max():.2e}")
                
                # 确保 result.q_optimized 的长度与声源数量一致
                if len(result.q_optimized) != len(self.sources):
                    QMessageBox.warning(
                        self,
                        "优化结果警告",
                        f"优化结果数量 ({len(result.q_optimized)}) 与声源数量 ({len(self.sources)}) 不一致。\n"
                        f"可能某些声源未被优化。"
                    )
                
                for idx, src in enumerate(self.sources):
                    if idx < len(result.q_optimized):
                        try:
                            q_opt = float(result.q_optimized[idx])
                            # 确保 meta 已初始化，并创建独立的副本以避免引用共享
                            if "meta" not in src:
                                src["meta"] = {}
                            # 创建 meta 的深拷贝，确保每个声源有独立的 meta 字典
                            # 这样可以避免在保存优化结果时，meta 被错误地共享
                            meta = dict(src["meta"])  # 浅拷贝应该足够，因为 meta 中的值都是基本类型
                            src_name = src.get("name", f"声源{idx+1}")
                            # 调试：检查 meta 中的 original_Lw 和 Lw 值，以及声源名称
                            meta_original_lw = meta.get("original_Lw")
                            meta_lw = meta.get("Lw")
                            self._debug(f"[优化结果保存] 声源 {idx+1} (名称='{src_name}'): meta['original_Lw'] = {meta_original_lw}, meta['Lw'] = {meta_lw}, meta keys = {list(meta.keys())}")
                            # 使用 original_Lw（在优化前已保存）作为 old_lw，避免读取被修改的 meta["Lw"]
                            # 如果 original_Lw 不存在，回退到 meta["Lw"]（向后兼容）
                            if meta_original_lw is not None:
                                old_lw = float(meta_original_lw)
                                self._debug(f"[优化结果保存] 声源 {idx+1}: 使用 meta['original_Lw'] = {old_lw:.2f} dB")
                            else:
                                old_lw = float(meta_lw if meta_lw is not None else 90.0)
                                self._debug(f"[优化结果保存] 声源 {idx+1}: original_Lw 不存在，使用 meta['Lw'] = {old_lw:.2f} dB")
                                # 保存 original_Lw 以便后续使用
                                meta["original_Lw"] = old_lw
                            sources_lw_lin = 10.0 ** (old_lw / 10.0)
                            old_lw_lin = sources_lw_lin
                            
                            # 方法1：如果 q_optimized 是绝对值，直接转换
                            # 但这样会导致负值，因为 q_opt 可能很小
                            lw_abs = 10.0 * np.log10(max(q_opt, 1e-12))
                            
                            # 方法2：计算相对变化（推荐）
                            # q_optimized 相对于初始值的倍数
                            if old_lw_lin > 1e-12:
                                q_relative = q_opt / old_lw_lin
                            else:
                                # 如果初始值太小，直接使用绝对值
                                q_relative = q_opt / 1e-12
                            
                            # 限制相对变化在合理范围内
                            q_relative = np.clip(q_relative, 1e-6, 1e6)
                            lw_change_db = 10.0 * np.log10(max(q_relative, 1e-12))
                            new_lw_method2 = old_lw + lw_change_db
                            
                            # 验证两种方法：计算用新 Lw 值预测的结果，选择误差更小的方法
                            # 注意：这里需要计算所有源的组合贡献，而不是单个源的贡献
                            # 使用 apply_source_spectrum 和 G_energy 计算（正确方式）
                            from esm_iso_core import apply_source_spectrum
                            
                            # 方法1：直接转换
                            # 构建所有源的频谱（使用优化后的值）
                            test_spectra_abs = []
                            for i, src_i in enumerate(self.sources):
                                if i == idx:
                                    test_spectra_abs.append(np.full(len(self.band_centers), lw_abs, dtype=float))
                                elif i < len(result.q_optimized):
                                    q_opt_i = float(result.q_optimized[i])
                                    lw_opt_i = 10.0 * np.log10(max(q_opt_i, 1e-12))
                                    test_spectra_abs.append(np.full(len(self.band_centers), lw_opt_i, dtype=float))
                                else:
                                    # 如果该声源没有优化结果，使用原始 Lw
                                    src_i_meta = src_i.get("meta", {})
                                    src_i_lw = float(src_i_meta.get("Lw", src_i_meta.get("original_Lw", 90.0)))
                                    test_spectra_abs.append(np.full(len(self.band_centers), src_i_lw, dtype=float))
                            p_test_abs_result = apply_source_spectrum(
                                G_energy,
                                test_spectra_abs,
                                self.band_centers,
                            )
                            p_test_abs_db = p_test_abs_result.laeq
                            test_error_abs = float(np.mean(np.abs(p_test_abs_db - p_meas_db)))
                            
                            # 方法2：相对变化
                            # 构建所有源的频谱（使用优化后的值）
                            test_spectra_method2 = []
                            for i, src_i in enumerate(self.sources):
                                if i == idx:
                                    test_spectra_method2.append(np.full(len(self.band_centers), new_lw_method2, dtype=float))
                                elif i < len(result.q_optimized):
                                    q_opt_i = float(result.q_optimized[i])
                                    lw_opt_i = 10.0 * np.log10(max(q_opt_i, 1e-12))
                                    test_spectra_method2.append(np.full(len(self.band_centers), lw_opt_i, dtype=float))
                                else:
                                    # 如果该声源没有优化结果，使用原始 Lw
                                    src_i_meta = src_i.get("meta", {})
                                    src_i_lw = float(src_i_meta.get("Lw", src_i_meta.get("original_Lw", 90.0)))
                                    test_spectra_method2.append(np.full(len(self.band_centers), src_i_lw, dtype=float))
                            p_test_method2_result = apply_source_spectrum(
                                G_energy,
                                test_spectra_method2,
                                self.band_centers,
                            )
                            p_test_method2_db = p_test_method2_result.laeq
                            test_error_method2 = float(np.mean(np.abs(p_test_method2_db - p_meas_db)))
                            
                            self._debug(f"\n【源 {idx+1} 转换方法验证】")
                            self._debug(f"  方法1 (直接转换): Lw = {lw_abs:.2f} dB, 预测误差 = {test_error_abs:.2f} dB")
                            self._debug(f"  方法2 (相对变化): Lw = {new_lw_method2:.2f} dB, 预测误差 = {test_error_method2:.2f} dB")
                            
                            # 选择误差更小的方法
                            if test_error_abs < test_error_method2 and 0.0 <= lw_abs <= 120.0:
                                new_lw = lw_abs
                                lw_change_db = new_lw - old_lw
                                self._debug(f"  选择方法1，Lw = {new_lw:.1f} dB (从 {old_lw:.1f} dB)")
                            else:
                                # 使用方法2（相对变化）
                                new_lw = new_lw_method2
                                self._debug(f"  选择方法2，Lw 从 {old_lw:.1f} dB 变为 {new_lw:.1f} dB (变化 {lw_change_db:+.1f} dB)")
                            
                            # 更新整体 Lw（保持频谱形状，整体缩放）
                            scale_factor = 10.0 ** (lw_change_db / 10.0)
                            new_spectrum = src["spectrum"] + 10.0 * np.log10(max(scale_factor, 1e-12))
                            src["spectrum"] = new_spectrum
                            # 保存优化后的数据到 meta
                            meta["Lw"] = new_lw
                            meta["optimized"] = True
                            meta["optimization_residual"] = result.final_residual
                            meta["lw_change_db"] = lw_change_db
                            # 确保 meta 被保存回 src（虽然字典引用应该已经生效，但显式保存更安全）
                            src["meta"] = meta
                            self._debug(f"源 {idx+1} 优化数据已保存: optimized={meta.get('optimized')}, Lw={meta.get('Lw')}, old_Lw={meta.get('original_Lw')}, change={meta.get('lw_change_db')}")
                            # 验证保存是否成功
                            self._debug(f"源 {idx+1} 保存后验证: src['meta']['optimized']={src['meta'].get('optimized')}, src['meta'] keys={list(src['meta'].keys())}")
                        except Exception as e:
                            # 如果处理某个声源时出错，记录错误但继续处理其他声源
                            self._debug(f"警告：处理声源 {idx+1} 时出错: {e}")
                            import traceback
                            self._debug(traceback.format_exc())
                    else:
                        # 如果该声源没有优化结果，给出警告
                        self._debug(f"警告：声源 {idx+1} ({src.get('name', '未知')}) 没有优化结果（idx={idx} >= len(result.q_optimized)={len(result.q_optimized)}）")
                
                # 在刷新前，验证所有声源的optimized标记
                self._debug("\n" + "=" * 60)
                self._debug("刷新前验证所有声源的optimized标记:")
                optimized_count = 0
                for i, s in enumerate(self.sources, start=1):
                    # 确保获取正确的 meta 字典
                    if "meta" not in s:
                        s["meta"] = {}
                    m = s.get("meta", {})
                    is_opt = m.get("optimized", False)
                    if is_opt:
                        optimized_count += 1
                    self._debug(f"  声源 {i} ({s.get('name', '未知')}): optimized={is_opt}, meta keys={list(m.keys())}, Lw={m.get('Lw', 'N/A')}")
                self._debug(f"总共 {optimized_count} 个声源被标记为已优化")
                self._debug("=" * 60 + "\n")
                
                self._refresh_source_list()
                self._refresh_optimization_results()  # 刷新优化结果显示
                self._simulation_cache.clear()  # 清空缓存
                self.lbl_info.setText(f"已更新 {len(self.sources)} 个声源的优化后源强")
                QMessageBox.information(
                    self,
                    "更新完成",
                    f"已更新 {len(self.sources)} 个声源的声功率级。\n"
                    f"建议重新运行仿真以查看优化后的结果。",
                )

            # 显示综合分析窗口
            self._show_optimization_analysis(result, ref_xy, ref_laeq, meas_receivers, prepared_sources)

        except RuntimeError:
            progress.close()
            self.lbl_info.setText("优化已取消")
        except Exception as exc:  # pragma: no cover
            progress.close()
            QMessageBox.critical(self, "优化失败", f"迭代优化过程中出错：\n{exc}")
            self._debug("迭代优化失败：", exc)

    def _show_optimization_analysis(
        self,
        result: IterativeOptimizationResult,
        ref_xy: np.ndarray,
        ref_laeq: np.ndarray,
        meas_receivers: List[np.ndarray],
        prepared_sources: List[Dict[str, object]],
    ) -> None:
        """显示 IWES 优化结果的综合分析窗口"""
        try:
            from matplotlib.gridspec import GridSpec
            n_sources_for_G = len(prepared_sources)

            # 创建新窗口
            analysis_window = QtWidgets.QDialog(self)
            analysis_window.setWindowTitle("IWES 优化结果综合分析")
            analysis_window.setMinimumSize(1400, 1000)
            analysis_window.resize(1400, 1000)

            layout = QVBoxLayout()
            analysis_window.setLayout(layout)

            # 创建 matplotlib 画布（多子图）- 2行3列布局
            # 调整尺寸以保持每个图表的宽高比
            # 原来3行2列是(20, 16)，每个子图约10×5.3，宽高比约1.89
            # 现在2行3列，调整为(24, 12)，每个子图约8×6，宽高比约1.33（更接近正方形，适合大多数图表）
            fig = Figure(figsize=(20, 10))
            fig.set_constrained_layout(True)  # 启用自动布局调整
            canvas = FigureCanvas(fig)
            layout.addWidget(canvas)

            # 使用 GridSpec，重新排版为2行3列布局
            # 第一行：各声源强度变化历史、预测 vs 实测、残差收敛历史
            # 第二行：最终权重分布、测点误差空间分布、残差分布
            gs = GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

            # 1. 各声源强度变化历史（第一行左）
            ax4 = fig.add_subplot(gs[0, 0])
            if result.q_history and len(result.q_history) > 0:
                q_array = np.array(result.q_history)  # (iterations, nsources)
                colors = plt.cm.tab10(np.linspace(0, 1, min(q_array.shape[1], 10)))
                for i in range(min(q_array.shape[1], 10)):  # 最多显示10个源
                    q_db = 10.0 * np.log10(np.maximum(q_array[:, i], 1e-12))
                    label = self.sources[i].get("name", f"源{i+1}") if i < len(self.sources) else f"源{i+1}"
                    ax4.plot(q_db, "o-", label=label, linewidth=2, markersize=5, alpha=0.8, color=colors[i])
                ax4.set_xlabel("迭代次数", labelpad=10, fontsize=10)
                ax4.set_ylabel("源强 (dB)", labelpad=10, fontsize=10)
                ax4.set_title("各声源强度变化历史", pad=15, fontsize=11, fontweight="bold")
                ax4.grid(True, alpha=0.3, linestyle="--")
                # 自动调整 Y 轴范围，避免过大范围
                y_min, y_max = ax4.get_ylim()
                y_range = y_max - y_min
                if y_range > 100:  # 如果范围太大，使用更合理的范围
                    q_all_db = 10.0 * np.log10(np.maximum(q_array, 1e-12))
                    y_min = float(np.percentile(q_all_db, 5))
                    y_max = float(np.percentile(q_all_db, 95))
                    margin = (y_max - y_min) * 0.1
                    ax4.set_ylim(y_min - margin, y_max + margin)
                if q_array.shape[1] <= 10:
                    ax4.legend(loc="best", fontsize=9, ncol=min(3, q_array.shape[1]), framealpha=0.9)

            # 3. 残差收敛历史（第一行右）
            ax1 = fig.add_subplot(gs[0, 1])
            if result.residuals:
                ax1.plot(result.residuals, "o-", linewidth=2, markersize=4)
                ax1.set_xlabel("迭代次数", labelpad=8, fontsize=10)
                ax1.set_ylabel("残差范数", labelpad=8, fontsize=10)
                ax1.set_title("残差收敛历史", pad=12, fontsize=11, fontweight="bold")
                ax1.grid(True, alpha=0.3)
                # 格式化 Y 轴，避免科学计数法
                ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.2e}' if abs(x) >= 1e6 or (abs(x) < 1e-3 and x != 0) else f'{x:.2f}'))
                if result.converged:
                    ax1.axvline(x=result.iterations - 1, color="green", linestyle="--", alpha=0.5, label="收敛点")
                    ax1.legend(loc="best", fontsize=9)

            # 2. 预测 vs 实测散点图（第一行中）
            ax2 = fig.add_subplot(gs[0, 2])
            if result.p_pred_final is not None and result.p_meas is not None:
                p_pred_db = 10.0 * np.log10(np.maximum(result.p_pred_final, 1e-12))
                p_meas_db = 10.0 * np.log10(np.maximum(result.p_meas, 1e-12))
                ax2.scatter(p_meas_db, p_pred_db, alpha=0.7, s=50, edgecolors="black", linewidths=0.5)
                # 1:1 线 - 统一坐标轴范围
                min_val = min(p_meas_db.min(), p_pred_db.min())
                max_val = max(p_meas_db.max(), p_pred_db.max())
                # 添加 5% 边距
                margin = (max_val - min_val) * 0.05 if max_val > min_val else 5.0
                ax2.plot([min_val - margin, max_val + margin], [min_val - margin, max_val + margin], 
                        "r--", linewidth=2, label="1:1 线", alpha=0.8)
                ax2.set_xlabel("实测 LAeq (dB)", labelpad=10, fontsize=10)
                ax2.set_ylabel("预测 LAeq (dB)", labelpad=10, fontsize=10)
                ax2.set_title("预测 vs 实测", pad=15, fontsize=11, fontweight="bold")
                # 统一坐标轴范围
                ax2.set_xlim(min_val - margin, max_val + margin)
                ax2.set_ylim(min_val - margin, max_val + margin)
                ax2.set_aspect("equal", adjustable="box")
                ax2.grid(True, alpha=0.3, linestyle="--")
                ax2.legend(loc="best", fontsize=9)
                # 计算 R²
                if linregress is not None:
                    try:
                        slope, intercept, r_value, p_value, std_err = linregress(p_meas_db, p_pred_db)
                        ax2.text(0.05, 0.95, f"R² = {r_value**2:.3f}", transform=ax2.transAxes,
                                verticalalignment="top", fontsize=10,
                                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))
                    except Exception:
                        pass

            # 4. 最终权重分布（第二行左）
            ax5 = fig.add_subplot(gs[1, 0])
            if result.weights and len(result.weights) > 0:
                final_weights = result.weights[-1]
                # 如果大部分权重接近 0，使用对数刻度或调整 bins
                if np.percentile(final_weights, 50) < 0.1:
                    # 使用对数刻度显示
                    non_zero_weights = final_weights[final_weights > 1e-6]
                    if len(non_zero_weights) > 0:
                        ax5.hist(non_zero_weights, bins=max(10, len(non_zero_weights)//2), edgecolor="black", alpha=0.7, color="orange")
                        ax5.set_yscale("log")
                        ax5.set_ylabel("测点数量（对数）", fontsize=10)
                    else:
                        ax5.hist(final_weights, bins=max(10, len(final_weights)//2), edgecolor="black", alpha=0.7, color="orange")
                        ax5.set_ylabel("测点数量", fontsize=10)
                else:
                    ax5.hist(final_weights, bins=max(10, len(final_weights)//2), edgecolor="black", alpha=0.7, color="orange")
                    ax5.set_ylabel("测点数量", fontsize=10)
                ax5.set_xlabel("权重值", labelpad=10, fontsize=10)
                ax5.set_title("最终权重分布", pad=15, fontsize=11, fontweight="bold")
                ax5.grid(True, alpha=0.3, axis="y", linestyle="--")
                # 标记低权重点（异常点）
                low_weight_threshold = np.percentile(final_weights, 10)
                n_low = np.sum(final_weights < low_weight_threshold)
                if low_weight_threshold > 0:
                    ax5.axvline(x=low_weight_threshold, color="red", linestyle="--", linewidth=2,
                               label=f"低权重阈值 ({n_low} 点)", alpha=0.8)
                    ax5.legend(loc="best", fontsize=9)
                # 显示统计信息
                mean_weight = float(np.mean(final_weights))
                n_very_low = np.sum(final_weights < 0.1)
                if n_very_low > len(final_weights) * 0.5:
                    warning = f"\n[警告] {n_very_low} 个测点权重<0.1"
                else:
                    warning = ""
                ax5.text(0.05, 0.95, f"平均权重: {mean_weight:.3f}{warning}",
                        transform=ax5.transAxes, verticalalignment="top", fontsize=9,
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

            # 6. 残差分布直方图（第二行右）
            ax3 = fig.add_subplot(gs[1, 1])
            if result.p_pred_final is not None and result.p_meas is not None:
                errors_db = 10.0 * np.log10(np.maximum(result.p_pred_final, 1e-12)) - \
                           10.0 * np.log10(np.maximum(result.p_meas, 1e-12))
                n, bins, patches = ax3.hist(errors_db, bins=max(10, len(errors_db)//2), edgecolor="black", alpha=0.7, color="steelblue")
                mean_err = float(np.mean(errors_db))
                std_err = float(np.std(errors_db))
                # 零误差线
                ax3.axvline(x=0, color="red", linestyle="--", linewidth=2, label="零误差", alpha=0.8)
                # 均值线（如果偏离零误差，用不同颜色标注）
                if abs(mean_err) > 1.0:
                    ax3.axvline(x=mean_err, color="orange", linestyle=":", linewidth=2, 
                               label=f"均值 ({mean_err:.2f} dB)", alpha=0.8)
                ax3.set_xlabel("误差 (dB)", labelpad=10, fontsize=10)
                ax3.set_ylabel("频数", labelpad=10, fontsize=10)
                ax3.set_title("残差分布", pad=15, fontsize=11, fontweight="bold")
                ax3.grid(True, alpha=0.3, axis="y", linestyle="--")
                ax3.legend(loc="best", fontsize=9)
                # 显示统计，如果存在系统性偏差则警告
                bias_warning = "\n[警告] 存在系统性偏差" if abs(mean_err) > 3.0 else ""
                ax3.text(0.05, 0.95, f"均值: {mean_err:.2f} dB\n标准差: {std_err:.2f} dB{bias_warning}",
                        transform=ax3.transAxes, verticalalignment="top", fontsize=9,
                        bbox=dict(boxstyle="round", facecolor="wheat" if abs(mean_err) <= 3.0 else "#ffcccc", alpha=0.7))


            # 5. 测点误差空间分布（第二行中）
            ax7 = fig.add_subplot(gs[1, 2])
            if result.p_pred_final is not None and result.p_meas is not None and ref_xy.shape[0] > 0:
                errors_db = 10.0 * np.log10(np.maximum(result.p_pred_final, 1e-12)) - \
                           10.0 * np.log10(np.maximum(result.p_meas, 1e-12))
                scatter = ax7.scatter(ref_xy[:, 0], ref_xy[:, 1], c=errors_db, cmap="RdBu_r", s=80, alpha=0.8, edgecolors="black", linewidths=0.5)
                ax7.set_xlabel("X (m)", labelpad=10, fontsize=10)
                ax7.set_ylabel("Y (m)", labelpad=10, fontsize=10)
                ax7.set_title("测点误差空间分布", pad=15, fontsize=11, fontweight="bold")
                ax7.set_aspect("equal", adjustable="box")
                ax7.grid(True, alpha=0.3, linestyle="--")
                cbar = fig.colorbar(scatter, ax=ax7, label="误差 (dB)", pad=0.02)
                cbar.ax.tick_params(labelsize=9)
                # 叠加声源位置（只标记一次）
                if len(prepared_sources) > 0:
                    for i, src in enumerate(prepared_sources):
                        pos = src["pos"]
                        label = "声源" if i == 0 else None
                        ax7.scatter(pos[0], pos[1], marker="*", s=300, color="red", 
                                   edgecolors="black", linewidths=1, zorder=10, label=label)
                    ax7.legend(loc="best", fontsize=9, framealpha=0.9)


            # 添加统计信息文本框
            stats_text = (
                f"优化统计：\n"
                f"迭代次数：{result.iterations}\n"
                f"是否收敛：{'是' if result.converged else '否'}\n"
                f"最终残差：{result.final_residual:.4f}\n"
            )
            if result.p_pred_final is not None and result.p_meas is not None:
                errors_db = 10.0 * np.log10(np.maximum(result.p_pred_final, 1e-12)) - \
                           10.0 * np.log10(np.maximum(result.p_meas, 1e-12))
                mae = float(np.mean(np.abs(errors_db)))
                rmse = float(np.sqrt(np.mean(errors_db**2)))
                stats_text += f"\n拟合质量：\n"
                stats_text += f"MAE：{mae:.2f} dB\n"
                stats_text += f"RMSE：{rmse:.2f} dB\n"
                stats_text += f"最大误差：{float(np.max(np.abs(errors_db))):.2f} dB"

            stats_label = QLabel(stats_text)
            stats_label.setWordWrap(True)
            stats_label.setStyleSheet("background-color: #f0f0f0; padding: 10px; border: 1px solid #ccc;")
            layout.addWidget(stats_label)

            # 按钮行
            button_layout = QHBoxLayout()
            btn_export = QPushButton("导出分析图表")
            btn_export.clicked.connect(lambda: self._export_optimization_figures(fig, result))
            button_layout.addWidget(btn_export)
            btn_close = QPushButton("关闭")
            btn_close.clicked.connect(analysis_window.accept)
            button_layout.addWidget(btn_close)
            layout.addLayout(button_layout)

            # 在绘制完成后，使用 tight_layout 进一步优化布局
            # 这会根据实际内容自动调整子图位置和大小
            try:
                fig.tight_layout(pad=2.0, h_pad=1.5, w_pad=1.5)
            except Exception:
                # 如果 tight_layout 失败，使用 constrained_layout 的默认设置
                pass

            canvas.draw()
            analysis_window.exec()

        except Exception as exc:  # pragma: no cover
            self._debug("显示综合分析窗口失败：", exc)
            # 回退到简单的残差历史图
            try:
                plt.figure(figsize=(6, 4))
                plt.plot(result.residuals, "o-")
                plt.xlabel("迭代次数")
                plt.ylabel("残差范数")
                plt.title("迭代优化残差历史")
                plt.grid(True)
                plt.tight_layout()
                plt.show()
            except Exception:
                pass

    def _export_optimization_figures(self, fig: Figure, result: IterativeOptimizationResult) -> None:
        """导出优化分析图表"""
        path, _ = QFileDialog.getSaveFileName(
            self, "保存分析图表", "iwes_analysis.png", "PNG 文件 (*.png);;PDF 文件 (*.pdf)"
        )
        if path:
            try:
                # 保存前再次应用 tight_layout，确保保存的图片布局与显示一致
                try:
                    fig.tight_layout(pad=2.0, h_pad=1.5, w_pad=1.5)
                except Exception:
                    pass
                # 使用 bbox_inches="tight" 自动裁剪空白边距，根据内容自适应图片大小
                fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.2, facecolor="white")
                self.lbl_info.setText(f"分析图表已保存：{path}")
            except Exception as exc:  # pragma: no cover
                QMessageBox.warning(self, "保存失败", f"无法保存图表：\n{exc}")

    def _run_dependency_check(self) -> None:
        report = self._collect_dependency_report()
        text = "\n".join(f"{name}：{'已安装' if ok else '缺失'}" + (f"（{info}）" if info else "") for name, ok, info in report)
        QMessageBox.information(self, "依赖检查结果", text or "无可检查项")

    def _collect_dependency_report(self) -> List[Tuple[str, bool, str]]:
        items: List[Tuple[str, bool, str]] = []
        # PyQt6 presence
        try:
            import PyQt6  # noqa: F401

            items.append(("PyQt6", True, ""))
        except Exception as exc:  # pragma: no cover
            items.append(("PyQt6", False, str(exc)))
        for name, status in core_dependency_report().items():
            items.append((f"esm_iso_core::{name}", bool(status), "" if status else "模块未安装"))
        fp_report = footprint_dependency_report()
        for lib in ("trimesh", "shapely"):
            items.append(
                (
                    f"building_footprint::{lib}",
                    bool(fp_report.get(lib)),
                    fp_report.get(f"{lib}_error", ""),
                )
            )
        try:
            import pandas  # noqa: F401

            items.append(("pandas", True, ""))
        except Exception as exc:  # pragma: no cover
            items.append(("pandas", False, str(exc)))
        return items

    def _show_deploy_tips(self) -> None:
        tips = (
            "PyInstaller 打包：\n"
            "  python -m PyInstaller --noconfirm --noconsole gui_esm.py\n"
            "Conda 环境：\n"
            "  conda env create -f deploy/environment.yml && conda activate esm-noise\n"
            "依赖自检：\n"
            "  python deploy/check_dependencies.py\n"
            "报告导出建议：\n"
            "  1) 使用 Excel 报表中的各 Sheet（Environment/Sources/AutoGrid/SensitivePoints/SourceContrib）\n"
            "  2) 在 Word 中引用等值线图片与图表，形成正式 PDF 报告\n"
        )
        QMessageBox.information(self, "部署说明", tips)

    def _undo_last_action(self) -> None:
        if not self.undo_stack:
            self.lbl_info.setText("没有可撤销的操作")
            self.btn_undo.setEnabled(False)
            return
        action, payload = self.undo_stack.pop()
        if not self.undo_stack:
            self.btn_undo.setEnabled(False)
        if action == "add_source":
            src = payload
            if src in self.sources:
                self.sources.remove(src)
                self._refresh_source_list()
                self.template_sensitive_points = self._get_sensitive_points()
                self.redraw()
                self.lbl_info.setText("已撤销：添加声源")
            else:
                self.lbl_info.setText("无法撤销：声源已不存在")
        elif action == "add_building":
            removed = False
            objs = payload if isinstance(payload, list) else [payload]
            for obj in objs:
                if obj in self.building_objects:
                    self.building_objects.remove(obj)
                    removed = True
            if removed:
                self._sync_building_geometry()
                self._refresh_building_list()
                self.template_sensitive_points = self._get_sensitive_points()
                self.redraw()
                self.lbl_info.setText("已撤销：添加建筑")
            else:
                self.lbl_info.setText("无法撤销：建筑已不存在")
        elif action == "clone_source":
            src = payload
            if src in self.sources:
                self.sources.remove(src)
                self._refresh_source_list()
                self.template_sensitive_points = self._get_sensitive_points()
                self.redraw()
                self.lbl_info.setText("已撤销：复制声源")
            else:
                self.lbl_info.setText("无法撤销：声源已不存在")
        elif action == "clone_building":
            removed = False
            objs = payload if isinstance(payload, list) else [payload]
            for obj in objs:
                if obj in self.building_objects:
                    self.building_objects.remove(obj)
                    removed = True
            if removed:
                self._sync_building_geometry()
                self._refresh_building_list()
                self.template_sensitive_points = self._get_sensitive_points()
                self.redraw()
                self.lbl_info.setText("已撤销：复制建筑")
            else:
                self.lbl_info.setText("无法撤销：建筑已不存在")
        else:
            self.lbl_info.setText("无法识别的撤销操作")

    def _get_sensitive_points(self) -> List[Tuple[float, float]]:
        """根据当前模式返回敏感点坐标列表。"""

        # 未启用敏感点：不返回任何点
        if not getattr(self, "sensitive_enabled", False):
            return []

        mode = getattr(self, "sensitive_mode", "auto")

        # 从 CSV 加载模式
        if mode == "csv" and self.csv_sensitive_points:
            return list(self.csv_sensitive_points)

        # 手动选择模式
        if mode == "manual" and self.manual_sensitive_points:
            return list(self.manual_sensitive_points)

        # 自动模式：根据当前评估区域模板生成一圈边界敏感点
        template = self.area_templates.get(self.current_area_template, {})
        points: List[Tuple[float, float]] = []
        t_mode = template.get("mode", "auto")
        if t_mode == "rect" and template.get("include_boundary_points"):
            x_min, x_max, y_min, y_max = self._content_bounds()
            cx = 0.5 * (x_min + x_max)
            cy = 0.5 * (y_min + y_max)
            points.extend(
                [
                    (x_min, y_min),
                    (x_min, y_max),
                    (x_max, y_min),
                    (x_max, y_max),
                    (cx, y_min),
                    (cx, y_max),
                    (x_min, cy),
                    (x_max, cy),
                ]
            )
        return points

    def _collect_scene_data(self) -> Dict[str, object]:
        """
        收集所有仿真参数到统一的 JSON 数据结构中。
        包含：环境参数、频带设置、声源参数、建筑参数、屏障参数、敏感点设置等。
        """
        data: Dict[str, object] = {
            "version": 2,  # 版本号，用于兼容性检查
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "description": "ESM 工厂界面噪声仿真场景配置",
            },
            # 环境参数
            "environment": {
                "ground_type": self.ground,
                "ground_type_iso": self.environment.ground_type,  # ISO 9613-2 标准地面类型
                "ground_G": float(self.environment.ground_G) if self.environment.ground_G is not None else None,
                "temperature_C": float(self.environment.temperature_K - 273.15),
                "temperature_K": float(self.environment.temperature_K),
                "relative_humidity": float(self.environment.relative_humidity),
                "pressure_Pa": float(self.environment.pressure_Pa),
                "c_met_dB": float(self.environment.c_met),
                "env_template": self.env_template_name,
            },
            # 频带设置
            "frequency_bands": {
                "type": self.band_type,  # "third" 或 "octave"
                "fmin_Hz": float(self.band_fmin),
                "fmax_Hz": float(self.band_fmax),
                "band_centers_Hz": self.band_centers.tolist(),
            },
            # 评估区域设置
            "area": {
                "template": self.current_area_template,
            "auto_grid": {
                    "enabled": self.auto_grid_enabled,
                "point_count": self.auto_grid_point_count,
                    "height_m": float(self.auto_grid_height),
                    "margin_ratio": float(self.auto_grid_margin_ratio),
                },
            },
            # 屏障参数
            "barrier": {
                "model": self.barrier_model,  # 仅支持"iso"模式
                "height_m": float(self.barrier_height_m),
                "polygon_loss_dB": float(self.building_polygon_loss_dB),
            },
            # 声源列表
            "sources": [],
            # 建筑列表
            "buildings": [],
            # 敏感点设置
            "sensitive_points": {
                "enabled": self.sensitive_enabled,
                "mode": self.sensitive_mode,  # "auto" / "manual" / "csv"
                "manual_points": [[float(x), float(y)] for x, y in self.manual_sensitive_points],
                "csv_points": [[float(x), float(y)] for x, y in self.csv_sensitive_points],
            },
            # 校准与验证
            "calibration": {
                "offset_dB": float(self.calibration_offset_dB),
            },
            # 显示设置（可选，用于恢复界面状态）
            "display": {
                "show_sensitive_overlay": self.show_sensitive_overlay,
                "show_building_labels": self.show_building_labels,
                "show_factory_boundary": self.show_factory_boundary,
            },
        }
        for src in self.sources:
            meta = dict(src.get("meta", {}))
            meta["name"] = src.get("name", "声源")
            meta["type"] = src.get("type", "自定义")
            meta["position"] = [float(src["pos"][0]), float(src["pos"][1])]
            meta["height"] = float(src["pos"][2])
            meta["Q"] = float(src.get("Q", 1.0))
            meta["Lw"] = float(meta.get("Lw", meta.get("overall_Lw", 90.0)))
            meta["indoor_loss_dB"] = float(meta.get("indoor_loss_dB", 0.0))
            spectrum = meta.get("spectrum")
            if spectrum is None or (isinstance(spectrum, list) and len(spectrum) != len(self.band_centers)):
                meta["spectrum"] = src["spectrum"].tolist()
            elif isinstance(spectrum, np.ndarray):
                meta["spectrum"] = spectrum.tolist()
            data["sources"].append(meta)
        for obj in self.building_objects:
            entry = {
                "name": obj["name"],
                "material": obj["material"],
                "loss_dB": obj["loss_dB"],
                "absorption": obj["absorption"],
                "reflection": obj["reflection"],
                "polygon": np.asarray(obj["polygon"], dtype=float).tolist(),
                "source": obj.get("source"),
                "height_m": float(obj.get("height_m", self.barrier_height_m)),  # 保存建筑的实际高度
            }
            data["buildings"].append(entry)
        return data

    def _save_scene_template(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "保存场景模板", "scene_template.json", "JSON 文件 (*.json)")
        if not path:
            return
        data = self._collect_scene_data()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self.lbl_info.setText(f"模板已保存：{path}")
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "保存失败", f"无法写入模板：\n{exc}")

    def _load_scene_template(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "加载场景模板", "", "JSON 文件 (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "加载失败", f"无法读取模板：\n{exc}")
            return
        self._apply_scene_data(data)
        self.lbl_info.setText(f"模板已加载：{path}")

    def _load_simulation_config(self) -> None:
        """加载仿真配置 JSON 文件（simulation_config.json），恢复所有仿真参数"""
        path, _ = QFileDialog.getOpenFileName(
            self, 
            "加载仿真配置", 
            "", 
            "JSON 文件 (*.json);;所有文件 (*)"
        )
        if not path:
            return
        progress = self._show_busy_dialog("正在加载仿真配置…")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:  # pragma: no cover
            progress.close()
            QMessageBox.critical(self, "加载失败", f"无法读取配置文件：\n{exc}")
            return
        finally:
            progress.close()
        
        self._apply_scene_data(data)
        self._refresh_source_list()
        self._refresh_building_list()
        self.redraw()
        self.lbl_info.setText(f"仿真配置已加载：{os.path.basename(path)}（所有参数已恢复）")

    def _load_sensitive_for_inversion(self) -> None:
        """加载测量数据 CSV，用于反演声源和对标分析（合并了原_load_reference_results的功能）"""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择测量数据 CSV（用于反演和对标分析）",
            "",
            "CSV 文件 (*.csv);;所有文件 (*)",
        )
        if not path:
            return
        progress = self._show_busy_dialog("正在加载测量数据…")
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # pragma: no cover
            progress.close()
            QMessageBox.critical(self, "加载失败", f"无法读取 CSV：\n{exc}")
            return
        finally:
            progress.close()
        
        # 识别坐标列（支持 x/X, y/Y）
        x_col = None
        y_col = None
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ("x", "x_m", "x坐标"):
                x_col = col
            elif col_lower in ("y", "y_m", "y坐标"):
                y_col = col
        
        if x_col is None or y_col is None:
            QMessageBox.warning(self, "列缺失", "CSV 文件需包含 X 和 Y 列（或 x_m, y_m）")
            return
        
        # 识别声级列（支持 LAeq/LAeq_dB/Lp_dB 等）
        value_col = None
        for cand in ("LAeq", "LAeq_dB", "LAeq_db", "LAeq_dB", "value", "Lp", "Lp_dB", "laeq"):
            if cand in df.columns:
                value_col = cand
                break
        
        if value_col is None:
            QMessageBox.warning(self, "列缺失", "CSV 文件需包含 LAeq 或 LAeq_dB 列")
            return
        
        # 构建参考测量数据（用于反演和对标分析）
        df_ref = pd.DataFrame(
            {
                "x": df[x_col],
                "y": df[y_col],
                "laeq": df[value_col],
            }
        ).dropna()
        
        if df_ref.empty:
            QMessageBox.warning(self, "数据为空", "CSV 文件未包含有效数据行")
            return
        
        self.reference_measurements = df_ref
        self.reference_file = path
        self.reference_stats = None
        self.lbl_info.setText(f"已加载测量数据：{len(df_ref)} 个测点，可用于迭代优化源强和对标分析")
        self._debug("已加载测量数据，测点数：", len(df_ref))

    def _write_scene_state(self, path: str) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self._collect_scene_data(), f, ensure_ascii=False, indent=2)
        except Exception as exc:  # pragma: no cover
            self._debug("写入场景文件失败：", exc)

    def _export_simulation_config(self) -> None:
        """导出仿真配置参数到 simulation_config.json"""
        path, _ = QFileDialog.getSaveFileName(
            self, 
            "保存仿真配置参数", 
            "simulation_config.json", 
            "JSON 文件 (*.json);;所有文件 (*)"
        )
        if not path:
            return
        try:
            self._write_scene_state(path)
            self.lbl_info.setText(f"仿真配置参数已导出：{os.path.basename(path)}")
            QMessageBox.information(self, "导出成功", f"仿真配置参数已保存到：\n{path}")
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "导出失败", f"无法保存配置文件：\n{exc}")

    def _export_sensitive_points(self) -> None:
        """导出敏感点数值结果到 sensitive_points.csv"""
        if not self.last_state or not self.last_state.get("sensitive"):
            self.lbl_info.setText("当前无敏感点数据可导出，请先运行仿真并启用敏感点")
            QMessageBox.warning(self, "无数据", "当前无敏感点数据可导出。\n请先运行仿真并确保已启用敏感点。")
            return
        
        sensitive_state = self.last_state.get("sensitive")
        sens_points = sensitive_state.get("points", [])
        sens_values = sensitive_state.get("values", [])
        
        if not sens_points or not sens_values:
            self.lbl_info.setText("当前无敏感点数据可导出")
            QMessageBox.warning(self, "无数据", "当前无敏感点数据可导出。")
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存敏感点数值结果",
            "sensitive_points.csv",
            "CSV 文件 (*.csv);;所有文件 (*)"
        )
        if not path:
            return
        
        try:
            sens_receivers = [
                np.array([pt[0], pt[1], sensitive_state.get("height", self.auto_grid_height)], dtype=float)
                for pt in sens_points
            ]
            df_sens = laeq_dataframe(sens_receivers, sens_values)
            df_sens.to_csv(path, index=False)
            self.lbl_info.setText(f"敏感点数值结果已导出：{os.path.basename(path)}（{len(sens_points)} 个点）")
            QMessageBox.information(
                self, 
                "导出成功", 
                f"敏感点数值结果已保存到：\n{path}\n\n共 {len(sens_points)} 个敏感点"
            )
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "导出失败", f"无法保存敏感点数据：\n{exc}")

    def _generate_report(
        self,
        path: str,
        auto_receivers: Sequence[np.ndarray],
        result: SimulationResult,
        sensitive_state: Optional[Mapping],
    ) -> None:
        env_data = {
            "地面类型": self.ground,
            "温度(°C)": round(self.environment.temperature_K - 273.15, 2),
            "相对湿度(%)": round(self.environment.relative_humidity, 2),
            "大气压(Pa)": round(self.environment.pressure_Pa, 2),
            "自动网格点数": len(auto_receivers),
        }
        env_df = pd.DataFrame([env_data])

        source_rows = []
        for src in self.sources:
            meta = src.get("meta", {})
            source_rows.append(
                {
                    "名称": src.get("name", ""),
                    "类型": src.get("type", ""),
                    "X (m)": round(float(src["pos"][0]), 2),
                    "Y (m)": round(float(src["pos"][1]), 2),
                    "高度 (m)": round(float(src["pos"][2]), 2),
                    "整体 Lw (dB)": round(float(meta.get("Lw", 0.0)), 2),
                    "Q": round(float(src.get("Q", 1.0)), 2),
                    "室内附加衰减 (dB)": round(float(meta.get("indoor_loss_dB", 0.0)), 2),
                }
            )
        df_sources = pd.DataFrame(source_rows) if source_rows else pd.DataFrame(columns=["名称", "类型"])

        auto_vals = result.laeq[: len(auto_receivers)]
        receiver_rows = []
        for rec, val in zip(auto_receivers, auto_vals):
            receiver_rows.append(
                {
                    "X (m)": round(float(rec[0]), 2),
                    "Y (m)": round(float(rec[1]), 2),
                    "Z (m)": round(float(rec[2]), 2),
                    "LAeq (dB)": round(float(val), 2),
                    "限值 (dB)": 65.0,
                    "超标值 (dB)": round(float(val) - 65.0, 2),
                }
            )
        df_auto = pd.DataFrame(receiver_rows)
        if not df_auto.empty:
            df_auto["是否达标"] = df_auto.apply(
                lambda r: "是" if r["LAeq (dB)"] <= r["限值 (dB)"] else "否", axis=1
            )

        df_sensitive = pd.DataFrame()
        if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
            rows = []
            for pt, val in zip(sensitive_state["points"], sensitive_state["values"]):
                rows.append(
                    {
                        "敏感点X (m)": round(float(pt[0]), 2),
                        "敏感点Y (m)": round(float(pt[1]), 2),
                        "测点高度 (m)": round(float(sensitive_state.get("height", self.auto_grid_height)), 2),
                        "LAeq (dB)": round(float(val), 2),
                        "限值 (dB)": 60.0,
                        "超标值 (dB)": round(float(val) - 60.0, 2),
                    }
                )
            df_sensitive = pd.DataFrame(rows)
            df_sensitive["是否达标"] = df_sensitive.apply(
                lambda r: "是" if r["LAeq (dB)"] <= r["限值 (dB)"] else "否", axis=1
            )

        summary_data = {
            "自动网格点数": len(auto_receivers),
            "LAeq 最大值": round(float(np.max(auto_vals)) if auto_vals.size else 0.0, 2),
            "LAeq 最小值": round(float(np.min(auto_vals)) if auto_vals.size else 0.0, 2),
            "LAeq 平均值": round(float(np.mean(auto_vals)) if auto_vals.size else 0.0, 2),
        }
        df_summary = pd.DataFrame([summary_data])

        # 选取一个代表性的敏感点用于源贡献分析（若存在）
        source_contrib_df = pd.DataFrame()
        if self.sources and sensitive_state and sensitive_state.get("points"):
            try:
                pt0 = sensitive_state["points"][0]
                contrib = self._compute_source_contributions_at_point(pt0)
                if contrib:
                    source_contrib_df = pd.DataFrame(contrib)
            except Exception as exc:  # pragma: no cover
                self._debug("源贡献分析失败：", exc)

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            env_df.to_excel(writer, sheet_name="Environment", index=False)
            df_sources.to_excel(writer, sheet_name="Sources", index=False)
            df_auto.to_excel(writer, sheet_name="AutoGrid", index=False)
            if not df_sensitive.empty:
                df_sensitive.to_excel(writer, sheet_name="SensitivePoints", index=False)
            df_summary.to_excel(writer, sheet_name="Summary", index=False)

            if not source_contrib_df.empty:
                source_contrib_df.to_excel(writer, sheet_name="SourceContrib", index=False)
                try:
                    from openpyxl.chart import BarChart, Reference

                    wb = writer.book
                    ws = writer.sheets["SourceContrib"]
                    max_row = ws.max_row
                    # 假设列结构：名称, 类型, LAeq_dB
                    data_ref = Reference(ws, min_col=3, min_row=1, max_row=max_row)
                    cats_ref = Reference(ws, min_col=1, min_row=2, max_row=max_row)
                    chart = BarChart()
                    chart.title = "敏感点源贡献 (LAeq)"
                    chart.y_axis.title = "LAeq (dB)"
                    chart.add_data(data_ref, titles_from_data=True)
                    chart.set_categories(cats_ref)
                    ws.add_chart(chart, "E2")
                except Exception as exc:  # pragma: no cover
                    self._debug("插入源贡献图表失败：", exc)

    def _export_report_dialog(self) -> None:
        if not self.last_state:
            self.lbl_info.setText("当前无仿真结果可生成报表")
            return
        path, _ = QFileDialog.getSaveFileName(self, "生成报表", "noise_report.xlsx", "Excel 文件 (*.xlsx)")
        if not path:
            return
        try:
            self._generate_report(
                path,
                self.last_state["auto_receivers"],  # type: ignore[index]
                self.last_state["simulation"],  # type: ignore[index]
                self.last_state.get("sensitive"),
            )
            self.lbl_info.setText(f"报表已生成：{path}")
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "生成报表失败", f"{exc}")

    def _export_project_archive(self) -> None:
        if not self.last_outputs:
            self.lbl_info.setText("没有可导出的档案，请先运行仿真")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出项目档案", "project_archive.zip", "ZIP 文件 (*.zip)")
        if not path:
            return
        files = [p for p in self.last_outputs.values() if p and os.path.exists(p)]
        if not files:
            self.lbl_info.setText("未找到可打包的文件")
            return
        try:
            with zipfile.ZipFile(path, "w") as zf:
                for file in files:
                    zf.write(file, arcname=os.path.basename(file))
            self.lbl_info.setText(f"项目档案已导出：{path}")
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "导出失败", f"{exc}")

    def _apply_scene_data(self, data: Mapping[str, object]) -> None:
        """
        从 JSON 数据中恢复所有仿真参数。
        支持版本 1 和版本 2 格式（向后兼容）。
        """
        # 兼容旧版本格式
        version = data.get("version", 1)
        
        # 环境参数
        env = data.get("environment", {})
        if isinstance(env, Mapping):
            # 兼容旧格式：直接使用 "ground"
            if "ground" in data:
                self.ground = str(data["ground"])
                self.environment.ground_type = self.ground
            elif "ground_type" in env:
                self.ground = str(env["ground_type"])
                self.environment.ground_type = str(env.get("ground_type_iso", self.ground))
            else:
                self.ground = str(env.get("ground_type", self.ground))
                self.environment.ground_type = self.ground
            
            # 兼容旧格式：ground_type_iso
            if "ground_type_iso" in env:
                self.environment.ground_type = str(env["ground_type_iso"])
            
            # G 值（可选）
            if "ground_G" in env and env["ground_G"] is not None:
                self.environment.ground_G = float(env["ground_G"])
            else:
                self.environment.ground_G = None
            
            # 温度（兼容旧格式 temperature_C 和新格式）
            if "temperature_C" in env:
                temp_c = float(env["temperature_C"])
            elif "temperature_K" in env:
                temp_c = float(env["temperature_K"]) - 273.15
            else:
                temp_c = self.environment.temperature_K - 273.15
            self.environment.temperature_K = temp_c + 273.15
            
            self.environment.relative_humidity = float(env.get("relative_humidity", self.environment.relative_humidity))
            self.environment.pressure_Pa = float(env.get("pressure_Pa", self.environment.pressure_Pa))
            self.environment.c_met = float(env.get("c_met_dB", env.get("c_met", self.environment.c_met)))
            
            # 环境模板
            if "env_template" in env:
                self.env_template_name = str(env["env_template"])
        
        # 频带设置
        freq_bands = data.get("frequency_bands", {})
        if isinstance(freq_bands, Mapping):
            self.band_type = str(freq_bands.get("type", self.band_type))
            self.band_fmin = float(freq_bands.get("fmin_Hz", self.band_fmin))
            self.band_fmax = float(freq_bands.get("fmax_Hz", self.band_fmax))
            self._rebuild_band_centers()
        
        # 评估区域设置
        area = data.get("area", {})
        if isinstance(area, Mapping):
            template_name = area.get("template") or data.get("area_template")
            if isinstance(template_name, str) and template_name in self.area_templates:
                self.current_area_template = template_name
            auto_grid = area.get("auto_grid", {})
            if isinstance(auto_grid, Mapping):
                self.auto_grid_enabled = bool(auto_grid.get("enabled", self.auto_grid_enabled))
                self.auto_grid_point_count = int(auto_grid.get("point_count", self.auto_grid_point_count))
                self.auto_grid_height = float(auto_grid.get("height_m", auto_grid.get("height", self.auto_grid_height)))
                # 加载边距比例，兼容旧格式（margin_m 或 margin）
                if "margin_ratio" in auto_grid:
                    self.auto_grid_margin_ratio = float(auto_grid["margin_ratio"])
                elif "margin_m" in auto_grid:
                    # 旧格式：固定边距（米），转换为比例（假设内容范围约 100 米）
                    old_margin = float(auto_grid["margin_m"])
                    estimated_range = 100.0  # 假设内容范围约 100 米
                    self.auto_grid_margin_ratio = old_margin / estimated_range if estimated_range > 0 else 0.5
                elif "margin" in auto_grid:
                    # 兼容更旧的格式
                    old_margin = float(auto_grid["margin"])
                    estimated_range = 100.0
                    self.auto_grid_margin_ratio = old_margin / estimated_range if estimated_range > 0 else 0.5
                else:
                    # 使用默认值
                    self.auto_grid_margin_ratio = 0.5
        else:
            # 兼容旧格式：顶层直接有 auto_grid 字段
            auto_grid = data.get("auto_grid", {})
        if isinstance(auto_grid, Mapping):
            self.auto_grid_point_count = int(auto_grid.get("point_count", self.auto_grid_point_count))
            self.auto_grid_height = float(auto_grid.get("height", self.auto_grid_height))
            # 加载边距比例，兼容旧格式
            if "margin_ratio" in auto_grid:
                self.auto_grid_margin_ratio = float(auto_grid["margin_ratio"])
            elif "margin" in auto_grid:
                # 旧格式：固定边距（米），转换为比例（假设内容范围约 100 米）
                old_margin = float(auto_grid["margin"])
                estimated_range = 100.0
                self.auto_grid_margin_ratio = old_margin / estimated_range if estimated_range > 0 else 0.5
            else:
                # 使用默认值
                self.auto_grid_margin_ratio = 0.5
        
        # 屏障参数
        barrier = data.get("barrier", {})
        if isinstance(barrier, Mapping):
            # 兼容旧配置：如果加载的是旧格式（simple/knife_edge），自动转换为 iso
            loaded_model = str(barrier.get("model", self.barrier_model))
            if loaded_model in ("simple", "knife_edge"):
                self.barrier_model = "iso"  # 强制使用 ISO 9613-2 标准屏障
            else:
                self.barrier_model = "iso"  # 固定为 ISO 9613-2
            self.barrier_height_m = float(barrier.get("height_m", self.barrier_height_m))
            self.building_polygon_loss_dB = float(barrier.get("polygon_loss_dB", self.building_polygon_loss_dB))
        
        # 敏感点设置
        sensitive = data.get("sensitive_points", {})
        if isinstance(sensitive, Mapping):
            self.sensitive_enabled = bool(sensitive.get("enabled", self.sensitive_enabled))
            self.sensitive_mode = str(sensitive.get("mode", self.sensitive_mode))
            manual_pts = sensitive.get("manual_points", [])
            if isinstance(manual_pts, list):
                self.manual_sensitive_points = [(float(p[0]), float(p[1])) for p in manual_pts if len(p) >= 2]
            csv_pts = sensitive.get("csv_points", [])
            if isinstance(csv_pts, list):
                self.csv_sensitive_points = [(float(p[0]), float(p[1])) for p in csv_pts if len(p) >= 2]
        
        # 校准偏移
        calibration = data.get("calibration", {})
        if isinstance(calibration, Mapping):
            self.calibration_offset_dB = float(calibration.get("offset_dB", self.calibration_offset_dB))
        
        # 显示设置
        display = data.get("display", {})
        if isinstance(display, Mapping):
            self.show_sensitive_overlay = bool(display.get("show_sensitive_overlay", self.show_sensitive_overlay))
            self.show_building_labels = bool(display.get("show_building_labels", self.show_building_labels))
            self.show_factory_boundary = bool(display.get("show_factory_boundary", self.show_factory_boundary))
        
        self._update_environment_controls()
        self._update_grid_label()
        self.template_sensitive_points = self._get_sensitive_points()

        self.sources = []
        for src in data.get("sources", []):
            if not isinstance(src, Mapping):
                continue
            pos = src.get("position") or src.get("pos")
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            height = float(src.get("height", src.get("pos_z", 1.5)))
            spectrum_list = src.get("spectrum")
            if isinstance(spectrum_list, list) and len(spectrum_list) == len(self.band_centers):
                spectrum = np.asarray(spectrum_list, dtype=float)
            else:
                spectrum = flat_spectrum_from_overall(float(src.get("Lw", 90.0)), self.band_centers)
            # 正确加载 meta：在保存时，整个 src 对象就是 meta 数据（没有嵌套的 meta 字段）
            # 所以需要从 src 顶层读取所有字段，而不是从 src["meta"] 读取
            src_meta = src.get("meta", {})
            if not isinstance(src_meta, dict):
                src_meta = {}
            # 确保 meta 中包含必要的字段（Lw, indoor_loss_dB, Lw_min, Lw_max 等）
            # 注意：在保存配置时，Lw_min/Lw_max 等字段是直接保存在 src 顶层的
            # 所以需要从 src 顶层读取这些字段
            meta_dict = dict(src_meta)
            # 从顶层复制所有可能的 meta 字段（向后兼容）
            for key in ["Lw", "indoor_loss_dB", "Lw_min", "Lw_max", "category", "voltage_kv", "capacity_mva", "original_Lw"]:
                if key in src and key not in meta_dict:
                    meta_dict[key] = src[key]
            # 调试：检查加载的 meta["Lw"] 值
            src_name = src.get("name", "未知")
            self._debug(f"[加载配置] 声源 '{src_name}': meta['Lw'] = {meta_dict.get('Lw', '未设置')} dB, 顶层 Lw = {src.get('Lw', '未设置')}")
            # 调试：检查 Lw_min/Lw_max 是否被加载
            lw_min = meta_dict.get("Lw_min")
            lw_max = meta_dict.get("Lw_max")
            if lw_min is not None:
                self._debug(f"[加载配置] 声源 '{src_name}': Lw_min = {float(lw_min):.1f} dB")
            else:
                self._debug(f"[加载配置] 声源 '{src_name}': 警告：未找到 Lw_min")
            if lw_max is not None:
                self._debug(f"[加载配置] 声源 '{src_name}': Lw_max = {float(lw_max):.1f} dB")
            else:
                self._debug(f"[加载配置] 声源 '{src_name}': 警告：未找到 Lw_max")
            
            # 如果 Lw_min/Lw_max 不存在，设置默认值（当前 Lw ± 10 dB）
            current_lw = meta_dict.get("Lw")
            if current_lw is None:
                current_lw = src.get("Lw", 90.0)  # 如果meta中没有，尝试从顶层获取
            if current_lw is not None:
                current_lw = float(current_lw)
                if lw_min is None:
                    meta_dict["Lw_min"] = max(40.0, current_lw - 10.0)  # 至少40 dB
                    self._debug(f"[加载配置] 声源 '{src_name}': 自动设置默认 Lw_min = {meta_dict['Lw_min']:.1f} dB（当前Lw - 10 dB）")
                if lw_max is None:
                    meta_dict["Lw_max"] = min(150.0, current_lw + 10.0)  # 最多150 dB
                    self._debug(f"[加载配置] 声源 '{src_name}': 自动设置默认 Lw_max = {meta_dict['Lw_max']:.1f} dB（当前Lw + 10 dB）")
            
            # 如果 original_Lw 不存在，从 meta["Lw"] 保存它（用于后续优化结果保存时读取）
            if "original_Lw" not in meta_dict:
                if "Lw" in meta_dict:
                    meta_dict["original_Lw"] = float(meta_dict["Lw"])
                    self._debug(f"[加载配置] 声源 '{src_name}': 保存 original_Lw = {meta_dict['original_Lw']:.2f} dB（从 meta['Lw'] 读取）")
                else:
                    self._debug(f"[加载配置] 声源 '{src_name}': 警告：meta 中既没有 original_Lw 也没有 Lw，将使用默认值 90.0 dB")
            else:
                self._debug(f"[加载配置] 声源 '{src_name}': original_Lw 已存在 = {meta_dict.get('original_Lw'):.2f} dB，不覆盖")
            
            entry = {
                "name": src.get("name", "声源"),
                "type": src.get("type", "自定义"),
                "pos": np.array([float(pos[0]), float(pos[1]), height], dtype=float),
                "spectrum": spectrum,
                "Q": float(src.get("Q", 1.0)),
                "meta": meta_dict,
            }
            self.sources.append(entry)
        self._refresh_source_list()
        self.source_id_counter = len(self.sources) + 1

        self.building_objects = []
        for b in data.get("buildings", []):
            if not isinstance(b, Mapping):
                continue
            polygon = np.asarray(b.get("polygon", []), dtype=float)
            if polygon.ndim != 2 or polygon.shape[1] < 2:
                continue
            material_name = b.get("material", next(iter(self.material_presets.keys()), "默认屏障"))
            preset_values = {
                "name": material_name,
                "loss_dB": float(b.get("loss_dB", self.building_polygon_loss_dB)),
                "absorption": float(b.get("absorption", 0.2)),
                "reflection": float(b.get("reflection", 0.8)),
            }
            self._ensure_material_entry(material_name, preset_values)
            obj = {
                "name": b.get("name", f"建筑{len(self.building_objects)+1}"),
                "material": material_name,
                "loss_dB": float(b.get("loss_dB", self.building_polygon_loss_dB)),
                "absorption": float(b.get("absorption", 0.2)),
                "reflection": float(b.get("reflection", 0.8)),
                "polygon": polygon,
                "source": b.get("source"),
                "height_m": float(b.get("height_m", self.barrier_height_m)),  # 恢复建筑的实际高度
            }
            self.building_objects.append(obj)
        self._sync_building_geometry()
        self._refresh_building_list()
        self._fit_axes_to_content()
        self.redraw()

    def _handle_polygon_click(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        self.drawing_points.append((event.xdata, event.ydata))
        self._update_drawing_artist()
        self.lbl_info.setText(f"绘制模式：已添加 {len(self.drawing_points)} 个顶点")

    def _update_drawing_artist(self) -> None:
        if len(self.drawing_points) < 2:
            return
        xs = [pt[0] for pt in self.drawing_points] + [self.drawing_points[0][0]]
        ys = [pt[1] for pt in self.drawing_points] + [self.drawing_points[0][1]]
        if self.drawing_artist is None:
            (self.drawing_artist,) = self.ax.plot(xs, ys, "k--", linewidth=1.0)
        else:
            self.drawing_artist.set_data(xs, ys)
        self.canvas.draw_idle()

    def _edit_selected_source(self) -> None:
        idx = self._get_selected_source_index()
        if idx is None or idx >= len(self.sources):
            return
        src = self.sources[idx]
        dialog = SourcePropertyDialog(
            self,
            presets=self.source_presets,
            band_centers=self.band_centers,
            position=(src["pos"][0], src["pos"][1]),
            existing=src,
            default_name=src.get("name", "声源"),
        )
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            updated = dialog.get_source_data()
            src["name"] = updated["name"]
            src["type"] = updated["type"]
            src["spectrum"] = updated["spectrum"]
            src["Q"] = updated["Q"]
            src["pos"][2] = updated["height"]
            src["meta"] = updated.get("meta", {})  # 只使用 updated["meta"]，而不是整个 updated
            # 调试：检查是否正确设置了 Lw_min/Lw_max
            if "Lw_min" in src["meta"] and "Lw_max" in src["meta"]:
                self._debug(f"[编辑声源] {src['name']}: 已设置 Lw_min={src['meta']['Lw_min']:.1f} dB, Lw_max={src['meta']['Lw_max']:.1f} dB")
            else:
                self._debug(f"[编辑声源] {src['name']}: 警告 - 未找到 Lw_min/Lw_max，meta 键 = {list(src['meta'].keys())}")
            self._refresh_source_list()
            self.template_sensitive_points = self._get_sensitive_points()
            self.redraw()

    def _remove_selected_source(self) -> None:
        idx = self._get_selected_source_index()
        if idx is None or idx >= len(self.sources):
            return
        self.sources.pop(idx)
        self._refresh_source_list()
        self.template_sensitive_points = self._get_sensitive_points()
        self.redraw()

    def redraw(self, heatmap=None, xi=None, yi=None):
        self.ax.cla(); self.ax.set_xlabel("X 方向（米）"); self.ax.set_ylabel("Y 方向（米）")
        grid_extent = None
        if heatmap is not None and xi is not None and yi is not None:
            grid_extent = (float(xi.min()), float(xi.max()), float(yi.min()), float(yi.max()))
        if self.building_polygons or self.sources or grid_extent:
            self._fit_axes_to_content(grid_extent=grid_extent)
        else:
            self.ax.set_xlim(-10,100); self.ax.set_ylim(-50,50)
        if heatmap is not None and xi is not None and yi is not None:
            masked_heatmap = self._mask_heatmap(xi, yi, heatmap)
            masked_heatmap = np.ma.masked_invalid(masked_heatmap)
            self.ax.contourf(
                xi,
                yi,
                masked_heatmap,
                levels=self.current_levels,
                cmap=self.cmap,
                norm=self.current_norm,
                extend="max",
                alpha=0.95,
            )
            finite_vals = np.asarray(masked_heatmap.compressed())
            if finite_vals.size > 1 and not self.uniform_field:
                line_levels = np.linspace(finite_vals.min(), finite_vals.max(), self.contour_line_count)
                line_levels = np.unique(np.round(line_levels, 2))
                self.ax.contour(
                    xi,
                    yi,
                    masked_heatmap,
                    levels=line_levels,
                    colors="black",
                    linewidths=0.3,
                    alpha=0.7,
                )

        for poly in self.building_polygons:
            patch = MplPolygon(poly, facecolor="white", edgecolor="black", linewidth=1.0, zorder=5)
            self.ax.add_patch(patch)
        # 获取敏感点数据用于绘制
        sensitive_points_for_draw = None
        sensitive_state = None
        if hasattr(self, "last_state") and isinstance(self.last_state, dict):
            sensitive_state = self.last_state.get("sensitive")
            if sensitive_state and sensitive_state.get("points"):
                sensitive_points_for_draw = sensitive_state.get("points")
        self._draw_overlays(self.ax, sensitive_points=sensitive_points_for_draw)
        # 在GUI画布上额外标注敏感点数值（确保显示）
        if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
            try:
                pts_state = list(sensitive_state["points"])
                vals_state = list(sensitive_state["values"])
                self._debug(f"[GUI画布] 准备标注 {len(pts_state)} 个敏感点的数值")
                for (x_pt, y_pt), val in zip(pts_state, vals_state):
                    self.ax.text(
                        float(x_pt),
                        float(y_pt) + 2.0,  # 稍微上移，避免与点重叠
                        f"{float(val):.2f} dB",
                        fontsize=9,
                        color="black",
                        ha="center",
                        va="bottom",
                        zorder=8,
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            fc="white",
                            ec="gray",
                            alpha=0.8,
                        ),
                    )
                self._debug(f"[GUI画布] 成功标注 {len(pts_state)} 个敏感点的数值")
            except Exception as exc:
                self._debug(f"[GUI画布] 标注敏感点数值失败：{exc}")
                import traceback
                self._debug(traceback.format_exc())
        legend_handles = []
        legend_labels = []
        # 绘制声源散点
        if self.sources:
            xs = [s["pos"][0] for s in self.sources]
            ys = [s["pos"][1] for s in self.sources]
            src_scatter = self.ax.scatter(xs, ys, c='red', marker='*', s=120, edgecolor='black', label='声源')
            legend_handles.append(src_scatter)
            legend_labels.append('声源')
        if legend_handles:
            self.ax.legend(legend_handles, legend_labels, loc='upper right')
        if self.drawing_mode == "polygon" and self.drawing_points:
            self._update_drawing_artist()
        else:
            self.canvas.draw()

    def clear_all(self):
        self.sources.clear()
        self._refresh_source_list()
        self.last_state = None
        self.last_grid_extent = None
        self.building_objects.clear()
        self._sync_building_geometry()
        self._refresh_building_list()
        self.source_id_counter = 1
        self._cancel_drawing_artist_state()
        self._simulation_cache.clear()
        self.template_sensitive_points = self._get_sensitive_points()
        self.last_outputs = {}
        self.undo_stack.clear()
        # 清空敏感点设置
        self.manual_sensitive_points.clear()
        self.csv_sensitive_points.clear()
        self.sensitive_enabled = False
        self.sensitive_mode = "auto"
        # 更新敏感点控件状态
        if hasattr(self, "chk_enable_sensitive") and self.chk_enable_sensitive is not None:
            self.chk_enable_sensitive.setChecked(False)
        if hasattr(self, "cmb_sensitive_mode") and self.cmb_sensitive_mode is not None:
            mode_idx = self.cmb_sensitive_mode.findData("auto")
            if mode_idx >= 0:
                self.cmb_sensitive_mode.setCurrentIndex(mode_idx)
        # 刷新敏感点列表显示
        self._refresh_sensitive_points_list()
        # 更新敏感点控件启用状态
        if hasattr(self, "_update_sensitive_controls"):
            self._update_sensitive_controls()
        if hasattr(self, "btn_undo"):
            self.btn_undo.setEnabled(False)
        if hasattr(self, "edit_source_filter"):
            self.edit_source_filter.blockSignals(True)
            self.edit_source_filter.clear()
            self.edit_source_filter.blockSignals(False)
        if hasattr(self, "edit_building_filter"):
            self.edit_building_filter.blockSignals(True)
            self.edit_building_filter.clear()
            self.edit_building_filter.blockSignals(False)
        self.lbl_info.setText("状态：已清空")
        self.redraw()

    def _fit_axes_to_content(self, grid_extent: Optional[Tuple[float, float, float, float]] = None):
        xs = [p[:, 0] for p in self.building_polygons]
        ys = [p[:, 1] for p in self.building_polygons]
        for src in self.sources:
            xs.append([src["pos"][0]])
            ys.append([src["pos"][1]])
        if grid_extent:
            xs.append([grid_extent[0], grid_extent[1]])
            ys.append([grid_extent[2], grid_extent[3]])
        if self.last_grid_extent:
            xs.append([self.last_grid_extent[0], self.last_grid_extent[1]])
            ys.append([self.last_grid_extent[2], self.last_grid_extent[3]])
        if not xs or not ys:
            self.ax.set_xlim(-10, 100)
            self.ax.set_ylim(-50, 50)
            self.ax.set_aspect("equal", adjustable="box")
            return
        x_concat = np.concatenate(xs)
        y_concat = np.concatenate(ys)
        x_min, x_max = float(np.min(x_concat)), float(np.max(x_concat))
        y_min, y_max = float(np.min(y_concat)), float(np.max(y_concat))
        span_x = max(x_max - x_min, 1.0)
        span_y = max(y_max - y_min, 1.0)
        padding = 0.2
        x_pad = span_x * padding
        y_pad = span_y * padding
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad

        ax_aspect = self.ax.get_data_ratio()
        plot_width = x_max - x_min
        plot_height = y_max - y_min
        data_aspect = plot_height / plot_width if plot_width != 0 else 1.0

        if data_aspect > ax_aspect:
            target_width = plot_height / ax_aspect
            width_diff = target_width - plot_width
            x_min -= width_diff / 2.0
            x_max += width_diff / 2.0
        else:
            target_height = plot_width * ax_aspect
            height_diff = target_height - plot_height
            y_min -= height_diff / 2.0
            y_max += height_diff / 2.0

        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)
        self.ax.set_aspect("equal", adjustable="box")

    def _mask_heatmap(self, Xi: np.ndarray, Yi: np.ndarray, Zi: np.ndarray) -> np.ndarray:
        if not self.building_polygons:
            return Zi

        points = np.column_stack((Xi.ravel(), Yi.ravel()))
        mask = np.zeros(points.shape[0], dtype=bool)

        if HAVE_SHAPELY and self.prepared_buildings:
            self._debug("使用 Shapely 对噪声场进行遮罩，建筑数量：", len(self.prepared_buildings))
            for idx, (px, py) in enumerate(points):
                pt = Point(px, py)
                for prep_poly in self.prepared_buildings:
                    if prep_poly.contains(pt) or prep_poly.touches(pt):
                        mask[idx] = True
                        break
        else:
            self._debug("仅使用 matplotlib 路径遮罩，建筑数量：", len(self.building_paths))
            for path in self.building_paths:
                mask |= path.contains_points(points)

        Z = np.array(Zi, copy=True)
        Z.flat[mask] = np.nan
        self._debug("遮罩统计：", np.count_nonzero(mask), "个网格点被屏蔽，总网格点数：", mask.size)
        return Z

    def _validate_with_reference(self, auto_receivers: Sequence[np.ndarray], laeq: np.ndarray) -> None:
        if self.reference_measurements is None or self.reference_measurements.empty:
            self.reference_stats = None
            return
        auto_xy = np.array([[r[0], r[1]] for r in auto_receivers], dtype=float)
        auto_vals = np.asarray(laeq[: len(auto_receivers)], dtype=float)
        ref_xy = self.reference_measurements[["x", "y"]].to_numpy(dtype=float)
        ref_vals = self.reference_measurements["laeq"].to_numpy(dtype=float)
        if auto_xy.size == 0 or ref_xy.size == 0:
            self.reference_stats = None
            return
        diff = auto_xy[:, None, :] - ref_xy[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        nearest_idx = np.argmin(dist2, axis=0)
        matched = auto_vals[nearest_idx]
        errors = matched - ref_vals
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors**2)))
        stats = {
            "count": int(ref_vals.size),
            "mean": float(np.mean(errors)),
            "mae": mae,
            "rmse": rmse,
            "max_abs": float(np.max(np.abs(errors))),
        }
        self.reference_stats = stats
        self._debug("对标统计：", stats)
        if mae > 3.0:
            self.lbl_info.setText(f"完成，但与参考偏差较大（MAE≈{mae:.1f} dB）")

    def _compute_source_contributions_at_point(self, pt: Tuple[float, float]) -> List[Dict[str, object]]:
        """
        对单个平面点计算各声源对该点的 LAeq 贡献，用于源贡献分析。
        """

        if not self.sources:
            return []
        x, y = float(pt[0]), float(pt[1])
        receivers = [np.array([x, y, self.auto_grid_height], dtype=float)]
        barrier_info = self._build_barrier_info()
        prepared_sources = self._prepare_sources_for_run()
        records: List[Dict[str, object]] = []
        for idx, src in enumerate(prepared_sources):
            try:
                res = run_esm_iso(
                    [src],
                    receivers,
                    ground=self.ground,
                    barriers=barrier_info,
                    environment=self.environment,
                    band_centers=self.band_centers,
                )
                laeq_val = float(res.laeq[0])
            except Exception as exc:  # pragma: no cover
                self._debug("单源贡献计算失败：", exc)
                laeq_val = float("nan")
            ui_src = self.sources[idx]
            records.append(
                {
                    "名称": ui_src.get("name", f"源{idx+1}"),
                    "类型": ui_src.get("type", "自定义"),
                    "LAeq_dB": round(laeq_val, 2),
                }
            )
        # 按贡献从大到小排序
        def _key(row: Dict[str, object]) -> float:
            val = row.get("LAeq_dB")
            try:
                return float(val)
            except Exception:
                return -999.0

        records.sort(key=_key, reverse=True)
        return records

    def _draw_overlays(
        self,
        ax,
        *,
        sensitive_points: Optional[Sequence[Tuple[float, float]]] = None,
        show_boundary: bool = True,
        show_sensitive: bool = True,
        show_labels: bool = True,
    ) -> None:
        if show_boundary and self.show_factory_boundary:
            x_min, x_max, y_min, y_max = self._content_bounds()
            rect = Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                fill=False,
                linestyle="--",
                linewidth=1.0,
                edgecolor="black",
                zorder=4,
            )
            ax.add_patch(rect)
        if show_labels and self.show_building_labels:
            for obj, poly in zip(self.building_objects, self.building_polygons):
                coords = np.asarray(poly, dtype=float)
                centroid = coords[:, :2].mean(axis=0)
                ax.text(
                    centroid[0],
                    centroid[1],
                    obj.get("name", ""),
                    fontsize=9,
                    color="dimgray",
                    ha="center",
                    va="center",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.6),
                )
        if show_sensitive and self.show_sensitive_overlay:
            pts = sensitive_points or self._get_sensitive_points()
            if pts:
                arr = np.array(pts, dtype=float)
                self.sensitive_scatter = ax.scatter(
                    arr[:, 0],
                    arr[:, 1],
                    marker="o",
                    s=35,
                    color="magenta",
                    edgecolor="black",
                    linewidth=0.5,
                    alpha=0.8,
                    label="敏感点",
                    zorder=7,
                    picker=True,  # 启用点击检测
                    pickradius=5,  # 点击检测半径（像素）
                )
                # 保存敏感点坐标，用于点击检测
                self.sensitive_points_coords = arr

                # 如果有仿真结果，则在敏感点旁标注 LAeq 数值
                sensitive_state = None
                if hasattr(self, "last_state") and isinstance(self.last_state, dict):
                    sensitive_state = self.last_state.get("sensitive")
                if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
                    try:
                        pts_state = list(sensitive_state["points"])
                        vals_state = list(sensitive_state["values"])
                        self._debug(f"[绘制] 准备标注 {len(pts_state)} 个敏感点的数值")
                        for (x_pt, y_pt), val in zip(pts_state, vals_state):
                            # 只给当前这一轮有效的敏感点标注
                            ax.text(
                                float(x_pt),
                                float(y_pt) + 2.0,  # 稍微上移，避免与点重叠
                                f"{float(val):.2f} dB",
                                fontsize=9,
                                color="black",
                                ha="center",
                                va="bottom",
                                zorder=8,
                                bbox=dict(
                                    boxstyle="round,pad=0.15",
                                    fc="white",
                                    ec="gray",
                                    alpha=0.8,
                                ),
                            )
                        self._debug(f"[绘制] 成功标注 {len(pts_state)} 个敏感点的数值")
                    except Exception as exc:
                        # 标注失败不影响主图，但记录错误
                        self._debug(f"[绘制] 标注敏感点数值失败：{exc}")
                        import traceback
                        self._debug(traceback.format_exc())
            else:
                self.sensitive_scatter = None
                self.sensitive_points_coords = None
        else:
            # 如果不显示敏感点，也清空坐标
            self.sensitive_scatter = None
            self.sensitive_points_coords = None

    def _auto_bounds_from_content(self) -> Tuple[float, float, float, float]:
        xs: List[float] = []
        ys: List[float] = []
        for poly in self.building_polygons:
            xs.extend(poly[:, 0].tolist())
            ys.extend(poly[:, 1].tolist())
        for src in self.sources:
            xs.append(float(src["pos"][0]))
            ys.append(float(src["pos"][1]))
        if not xs or not ys:
            return -50.0, 50.0, -50.0, 50.0
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        # 计算内容的空间范围
        x_range = x_max - x_min
        y_range = y_max - y_min
        # 边距 = 整个空间 × 边距比例
        x_margin = x_range * self.auto_grid_margin_ratio
        y_margin = y_range * self.auto_grid_margin_ratio
        # 如果范围太小（接近0），使用最小边距（10米）作为兜底
        if x_range < 1.0:
            x_margin = max(x_margin, 10.0)
        if y_range < 1.0:
            y_margin = max(y_margin, 10.0)
        x_min -= x_margin
        x_max += x_margin
        y_min -= y_margin
        y_max += y_margin
        return x_min, x_max, y_min, y_max

    def _content_bounds(self) -> Tuple[float, float, float, float]:
        template = self.area_templates.get(self.current_area_template, {})
        mode = template.get("mode", "auto")
        auto_bounds = self._auto_bounds_from_content()
        if mode == "rect":
            width = float(template.get("width", auto_bounds[1] - auto_bounds[0]))
            height = float(template.get("height", auto_bounds[3] - auto_bounds[2]))
            center = template.get("center", "auto")
            if center == "auto":
                cx = 0.5 * (auto_bounds[0] + auto_bounds[1])
                cy = 0.5 * (auto_bounds[2] + auto_bounds[3])
            else:
                cx, cy = center
            x_min = cx - width / 2.0
            x_max = cx + width / 2.0
            y_min = cy - height / 2.0
            y_max = cy + height / 2.0
            return x_min, x_max, y_min, y_max
        return auto_bounds

    def _generate_auto_receivers(self) -> List[np.ndarray]:
        target = int(self.auto_grid_point_count)
        if not self.auto_grid_enabled or target <= 0:
            self._debug("自动网格功能已停用或点数配置无效")
            return []
        x_min, x_max, y_min, y_max = self._content_bounds()
        n_side = max(1, int(np.ceil(np.sqrt(target))))
        xs = np.linspace(x_min, x_max, n_side)
        ys = np.linspace(y_min, y_max, n_side)
        receivers = [
            np.array([x, y, self.auto_grid_height], dtype=float)
            for x in xs
            for y in ys
        ]
        if len(receivers) > target:
            receivers = receivers[:target]
        self._debug("自动生成接收点数量：", len(receivers), "（每轴点数：", n_side, "）")
        return receivers

    def _build_barrier_info(self) -> Optional[Dict]:
        base = dict(self.barrier) if self.barrier else {}
        # 统一配置屏障衍射模型与多棱边组合方式：
        #   - diffraction_model: "fresnel"（默认，严格 Fresnel 积分）或 "approx"
        #   - combine_mode: "series"（多屏障串联，损失近似相加）或 "max"
        base.setdefault("diffraction_model", "fresnel")
        base.setdefault("combine_mode", "series")
        if HAVE_SHAPELY and self.building_polygons_geom:
            polygons = list(base.get("polygons", []))
            polygons.extend(self.building_polygons_geom)
            base["polygons"] = polygons
            if "polygon_loss_dB" not in base:
                base["polygon_loss_dB"] = self.building_polygon_loss_dB
            base["polygon_loss_list"] = [obj.get("loss_dB", base["polygon_loss_dB"]) for obj in self.building_objects]
            base["barrier_mode"] = self.barrier_model
            # 为每个建筑使用其实际高度，如果没有则使用默认值
            base["polygon_edge_height"] = self.barrier_height_m  # 默认值（向后兼容）
            base["polygon_height_list"] = [
                float(obj.get("height_m", self.barrier_height_m)) for obj in self.building_objects
            ]
            # 传递建筑表面的反射/吸收参数列表
            base["polygon_absorption_list"] = [
                float(obj.get("absorption", 0.2)) for obj in self.building_objects
            ]
            base["polygon_reflection_list"] = [
                float(obj.get("reflection", 0.8)) for obj in self.building_objects
            ]
            # 显示每个建筑的实际高度，用于调试
            height_list = base['polygon_height_list']
            if len(height_list) <= 6:
                height_details = ", ".join([f"{h:.1f}" for h in height_list])
            else:
                height_details = f"{', '.join([f'{h:.1f}' for h in height_list[:3]])}, ..., {height_list[-1]:.1f}"
            self._debug(
                "屏障信息包含",
                len(polygons),
                "个多边形，模式=",
                self.barrier_model,
                "默认高度=",
                self.barrier_height_m,
                "实际高度范围=",
                f"{min(height_list):.1f}-{max(height_list):.1f} m",
                f"（详细: [{height_details}] m）",
                "扣减值（dB）=",
                base["polygon_loss_dB"],
            )
        elif self.building_polygons_geom and not HAVE_SHAPELY:
            self.lbl_info.setText("安装 shapely 以启用建筑屏障效果")
            self._debug("Shapely missing; polygons won't affect barrier loss")
        return base or None

    def _prepare_sources_for_run(self) -> List[Dict[str, object]]:
        prepared: List[Dict[str, object]] = []
        for src in self.sources:
            spec = np.array(src["spectrum"], dtype=float)
            meta = src.get("meta", {}) or {}
            indoor_loss = float(meta.get("indoor_loss_dB", 0.0))
            if indoor_loss > 0.0:
                spec = spec - indoor_loss
            if self.calibration_offset_dB:
                spec = spec + self.calibration_offset_dB
            # 将与源强相关的先验信息一并传递给核心算法（用于 Lw_min/Lw_max 硬约束等）
            src_meta_for_core: Dict[str, object] = {}
            for key in ("Lw_min", "Lw_max", "category", "voltage_kv", "capacity_mva"):
                if key in meta:
                    src_meta_for_core[key] = meta[key]
            prepared.append(
                {
                    "pos": np.array(src["pos"], dtype=float),
                    "spectrum": spec,
                    "Q": float(src.get("Q", 1.0)),
                    "meta": src_meta_for_core,
                }
            )
        return prepared

    def _make_cache_key(self, sources: Sequence[Mapping], receivers: Sequence[np.ndarray]) -> str:
        serial_sources = []
        for src in sources:
            serial_sources.append(
                {
                    "pos": np.round(np.asarray(src["pos"], dtype=float), 3).tolist(),
                    "spectrum": np.round(np.asarray(src["spectrum"], dtype=float), 2).tolist(),
                    "Q": float(src.get("Q", 1.0)),
                }
            )
        if receivers:
            rec_array = np.round(np.asarray(receivers, dtype=float), 2)
            recs = rec_array.tolist()
        else:
            recs = []
        payload = {
            "scene": self._collect_scene_data(),
            "sources": serial_sources,
            "receivers": recs,
        }
        payload_json = json.dumps(payload, sort_keys=True)
        return hashlib.sha1(payload_json.encode("utf-8")).hexdigest()

    def _clone_simulation_result(self, result: SimulationResult) -> SimulationResult:
        return SimulationResult(
            band_centers=np.array(result.band_centers, copy=True),
            lp_bands=np.array(result.lp_bands, copy=True),
            laeq=np.array(result.laeq, copy=True),
        )

    def _run_simulation_batches(
        self,
        sources: Sequence[Mapping],
        receivers: Sequence[np.ndarray],
        *,
        ground: str,
        barriers: Optional[Mapping],
        environment: Environment,
        progress: Optional[QtWidgets.QProgressDialog] = None,
    ) -> SimulationResult:
        total = len(receivers)
        if self.max_batch_receivers <= 0 or total <= self.max_batch_receivers:
            if progress:
                progress.setLabelText("运行仿真...")
                progress.setValue(progress.value() + 1)
                QtWidgets.QApplication.processEvents()
            return run_esm_iso(
                sources,
                receivers,
                ground=ground,
                barriers=barriers,
                environment=environment,
                band_centers=self.band_centers,
            )

        laeq_chunks: List[np.ndarray] = []
        lp_chunks: List[np.ndarray] = []
        batch_size = self.max_batch_receivers
        batches = (total + batch_size - 1) // batch_size
        for idx in range(batches):
            start = idx * batch_size
            end = min(total, start + batch_size)
            chunk = receivers[start:end]
            if progress:
                progress.setLabelText(f"运行仿真（批次 {idx + 1}/{batches}）")
                progress.setValue(min(progress.value() + 1, progress.maximum()))
                QtWidgets.QApplication.processEvents()
                if progress.wasCanceled():
                    raise RuntimeError("仿真已取消")
            result = run_esm_iso(
                sources,
                chunk,
                ground=ground,
                barriers=barriers,
                environment=environment,
                band_centers=self.band_centers,
            )
            laeq_chunks.append(result.laeq)
            lp_chunks.append(result.lp_bands)
        laeq = np.concatenate(laeq_chunks, axis=0)
        lp_bands = np.concatenate(lp_chunks, axis=1)
        return SimulationResult(band_centers=self.band_centers, lp_bands=lp_bands, laeq=laeq)

    def run_sim(self):
        if not self.sources:
            self.lbl_info.setText("请先添加至少一个声源再运行仿真")
            return
        auto_receivers = self._generate_auto_receivers()
        if not auto_receivers:
            self.lbl_info.setText("自动网格未生成接收点，请调整间距或扩展场景范围")
            return
        self._debug(
            "开始仿真，声源数量：",
            len(self.sources),
            "，自动接收点数量：",
            len(auto_receivers),
        )
        self.lbl_info.setText("正在运行 ISO 等效源仿真……")
        QApplication.processEvents()
        prepared_sources = self._prepare_sources_for_run()

        # 根据当前敏感点模式生成敏感点，仅在启用时参与计算
        sensitive_points: List[Tuple[float, float]] = self._get_sensitive_points()
        sensitive_receivers = [
            np.array([pt[0], pt[1], self.auto_grid_height], dtype=float) for pt in sensitive_points
        ]
        combined_receivers = list(auto_receivers) + sensitive_receivers
        barrier_info = self._build_barrier_info()
        if barrier_info is not None:
            barrier_info["debug"] = []

        cache_key = self._make_cache_key(prepared_sources, combined_receivers)
        batches_est = max(1, (len(combined_receivers) + self.max_batch_receivers - 1) // self.max_batch_receivers)
        progress = QtWidgets.QProgressDialog(
            "正在运行 ISO 等效源仿真…", "取消", 0, max(6, batches_est + 4), self
        )
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        try:
            if cache_key in self._simulation_cache:
                progress.setLabelText("已命中缓存，正在载入结果…")
                QtWidgets.QApplication.processEvents()
                result_total = self._clone_simulation_result(self._simulation_cache[cache_key])
            else:
                progress.setLabelText("正在计算传输损失…")
                QtWidgets.QApplication.processEvents()
                result_total = self._run_simulation_batches(
                    prepared_sources,
                    combined_receivers,
                    ground=self.ground,
                    barriers=barrier_info,
                    environment=self.environment,
                    progress=progress,
                )
                self._simulation_cache[cache_key] = self._clone_simulation_result(result_total)
            progress.setValue(progress.maximum())
        except RuntimeError:
            progress.close()
            self.lbl_info.setText("仿真已取消")
            return
        finally:
            progress.close()

        auto_count = len(auto_receivers)
        auto_result = SimulationResult(
            band_centers=result_total.band_centers,
            lp_bands=result_total.lp_bands[:, :auto_count],
            laeq=result_total.laeq[:auto_count],
        )
        sens_result = None
        if sensitive_receivers:
            sens_values = result_total.laeq[auto_count:]
            sens_result = {
                "points": sensitive_points,
                "values": sens_values.tolist(),
                "height": self.auto_grid_height,
            }
            self._debug(f"[仿真] 保存敏感点数据：{len(sensitive_points)} 个点，数值范围：{float(sens_values.min()):.2f} - {float(sens_values.max()):.2f} dB")

        rec_array = np.asarray(auto_receivers, dtype=float)
        Xi, Yi, Zi = interpolate_noise_field(rec_array, auto_result.laeq, grid_points=self.grid_points, padding=1.0)
        Zi = self._mask_heatmap(Xi, Yi, Zi)
        self._debug(
            "插值后网格统计：",
            "最小值", float(np.nanmin(Zi)),
            "最大值", float(np.nanmax(Zi)),
            "NaN 比例%", float(np.isnan(Zi).sum()) / Zi.size * 100.0,
        )
        # 确保使用固定的 12 档色带（不受数据范围影响）
        self._update_colormap()
        self.last_state = {
            "simulation": auto_result,
            "auto_receivers": auto_receivers,
            "combined_receivers": combined_receivers,
            "grid": (Xi, Yi, Zi),
            "sensitive": sens_result,
        }
        self.last_grid_extent = (float(Xi.min()), float(Xi.max()), float(Yi.min()), float(Yi.max()))
        self._validate_with_reference(auto_receivers, auto_result.laeq)
        # 不再自动保存，只在 GUI 中显示
        self.redraw(heatmap=Zi, xi=Xi, yi=Yi)
        self.lbl_info.setText("仿真完成（结果已显示在左侧画布）")
        if barrier_info is not None and barrier_info.get("debug"):
            for entry in barrier_info["debug"]:
                self._debug("屏障调试信息：", entry)

    def _autosave_outputs(self):
        """
        自动保存必要的输出文件：
        1. Lp_results.png - 噪声分贝图
        2. simulation_config.json - 仿真参数配置（用于下次直接加载）
        3. sensitive_points.csv - 敏感点数值结果（用于反演输入）
        """
        if not self.last_state:
            return

        result: SimulationResult = self.last_state["simulation"]  # type: ignore[index]
        auto_receivers = self.last_state["auto_receivers"]  # type: ignore[index]
        Xi, Yi, Zi = self.last_state["grid"]  # type: ignore[index]

        out_dir = os.getcwd()
        
        # 1. 保存噪声分贝图 Lp_results.png
        png_path = os.path.join(out_dir, "Lp_results.png")
        pts_auto = np.array([[r[0], r[1]] for r in auto_receivers])
        plt.figure(figsize=(8, 4))
        Zi_plot = np.ma.masked_invalid(Zi)
        contour = plt.contourf(
            Xi,
            Yi,
            Zi_plot,
            levels=self.current_levels,
            cmap=self.cmap,
            norm=self.current_norm,
            extend="max",
        )
        finite_vals = Zi_plot.compressed()
        if finite_vals.size > 1 and not self.uniform_field:
            line_levels = np.linspace(finite_vals.min(), finite_vals.max(), self.contour_line_count)
            line_levels = np.unique(np.round(line_levels, 2))
            plt.contour(Xi, Yi, Zi_plot, levels=line_levels, colors="black", linewidths=0.3, alpha=0.7)

        ax = plt.gca()
        for poly in self.building_polygons:
            patch = MplPolygon(poly, facecolor="white", edgecolor="black", linewidth=1.0, zorder=5)
            ax.add_patch(patch)

        if self.export_show_receivers:
            plt.scatter(pts_auto[:, 0], pts_auto[:, 1], c="white", edgecolor="black", s=10, alpha=0.5)
        
        sensitive_state = self.last_state.get("sensitive")
        sens_points_for_plot = None
        sens_csv = None
        
        # 2. 保存敏感点 CSV（用于反演输入）
        if sensitive_state:
            sens_points = sensitive_state.get("points", [])
            sens_values = sensitive_state.get("values", [])
            if sens_points and sens_values:
                sens_points_for_plot = sens_points
                sens_receivers = [
                    np.array([pt[0], pt[1], sensitive_state.get("height", self.auto_grid_height)], dtype=float)
                    for pt in sens_points
                ]
                df_sens = laeq_dataframe(sens_receivers, sens_values)
                sens_csv = os.path.join(out_dir, "sensitive_points.csv")
                df_sens.to_csv(sens_csv, index=False)
                self._debug("已写出敏感点 CSV（用于反演输入）：", sens_csv)
        
        # 绘制敏感点（包括数值标注）
        self._draw_overlays(ax, sensitive_points=sens_points_for_plot)
        # 在PNG中额外标注敏感点数值（确保显示）
        if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
            try:
                pts_state = list(sensitive_state["points"])
                vals_state = list(sensitive_state["values"])
                self._debug(f"[PNG保存] 准备标注 {len(pts_state)} 个敏感点的数值")
                for (x_pt, y_pt), val in zip(pts_state, vals_state):
                    ax.text(
                        float(x_pt),
                        float(y_pt) + 2.0,  # 稍微上移，避免与点重叠
                        f"{float(val):.2f} dB",
                        fontsize=9,
                        color="black",
                        ha="center",
                        va="bottom",
                        zorder=8,
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            fc="white",
                            ec="gray",
                            alpha=0.8,
                        ),
                    )
                self._debug(f"[PNG保存] 成功标注 {len(pts_state)} 个敏感点的数值")
            except Exception as exc:
                self._debug(f"[PNG保存] 标注敏感点数值失败：{exc}")
                import traceback
                self._debug(traceback.format_exc())
        
        plt.colorbar(
            contour,
            boundaries=self.current_levels,
            ticks=self.current_levels,
            spacing="proportional",
            label="LAeq（分贝）",
        )
        plt.title("工厂边界噪声等值线图（A 加权）")
        plt.xlabel("X 方向（米）")
        plt.ylabel("Y 方向（米）")
        plt.savefig(png_path, dpi=200)
        plt.close()
        self._debug("已保存噪声分贝图：", png_path)

        # 3. 保存仿真参数配置 JSON（用于下次直接加载）
        scene_state_path = os.path.join(out_dir, "simulation_config.json")
        self._write_scene_state(scene_state_path)
        self._debug("已保存仿真配置：", scene_state_path)

        outputs = {
            "png": png_path,
            "config": scene_state_path,
            "sensitive_csv": sens_csv,
        }

        saved_files = [png_path, scene_state_path]
        if sens_csv:
            saved_files.append(sens_csv)
        self.lbl_info.setText(f"已保存：{', '.join([os.path.basename(f) for f in saved_files])}")

        self.last_outputs = outputs

    def export_noise_map(self):
        """导出噪声分贝图（PNG格式）"""
        if not self.last_state:
            self.lbl_info.setText("当前无可导出的结果，请先运行仿真")
            return

        path, _ = QFileDialog.getSaveFileName(self, "保存噪声分贝图", "Lp_results.png", "PNG 文件 (*.png)")
        if not path:
            return

        result: SimulationResult = self.last_state["simulation"]  # type: ignore[index]
        auto_receivers = self.last_state["auto_receivers"]  # type: ignore[index]
        Xi, Yi, Zi = self.last_state["grid"]  # type: ignore[index]

        png_path = path
        pts_auto = np.array([[r[0], r[1]] for r in auto_receivers])
        plt.figure(figsize=(8, 4))
        Zi_plot = np.ma.masked_invalid(Zi)
        contour = plt.contourf(
            Xi,
            Yi,
            Zi_plot,
            levels=self.current_levels,
            cmap=self.cmap,
            norm=self.current_norm,
            extend="max",
        )
        finite_vals = Zi_plot.compressed()
        if finite_vals.size > 1 and not self.uniform_field:
            line_levels = np.linspace(finite_vals.min(), finite_vals.max(), self.contour_line_count)
            line_levels = np.unique(np.round(line_levels, 2))
            plt.contour(Xi, Yi, Zi_plot, levels=line_levels, colors="black", linewidths=0.3, alpha=0.7)

        ax = plt.gca()
        for poly in self.building_polygons:
            patch = MplPolygon(poly, facecolor="white", edgecolor="black", linewidth=1.0, zorder=5)
            ax.add_patch(patch)

        if self.export_show_receivers:
            plt.scatter(pts_auto[:, 0], pts_auto[:, 1], c="white", edgecolor="black", s=10, alpha=0.5)
        
        sensitive_state = self.last_state.get("sensitive")
        sens_points_for_plot = sensitive_state.get("points") if sensitive_state else None
        self._draw_overlays(ax, sensitive_points=sens_points_for_plot)
        # 在PNG中额外标注敏感点数值（确保显示）
        if sensitive_state and sensitive_state.get("points") and sensitive_state.get("values"):
            try:
                pts_state = list(sensitive_state["points"])
                vals_state = list(sensitive_state["values"])
                self._debug(f"[导出PNG] 准备标注 {len(pts_state)} 个敏感点的数值")
                for (x_pt, y_pt), val in zip(pts_state, vals_state):
                    ax.text(
                        float(x_pt),
                        float(y_pt) + 2.0,  # 稍微上移，避免与点重叠
                        f"{float(val):.2f} dB",
                        fontsize=9,
                        color="black",
                        ha="center",
                        va="bottom",
                        zorder=8,
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            fc="white",
                            ec="gray",
                            alpha=0.8,
                        ),
                    )
                self._debug(f"[导出PNG] 成功标注 {len(pts_state)} 个敏感点的数值")
            except Exception as exc:
                self._debug(f"[导出PNG] 标注敏感点数值失败：{exc}")
                import traceback
                self._debug(traceback.format_exc())
        plt.colorbar(
            contour,
            boundaries=self.current_levels,
            ticks=self.current_levels,
            spacing="proportional",
            label="LAeq（分贝）",
        )
        plt.title("工厂边界噪声等值线图（A 加权）")
        plt.xlabel("X 方向（米）")
        plt.ylabel("Y 方向（米）")
        plt.savefig(png_path, dpi=200)
        plt.close()

        self.lbl_info.setText(f"已导出噪声分贝图：{os.path.basename(png_path)}")
        QMessageBox.information(self, "导出成功", f"噪声分贝图已保存到：\n{png_path}")


class SourcePropertyDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: ESMGui,
        *,
        presets: Dict[str, Dict[str, float]],
        band_centers: np.ndarray,
        position: Tuple[float, float],
        existing: Optional[Dict[str, object]] = None,
        default_name: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("声源参数配置")
        self.presets = presets
        self.band_centers = band_centers
        self.position = position
        self.spectrum: Optional[np.ndarray] = None
        self.csv_path: Optional[str] = None
        self.loaded_custom_spectrum = False

        layout = QVBoxLayout()
        form_name = QHBoxLayout()
        form_name.addWidget(QLabel("名称："))
        self.edit_name = QLineEdit()
        form_name.addWidget(self.edit_name)
        layout.addLayout(form_name)

        form_type = QHBoxLayout()
        form_type.addWidget(QLabel("类型："))
        self.combo_type = QComboBox()
        # 按 category 分组显示变压器
        transformer_presets = []
        other_presets = []
        for key, preset_data in presets.items():
            if preset_data.get("category") == "transformer":
                voltage = preset_data.get("voltage_kv", 0)
                capacity = preset_data.get("capacity_mva", 0)
                display_name = f"{key}"
                transformer_presets.append((display_name, key))
            else:
                other_presets.append((key, key))
        # 先添加变压器（按电压和容量排序）
        transformer_presets.sort(key=lambda x: (presets[x[1]].get("voltage_kv", 0), presets[x[1]].get("capacity_mva", 0)))
        for display_name, key in transformer_presets:
            self.combo_type.addItem(display_name, key)
        # 添加分隔符（如果有变压器和其他类型）
        if transformer_presets and other_presets:
            self.combo_type.insertSeparator(len(transformer_presets))
        # 添加其他类型
        for display_name, key in other_presets:
            self.combo_type.addItem(display_name, key)
        form_type.addWidget(self.combo_type)
        layout.addLayout(form_type)
        
        # 显示选中预设的描述（当前隐藏，小字说明不再显示）
        self.lbl_description = QLabel("")
        self.lbl_description.setWordWrap(True)
        self.lbl_description.setStyleSheet("color: gray; font-size: 9pt;")
        layout.addWidget(self.lbl_description)
        # 默认隐藏小字说明
        self.lbl_description.setVisible(False)

        self.spin_lw = QDoubleSpinBox()
        # 默认范围，稍后根据预设类型动态调整
        self.spin_lw.setRange(40.0, 150.0)
        self.spin_lw.setSuffix(" dB")
        self.spin_lw.setSingleStep(1.0)
        # 存储当前的允许范围（用于验证）
        self.lw_min_allowed = 40.0
        self.lw_max_allowed = 150.0
        # 标记自定义范围是否已设置
        self._custom_range_set = False
        # Lw 标签
        self.lbl_lw = QLabel("整体声功率级 (Lw)：")
        layout.addWidget(self.lbl_lw)
        layout.addWidget(self.spin_lw)
        # 在数值下面单独显示允许范围
        self.lbl_lw_range = QLabel("")
        self.lbl_lw_range.setStyleSheet("color: gray; font-size: 12pt;")
        layout.addWidget(self.lbl_lw_range)
        # 连接值改变信号，检查是否在允许范围内
        self.spin_lw.valueChanged.connect(self._on_lw_value_changed)
        
        # 为自定义类型添加手动设置允许范围的控件
        self.lw_range_container = QWidget()
        self.lw_range_layout = QHBoxLayout()
        self.lw_range_container.setLayout(self.lw_range_layout)
        self.lw_range_container.setVisible(False)  # 默认隐藏，只在自定义类型时显示
        
        self.lbl_lw_min = QLabel("允许范围下限 (Lw_min)：")
        self.spin_lw_min = QDoubleSpinBox()
        self.spin_lw_min.setRange(40.0, 150.0)
        self.spin_lw_min.setSuffix(" dB")
        self.spin_lw_min.setSingleStep(1.0)
        self.spin_lw_min.setValue(85.0)
        
        self.lbl_lw_max = QLabel("允许范围上限 (Lw_max)：")
        self.spin_lw_max = QDoubleSpinBox()
        self.spin_lw_max.setRange(40.0, 150.0)
        self.spin_lw_max.setSuffix(" dB")
        self.spin_lw_max.setSingleStep(1.0)
        self.spin_lw_max.setValue(95.0)
        
        # 连接信号，当范围改变时更新允许范围
        self.spin_lw_min.valueChanged.connect(self._on_range_changed)
        self.spin_lw_max.valueChanged.connect(self._on_range_changed)
        
        self.lw_range_layout.addWidget(self.lbl_lw_min)
        self.lw_range_layout.addWidget(self.spin_lw_min)
        self.lw_range_layout.addWidget(self.lbl_lw_max)
        self.lw_range_layout.addWidget(self.spin_lw_max)
        self.lw_range_layout.addStretch()
        
        layout.addWidget(self.lw_range_container) 


        self.spin_q = QDoubleSpinBox()
        self.spin_q.setRange(0.1, 10.0)
        self.spin_q.setSingleStep(0.1)
        layout.addWidget(QLabel("指向性系数 Q："))
        layout.addWidget(self.spin_q)

        self.spin_height = QDoubleSpinBox()
        self.spin_height.setRange(0.1, 50.0)
        self.spin_height.setSingleStep(0.1)
        self.spin_height.setSuffix(" m")
        layout.addWidget(QLabel("安装高度 (m)："))
        layout.addWidget(self.spin_height)

        self.spin_indoor = QDoubleSpinBox()
        self.spin_indoor.setRange(0.0, 40.0)
        self.spin_indoor.setSingleStep(0.5)
        self.spin_indoor.setSuffix(" dB")
        layout.addWidget(QLabel("室内附加衰减 (dB)："))
        layout.addWidget(self.spin_indoor)

        self.btn_load_csv = QPushButton("加载频谱 CSV")
        self.btn_load_csv.clicked.connect(self._load_csv)
        layout.addWidget(self.btn_load_csv)
        self.lbl_csv = QLabel("未加载频谱文件，将使用平坦谱（支持 1/1 或 1/3 倍频程 CSV，自动插值到当前频带设置）。")
        self.lbl_csv.setWordWrap(True)
        layout.addWidget(self.lbl_csv)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        self.setLayout(layout)

        self.loaded_custom_spectrum = False

        if existing:
            self.edit_name.setText(existing.get("name", "声源"))
            type_name = existing.get("type", "自定义")
            # 查找匹配的项（可能是显示名称或实际 key）
            idx = self.combo_type.findData(type_name)
            if idx < 0:
                # 尝试按文本匹配
                idx = self.combo_type.findText(type_name)
            if idx >= 0:
                self.combo_type.setCurrentIndex(idx)
                # 应用预设以设置允许范围
                type_key = self.combo_type.itemData(idx)
                if type_key:
                    self._apply_preset(type_key)
            else:
                # 如果找不到，尝试匹配变压器型号
                meta = existing.get("meta", {})
                if meta.get("voltage_kv") and meta.get("capacity_mva"):
                    for i in range(self.combo_type.count()):
                        key = self.combo_type.itemData(i)
                        if key and key in self.presets:
                            p = self.presets[key]
                            if (p.get("voltage_kv") == meta.get("voltage_kv") and 
                                p.get("capacity_mva") == meta.get("capacity_mva")):
                                self.combo_type.setCurrentIndex(i)
                                # 应用预设以设置允许范围
                                self._apply_preset(key)
                                break
            # 如果找不到匹配的类型，可能是自定义类型，使用meta中的Lw_min/Lw_max（如果存在）
            meta = existing.get("meta", {})
            # 检查是否是自定义类型
            if idx < 0 or (idx >= 0 and (self.combo_type.itemData(idx) is None or self.combo_type.itemData(idx) not in self.presets)):
                # 是自定义类型，显示手动设置允许范围的控件
                self.lw_range_container.setVisible(True)
                if "Lw_min" in meta:
                    self.spin_lw_min.setValue(float(meta["Lw_min"]))
                    self._custom_range_set = True
                if "Lw_max" in meta:
                    self.spin_lw_max.setValue(float(meta["Lw_max"]))
                    self._custom_range_set = True
                # 如果meta中没有范围，使用当前Lw值±10 dB
                if "Lw_min" not in meta or "Lw_max" not in meta:
                    current_lw = float(existing.get("meta", {}).get("Lw", self.spin_lw.value()))
                    if "Lw_min" not in meta:
                        self.spin_lw_min.setValue(max(40.0, current_lw - 10.0))
                    if "Lw_max" not in meta:
                        self.spin_lw_max.setValue(min(150.0, current_lw + 10.0))
                # 更新允许范围
                self.lw_min_allowed = self.spin_lw_min.value()
                self.lw_max_allowed = self.spin_lw_max.value()
                self.lbl_lw_range.setText(f"允许范围：[{self.lw_min_allowed:.1f}, {self.lw_max_allowed:.1f}] dB（手动设置）")
            elif "Lw_min" in meta or "Lw_max" in meta:
                # 有预设类型但meta中有范围信息（可能是之前手动设置的），隐藏手动设置控件
                self.lw_range_container.setVisible(False)
                lw_min = float(meta.get("Lw_min", 40.0))
                lw_max = float(meta.get("Lw_max", 150.0))
                self.lw_min_allowed = lw_min
                self.lw_max_allowed = lw_max
                self.spin_lw.blockSignals(True)
                self.spin_lw.setRange(max(40.0, lw_min - 10.0), min(150.0, lw_max + 10.0))
                self.lbl_lw_range.setText(f"允许范围：[{lw_min:.1f}, {lw_max:.1f}] dB")
                self.spin_lw.blockSignals(False)
            # 设置Lw值（在允许范围设置之后）
            existing_lw = float(existing.get("meta", {}).get("Lw", self.spin_lw.value()))
            # 如果现有值超出允许范围，显示警告并调整
            if existing_lw < self.lw_min_allowed:
                QMessageBox.warning(
                    self,
                    "超出允许范围",
                    f"当前声功率级 {existing_lw:.1f} dB 低于允许范围下限 {self.lw_min_allowed:.1f} dB。\n\n"
                    f"已自动调整为允许范围的下限值。"
                )
                existing_lw = self.lw_min_allowed
            elif existing_lw > self.lw_max_allowed:
                QMessageBox.warning(
                    self,
                    "超出允许范围",
                    f"当前声功率级 {existing_lw:.1f} dB 高于允许范围上限 {self.lw_max_allowed:.1f} dB。\n\n"
                    f"已自动调整为允许范围的上限值。"
                )
                existing_lw = self.lw_max_allowed
            self.spin_lw.blockSignals(True)
            self.spin_lw.setValue(existing_lw)
            self.spin_lw.blockSignals(False)
            self.spin_q.setValue(float(existing.get("Q", 1.0)))
            self.spin_height.setValue(float(existing["pos"][2]))
            self.spin_indoor.setValue(float(existing.get("meta", {}).get("indoor_loss_dB", 0.0)))
            self.spectrum = np.array(existing["spectrum"], dtype=float)
            self.loaded_custom_spectrum = True
            if meta.get("csv_path"):
                self.csv_path = meta["csv_path"]
                self.lbl_csv.setText(f"已加载：{os.path.basename(self.csv_path)}")
                self.loaded_custom_spectrum = True
        else:
            self.edit_name.setText(default_name or "声源")
            self.combo_type.setCurrentIndex(0)
            # 获取当前选中项的 key
            idx = self.combo_type.currentIndex()
            if idx >= 0:
                type_key = self.combo_type.itemData(idx)
                if not type_key:
                    type_key = self.combo_type.currentText().split(" (")[0] if " (" in self.combo_type.currentText() else self.combo_type.currentText()
                # 检查是否是自定义类型
                if type_key and type_key in self.presets:
                    self._apply_preset(type_key)
                else:
                    # 自定义类型，显示手动设置允许范围的控件
                    self.lw_range_container.setVisible(True)
                    current_lw = self.spin_lw.value()
                    self.spin_lw_min.setValue(max(40.0, current_lw - 10.0))
                    self.spin_lw_max.setValue(min(150.0, current_lw + 10.0))
                    self.lw_min_allowed = self.spin_lw_min.value()
                    self.lw_max_allowed = self.spin_lw_max.value()
                    self.lbl_lw_range.setText(f"允许范围：[{self.lw_min_allowed:.1f}, {self.lw_max_allowed:.1f}] dB（手动设置）")

        self.combo_type.currentTextChanged.connect(self._on_type_changed)

    def _on_lw_value_changed(self, value: float) -> None:
        """当Lw值改变时，检查是否在允许范围内"""
        if value < self.lw_min_allowed:
            QMessageBox.warning(
                self,
                "超出允许范围",
                f"声功率级 {value:.1f} dB 低于允许范围下限 {self.lw_min_allowed:.1f} dB。\n\n"
                f"已自动调整为允许范围的下限值。"
            )
            self.spin_lw.blockSignals(True)
            self.spin_lw.setValue(self.lw_min_allowed)
            self.spin_lw.blockSignals(False)
        elif value > self.lw_max_allowed:
            QMessageBox.warning(
                self,
                "超出允许范围",
                f"声功率级 {value:.1f} dB 高于允许范围上限 {self.lw_max_allowed:.1f} dB。\n\n"
                f"已自动调整为允许范围的上限值。"
            )
            self.spin_lw.blockSignals(True)
            self.spin_lw.setValue(self.lw_max_allowed)
            self.spin_lw.blockSignals(False)
    
    def _on_range_changed(self) -> None:
        """当允许范围改变时，更新允许范围并检查当前Lw值"""
        lw_min = self.spin_lw_min.value()
        lw_max = self.spin_lw_max.value()
        # 确保下限不大于上限
        if lw_min > lw_max:
            if self.sender() == self.spin_lw_min:
                self.spin_lw_min.blockSignals(True)
                self.spin_lw_min.setValue(lw_max)
                self.spin_lw_min.blockSignals(False)
                lw_min = lw_max
            else:
                self.spin_lw_max.blockSignals(True)
                self.spin_lw_max.setValue(lw_min)
                self.spin_lw_max.blockSignals(False)
                lw_max = lw_min
        # 更新允许范围
        self.lw_min_allowed = lw_min
        self.lw_max_allowed = lw_max
        # 更新显示
        self.lbl_lw_range.setText(f"允许范围：[{lw_min:.1f}, {lw_max:.1f}] dB（手动设置）")
        # 检查当前Lw值是否在范围内
        current_lw = self.spin_lw.value()
        if current_lw < lw_min:
            self.spin_lw.blockSignals(True)
            self.spin_lw.setValue(lw_min)
            self.spin_lw.blockSignals(False)
        elif current_lw > lw_max:
            self.spin_lw.blockSignals(True)
            self.spin_lw.setValue(lw_max)
            self.spin_lw.blockSignals(False)

    def _on_type_changed(self, display_text: str) -> None:
        """当类型选择改变时，应用预设并更新描述"""
        idx = self.combo_type.currentIndex()
        if idx < 0:
            return
        type_key = self.combo_type.itemData(idx)
        if not type_key:
            # 如果没有 data，尝试从文本中提取
            type_key = display_text.split(" (")[0] if " (" in display_text else display_text
        
        # 检查是否是预设类型
        if type_key and type_key in self.presets:
            # 是预设类型，应用预设（会隐藏手动设置控件）
            self._apply_preset(type_key)
        else:
            # 是自定义类型，显示手动设置允许范围的控件
            self.lw_range_container.setVisible(True)
            current_lw = self.spin_lw.value()
            # 如果还没有设置过，使用当前Lw值±10 dB
            if not self._custom_range_set:
                self.spin_lw_min.setValue(max(40.0, current_lw - 10.0))
                self.spin_lw_max.setValue(min(150.0, current_lw + 10.0))
            # 更新允许范围
            self.lw_min_allowed = self.spin_lw_min.value()
            self.lw_max_allowed = self.spin_lw_max.value()
            self.lbl_lw_range.setText(f"允许范围：[{self.lw_min_allowed:.1f}, {self.lw_max_allowed:.1f}] dB（手动设置）")
    
    def _apply_preset(self, type_key: str) -> None:
        self.loaded_custom_spectrum = False
        if type_key in self.presets:
            preset = self.presets[type_key]
            # 根据预设设置 Lw 范围和默认值
            lw_default = float(preset.get("Lw", 90.0))
            lw_min = float(preset.get("Lw_min", lw_default - 5.0))
            lw_max = float(preset.get("Lw_max", lw_default + 5.0))
            # 确保范围合理
            if lw_min > lw_max:
                lw_min, lw_max = lw_max - 5.0, lw_max + 5.0
            # 更新允许范围（用于验证）
            self.lw_min_allowed = lw_min
            self.lw_max_allowed = lw_max
            # 设置SpinBox的范围（允许用户输入的范围）
            # 但实际验证时使用允许范围
            self.spin_lw.blockSignals(True)
            self.spin_lw.setRange(max(40.0, lw_min - 10.0), min(150.0, lw_max + 10.0))  # 扩大输入范围以便显示警告
            # 如果当前值超出允许范围，自动调整
            current_value = self.spin_lw.value()
            if current_value < lw_min:
                self.spin_lw.setValue(lw_min)
            elif current_value > lw_max:
                self.spin_lw.setValue(lw_max)
            else:
                self.spin_lw.setValue(lw_default)
            self.spin_lw.blockSignals(False)
            # 在功率数值下面显示允许范围
            self.lbl_lw.setText("整体声功率级 (Lw)：")
            self.lbl_lw_range.setText(f"允许范围：[{lw_min:.1f}, {lw_max:.1f}] dB")
            self.spin_q.setValue(float(preset.get("Q", 1.0)))
            self.spin_height.setValue(float(preset.get("height", 1.5)))
            self.spin_indoor.setValue(float(preset.get("indoor_loss_dB", 0.0)))
            # 小字描述不再使用
            self.lbl_description.setText("")
            if not self.loaded_custom_spectrum:
                spec = preset.get("spectrum")
                if isinstance(spec, list) and len(spec) == len(self.band_centers):
                    self.spectrum = np.asarray(spec, dtype=float)
                else:
                    self.spectrum = None
        else:
            # 如果是自定义类型，显示手动设置允许范围的控件
            # 检查是否是"自定义"类型
            current_text = self.combo_type.currentText()
            if "自定义" in current_text or type_key is None or type_key not in self.presets:
                # 显示手动设置允许范围的控件
                self.lw_range_container.setVisible(True)
                # 如果已有值，使用已有值；否则使用当前Lw值±10 dB
                current_lw = self.spin_lw.value()
                if not hasattr(self, '_custom_range_set') or not self._custom_range_set:
                    self.spin_lw_min.setValue(max(40.0, current_lw - 10.0))
                    self.spin_lw_max.setValue(min(150.0, current_lw + 10.0))
                    self._custom_range_set = False
                # 更新允许范围
                self.lw_min_allowed = self.spin_lw_min.value()
                self.lw_max_allowed = self.spin_lw_max.value()
                self.lbl_lw_range.setText(f"允许范围：[{self.lw_min_allowed:.1f}, {self.lw_max_allowed:.1f}] dB（手动设置）")
            else:
                # 隐藏手动设置控件
                self.lw_range_container.setVisible(False)
                # 使用默认范围
                self.lw_min_allowed = 40.0
                self.lw_max_allowed = 150.0
                self.lbl_lw_range.setText("允许范围：[40.0, 150.0] dB（默认）")

    def _load_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 1/3 倍频程 CSV", "", "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            self.spectrum = load_spectrum_csv(path, self.band_centers)
            self.csv_path = path
            self.lbl_csv.setText(f"已加载：{os.path.basename(path)}")
            self.loaded_custom_spectrum = True
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "加载失败", f"无法读取 CSV：\n{exc}")

    def accept(self) -> None:
        """重写accept方法，在确认前验证Lw值是否在允许范围内"""
        current_lw = self.spin_lw.value()
        if current_lw < self.lw_min_allowed:
            QMessageBox.warning(
                self,
                "超出允许范围",
                f"声功率级 {current_lw:.1f} dB 低于允许范围下限 {self.lw_min_allowed:.1f} dB。\n\n"
                f"请将值调整为允许范围内。"
            )
            self.spin_lw.setFocus()
            return
        elif current_lw > self.lw_max_allowed:
            QMessageBox.warning(
                self,
                "超出允许范围",
                f"声功率级 {current_lw:.1f} dB 高于允许范围上限 {self.lw_max_allowed:.1f} dB。\n\n"
                f"请将值调整为允许范围内。"
            )
            self.spin_lw.setFocus()
            return
        # 如果值在允许范围内，调用父类的accept方法
        super().accept()

    def get_source_data(self) -> Dict[str, object]:
        data = {
            "name": self.edit_name.text().strip() or "声源",
            "type": self.combo_type.currentText(),
            "Lw": float(self.spin_lw.value()),
            "Q": float(self.spin_q.value()),
            "height": float(self.spin_height.value()),
            "csv_path": self.csv_path,
            "indoor_loss_dB": float(self.spin_indoor.value()),
        }
        # 将预设中的附加信息写入 meta，供后续先验约束使用
        idx = self.combo_type.currentIndex()
        type_key = self.combo_type.itemData(idx) if idx >= 0 else None
        meta: Dict[str, object] = {
            "Lw": data["Lw"],
            "indoor_loss_dB": data["indoor_loss_dB"],
        }
        if type_key and type_key in self.presets:
            p = self.presets[type_key]
            if "Lw_min" in p:
                meta["Lw_min"] = float(p["Lw_min"])
            if "Lw_max" in p:
                meta["Lw_max"] = float(p["Lw_max"])
            if p.get("category") == "transformer":
                meta["category"] = "transformer"
                if "voltage_kv" in p:
                    meta["voltage_kv"] = p["voltage_kv"]
                if "capacity_mva" in p:
                    meta["capacity_mva"] = p["capacity_mva"]
        else:
            # 如果是自定义类型，从手动设置的控件中读取允许范围
            if self.lw_range_container.isVisible():
                meta["Lw_min"] = float(self.spin_lw_min.value())
                meta["Lw_max"] = float(self.spin_lw_max.value())
                # 确保范围合理
                if meta["Lw_min"] > meta["Lw_max"]:
                    meta["Lw_min"], meta["Lw_max"] = meta["Lw_max"], meta["Lw_min"]
        
        # 确保所有声源都有允许范围（如果没有，基于当前Lw值设置默认范围）
        if "Lw_min" not in meta or "Lw_max" not in meta:
            current_lw = data["Lw"]
            if "Lw_min" not in meta:
                meta["Lw_min"] = max(40.0, current_lw - 10.0)  # 至少40 dB
            if "Lw_max" not in meta:
                meta["Lw_max"] = min(150.0, current_lw + 10.0)  # 最多150 dB
            # 确保范围合理
            if meta["Lw_min"] >= meta["Lw_max"]:
                meta["Lw_min"] = max(40.0, current_lw - 10.0)
                meta["Lw_max"] = min(150.0, current_lw + 10.0)
        
        data["meta"] = meta
        if self.spectrum is None:
            data["spectrum"] = flat_spectrum_from_overall(data["Lw"], self.band_centers)
        else:
            data["spectrum"] = np.asarray(self.spectrum, dtype=float)
        return data

def main():
    app = QApplication(sys.argv)
    win = ESMGui()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
