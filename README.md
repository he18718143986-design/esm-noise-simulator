# ESM Noise Simulator / 基于等效源法的厂界噪声仿真软件

> ISO 9613-2 equivalent-source-method (ESM) desktop simulator for factory-boundary
> noise: multi-source propagation, building/barrier diffraction, ground effects,
> atmospheric absorption, sensitive-point assessment, and iterative source-strength
> inversion from field measurements.
>
> 基于 ISO 9613-2 等效源模型的厂界噪声仿真桌面软件，支持多声源传播、建筑/屏障衍射、
> 地面效应、大气吸收、敏感点评估，以及基于实测数据的迭代源强反演。

---

## Highlights / 项目亮点

- **Standards-based acoustics / 标准声学模型**：third-octave-band propagation per
  ISO 9613-2 — atmospheric absorption, ground effect, barrier diffraction, transfer
  matrix, and A-weighted LAeq aggregation.
- **Interactive PyQt6 GUI / 交互式界面**：draw sources on a 2D plant layout, load OBJ
  building models, run simulations, visualize noise contours, manage sensitive points.
- **Source-strength inversion / 源强反演**：iterative weighted least-squares optimization
  calibrated against CSV measurement data.
- **Scene persistence / 场景持久化**：export/import simulation configs (JSON), noise
  contour maps (PNG), and sensitive-point results (CSV).
- **Preset library / 预设库**：transformer and material presets in `presets.json`,
  aligned with GB/T and IEC references.

## Architecture / 模块结构

| File | Role |
|---|---|
| `esm_iso_core.py` | Core acoustics engine: bands, attenuation models, transfer matrix, field interpolation, iterative inversion. 核心计算库。 |
| `gui_esm.py` | PyQt6 GUI: layout canvas, tabs (sources / buildings / environment / sensitive points), export & undo stack. 交互界面。 |
| `building_footprint.py` | Extract 2D building footprints and heights from Wavefront OBJ models. OBJ 建筑轮廓提取。 |
| `presets.json` | Reusable source & material parameter presets. 声源与材料预设。 |

```
User / GUI (gui_esm.py)
    ↓ scene config, sources, buildings, receivers
esm_iso_core.py  —  ISO 9613-2 propagation + inversion
    ↑ building footprints
building_footprint.py  —  OBJ → 2D polygons
```

## Quick start / 快速开始

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python gui_esm.py
```

Minimum core deps if you prefer a lighter install:

```bash
pip install numpy scipy pandas matplotlib pyqt6 trimesh shapely
```

## Typical workflow / 典型流程

1. Load an OBJ building model (optional) or draw sources by clicking the canvas.
2. Configure environment (ground type, temperature, humidity, C_met) and frequency bands.
3. Add sensitive points (auto grid / manual / CSV import).
4. **Run simulation** → LAeq contour map on canvas.
5. Load measurement CSV → **Iterative source optimization** to calibrate Lw.
6. Export PNG contour map, sensitive-point CSV, and JSON scene config.

（加载 OBJ 建筑 → 配置环境与敏感点 → 运行仿真 → 可选加载实测数据反演源强 → 导出结果。）

## GUI overview / 界面概览

- **Left canvas**：plant layout (meters), building footprints, noise contours, sensitive points.
- **Right toolbar**：run simulation · optimize sources · load OBJ/CSV · export PNG/CSV/JSON · undo/redo.
- **Tabs**：Sources · Buildings/Barriers · Environment · Sensitive Points.

See the original Chinese user guide sections in commit history or contact the author for the full operator manual.

## Not included / 未包含项

Large deliverables (sample OBJ models, result images, client reports) are excluded via
`.gitignore`. Bring your own `.obj` building models and `.csv` measurement data.

（示例模型、结果图、交付文档等大文件未纳入仓库，请自备 OBJ 与 CSV 数据。）

## Tech stack / 技术栈

`Python 3.8+` · `PyQt6` · `NumPy` · `SciPy` · `pandas` · `matplotlib` · `trimesh` · `shapely` · `rasterio` (optional)

## License

[MIT](LICENSE)
