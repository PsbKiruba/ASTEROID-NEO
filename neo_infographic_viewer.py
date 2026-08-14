#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import asteroid_neo as neo

try:
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
    from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QFont, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF, QRadialGradient
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHeaderView,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSplitter,
        QStyle,
        QStyleFactory,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QToolBar,
        QToolButton,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except Exception:
    try:
        from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, pyqtSignal as Signal
        from PyQt6.QtGui import QAction, QBrush, QColor, QDesktopServices, QFont, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF, QRadialGradient
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QFileDialog,
            QFrame,
            QGridLayout,
            QHeaderView,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QScrollArea,
            QSizePolicy,
            QSlider,
            QSplitter,
            QStyle,
            QStyleFactory,
            QTabWidget,
            QTableWidget,
            QTableWidgetItem,
            QToolBar,
            QToolButton,
            QTreeWidget,
            QTreeWidgetItem,
            QVBoxLayout,
            QWidget,
        )
    except Exception as exc:  # pragma: no cover - import-time user guidance
        raise SystemExit(
            "This viewer needs a Qt6 Python binding. Install one with "
            "`python -m pip install PySide6` or `python -m pip install PyQt6`. "
            f"Import error: {exc}"
        ) from exc


AU_KM = 149_597_870.7
DEFAULT_BUNDLE = Path("outputs/predictor_3x_samples")
FIXTURE_BUNDLE = Path(__file__).resolve().parent / "tests" / "fixtures" / "dense_bundle"
EARTH_RADIUS_KM = 6_378.137
LUNAR_DISTANCE_KM = 384_400.0
_SPICE_CACHE: dict[tuple[int, float, float, int, str, str], tuple[np.ndarray, np.ndarray, str]] = {}
_SPICE_KERNELS_LOADED = False


@dataclass(frozen=True)
class Anchor:
    label: str
    jd: float
    cad_distance_km: float
    integrated_minus_cad_km: float
    horizons_minus_cad_km: float
    sample_offset_hours: float
    nearest_index: int


@dataclass(frozen=True)
class RunData:
    bundle: Path
    report: dict[str, Any]
    jd: np.ndarray
    calendar: list[str]
    horizons_dist_au: np.ndarray
    integrated_dist_au: np.ndarray
    residual_km: np.ndarray
    pos_au: np.ndarray
    vel_au_d: np.ndarray
    gi_log: np.ndarray
    oi_log: np.ndarray
    anchors: list[Anchor]
    earth_pos_au: np.ndarray
    sun_pos_au: np.ndarray
    earth_fixed_au: np.ndarray
    earth_source: str
    earth_range_consistency_km: float
    figures: tuple[Path, ...]
    close_index: int

    @property
    def speed_km_s(self) -> np.ndarray:
        return np.linalg.norm(self.vel_au_d, axis=1) * AU_KM / 86_400.0

    @property
    def range_rate_km_s(self) -> np.ndarray:
        seconds = self.jd * 86_400.0
        return np.gradient(self.integrated_dist_au * AU_KM, seconds)

    @property
    def tier_label(self) -> str:
        diagnostics = self.report.get("dynamics", {}).get("numerical_diagnostics", {})
        return str(
            diagnostics.get("forecast_tier_label")
            or diagnostics.get("forecast_tier")
            or self.bundle.name
        )

    @property
    def object_name(self) -> str:
        return str(self.report.get("object", {}).get("fullname") or "Apophis")


def _to_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _short_date(text: str) -> str:
    parts = str(text).replace("A.D.", "").strip().split()
    return " ".join(parts[:2]) if len(parts) >= 2 else str(text)


def _fmt_km(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}{value / 1_000_000:.2f}M km"
    if value >= 10_000:
        return f"{sign}{value / 1_000:.1f}k km"
    if value >= 100:
        return f"{sign}{value:,.0f} km"
    return f"{sign}{value:.1f} km"


def _fmt_au(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.6f} au"


def _fmt_gate(value: Any) -> str:
    if value is True:
        return "accepted"
    if value is False:
        return "rejected"
    return "n/a"


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _state_convention(report: dict[str, Any]) -> tuple[str, str] | None:
    diagnostics = report.get("dynamics", {}).get("numerical_diagnostics", {})
    convention = diagnostics.get("integrated_state_convention") or {}
    frame_name = str(convention.get("state_frame") or "").strip().lower()
    origin_name = str(convention.get("state_origin") or "").strip().lower()
    if "ecliptic" in frame_name:
        spice_frame = "ECLIPJ2000"
    elif frame_name in {"j2000", "icrf", "j2000_equatorial"}:
        spice_frame = "J2000"
    else:
        return None
    if origin_name in {"ssb", "solar_system_barycenter", "solar system barycenter"}:
        observer = "SOLAR SYSTEM BARYCENTER"
    elif origin_name in {"sun", "heliocentric"}:
        observer = "SUN"
    else:
        return None
    return spice_frame, observer


def _spice_earth_sun_states(
    jd_tdb: np.ndarray,
    report: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Resolve Earth and Sun in the predictor's declared frame and origin."""
    convention = _state_convention(report)
    if convention is None:
        return None
    spice_frame, observer = convention
    key = (
        len(jd_tdb),
        round(float(jd_tdb[0]), 9),
        round(float(jd_tdb[-1]), 9),
        hash(np.asarray(jd_tdb, dtype=np.float64).tobytes()),
        spice_frame,
        observer,
    )
    if key in _SPICE_CACHE:
        return _SPICE_CACHE[key]

    kernel_root = Path(__file__).resolve().parent / "data" / "spice_kernels"
    leapseconds = kernel_root / "naif0012.tls"
    planetary = kernel_root / "de442s.bsp"
    if not leapseconds.exists() or not planetary.exists():
        return None
    try:
        import spiceypy as spice

        global _SPICE_KERNELS_LOADED
        if not _SPICE_KERNELS_LOADED:
            spice.furnsh(str(leapseconds))
            spice.furnsh(str(planetary))
            _SPICE_KERNELS_LOADED = True
        et = (np.asarray(jd_tdb, dtype=float) - 2_451_545.0) * 86_400.0
        earth_state, _ = spice.spkezr("EARTH", et, spice_frame, "NONE", observer)
        earth = np.asarray(earth_state, dtype=float)[:, :3] / AU_KM
        if observer == "SUN":
            sun = np.zeros_like(earth)
        else:
            sun_state, _ = spice.spkezr("SUN", et, spice_frame, "NONE", observer)
            sun = np.asarray(sun_state, dtype=float)[:, :3] / AU_KM
    except Exception:
        return None
    source = f"SPICE DE442s {observer} / {spice_frame} / TDB"
    result = (earth, sun, source)
    _SPICE_CACHE[key] = result
    return result


def load_run(bundle: Path) -> RunData:
    bundle = bundle.expanduser().resolve()
    report_path = bundle / "report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing required file: {report_path}")
    neo.validate_report_file(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    timeseries_path = bundle / "table_dynamical_integrator_timeseries.csv"
    neo.validate_csv_table(timeseries_path)
    rows = _load_csv_rows(timeseries_path)
    if len(rows) < 2:
        raise ValueError("Timeseries needs at least two samples for animation")

    jd = np.asarray([_to_float(row["jd_tdb"]) for row in rows], dtype=float)
    calendar = [row["calendar_tdb"] for row in rows]
    horizons_dist_au = np.asarray([_to_float(row["horizons_geocentric_distance_au"]) for row in rows], dtype=float)
    integrated_dist_au = np.asarray([_to_float(row["integrated_geocentric_distance_au"]) for row in rows], dtype=float)
    residual_km = np.asarray([_to_float(row["integrated_minus_horizons_km"]) for row in rows], dtype=float)
    pos_au = np.asarray(
        [
            [
                _to_float(row["integrated_helio_x_au"]),
                _to_float(row["integrated_helio_y_au"]),
                _to_float(row["integrated_helio_z_au"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    vel_au_d = np.asarray(
        [
            [
                _to_float(row["integrated_helio_vx_au_d"]),
                _to_float(row["integrated_helio_vy_au_d"]),
                _to_float(row["integrated_helio_vz_au_d"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    gi_log = np.asarray([_to_float(row["gi_log10_abs"]) for row in rows], dtype=float)
    oi_log = np.asarray([_to_float(row["oi_log10_abs"]) for row in rows], dtype=float)

    anchors: list[Anchor] = []
    anchor_path = bundle / "table_dynamical_integrator_anchor_validation.csv"
    if anchor_path.exists():
        neo.validate_csv_table(anchor_path)
        for row in _load_csv_rows(anchor_path):
            anchor_jd = _to_float(row.get("cad_jd_tdb"))
            nearest_index = int(np.argmin(np.abs(jd - anchor_jd))) if math.isfinite(anchor_jd) else 0
            anchors.append(
                Anchor(
                    label=str(row.get("cad_date_tdb") or "CAD anchor"),
                    jd=anchor_jd,
                    cad_distance_km=_to_float(row.get("cad_distance_km")),
                    integrated_minus_cad_km=_to_float(row.get("integrated_minus_cad_km")),
                    horizons_minus_cad_km=_to_float(row.get("horizons_interpolated_minus_cad_km")),
                    sample_offset_hours=_to_float(row.get("nearest_sample_offset_hours")),
                    nearest_index=nearest_index,
                )
            )

    if anchors:
        close_anchor = min(anchors, key=lambda item: item.cad_distance_km)
        close_index = int(close_anchor.nearest_index)
    else:
        close_index = int(np.argmin(integrated_dist_au))

    earth_columns = (
        "earth_helio_x_au",
        "earth_helio_y_au",
        "earth_helio_z_au",
    )
    has_earth_columns = bool(rows) and all(
        column in rows[0] for column in earth_columns
    )
    spice_states = _spice_earth_sun_states(jd, report)
    earth_range_consistency_km = float("nan")
    if has_earth_columns:
        earth_pos_au = np.asarray(
            [[_to_float(row[column]) for column in earth_columns] for row in rows],
            dtype=float,
        )
        sun_pos_au = (
            spice_states[1] if spice_states is not None else np.zeros_like(earth_pos_au)
        )
        earth_source = "propagated Earth ephemeris from predictor output"
    elif spice_states is not None:
        spice_earth, spice_sun, spice_source = spice_states
        consistency_km = (
            np.abs(np.linalg.norm(pos_au - spice_earth, axis=1) - integrated_dist_au)
            * AU_KM
        )
        finite = np.isfinite(consistency_km)
        earth_range_consistency_km = (
            float(np.nanmedian(consistency_km[finite])) if np.any(finite) else float("inf")
        )
        close_consistency_km = float(consistency_km[close_index])
        close_limit_km = max(
            25.0,
            float(integrated_dist_au[close_index]) * AU_KM * 0.01,
        )
        if earth_range_consistency_km <= 100.0 and close_consistency_km <= close_limit_km:
            earth_pos_au = spice_earth
            sun_pos_au = spice_sun
            earth_source = (
                f"{spice_source}; median range check "
                f"{earth_range_consistency_km:.3f} km"
            )
        else:
            spice_states = None
    if not has_earth_columns and spice_states is None:
        close_xy = np.asarray(pos_au[close_index, :2], dtype=float)
        close_xy_norm = max(float(np.linalg.norm(close_xy)), 1.0e-12)
        phase_at_close = math.atan2(close_xy[1], close_xy[0])
        phase = phase_at_close + math.tau * (jd - jd[close_index]) / 365.256363004
        earth_pos_au = np.column_stack(
            [np.cos(phase), np.sin(phase), np.zeros(len(phase), dtype=float)]
        )
        earth_pos_au[close_index, :2] = close_xy / close_xy_norm
        sun_pos_au = np.zeros_like(earth_pos_au)
        earth_source = "1 au circular Earth context (output has range but no Earth XYZ)"
    consistency_km = (
        np.abs(np.linalg.norm(pos_au - earth_pos_au, axis=1) - integrated_dist_au)
        * AU_KM
    )
    finite = np.isfinite(consistency_km)
    if np.any(finite):
        earth_range_consistency_km = float(np.nanmedian(consistency_km[finite]))
    earth_fixed_au = np.asarray(earth_pos_au[close_index], dtype=float)

    figure_candidates: list[Path] = sorted(bundle.glob("fig_*.png"))
    for value in report.get("dynamics", {}).get("figures", []):
        path = Path(str(value))
        if not path.is_absolute():
            direct = (Path.cwd() / path).resolve()
            local = (bundle / path.name).resolve()
            path = direct if direct.exists() else local
        if path.suffix.lower() == ".png" and path.exists():
            figure_candidates.append(path.resolve())
    figures = tuple(dict.fromkeys(path.resolve() for path in figure_candidates))

    return RunData(
        bundle=bundle,
        report=report,
        jd=jd,
        calendar=calendar,
        horizons_dist_au=horizons_dist_au,
        integrated_dist_au=integrated_dist_au,
        residual_km=residual_km,
        pos_au=pos_au,
        vel_au_d=vel_au_d,
        gi_log=gi_log,
        oi_log=oi_log,
        anchors=anchors,
        earth_pos_au=earth_pos_au,
        sun_pos_au=sun_pos_au,
        earth_fixed_au=earth_fixed_au,
        earth_source=earth_source,
        earth_range_consistency_km=earth_range_consistency_km,
        figures=figures,
        close_index=close_index,
    )


def find_default_bundle() -> Path:
    candidates = [DEFAULT_BUNDLE, FIXTURE_BUNDLE]
    output_root = Path(__file__).resolve().parent / "outputs"
    if output_root.exists():
        reports = sorted(
            output_root.rglob("report.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        candidates[1:1] = [path.parent for path in reports]
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (
            (resolved / "report.json").exists()
            and (resolved / "table_dynamical_integrator_timeseries.csv").exists()
        ):
            return resolved
    raise FileNotFoundError("No complete ASTEROID-NEO output bundle was found")


def discover_output_bundles(root: Path, limit: int = 250) -> list[Path]:
    root = root.expanduser().resolve()
    if not root.exists():
        return []
    bundles = [
        path.parent
        for path in root.rglob("report.json")
        if (path.parent / "table_dynamical_integrator_timeseries.csv").exists()
    ]
    bundles.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return bundles[: max(1, int(limit))]


def load_companion_runs(data: RunData, limit: int = 5) -> list[RunData]:
    candidates = [
        path
        for path in data.bundle.parent.iterdir()
        if path.is_dir()
        and path.resolve() != data.bundle
        and (path / "report.json").exists()
        and (path / "table_dynamical_integrator_timeseries.csv").exists()
    ]
    candidates.sort(key=lambda path: path.name)
    companions: list[RunData] = []
    for path in candidates:
        try:
            companion = load_run(path)
        except Exception:
            continue
        if companion.object_name != data.object_name:
            continue
        companions.append(companion)
        if len(companions) >= max(0, int(limit)):
            break
    return companions


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "n/a", accent: str = "#71d3ff") -> None:
        super().__init__()
        self.title = QLabel(title)
        self.value = QLabel(value)
        self.title.setWordWrap(True)
        self.value.setWordWrap(True)
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.title.setObjectName("cardTitle")
        self.value.setObjectName("cardValue")
        self.setObjectName("statCard")
        self.setStyleSheet(
            f"""
            QFrame#statCard {{
                border: 1px solid rgba(255, 255, 255, 32);
                border-left: 3px solid {accent};
                background: rgba(11, 19, 32, 178);
                border-radius: 8px;
            }}
            QLabel#cardTitle {{
                color: rgba(216, 229, 242, 190);
                font-size: 11px;
                font-weight: 600;
            }}
            QLabel#cardValue {{
                color: #f5f8ff;
                font-size: 15px;
                font-weight: 700;
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(2)
        layout.addWidget(self.title)
        layout.addWidget(self.value)

    def set_value(self, value: str) -> None:
        self.value.setText(value)


class TrajectoryCanvas(QWidget):
    indexChanged = Signal(int)

    def __init__(self, data: RunData, companions: list[RunData] | None = None) -> None:
        super().__init__()
        self.data = data
        self.companions = list(companions or [])
        self.index = 0
        self.yaw = -0.72
        self.pitch = 0.52
        self.zoom = 0.92
        self.auto_rotate = False
        self.view_mode = "auto"
        self.show_comparisons = True
        self.show_velocity = True
        self.show_anchors = True
        self.show_context = True
        self.trail_points = 900
        self.max_orbit_draw_points = 1600
        self.max_trail_draw_points = 420
        self.full_draw_idx = np.linspace(
            0,
            len(data.pos_au) - 1,
            min(self.max_orbit_draw_points, len(data.pos_au)),
        ).astype(int)
        close_start = max(0, data.close_index - 1800)
        close_end = min(len(data.pos_au) - 1, data.close_index + 1800)
        self.close_draw_idx = np.linspace(close_start, close_end, min(900, close_end - close_start + 1)).astype(int)
        self.comparison_draw_idx = {
            companion.bundle: np.linspace(
                0,
                len(companion.pos_au) - 1,
                min(1100, len(companion.pos_au)),
            ).astype(int)
            for companion in self.companions
        }
        rng = np.random.default_rng(20290413)
        self.stars = np.column_stack(
            [
                rng.random(220),
                rng.random(220),
                rng.uniform(0.45, 1.9, 220),
                rng.uniform(34, 150, 220),
                rng.uniform(0.0, math.tau, 220),
            ]
        )
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._tick)
        self.step = max(1, len(data.jd) // 700)
        self._drag_pos: QPointF | None = None
        self.setMinimumSize(760, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def play(self) -> None:
        self.timer.start()

    def pause(self) -> None:
        self.timer.stop()

    def set_running(self, running: bool) -> None:
        self.play() if running else self.pause()

    def set_index(self, value: int) -> None:
        value = int(max(0, min(len(self.data.jd) - 1, value)))
        if value != self.index:
            self.index = value
            self.indexChanged.emit(value)
            self.update()

    def set_speed(self, value: int) -> None:
        self.step = max(1, int(value))

    def set_trail(self, value: int) -> None:
        self.trail_points = max(60, int(value))
        self.update()

    def set_auto_rotate(self, enabled: bool) -> None:
        self.auto_rotate = bool(enabled)

    def set_show_comparisons(self, enabled: bool) -> None:
        self.show_comparisons = bool(enabled)
        self.update()

    def set_show_velocity(self, enabled: bool) -> None:
        self.show_velocity = bool(enabled)
        self.update()

    def set_show_anchors(self, enabled: bool) -> None:
        self.show_anchors = bool(enabled)
        self.update()

    def set_show_context(self, enabled: bool) -> None:
        self.show_context = bool(enabled)
        self.update()

    def set_view_mode(self, mode: str) -> None:
        normalized = str(mode).strip().lower()
        if "auto" in normalized:
            self.view_mode = "auto"
        elif "earth-moon" in normalized:
            self.view_mode = "earth_moon"
        elif "2029" in normalized or "encounter" in normalized:
            self.view_mode = "encounter"
        else:
            self.view_mode = "solar"
        self.zoom = 1.18 if self._encounter_active() else 0.92
        self.update()

    def _tick(self) -> None:
        if self.auto_rotate:
            self.yaw += 0.002
        next_index = self.index + self.step
        if next_index >= len(self.data.jd):
            next_index = 0
        self.set_index(next_index)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_pos is None:
            return
        pos = event.position()
        delta = pos - self._drag_pos
        self._drag_pos = pos
        self.yaw += float(delta.x()) * 0.009
        self.pitch = max(-1.25, min(1.25, self.pitch + float(delta.y()) * 0.007))
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        self._drag_pos = None

    def wheelEvent(self, event: Any) -> None:
        self.zoom = max(0.35, min(8.0, self.zoom * (1.0 + event.angleDelta().y() / 1800.0)))
        self.update()

    def _rotation_matrix(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        return rx @ ry

    def _encounter_active(self) -> bool:
        if self.view_mode in {"encounter", "earth_moon"}:
            return True
        if self.view_mode != "auto":
            return False
        return abs(float(self.data.jd[self.index] - self.data.jd[self.data.close_index])) <= 24.0

    def _scene_center_radius(self) -> tuple[np.ndarray, float]:
        if self._encounter_active():
            close_range_au = max(
                float(self.data.integrated_dist_au[self.data.close_index]),
                1.0e-6,
            )
            if self.view_mode == "earth_moon":
                radius = min(
                    0.03,
                    max(LUNAR_DISTANCE_KM / AU_KM * 1.15, close_range_au * 12.0),
                )
            else:
                radius = min(0.015, max(0.0007, close_range_au * 4.5))
            return np.asarray(self.data.earth_fixed_au, dtype=float), radius
        full_radius = max(float(np.nanmax(np.linalg.norm(self.data.pos_au, axis=1))), 1e-6)
        return np.zeros(3, dtype=float), full_radius

    def _project(self, pts: np.ndarray, rect: QRectF) -> tuple[np.ndarray, np.ndarray]:
        center, scene_radius = self._scene_center_radius()
        centered = pts - center
        rot = centered @ self._rotation_matrix().T
        scale = min(rect.width(), rect.height()) * 0.38 * self.zoom / scene_radius
        depth = 4.0 + rot[:, 2]
        perspective = 4.0 / np.maximum(depth, 0.45)
        x = rect.center().x() + rot[:, 0] * scale * perspective
        y = rect.center().y() - rot[:, 1] * scale * perspective
        return np.column_stack([x, y]), rot[:, 2]

    def _display_positions(self, run: RunData, indices: np.ndarray) -> np.ndarray:
        """Return heliocentric positions or a fixed-anchor geocentric encounter arc."""
        indices = np.asarray(indices, dtype=int)
        if not self._encounter_active():
            return run.pos_au[indices]
        return self.data.earth_fixed_au + (
            run.pos_au[indices] - run.earth_pos_au[indices]
        )

    def _visible_encounter_indices(self, run: RunData, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=int)
        if not self._encounter_active() or len(indices) < 2:
            return indices
        relative = run.pos_au[indices] - run.earth_pos_au[indices]
        radius = self._scene_center_radius()[1]
        visible = np.linalg.norm(relative, axis=1) <= radius * 2.8
        selected = indices[visible]
        if len(selected) >= 2:
            return selected
        nearest = int(np.argmin(np.linalg.norm(relative, axis=1)))
        lo = max(0, nearest - 2)
        hi = min(len(indices), nearest + 3)
        return indices[lo:hi]

    def _draw_polyline(
        self,
        painter: QPainter,
        points: np.ndarray,
        color: QColor,
        width: float,
        alpha: int = 255,
        style: Qt.PenStyle = Qt.PenStyle.SolidLine,
    ) -> None:
        if len(points) < 2:
            return
        color = QColor(color)
        color.setAlpha(alpha)
        pen = QPen(color, width)
        pen.setStyle(style)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath(QPointF(float(points[0, 0]), float(points[0, 1])))
        for x, y in points[1:]:
            path.lineTo(float(x), float(y))
        painter.drawPath(path)

    def _draw_chunked_trail(self, painter: QPainter, points: np.ndarray) -> None:
        if len(points) < 2:
            return
        chunks = np.array_split(points, min(7, max(1, len(points) // 24)))
        for i, chunk in enumerate(chunks):
            if len(chunk) < 2:
                continue
            t = (i + 1) / len(chunks)
            color = QColor.fromRgbF(0.18 + 0.48 * t, 0.68 + 0.23 * t, 1.0, 0.22 + 0.58 * t)
            self._draw_polyline(painter, chunk, color, 1.0 + 2.2 * t, color.alpha())

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(14, 14, -14, -14)
        self._paint_background(painter, rect)
        self._draw_starfield(painter, rect)

        painter.save()
        painter.setClipRect(rect)

        full_idx = self._visible_encounter_indices(self.data, self.full_draw_idx)
        full_pts, _ = self._project(self._display_positions(self.data, full_idx), rect)
        self._draw_orbit_halo(painter, rect)
        if self.show_context:
            self._draw_earth_orbit(painter, rect)
        if self.show_comparisons:
            self._draw_comparison_paths(painter, rect)
        self._draw_polyline(painter, full_pts, QColor("#315b88"), 1.1, 112)
        self._draw_close_corridor(painter, rect)

        start = max(0, self.index - self.trail_points)
        trail_idx = np.linspace(start, self.index, min(self.max_trail_draw_points, self.index - start + 1)).astype(int)
        trail_idx = self._visible_encounter_indices(self.data, trail_idx)
        if len(trail_idx) > 1 and not self._encounter_active():
            trail_pts, _ = self._project(self._display_positions(self.data, trail_idx), rect)
            self._draw_chunked_trail(painter, trail_pts)

        current_idx = np.asarray([self.index], dtype=int)
        current_pt, _ = self._project(self._display_positions(self.data, current_idx), rect)
        current = QPointF(float(current_pt[0, 0]), float(current_pt[0, 1]))
        if self.show_context:
            self._draw_sun(painter, rect)
            self._draw_earth(painter, rect)
        if self.show_anchors:
            self._draw_anchors(painter, rect)
        if self.show_velocity:
            self._draw_velocity_vector(painter, rect)
        self._draw_current_body(painter, current)
        if self._encounter_active():
            self._draw_scale_bar(painter, rect)
        painter.restore()
        self._draw_hud(painter, rect)

    def _draw_earth_orbit(self, painter: QPainter, rect: QRectF) -> None:
        if self._encounter_active():
            return
        sample = np.linspace(
            0,
            len(self.data.earth_pos_au) - 1,
            min(720, len(self.data.earth_pos_au)),
        ).astype(int)
        points, _ = self._project(self.data.earth_pos_au[sample], rect)
        self._draw_polyline(painter, points, QColor("#3da9fc"), 1.0, 86)

    def _draw_comparison_paths(self, painter: QPainter, rect: QRectF) -> None:
        colors = [QColor("#ffcc66"), QColor("#ff7b93"), QColor("#96f7a6"), QColor("#d8a2ff"), QColor("#f4a261")]
        for companion, color in zip(self.companions, colors):
            indices = self._visible_encounter_indices(
                companion, self.comparison_draw_idx[companion.bundle]
            )
            points, _ = self._project(
                self._display_positions(companion, indices), rect
            )
            self._draw_polyline(
                painter,
                points,
                color,
                1.45,
                190,
                Qt.PenStyle.DashLine,
            )
            nearest = int(np.argmin(np.abs(companion.jd - self.data.jd[self.index])))
            marker, _ = self._project(
                self._display_positions(companion, np.asarray([nearest])), rect
            )
            painter.setPen(QPen(color, 1.0))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(float(marker[0, 0]), float(marker[0, 1])), 3.5, 3.5)

    def _paint_background(self, painter: QPainter, rect: QRectF) -> None:
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, QColor("#050814"))
        gradient.setColorAt(0.45, QColor("#081625"))
        gradient.setColorAt(1.0, QColor("#12091a"))
        painter.fillRect(self.rect(), gradient)

        painter.setPen(QPen(QColor(255, 255, 255, 24), 1))
        center = rect.center()
        for r in np.linspace(0.18, 0.88, 5):
            radius = min(rect.width(), rect.height()) * float(r) * 0.5
            painter.drawEllipse(center, radius, radius * 0.58)
        painter.setPen(QPen(QColor("#315b88"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(rect.left(), center.y()), QPointF(rect.right(), center.y()))
        painter.drawLine(QPointF(center.x(), rect.top()), QPointF(center.x(), rect.bottom()))

    def _draw_starfield(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        drift_x = math.sin(self.yaw) * 18.0
        drift_y = math.sin(self.pitch) * 12.0
        for sx, sy, radius, alpha, phase in self.stars:
            x = rect.left() + float(sx) * rect.width() + drift_x * (float(radius) - 1.0)
            y = rect.top() + float(sy) * rect.height() + drift_y * (float(radius) - 1.0)
            color = QColor(210, 232, 255, int(float(alpha) * 0.68))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, y), float(radius), float(radius))

    def _draw_orbit_halo(self, painter: QPainter, rect: QRectF) -> None:
        center = rect.center()
        halo = QRadialGradient(center, min(rect.width(), rect.height()) * 0.48)
        halo.setColorAt(0.0, QColor(33, 148, 255, 18))
        halo.setColorAt(0.55, QColor(56, 103, 180, 7))
        halo.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(halo))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(center, rect.width() * 0.42, rect.height() * 0.36)

    def _draw_close_corridor(self, painter: QPainter, rect: QRectF) -> None:
        indices = self._visible_encounter_indices(self.data, self.close_draw_idx)
        active = self._encounter_active()
        if len(indices) < 2:
            return
        if not active:
            corridor_pts, _ = self._project(
                self._display_positions(self.data, indices), rect
            )
            self._draw_polyline(painter, corridor_pts, QColor("#7df9ff"), 1.6, 92)
            return
        incoming = indices[indices <= self.data.close_index]
        outgoing = indices[indices >= self.data.close_index]
        if len(incoming) >= 2:
            points, _ = self._project(
                self._display_positions(self.data, incoming), rect
            )
            self._draw_polyline(painter, points, QColor("#4fd1c5"), 3.0, 230)
        if len(outgoing) >= 2:
            points, _ = self._project(
                self._display_positions(self.data, outgoing), rect
            )
            self._draw_polyline(painter, points, QColor("#ff7b93"), 3.0, 230)

    def _pixels_per_au(self, rect: QRectF, point: np.ndarray) -> float:
        delta = 1.0e-5
        basis = np.asarray(
            [
                point,
                point + np.asarray([delta, 0.0, 0.0]),
                point + np.asarray([0.0, delta, 0.0]),
                point + np.asarray([0.0, 0.0, delta]),
            ],
            dtype=float,
        )
        projected, _ = self._project(basis, rect)
        scales = np.linalg.norm(projected[1:] - projected[0], axis=1) / delta
        finite = scales[np.isfinite(scales) & (scales > 0.0)]
        return float(np.nanmedian(finite)) if len(finite) else 1.0

    def _draw_sun(self, painter: QPainter, rect: QRectF) -> None:
        if self._encounter_active():
            vector = self.data.sun_pos_au[self.index] - self.data.earth_pos_au[self.index]
            rotated = vector @ self._rotation_matrix().T
            direction = np.asarray([rotated[0], -rotated[1]], dtype=float)
            norm = max(float(np.linalg.norm(direction)), 1.0e-12)
            direction /= norm
            origin = QPointF(rect.right() - 74.0, rect.top() + 84.0)
            endpoint = QPointF(
                origin.x() + float(direction[0]) * 28.0,
                origin.y() + float(direction[1]) * 28.0,
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 209, 102, 100), 1.0))
            painter.drawEllipse(origin, 34.0, 34.0)
            painter.setPen(QPen(QColor("#ffd166"), 2.0))
            painter.drawLine(origin, endpoint)
            dx = endpoint.x() - origin.x()
            dy = endpoint.y() - origin.y()
            length = max(math.hypot(dx, dy), 1.0)
            ux, uy = dx / length, dy / length
            painter.drawLine(endpoint, QPointF(endpoint.x() - 9 * ux - 4 * uy, endpoint.y() - 9 * uy + 4 * ux))
            painter.drawLine(endpoint, QPointF(endpoint.x() - 9 * ux + 4 * uy, endpoint.y() - 9 * uy - 4 * ux))
            painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
            painter.drawText(origin + QPointF(-43, 51), "Sun direction")
            return
        sun_state = self.data.sun_pos_au[self.index]
        sun_pt, _ = self._project(np.asarray([sun_state], dtype=float), rect)
        sun = QPointF(float(sun_pt[0, 0]), float(sun_pt[0, 1]))
        grad = QRadialGradient(sun, 28)
        grad.setColorAt(0.0, QColor("#fff2a4"))
        grad.setColorAt(0.38, QColor("#ffab40"))
        grad.setColorAt(1.0, QColor(255, 157, 64, 0))
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(sun, 30, 30)
        painter.setBrush(QColor("#ffd166"))
        painter.drawEllipse(sun, 6, 6)

    def _draw_earth(self, painter: QPainter, rect: QRectF) -> None:
        earth_state = (
            self.data.earth_fixed_au
            if self._encounter_active()
            else self.data.earth_pos_au[self.index]
        )
        earth_pt, _ = self._project(np.asarray([earth_state], dtype=float), rect)
        earth = QPointF(float(earth_pt[0, 0]), float(earth_pt[0, 1]))
        active = self._encounter_active()
        pixels_per_au = self._pixels_per_au(rect, np.asarray(earth_state, dtype=float))
        physical_radius = pixels_per_au * EARTH_RADIUS_KM / AU_KM
        radius = max(5.5, min(18.0, physical_radius)) if active else 8.0
        halo = QRadialGradient(earth, radius * 2.1)
        halo.setColorAt(0.0, QColor(113, 211, 255, 82 if active else 64))
        halo.setColorAt(0.55, QColor(64, 132, 255, 24 if active else 18))
        halo.setColorAt(1.0, QColor(64, 132, 255, 0))
        painter.setBrush(QBrush(halo))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(earth, radius * 2.2, radius * 2.2)

        sun_vector = self.data.sun_pos_au[self.index] - self.data.earth_pos_au[self.index]
        rotated_sun = sun_vector @ self._rotation_matrix().T
        light = np.asarray([rotated_sun[0], -rotated_sun[1]], dtype=float)
        light /= max(float(np.linalg.norm(light)), 1.0e-12)
        globe = QLinearGradient(
            QPointF(earth.x() + float(light[0]) * radius, earth.y() + float(light[1]) * radius),
            QPointF(earth.x() - float(light[0]) * radius, earth.y() - float(light[1]) * radius),
        )
        globe.setColorAt(0.0, QColor("#b9efff"))
        globe.setColorAt(0.28, QColor("#2389c9"))
        globe.setColorAt(0.72, QColor("#0c4776"))
        globe.setColorAt(1.0, QColor("#04182b"))
        painter.setBrush(QBrush(globe))
        painter.setPen(QPen(QColor("#d9f2ff"), 1.0))
        painter.drawEllipse(earth, radius, radius)

        if radius >= 7.0:
            painter.save()
            globe_clip = QPainterPath()
            globe_clip.addEllipse(earth, radius, radius)
            painter.setClipPath(globe_clip)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(88, 177, 112, 180))
            continent_a = QPolygonF(
                [
                    earth + QPointF(-0.72 * radius, -0.18 * radius),
                    earth + QPointF(-0.30 * radius, -0.62 * radius),
                    earth + QPointF(0.02 * radius, -0.34 * radius),
                    earth + QPointF(-0.15 * radius, 0.04 * radius),
                    earth + QPointF(-0.46 * radius, 0.35 * radius),
                ]
            )
            continent_b = QPolygonF(
                [
                    earth + QPointF(0.18 * radius, -0.08 * radius),
                    earth + QPointF(0.62 * radius, -0.28 * radius),
                    earth + QPointF(0.76 * radius, 0.10 * radius),
                    earth + QPointF(0.34 * radius, 0.52 * radius),
                    earth + QPointF(0.06 * radius, 0.24 * radius),
                ]
            )
            painter.drawPolygon(continent_a)
            painter.drawPolygon(continent_b)
            painter.restore()

        if active:
            pixels_per_km = pixels_per_au / AU_KM
            scale_rings = [
                (42_164.0, "#4fd1c5", "GEO radius 42,164 km"),
                (LUNAR_DISTANCE_KM, "#9fb3c8", "Moon distance 384,400 km"),
            ]
        else:
            scale_rings = []
        for ring_km, color, label in scale_rings:
            ring = ring_km * pixels_per_km
            painter.setBrush(Qt.BrushStyle.NoBrush)
            ring_color = QColor(color)
            ring_color.setAlpha(120 if ring_km < 100_000.0 else 78)
            painter.setPen(QPen(ring_color, 1.0, Qt.PenStyle.DashLine))
            painter.drawEllipse(earth, ring, ring)
            label_point = earth + QPointF(
                ring * 0.72 + 6.0,
                ring * (0.69 if ring_km < 100_000.0 else -0.69),
            )
            if rect.adjusted(8, 8, -8, -8).contains(label_point):
                painter.setPen(QColor(210, 226, 241, 155))
                painter.setFont(QFont("Helvetica Neue", 7, QFont.Weight.DemiBold))
                painter.drawText(label_point, label)
        painter.setPen(QPen(QColor("#d9f2ff"), 1))
        painter.setFont(QFont("Helvetica Neue", 9, QFont.Weight.DemiBold))
        painter.drawText(
            earth + QPointF(radius + 7.0, radius + 16.0),
            "Earth encounter anchor" if active else "Earth reference",
        )

    def _draw_current_body(self, painter: QPainter, point: QPointF) -> None:
        grad = QRadialGradient(point, 15)
        grad.setColorAt(0.0, QColor(255, 225, 170, 110))
        grad.setColorAt(0.35, QColor(255, 180, 104, 36))
        grad.setColorAt(1.0, QColor(255, 180, 104, 0))
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(point, 16, 16)
        angle = self.index * 0.021
        radii = [7.0, 5.6, 6.7, 5.2, 6.4, 5.5, 6.8, 5.4]
        vertices = [
            point
            + QPointF(
                math.cos(angle + i * math.tau / len(radii)) * radius,
                math.sin(angle + i * math.tau / len(radii)) * radius,
            )
            for i, radius in enumerate(radii)
        ]
        rock = QLinearGradient(point + QPointF(-7, -7), point + QPointF(7, 7))
        rock.setColorAt(0.0, QColor("#f2d0a4"))
        rock.setColorAt(0.45, QColor("#9a6d4b"))
        rock.setColorAt(1.0, QColor("#39271f"))
        painter.setBrush(QBrush(rock))
        painter.setPen(QPen(QColor("#ffe0b5"), 0.9))
        painter.drawPolygon(QPolygonF(vertices))

    def _draw_scale_bar(self, painter: QPainter, rect: QRectF) -> None:
        pixels_per_au = self._pixels_per_au(rect, self.data.earth_fixed_au)
        pixels_per_km = pixels_per_au / AU_KM
        target_km = rect.width() * 0.13 / max(pixels_per_km, 1.0e-12)
        exponent = 10.0 ** math.floor(math.log10(max(target_km, 1.0)))
        fraction = target_km / exponent
        nice_fraction = 1.0 if fraction < 1.5 else 2.0 if fraction < 3.5 else 5.0
        distance_km = nice_fraction * exponent
        width = distance_km * pixels_per_km
        right = rect.right() - 24.0
        y = rect.bottom() - 47.0
        left = right - width
        painter.setPen(QPen(QColor(224, 235, 246, 190), 1.4))
        painter.drawLine(QPointF(left, y), QPointF(right, y))
        painter.drawLine(QPointF(left, y - 5), QPointF(left, y + 5))
        painter.drawLine(QPointF(right, y - 5), QPointF(right, y + 5))
        painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(left, y - 22, width, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{distance_km:,.0f} km",
        )

    def _draw_velocity_vector(self, painter: QPainter, rect: QRectF) -> None:
        p0 = self._display_positions(
            self.data, np.asarray([self.index], dtype=int)
        )[0]
        v = np.asarray(self.data.vel_au_d[self.index], dtype=float)
        if self._encounter_active() and len(self.data.earth_pos_au) > 2:
            lo = max(0, self.index - 1)
            hi = min(len(self.data.jd) - 1, self.index + 1)
            dt = max(float(self.data.jd[hi] - self.data.jd[lo]), 1.0e-12)
            earth_velocity = (self.data.earth_pos_au[hi] - self.data.earth_pos_au[lo]) / dt
            v = v - earth_velocity
        v_norm = max(float(np.linalg.norm(v)), 1e-12)
        direction = v / v_norm
        scene_radius = self._scene_center_radius()[1]
        p1 = p0 + direction * scene_radius * 0.18
        pts, _ = self._project(np.asarray([p0, p1], dtype=float), rect)
        a = QPointF(float(pts[0, 0]), float(pts[0, 1]))
        b = QPointF(float(pts[1, 0]), float(pts[1, 1]))
        painter.setPen(QPen(QColor(255, 243, 176, 210), 2.1))
        painter.drawLine(a, b)
        dx = b.x() - a.x()
        dy = b.y() - a.y()
        length = max(math.hypot(dx, dy), 1.0)
        ux, uy = dx / length, dy / length
        left = QPointF(b.x() - 12 * ux - 6 * uy, b.y() - 12 * uy + 6 * ux)
        right = QPointF(b.x() - 12 * ux + 6 * uy, b.y() - 12 * uy - 6 * ux)
        painter.drawLine(b, left)
        painter.drawLine(b, right)
        painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
        display_speed = (
            float(np.linalg.norm(v)) * AU_KM / 86400.0
            if self._encounter_active()
            else float(self.data.speed_km_s[self.index])
        )
        painter.drawText(b + QPointF(7, -7), f"v {display_speed:.2f} km/s")

    def _draw_probe_particles(self, painter: QPainter, trail_idx: np.ndarray, rect: QRectF) -> None:
        if len(trail_idx) < 8:
            return
        sample = trail_idx[np.linspace(0, len(trail_idx) - 1, min(28, len(trail_idx))).astype(int)]
        pts, _ = self._project(self.data.pos_au[sample], rect)
        painter.setPen(Qt.PenStyle.NoPen)
        for n, (x, y) in enumerate(pts):
            t = n / max(len(pts) - 1, 1)
            alpha = int(18 + 120 * t)
            radius = 1.2 + 3.8 * t
            painter.setBrush(QColor(125, 249, 255, alpha))
            painter.drawEllipse(QPointF(float(x), float(y)), radius, radius)

    def _draw_anchors(self, painter: QPainter, rect: QRectF) -> None:
        if not self.data.anchors:
            return
        anchor_indices = np.asarray(
            [anchor.nearest_index for anchor in self.data.anchors], dtype=int
        )
        positions = self._display_positions(self.data, anchor_indices)
        pts, _ = self._project(positions, rect)
        painter.setFont(QFont("Helvetica Neue", 9, QFont.Weight.DemiBold))
        labelled_dates: set[str] = set()
        for anchor, (x, y) in zip(self.data.anchors, pts):
            if not rect.adjusted(-8, -8, 8, 8).contains(QPointF(float(x), float(y))):
                continue
            point = QPointF(float(x), float(y))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 204, 102, 36))
            painter.drawEllipse(point, 11, 11)
            painter.setPen(QPen(QColor("#050814"), 3))
            painter.setBrush(QColor("#ffcc66"))
            painter.drawEllipse(point, 6.5, 6.5)
            label = _short_date(anchor.label)
            if label not in labelled_dates:
                painter.setPen(QPen(QColor("#ffdf8b"), 1))
                painter.drawText(point + QPointF(-112, -10), label)
                labelled_dates.add(label)

    def _draw_hud(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QColor(230, 242, 255, 220))
        painter.setFont(QFont("Helvetica Neue", 13, QFont.Weight.Bold))
        painter.drawText(
            QRectF(rect.left() + 16, rect.top() + 14, 640, 28),
            f"{self.data.object_name} Orbital Dynamics",
        )
        painter.setFont(QFont("Helvetica Neue", 10))
        painter.setPen(QColor(190, 216, 242, 190))
        painter.drawText(
            QRectF(rect.left() + 16, rect.top() + 43, 720, 26),
            f"{_short_date(self.data.calendar[self.index])}  |  sample {self.index + 1:,}/{len(self.data.jd):,}",
        )
        if self._encounter_active():
            painter.setPen(QColor("#7df9ff"))
            painter.setFont(QFont("Helvetica Neue", 10, QFont.Weight.DemiBold))
            days = float(self.data.jd[self.index] - self.data.jd[self.data.close_index])
            painter.drawText(
                QRectF(rect.left() + 16, rect.top() + 70, 780, 24),
                (
                    f"{'Earth-Moon context' if self.view_mode == 'earth_moon' else '2029 GEO-scale encounter'}"
                    f"  |  T{days:+.2f} d  |  fixed Earth-centered scale"
                ),
            )
            range_km = float(self.data.integrated_dist_au[self.index] * AU_KM)
            range_rate = float(self.data.range_rate_km_s[self.index])
            painter.setPen(QColor(226, 237, 247, 205))
            painter.setFont(QFont("Helvetica Neue", 9, QFont.Weight.DemiBold))
            painter.drawText(
                QRectF(rect.left() + 16, rect.top() + 94, 900, 22),
                (
                    f"Range {range_km:,.0f} km  |  {range_km / EARTH_RADIUS_KM:.2f} Earth radii"
                    f"  |  {range_km / LUNAR_DISTANCE_KM:.3f} lunar distances"
                    f"  |  range rate {range_rate:+.2f} km/s"
                ),
            )
            painter.setPen(QColor(180, 199, 218, 165))
            painter.setFont(QFont("Helvetica Neue", 8))
            painter.drawText(
                QRectF(rect.left() + 16, rect.top() + 116, 900, 20),
                "Earth, GEO and lunar-distance rings use one distance scale; asteroid marker is enlarged.",
            )
        if self.show_comparisons and self.companions:
            colors = ["#ffcc66", "#ff7b93", "#96f7a6", "#d8a2ff", "#f4a261"]
            y = rect.bottom() - 18.0
            x = rect.left() + 18.0
            painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
            painter.setPen(QPen(QColor("#4fd1c5"), 3.0))
            painter.drawLine(QPointF(x, y), QPointF(x + 9.0, y))
            painter.setPen(QPen(QColor("#ff7b93"), 3.0))
            painter.drawLine(QPointF(x + 9.0, y), QPointF(x + 18.0, y))
            painter.setPen(QColor(220, 233, 247, 205))
            current_label = self.data.tier_label.replace("Tier ", "")
            painter.drawText(QPointF(x + 24.0, y + 4.0), current_label[:34])
            x += 24.0 + min(230.0, max(104.0, len(current_label) * 5.4))
            for companion, color in zip(self.companions, colors):
                painter.setPen(QPen(QColor(color), 3.0))
                painter.drawLine(QPointF(x, y), QPointF(x + 18.0, y))
                painter.setPen(QColor(220, 233, 247, 205))
                label = companion.tier_label.replace("Tier ", "")
                painter.drawText(QPointF(x + 24.0, y + 4.0), label[:28])
                x += 24.0 + min(190.0, 7.0 * len(label))


class Sparkline(QWidget):
    def __init__(self, data: RunData) -> None:
        super().__init__()
        self.data = data
        self.metric_key = "residual"
        self.index = 0
        self.setMinimumHeight(168)

    def set_metric(self, metric: str) -> None:
        self.metric_key = metric
        self.update()

    def set_index(self, index: int) -> None:
        self.index = int(index)
        self.update()

    def _values(self) -> tuple[np.ndarray, str, QColor]:
        if self.metric_key == "integrated range":
            return self.data.integrated_dist_au * AU_KM, "Integrated geocentric distance (km)", QColor("#71d3ff")
        if self.metric_key == "horizons range":
            return self.data.horizons_dist_au * AU_KM, "Horizons geocentric distance (km)", QColor("#a8dadc")
        if self.metric_key == "gi":
            return self.data.gi_log, "log10 |GI_N|", QColor("#96f7a6")
        if self.metric_key == "oi":
            return self.data.oi_log, "log10 |OI_N|", QColor("#ffcc66")
        if self.metric_key == "speed":
            return self.data.speed_km_s, "Heliocentric speed (km/s)", QColor("#d8a2ff")
        if self.metric_key == "range delta":
            return (self.data.integrated_dist_au - self.data.horizons_dist_au) * AU_KM, "Integrated range - Horizons range (km)", QColor("#ff7b93")
        return self.data.residual_km, "Integrated minus Horizons (km)", QColor("#ff7b93")

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(14, 16, -14, -24)
        painter.fillRect(self.rect(), QColor("#07111d"))
        values, label, color = self._values()
        finite = np.isfinite(values)
        if not np.any(finite):
            return
        draw_idx = np.linspace(0, len(values) - 1, min(900, len(values))).astype(int)
        yvals = values[draw_idx]
        lo = float(np.nanpercentile(yvals, 1))
        hi = float(np.nanpercentile(yvals, 99))
        if abs(hi - lo) < 1e-12:
            hi = lo + 1.0
        x = np.linspace(rect.left(), rect.right(), len(draw_idx))
        y = rect.bottom() - (np.clip(yvals, lo, hi) - lo) / (hi - lo) * rect.height()
        path = QPainterPath(QPointF(float(x[0]), float(y[0])))
        for xx, yy in zip(x[1:], y[1:]):
            path.lineTo(float(xx), float(yy))
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1))
        for frac in (0.25, 0.5, 0.75):
            yy = rect.top() + rect.height() * frac
            painter.drawLine(QPointF(rect.left(), yy), QPointF(rect.right(), yy))
        painter.setPen(QPen(color, 2.0))
        painter.drawPath(path)
        cursor_x = rect.left() + self.index / max(len(values) - 1, 1) * rect.width()
        painter.setPen(QPen(QColor("#ffffff"), 1.4))
        painter.drawLine(QPointF(cursor_x, rect.top()), QPointF(cursor_x, rect.bottom()))
        painter.setFont(QFont("Helvetica Neue", 10, QFont.Weight.DemiBold))
        painter.setPen(QColor("#eef6ff"))
        painter.drawText(QRectF(rect.left(), 2, rect.width(), 18), label)
        painter.setFont(QFont("Helvetica Neue", 9))
        painter.setPen(QColor(200, 216, 232, 180))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 4, rect.width(), 18), f"p01={lo:,.3g}   p99={hi:,.3g}")


class CloseApproachDashboard(QWidget):
    def __init__(self, data: RunData) -> None:
        super().__init__()
        self.data = data
        self.index = int(data.close_index)
        self.lunar_distance_km = 384_400.0
        self.earth_radius_km = 6_371.0
        self.days = data.jd - data.jd[data.close_index]
        self.window = np.abs(self.days) <= 35.0
        if int(np.count_nonzero(self.window)) < 8:
            self.window = np.ones_like(self.days, dtype=bool)
        self.geom_window = np.abs(self.days) <= 1.0
        if int(np.count_nonzero(self.geom_window)) < 4:
            self.geom_window = self.window
        self.range_rate = data.range_rate_km_s
        self.geo_re = (data.pos_au - data.earth_pos_au) * AU_KM / self.earth_radius_km
        self.setMinimumHeight(400)

    def set_index(self, index: int) -> None:
        self.index = int(max(0, min(len(self.data.jd) - 1, index)))
        self.update()

    def _panel_rects(self) -> list[QRectF]:
        outer = QRectF(self.rect()).adjusted(58, 10, -18, -30)
        gap = 42.0
        title_h = 28.0
        w = (outer.width() - gap) / 2.0
        h = (outer.height() - title_h - gap) / 2.0
        top = outer.top() + title_h
        return [
            QRectF(outer.left(), top, w, h),
            QRectF(outer.left() + w + gap, top, w, h),
            QRectF(outer.left(), top + h + gap, w, h),
            QRectF(outer.left() + w + gap, top + h + gap, w, h),
        ]

    def _map_x(self, rect: QRectF, days: np.ndarray | float) -> np.ndarray | float:
        lo, hi = -35.0, 35.0
        return rect.left() + (np.asarray(days) - lo) / (hi - lo) * rect.width()

    def _map_y_linear(self, rect: QRectF, values: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
        hi = hi if abs(hi - lo) > 1e-12 else lo + 1.0
        return rect.bottom() - (np.asarray(values) - lo) / (hi - lo) * rect.height()

    def _map_y_log(self, rect: QRectF, values: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
        vlo = math.log10(max(lo, 1e-6))
        vhi = math.log10(max(hi, lo * 10.0))
        arr = np.log10(np.maximum(np.asarray(values), 1e-6))
        return rect.bottom() - (arr - vlo) / max(vhi - vlo, 1e-12) * rect.height()

    def _draw_frame(self, painter: QPainter, rect: QRectF, title: str, label: str) -> None:
        painter.fillRect(rect, QColor("#fbfbfb"))
        painter.setPen(QPen(QColor("#d7d7d7"), 1))
        for frac in (0.25, 0.5, 0.75):
            x = rect.left() + rect.width() * frac
            y = rect.top() + rect.height() * frac
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QPen(QColor("#222222"), 1.2))
        painter.drawRect(rect)
        painter.setFont(QFont("Helvetica Neue", 12, QFont.Weight.DemiBold))
        painter.drawText(QRectF(rect.left(), rect.top() - 22, rect.width(), 20), Qt.AlignmentFlag.AlignCenter, title)
        badge = QRectF(rect.left() + 8, rect.top() + 8, 22, 22)
        painter.setBrush(QColor("#f7f7f7"))
        painter.setPen(QPen(QColor("#cfcfcf"), 1))
        painter.drawRoundedRect(badge, 4, 4)
        painter.setPen(QColor("#111111"))
        painter.setFont(QFont("Helvetica Neue", 10, QFont.Weight.Bold))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_time_cursor(self, painter: QPainter, rect: QRectF, color: QColor = QColor("#d1495b")) -> float | None:
        day = float(self.days[self.index])
        if day < -35.0 or day > 35.0:
            return None
        cursor_x = float(self._map_x(rect, day))
        painter.setPen(QPen(color, 1.1))
        painter.drawLine(QPointF(cursor_x, rect.top()), QPointF(cursor_x, rect.bottom()))
        return cursor_x

    def _draw_axis_text(
        self,
        painter: QPainter,
        rect: QRectF,
        x_label: str,
        y_label: str,
        y_min: float,
        y_max: float,
        show_limits: bool = True,
    ) -> None:
        painter.setFont(QFont("Helvetica Neue", 8))
        painter.setPen(QColor("#333333"))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width(), 14), Qt.AlignmentFlag.AlignCenter, x_label)
        painter.save()
        painter.translate(rect.left() - 30, rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-rect.height() / 2, -7, rect.height(), 14), Qt.AlignmentFlag.AlignCenter, y_label)
        painter.restore()
        if show_limits:
            painter.setPen(QColor("#555555"))
            painter.drawText(QRectF(rect.left() - 44, rect.top() - 2, 40, 12), Qt.AlignmentFlag.AlignRight, f"{y_max:.3g}")
            painter.drawText(QRectF(rect.left() - 44, rect.bottom() - 10, 40, 12), Qt.AlignmentFlag.AlignRight, f"{y_min:.3g}")

    def _nice_limit(self, value: float) -> float:
        value = abs(float(value))
        if not math.isfinite(value) or value <= 0.0:
            return 1.0
        exponent = math.floor(math.log10(value))
        fraction = value / (10.0**exponent)
        if fraction <= 1.5:
            nice = 1.5
        elif fraction <= 2.0:
            nice = 2.0
        elif fraction <= 3.0:
            nice = 3.0
        elif fraction <= 5.0:
            nice = 5.0
        else:
            nice = 10.0
        return nice * (10.0**exponent)

    def _draw_y_ticks(self, painter: QPainter, rect: QRectF, ticks: list[float], lo: float, hi: float) -> None:
        painter.setFont(QFont("Helvetica Neue", 8))
        for tick in ticks:
            y = float(self._map_y_linear(rect, tick, lo, hi))
            painter.setPen(QPen(QColor("#dedede"), 1))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(QColor("#555555"))
            painter.drawText(QRectF(rect.left() - 46, y - 7, 42, 14), Qt.AlignmentFlag.AlignRight, f"{tick:g}")

    def _draw_value_badge(self, painter: QPainter, rect: QRectF, text: str, color: QColor) -> None:
        painter.setFont(QFont("Helvetica Neue", 9, QFont.Weight.DemiBold))
        badge = QRectF(rect.right() - 154, rect.top() + 10, 144, 24)
        painter.setPen(QPen(color, 1))
        fill = QColor(color)
        fill.setAlpha(34)
        painter.setBrush(fill)
        painter.drawRoundedRect(badge, 5, 5)
        painter.setPen(color.darker(130))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_segmented_path(
        self,
        painter: QPainter,
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
        positive_color: QColor,
        negative_color: QColor,
        width: float,
    ) -> None:
        if len(x) < 2:
            return
        start = 0
        current_positive = values[0] >= 0.0
        for i in range(1, len(x)):
            is_positive = values[i] >= 0.0
            if is_positive != current_positive:
                color = positive_color if current_positive else negative_color
                self._draw_path(painter, x[start : i + 1], y[start : i + 1], color, width)
                start = i
                current_positive = is_positive
        color = positive_color if current_positive else negative_color
        self._draw_path(painter, x[start:], y[start:], color, width)

    def _draw_path(self, painter: QPainter, x: np.ndarray, y: np.ndarray, color: QColor, width: float, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> None:
        if len(x) < 2:
            return
        path = QPainterPath(QPointF(float(x[0]), float(y[0])))
        for xx, yy in zip(x[1:], y[1:]):
            path.lineTo(float(xx), float(yy))
        pen = QPen(color, width)
        pen.setStyle(style)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#f5f6f8"))
        outer = QRectF(self.rect()).adjusted(12, 2, -12, -2)
        painter.setPen(QColor("#101010"))
        painter.setFont(QFont("Helvetica Neue", 15, QFont.Weight.DemiBold))
        painter.drawText(QRectF(outer.left(), outer.top(), outer.width(), 24), Qt.AlignmentFlag.AlignCenter, "Live Close-Approach Dashboard")
        rect_a, rect_b, rect_c, rect_d = self._panel_rects()
        self._draw_range_panel(painter, rect_a)
        self._draw_rate_panel(painter, rect_b)
        self._draw_geometry_panel(painter, rect_c)
        self._draw_residual_panel(painter, rect_d)

    def _draw_range_panel(self, painter: QPainter, rect: QRectF) -> None:
        self._draw_frame(painter, rect, "How Close Is the Encounter?", "A")
        days = self.days[self.window]
        integrated_ld = self.data.integrated_dist_au[self.window] * AU_KM / self.lunar_distance_km
        horizons_ld = self.data.horizons_dist_au[self.window] * AU_KM / self.lunar_distance_km
        hi = max(float(np.nanpercentile(np.r_[integrated_ld, horizons_ld], 99.5)) * 1.12, 1.2)
        lo = max(min(float(np.nanmin(integrated_ld)), float(np.nanmin(horizons_ld)), 0.08), 0.05)
        x = self._map_x(rect, days)
        self._draw_path(painter, x, self._map_y_log(rect, integrated_ld, lo, hi), QColor("#29495a"), 2.0)
        self._draw_path(painter, x, self._map_y_log(rect, horizons_ld, lo, hi), QColor("#2a9d8f"), 1.6, Qt.PenStyle.DashLine)
        moon_y = float(self._map_y_log(rect, 1.0, lo, hi))
        painter.setPen(QPen(QColor("#888888"), 1.0, Qt.PenStyle.DotLine))
        painter.drawLine(QPointF(rect.left(), moon_y), QPointF(rect.right(), moon_y))
        self._draw_axis_text(painter, rect, "Days from nearest CAD epoch", "Lunar distances", lo, hi)
        cursor_x = self._draw_time_cursor(painter, rect)
        if cursor_x is not None:
            current_ld = float(self.data.integrated_dist_au[self.index] * AU_KM / self.lunar_distance_km)
            painter.setBrush(QColor("#d1495b"))
            painter.drawEllipse(QPointF(cursor_x, float(self._map_y_log(rect, current_ld, lo, hi))), 4.5, 4.5)

    def _draw_rate_panel(self, painter: QPainter, rect: QRectF) -> None:
        self._draw_frame(painter, rect, "Inbound / Outbound Range Rate", "B")
        days = self.days[self.window]
        values = self.range_rate[self.window]
        finite = values[np.isfinite(values)]
        limit = self._nice_limit(max(float(np.nanmax(np.abs(finite))) * 1.05, 1.0)) if len(finite) else 1.0
        x = self._map_x(rect, days)
        y = self._map_y_linear(rect, values, -limit, limit)
        zero_y = float(self._map_y_linear(rect, 0.0, -limit, limit))

        painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), max(0.0, zero_y - rect.top())), QColor("#fff2f4"))
        painter.fillRect(QRectF(rect.left(), zero_y, rect.width(), max(0.0, rect.bottom() - zero_y)), QColor("#eefaf8"))
        self._draw_y_ticks(painter, rect, [-limit, -limit / 2.0, 0.0, limit / 2.0, limit], -limit, limit)
        painter.setPen(QPen(QColor("#6a6a6a"), 1.5))
        painter.drawLine(QPointF(rect.left(), zero_y), QPointF(rect.right(), zero_y))
        painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
        painter.setPen(QColor(161, 45, 65, 150))
        painter.drawText(QRectF(rect.left() + 8, rect.top() + 34, 100, 16), Qt.AlignmentFlag.AlignLeft, "OUTBOUND")
        painter.setPen(QColor(24, 117, 108, 150))
        painter.drawText(QRectF(rect.left() + 8, rect.bottom() - 22, 100, 16), Qt.AlignmentFlag.AlignLeft, "INBOUND")
        self._draw_segmented_path(painter, x, y, values, QColor("#d1495b"), QColor("#2a9d8f"), 2.6)
        self._draw_axis_text(painter, rect, "Days from nearest CAD epoch", "km/s", -limit, limit, False)
        cursor_x = self._draw_time_cursor(painter, rect, QColor("#111111"))
        if cursor_x is not None:
            current_rate = float(self.range_rate[self.index])
            color = QColor("#d1495b") if current_rate >= 0.0 else QColor("#2a9d8f")
            cy = float(self._map_y_linear(rect, np.clip(current_rate, -limit, limit), -limit, limit))
            painter.setPen(QPen(QColor("#111111"), 1.0))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(cursor_x, cy), 5.0, 5.0)
            direction = "outbound" if current_rate >= 0.0 else "inbound"
            self._draw_value_badge(painter, rect, f"{direction} {current_rate:+.2f}", color)

    def _draw_geometry_panel(self, painter: QPainter, rect: QRectF) -> None:
        self._draw_frame(painter, rect, "Earth-Moon Scale Encounter Geometry", "C")
        geom = self.geo_re[self.geom_window, :2]
        lim = max(float(np.nanmax(np.abs(geom))) * 1.08, self.lunar_distance_km / self.earth_radius_km * 1.08, 10.0)
        x = rect.center().x() + geom[:, 0] / lim * rect.width() * 0.46
        y = rect.center().y() - geom[:, 1] / lim * rect.height() * 0.46
        painter.save()
        painter.setClipRect(rect)
        self._draw_path(painter, x, y, QColor("#29495a"), 2.0)
        painter.setBrush(QColor(93, 178, 242, 120))
        painter.setPen(QPen(QColor("#2a9df4"), 1.0))
        painter.drawEllipse(rect.center(), 5.5, 5.5)
        moon_r = self.lunar_distance_km / self.earth_radius_km / lim * rect.width() * 0.46
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#8a8a8a"), 1.2, Qt.PenStyle.DashLine))
        painter.drawEllipse(rect.center(), moon_r, moon_r)
        current = (
            self.data.pos_au[self.index] - self.data.earth_pos_au[self.index]
        ) * AU_KM / self.earth_radius_km
        cx = rect.center().x() + float(current[0]) / lim * rect.width() * 0.46
        cy = rect.center().y() - float(current[1]) / lim * rect.height() * 0.46
        painter.setBrush(QColor("#d1495b"))
        painter.setPen(QPen(QColor("#111111"), 1.2))
        painter.drawEllipse(QPointF(cx, cy), 6.5, 6.5)
        painter.restore()
        self._draw_axis_text(painter, rect, "Geocentric X (Earth radii)", "Geocentric Y", -lim, lim)

    def _draw_residual_panel(self, painter: QPainter, rect: QRectF) -> None:
        self._draw_frame(painter, rect, "Prediction Residual, Focused", "D")
        days = self.days[self.window]
        values = self.data.residual_km[self.window]
        focus = self.window & (np.abs(self.days) <= 12.0)
        scale_values = self.data.residual_km[focus]
        scale_values = scale_values[np.isfinite(scale_values)]
        if len(scale_values):
            p2, p98 = np.nanpercentile(scale_values, [2.0, 98.0])
            spread = max(abs(float(p2)), abs(float(p98)), 100.0)
        else:
            finite = values[np.isfinite(values)]
            spread = max(float(np.nanmax(np.abs(finite))) if len(finite) else 100.0, 100.0)
        current_day = float(self.days[self.index])
        current_residual = float(self.data.residual_km[self.index])
        if abs(current_day) <= 12.0 and math.isfinite(current_residual):
            spread = max(spread, abs(current_residual))
        limit = self._nice_limit(spread * 1.15)
        lo, hi = -limit, limit
        clipped_values = np.clip(values, lo, hi)
        x = self._map_x(rect, days)
        y = self._map_y_linear(rect, clipped_values, lo, hi)
        zero_y = float(self._map_y_linear(rect, 0.0, lo, hi))

        painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), max(0.0, zero_y - rect.top())), QColor("#f4fbef"))
        painter.fillRect(QRectF(rect.left(), zero_y, rect.width(), max(0.0, rect.bottom() - zero_y)), QColor("#f0f6fb"))
        self._draw_y_ticks(painter, rect, [-limit, -limit / 2.0, 0.0, limit / 2.0, limit], lo, hi)
        painter.setPen(QPen(QColor("#6a6a6a"), 1.4))
        painter.drawLine(QPointF(rect.left(), zero_y), QPointF(rect.right(), zero_y))
        self._draw_segmented_path(painter, x, y, clipped_values, QColor("#6a994e"), QColor("#457b9d"), 2.5)
        clipped_high = values > hi
        clipped_low = values < lo
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(209, 73, 91, 130))
        for xx in x[clipped_high]:
            painter.drawEllipse(QPointF(float(xx), rect.top() + 4.0), 2.2, 2.2)
        painter.setBrush(QColor(69, 123, 157, 130))
        for xx in x[clipped_low]:
            painter.drawEllipse(QPointF(float(xx), rect.bottom() - 4.0), 2.2, 2.2)
        painter.setFont(QFont("Helvetica Neue", 8, QFont.Weight.DemiBold))
        painter.setPen(QColor(80, 80, 80, 150))
        painter.drawText(QRectF(rect.left() + 8, rect.top() + 34, rect.width() - 16, 16), Qt.AlignmentFlag.AlignLeft, "focused scale; dots mark clipped tails")
        self._draw_axis_text(painter, rect, "Days from nearest CAD epoch", "km", lo, hi, False)
        cursor_x = self._draw_time_cursor(painter, rect)
        if cursor_x is not None:
            plot_residual = float(np.clip(current_residual, lo, hi))
            color = QColor("#6a994e") if current_residual >= 0.0 else QColor("#457b9d")
            painter.setPen(QPen(QColor("#111111"), 1.0))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(cursor_x, float(self._map_y_linear(rect, plot_residual, lo, hi))), 5.0, 5.0)
            suffix = " clipped" if current_residual < lo or current_residual > hi else ""
            self._draw_value_badge(painter, rect, f"{current_residual:+,.0f} km{suffix}", color)


class FigureTile(QFrame):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path.resolve()
        self.setObjectName("figureTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        preview = QLabel()
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setMinimumSize(360, 220)
        preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        pixmap = QPixmap(str(self.path))
        if pixmap.isNull():
            preview.setText("Preview unavailable")
        else:
            preview.setPixmap(
                pixmap.scaled(
                    720,
                    410,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        title = QLabel(self.path.stem.replace("fig_", "").replace("_", " ").title())
        title.setObjectName("figureTitle")
        title.setWordWrap(True)
        open_button = QToolButton()
        open_button.setToolTip("Open full-resolution figure")
        open_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        open_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))
        )
        footer = QHBoxLayout()
        footer.addWidget(title, 1)
        footer.addWidget(open_button)
        layout.addWidget(preview, 1)
        layout.addLayout(footer)


class FigureGallery(QWidget):
    def __init__(self, data: RunData) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        heading = QLabel(f"Generated Figures  |  {len(data.figures)} available")
        heading.setObjectName("panelTitle")
        root.addWidget(heading)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        if data.figures:
            priority = {
                "fig_public_close_approach_dashboard.png": 0,
                "fig_dynamical_integrator_3d_trajectory.png": 1,
                "fig_dynamical_integrator_close_approach_zoom.png": 2,
                "fig_dynamical_integrator_residuals.png": 3,
                "fig_public_force_budget.png": 4,
                "fig_public_hypothesis_diagnostics.png": 5,
            }
            figures = sorted(
                data.figures,
                key=lambda path: (priority.get(path.name, 50), path.name),
            )
            for index, path in enumerate(figures):
                grid.addWidget(FigureTile(path), index // 2, index % 2)
        else:
            empty = QLabel("This bundle contains validated tables but no generated PNG figures.")
            empty.setObjectName("emptyState")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(empty, 0, 0, 1, 2)
        grid.setRowStretch(grid.rowCount(), 1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)


class OutputExplorer(QWidget):
    def __init__(self, data: RunData) -> None:
        super().__init__()
        self.data = data
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        self.tabs = QTabWidget()
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.setContentsMargins(0, 0, 0, 0)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter epochs or values")
        self.filter_edit.textChanged.connect(self._filter_rows)
        table_layout.addWidget(self.filter_edit)
        table_layout.addWidget(self.table, 1)
        self.tabs.addTab(table_page, "Time Series")

        self.report_tree = QTreeWidget()
        self.report_tree.setHeaderLabels(["Field", "Value"])
        self.report_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.report_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tabs.addTab(self.report_tree, "Validated Report")

        artifacts = QTreeWidget()
        artifacts.setHeaderLabels(["Artifact", "Path"])
        artifacts.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        artifacts.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for path in sorted(data.bundle.iterdir(), key=lambda item: item.name):
            if path.is_file():
                item = QTreeWidgetItem([path.name, str(path)])
                item.setData(0, Qt.ItemDataRole.UserRole, str(path))
                artifacts.addTopLevelItem(item)
        artifacts.itemDoubleClicked.connect(self._open_artifact)
        self.tabs.addTab(artifacts, "Artifacts")
        root.addWidget(self.tabs, 1)
        self._populate_table()
        self._populate_report_tree()

    def _populate_table(self) -> None:
        headers = ["Epoch", "Range km", "Horizons km", "Residual km", "Speed km/s", "Range rate km/s", "GI log10", "OI log10"]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        max_rows = 2500
        indices = np.linspace(
            0,
            len(self.data.jd) - 1,
            min(max_rows, len(self.data.jd)),
        ).astype(int)
        self.table.setRowCount(len(indices))
        rates = self.data.range_rate_km_s
        for row_index, source_index in enumerate(indices):
            values = [
                _short_date(self.data.calendar[source_index]),
                f"{self.data.integrated_dist_au[source_index] * AU_KM:.6f}",
                f"{self.data.horizons_dist_au[source_index] * AU_KM:.6f}",
                f"{self.data.residual_km[source_index]:.6f}",
                f"{self.data.speed_km_s[source_index]:.9f}",
                f"{rates[source_index]:.9f}",
                f"{self.data.gi_log[source_index]:.9f}",
                f"{self.data.oi_log[source_index]:.9f}",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column > 0:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row_index, column, item)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in range(1, len(headers)):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)

    def _populate_report_tree(self) -> None:
        def add_value(parent: QTreeWidgetItem | QTreeWidget, key: str, value: Any) -> None:
            if isinstance(value, dict):
                item = QTreeWidgetItem([str(key), ""])
                parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)
                for child_key, child_value in value.items():
                    add_value(item, str(child_key), child_value)
            elif isinstance(value, list):
                summary = f"{len(value)} items"
                item = QTreeWidgetItem([str(key), summary])
                parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)
                for index, child_value in enumerate(value[:200]):
                    add_value(item, f"[{index}]", child_value)
            else:
                item = QTreeWidgetItem([str(key), str(value)])
                parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)

        for key, value in self.data.report.items():
            add_value(self.report_tree, str(key), value)

    def _filter_rows(self, text: str) -> None:
        query = text.strip().lower()
        for row in range(self.table.rowCount()):
            visible = not query or any(
                query in (self.table.item(row, column).text().lower() if self.table.item(row, column) else "")
                for column in range(self.table.columnCount())
            )
            self.table.setRowHidden(row, not visible)

    def _open_artifact(self, item: QTreeWidgetItem, column: int) -> None:
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class DetailPanel(QWidget):
    def __init__(self, data: RunData) -> None:
        super().__init__()
        self.data = data
        dyn = data.report.get("dynamics", {})
        nd = dyn.get("numerical_diagnostics", {})
        cadence = str(dyn.get("horizons_step", "n/a"))
        prediction_mode = str(nd.get("prediction_mode", "n/a"))
        forecast_tier = str(nd.get("forecast_tier_label", nd.get("forecast_tier", "n/a")))
        trust_claim = str(nd.get("trust_claim", "n/a")).replace("_", " ")
        initial_source = str(nd.get("initial_state_source", "n/a")).replace("_", " ")
        refresh_count = int(float(nd.get("state_refresh_count", 0.0))) if nd.get("state_refresh_count") is not None else 0
        refresh_days = float(nd.get("state_refresh_segment_days", 0.0) or 0.0)
        refresh_text = "none" if refresh_count <= 0 else f"{refresh_count} / {refresh_days:g} d"
        protocol = str(nd.get("forecast_protocol", "n/a")).replace("_", " ")
        future_use = str(nd.get("future_object_state_use", "n/a")).replace("_", " ")
        hypothesis_role = str(nd.get("hypothesis_layer_role", "diagnostic only")).replace("_", " ")
        tier_c_status = str(
            nd.get("tier_c_trust_status", nd.get("od_preforecast_gate_status", "n/a"))
        ).replace("_", " ")
        holdout_samples = int(float(nd.get("validation_sample_count", dyn.get("n_samples", len(data.jd))) or 0))
        cad_anchor_rmse = nd.get("cad_anchor_integrated_rmse_km", dyn.get("validation_rmse_km", float("nan")))
        branch_status = str(nd.get("astrometry_branch_ambiguity_status", "n/a")).replace("_", " ")
        branch_spread = _fmt_km(float(nd.get("astrometry_branch_cutoff_position_spread_km", float("nan"))))
        branch_velocity = float(nd.get("astrometry_branch_cutoff_velocity_spread_m_s", float("nan")))
        branch_velocity_text = "n/a" if not math.isfinite(branch_velocity) else f"{branch_velocity:.3g} m/s"
        self.trust_cards: dict[str, StatCard] = {
            "tier": StatCard("Forecast Tier", forecast_tier, "#ffe8a3"),
            "mode": StatCard("Prediction Mode", prediction_mode.replace("_", " "), "#ffd166"),
            "trust": StatCard("Trust Claim", trust_claim, "#cdeac0"),
            "init": StatCard("Initial State", initial_source, "#bde0fe"),
            "protocol": StatCard("Forecast Protocol", protocol, "#f7d6e0"),
            "refresh": StatCard("State Refresh", refresh_text, "#ffb703"),
            "future_use": StatCard("Future States", future_use, "#a3cef1"),
            "hypothesis": StatCard("PDF Layer", hypothesis_role, "#ffe8a3"),
            "tier_c_status": StatCard("Tier C Trust", tier_c_status, "#ff7b93"),
            "val_rmse": StatCard("Validation RMSE", _fmt_km(float(dyn.get("validation_rmse_km", float("nan")))), "#a8dadc"),
            "cad_error": StatCard("Nearest CAD Error", _fmt_km(float(dyn.get("cad_validation_error_km", float("nan")))), "#7df9ff"),
            "cad_rmse": StatCard("CAD Anchor RMSE", _fmt_km(float(cad_anchor_rmse)), "#b8f2e6"),
            "cadence": StatCard("Sample Cadence", cadence, "#cdb4db"),
            "branch_status": StatCard("Branch Stability", branch_status, "#f7d6e0"),
            "branch_spread": StatCard("Branch Spread", branch_spread, "#ffb703"),
            "branch_velocity": StatCard("Branch Drift", branch_velocity_text, "#e9c46a"),
            "global_gate": StatCard("Global Forecast Gate", _fmt_gate(nd.get("global_residual_gate_accepted")), "#f4a261"),
            "local_gate": StatCard("Local Sample Gate", _fmt_gate(nd.get("local_gate_accepted")), "#e9c46a"),
            "tf_gate": StatCard("CAD Reconstruction Gate", _fmt_gate(nd.get("tensorflow_continuous_anchor_gate_accepted")), "#d8a2ff"),
            "samples": StatCard("Samples", f"{int(dyn.get('n_samples', len(data.jd))):,}", "#96f7a6"),
            "holdout": StatCard("Holdout Samples", f"{holdout_samples:,}", "#d0f4de"),
        }
        self.cards: dict[str, StatCard] = {
            "date": StatCard("Current Epoch", "n/a", "#71d3ff"),
            "distance": StatCard("Integrated Range", "n/a", "#96f7a6"),
            "horizons": StatCard("Horizons Range", "n/a", "#a8dadc"),
            "residual": StatCard("Horizons Residual", "n/a", "#ff7b93"),
            "speed": StatCard("Heliocentric Speed", "n/a", "#d8a2ff"),
            "gi": StatCard("log10 |GI_N|", "n/a", "#ffcc66"),
            "oi": StatCard("log10 |OI_N|", "n/a", "#ff9f7a"),
            "cov": StatCard("Median Cov90", _fmt_km(float(nd.get("covariance_width90_km_median", float("nan")))), "#b8f2e6"),
            "cascade": StatCard("Cascade Accel", f"{float(nd.get('cascade_acceleration_au_d2_median', float('nan'))):.3e} au/d2", "#f4a261"),
            "phase": StatCard("Phase Accel", f"{float(nd.get('phase_acceleration_au_d2_median', float('nan'))):.3e} au/d2", "#e9c46a"),
            "solar_gr": StatCard("Solar GR Accel", f"{float(nd.get('solar_gr_acceleration_au_d2_median', float('nan'))):.3e} au/d2", "#e76f51"),
            "nongrav": StatCard("A1/A2 Accel", f"{float(nd.get('standard_nongrav_acceleration_au_d2_median', float('nan'))):.3e} au/d2", "#2a9d8f"),
            "frame": StatCard("Dynamics Frame", str(nd.get("dynamics_frame", "n/a")), "#bde0fe"),
            "earth": StatCard("Earth Geometry", data.earth_source, "#3da9fc"),
        }
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        trust_title = QLabel("Trust / Validation")
        trust_title.setObjectName("panelTitle")
        layout.addWidget(trust_title)
        trust_grid = QGridLayout()
        trust_grid.setHorizontalSpacing(10)
        trust_grid.setVerticalSpacing(10)
        for i, card in enumerate(self.trust_cards.values()):
            trust_grid.addWidget(card, i // 2, i % 2)
        layout.addLayout(trust_grid)

        title = QLabel("Live Dynamics Fields")
        title.setObjectName("panelTitle")
        layout.addWidget(title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for i, card in enumerate(self.cards.values()):
            grid.addWidget(card, i // 2, i % 2)
        layout.addLayout(grid)
        self.anchor_label = QLabel()
        self.anchor_label.setObjectName("anchorBox")
        self.anchor_label.setWordWrap(True)
        layout.addWidget(self.anchor_label)
        layout.addStretch(1)
        self.setMinimumWidth(370)

    def update_index(self, index: int) -> None:
        data = self.data
        self.cards["date"].set_value(_short_date(data.calendar[index]))
        self.cards["distance"].set_value(_fmt_km(float(data.integrated_dist_au[index] * AU_KM)))
        self.cards["horizons"].set_value(_fmt_km(float(data.horizons_dist_au[index] * AU_KM)))
        self.cards["residual"].set_value(_fmt_km(float(data.residual_km[index])))
        self.cards["speed"].set_value(f"{float(data.speed_km_s[index]):.3f} km/s")
        self.cards["gi"].set_value(f"{float(data.gi_log[index]):.3f}")
        self.cards["oi"].set_value(f"{float(data.oi_log[index]):.3f}")
        if data.anchors:
            nearest = min(data.anchors, key=lambda anchor: abs(anchor.nearest_index - index))
            self.anchor_label.setText(
                "Nearest CAD anchor\n"
                f"{nearest.label}\n"
                f"CAD range: {_fmt_km(nearest.cad_distance_km)}\n"
                f"Integrated - CAD: {_fmt_km(nearest.integrated_minus_cad_km)}\n"
                f"Horizons - CAD: {_fmt_km(nearest.horizons_minus_cad_km)}"
            )


class MainWindow(QMainWindow):
    def __init__(self, data: RunData, autoplay: bool = True) -> None:
        super().__init__()
        self.data = data
        self.companions = load_companion_runs(data)
        self._next_window: MainWindow | None = None
        self.setWindowTitle("ASTEROID-NEO Immersive Dynamics Infographic")
        self.resize(1560, 980)
        self.setMinimumSize(1080, 720)
        self.canvas = TrajectoryCanvas(data, self.companions)
        self.details = DetailPanel(data)
        self.sparkline = Sparkline(data)
        self.dashboard = CloseApproachDashboard(data)
        self.figure_gallery = FigureGallery(data)
        self.output_explorer = OutputExplorer(data)
        self.play_button = QPushButton("Pause" if autoplay else "Play")
        self.scrubber = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.trail_slider = QSlider(Qt.Orientation.Horizontal)
        self.metric_combo = QComboBox()
        self.view_combo = QComboBox()
        self.auto_rotate = QCheckBox("Auto rotate")
        self.show_comparisons = QCheckBox("Tier overlays")
        self.show_velocity = QCheckBox("Velocity")
        self.show_anchors = QCheckBox("CAD anchors")
        self.show_context = QCheckBox("Sun / Earth")
        self._build_ui()
        self._connect()
        if autoplay:
            self.canvas.play()
        self.details.update_index(0)
        self.statusBar().showMessage(
            f"Loaded {data.bundle}  |  {len(self.companions)} companion trajectories"
        )

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = self._make_header()
        root.addWidget(header)
        controls = self._make_controls()
        root.addWidget(controls)

        self.workspace_tabs = QTabWidget()
        self.workspace_tabs.setDocumentMode(True)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self.canvas, 4)
        left_layout.addWidget(self.sparkline, 1)
        splitter.addWidget(left)
        detail_scroll = QScrollArea()
        detail_scroll.setWidgetResizable(True)
        detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        detail_scroll.setMinimumHeight(0)
        detail_scroll.setMinimumWidth(430)
        detail_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        detail_scroll.setWidget(self.details)
        splitter.addWidget(detail_scroll)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        self.workspace_tabs.addTab(splitter, "Trajectory")

        analysis_splitter = QSplitter(Qt.Orientation.Vertical)
        analysis_splitter.addWidget(self.dashboard)
        analysis_splitter.addWidget(self.figure_gallery)
        analysis_splitter.setStretchFactor(0, 3)
        analysis_splitter.setStretchFactor(1, 2)
        self.workspace_tabs.addTab(analysis_splitter, "Analysis + Figures")
        self.workspace_tabs.addTab(self.output_explorer, "Data + Report")
        root.addWidget(self.workspace_tabs, 1)
        self.setCentralWidget(central)
        self._make_menu()
        self._apply_style()

    def _make_header(self) -> QWidget:
        dyn = self.data.report.get("dynamics", {})
        obj = self.data.report.get("object", {})
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 12, 18, 12)
        text = QLabel(
            f"{obj.get('fullname', '99942 Apophis')}  |  "
            f"{dyn.get('n_samples', len(self.data.jd)):,} samples  |  "
            f"Nearest CAD error {_fmt_km(float(dyn.get('cad_validation_error_km', float('nan'))))}"
        )
        text.setObjectName("headerTitle")
        bundle_parts = self.data.bundle.parts
        compact_bundle = str(Path(*bundle_parts[-4:])) if len(bundle_parts) > 4 else str(self.data.bundle)
        bundle = QLabel(compact_bundle)
        bundle.setToolTip(str(self.data.bundle))
        bundle.setObjectName("headerPath")
        layout.addWidget(text, 1)
        layout.addWidget(bundle)
        return header

    def _make_controls(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("controls")
        layout = QGridLayout(panel)
        layout.setContentsMargins(14, 8, 14, 9)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(7)
        self.scrubber.setRange(0, len(self.data.jd) - 1)
        self.scrubber.setSingleStep(max(1, len(self.data.jd) // 1000))
        self.speed_slider.setRange(1, max(2, len(self.data.jd) // 90))
        self.speed_slider.setValue(self.canvas.step)
        self.trail_slider.setRange(80, min(3000, len(self.data.jd)))
        self.trail_slider.setValue(self.canvas.trail_points)
        self.auto_rotate.setChecked(False)
        self.show_comparisons.setChecked(bool(self.companions))
        self.show_comparisons.setEnabled(bool(self.companions))
        self.show_velocity.setChecked(True)
        self.show_anchors.setChecked(True)
        self.show_context.setChecked(True)
        self.view_combo.addItems(
            [
                "Auto encounter focus",
                "Solar frame",
                "Earth-Moon context",
                "2029 encounter",
            ]
        )
        self.metric_combo.addItems(["residual", "range delta", "integrated range", "horizons range", "speed", "gi", "oi"])
        self.play_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause)
        )

        layout.addWidget(self.play_button, 0, 0)
        layout.addWidget(QLabel("View"), 0, 1)
        layout.addWidget(self.view_combo, 0, 2)
        layout.addWidget(QLabel("Timeline"), 0, 3)
        layout.addWidget(self.scrubber, 0, 4, 1, 8)
        layout.addWidget(QLabel("Speed"), 1, 0)
        layout.addWidget(self.speed_slider, 1, 1, 1, 2)
        layout.addWidget(QLabel("Trail"), 1, 3)
        layout.addWidget(self.trail_slider, 1, 4, 1, 2)
        layout.addWidget(QLabel("Field"), 1, 6)
        layout.addWidget(self.metric_combo, 1, 7)
        layout.addWidget(self.show_comparisons, 1, 8)
        layout.addWidget(self.show_velocity, 1, 9)
        layout.addWidget(self.show_anchors, 1, 10)
        layout.addWidget(self.show_context, 1, 11)
        layout.addWidget(self.auto_rotate, 1, 12)
        layout.setColumnStretch(4, 4)
        layout.setColumnStretch(11, 1)
        return panel

    def _make_menu(self) -> None:
        toolbar = QToolBar("Run")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)
        open_action = QAction("Open Bundle", self)
        open_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_bundle)
        toolbar.addAction(open_action)
        reset_action = QAction("Reset Camera", self)
        reset_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        reset_action.setShortcut("R")
        reset_action.triggered.connect(self._reset_camera)
        toolbar.addAction(reset_action)
        jump_action = QAction("Jump 2029 Encounter", self)
        jump_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowForward))
        jump_action.setShortcut("J")
        jump_action.triggered.connect(self._jump_close_approach)
        toolbar.addAction(jump_action)
        screenshot_action = QAction("Export View", self)
        screenshot_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        screenshot_action.setShortcut("Ctrl+Shift+S")
        screenshot_action.triggered.connect(self._export_view)
        toolbar.addAction(screenshot_action)
        folder_action = QAction("Open Output Folder", self)
        folder_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        folder_action.triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.data.bundle)))
        )
        toolbar.addAction(folder_action)
        play_action = QAction(self)
        play_action.setShortcut("Space")
        play_action.triggered.connect(self._toggle_play)
        self.addAction(play_action)

    def _connect(self) -> None:
        self.canvas.indexChanged.connect(self.scrubber.setValue)
        self.canvas.indexChanged.connect(self.details.update_index)
        self.canvas.indexChanged.connect(self.sparkline.set_index)
        self.canvas.indexChanged.connect(self.dashboard.set_index)
        self.scrubber.valueChanged.connect(self.canvas.set_index)
        self.speed_slider.valueChanged.connect(self.canvas.set_speed)
        self.trail_slider.valueChanged.connect(self.canvas.set_trail)
        self.auto_rotate.toggled.connect(self.canvas.set_auto_rotate)
        self.show_comparisons.toggled.connect(self.canvas.set_show_comparisons)
        self.show_velocity.toggled.connect(self.canvas.set_show_velocity)
        self.show_anchors.toggled.connect(self.canvas.set_show_anchors)
        self.show_context.toggled.connect(self.canvas.set_show_context)
        self.view_combo.currentTextChanged.connect(self.canvas.set_view_mode)
        self.metric_combo.currentTextChanged.connect(self.sparkline.set_metric)
        self.play_button.clicked.connect(self._toggle_play)

    def _toggle_play(self) -> None:
        running = not self.canvas.timer.isActive()
        self.canvas.set_running(running)
        self.play_button.setText("Pause" if running else "Play")
        self.play_button.setIcon(
            self.style().standardIcon(
                QStyle.StandardPixmap.SP_MediaPause
                if running
                else QStyle.StandardPixmap.SP_MediaPlay
            )
        )

    def _reset_camera(self) -> None:
        self.canvas.yaw = -0.72
        self.canvas.pitch = 0.52
        self.canvas.zoom = 0.92
        self.canvas.update()

    def _jump_close_approach(self) -> None:
        self.canvas.pause()
        self.play_button.setText("Play")
        self.play_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.view_combo.setCurrentText("2029 encounter")
        self.canvas.set_index(self.data.close_index)
        self.canvas.zoom = 1.25
        self.canvas.update()

    def _open_bundle(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open ASTEROID-NEO output bundle", str(self.data.bundle))
        if not path:
            return
        try:
            data = load_run(Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not open bundle", str(exc))
            return
        self.canvas.pause()
        self._next_window = MainWindow(data)
        self._next_window.show()
        self.close()

    def _export_view(self) -> None:
        suggested = self.data.bundle / "viewer_workspace.png"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export current workspace",
            str(suggested),
            "PNG image (*.png)",
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        if not self.grab().save(str(target), "PNG"):
            QMessageBox.critical(self, "Export failed", f"Could not write {target}")
            return
        self.statusBar().showMessage(f"Exported {target}", 8000)

    def closeEvent(self, event: Any) -> None:
        self.canvas.pause()
        super().closeEvent(event)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0d1117;
                color: #eaf4ff;
                font-family: "Helvetica Neue", Arial, sans-serif;
            }
            QFrame#header {
                background: #161b22;
                border-bottom: 1px solid rgba(255,255,255,38);
            }
            QLabel#headerTitle {
                font-size: 18px;
                font-weight: 800;
                color: #f7fbff;
            }
            QLabel#headerPath {
                color: rgba(216,229,242,165);
                font-size: 11px;
            }
            QLabel#panelTitle {
                font-size: 18px;
                font-weight: 800;
                color: #f7fbff;
                padding-bottom: 6px;
            }
            QLabel#anchorBox {
                border: 1px solid rgba(255,255,255,30);
                background: rgba(255,255,255,9);
                border-radius: 8px;
                padding: 12px;
                color: #dcecff;
                font-size: 13px;
                line-height: 1.35;
            }
            QFrame#controls {
                background: #171c23;
                border-top: 1px solid rgba(255,255,255,32);
                border-bottom: 1px solid rgba(255,255,255,24);
            }
            QPushButton {
                background: #163557;
                border: 1px solid #2b6da6;
                border-radius: 7px;
                padding: 8px 16px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #1e4771;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #26384e;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #71d3ff;
                width: 15px;
                margin: -6px 0;
                border-radius: 7px;
            }
            QComboBox {
                background: #20262e;
                border: 1px solid #46505c;
                padding: 6px 10px;
                border-radius: 6px;
            }
            QLineEdit {
                background: #151a20;
                border: 1px solid #46505c;
                border-radius: 5px;
                padding: 7px 10px;
                selection-background-color: #2b6da6;
            }
            QCheckBox {
                spacing: 8px;
            }
            QTabWidget::pane {
                border: 0;
                border-top: 1px solid rgba(255,255,255,24);
            }
            QTabBar::tab {
                background: #171c23;
                color: #b9c7d7;
                padding: 9px 18px;
                border-right: 1px solid rgba(255,255,255,18);
            }
            QTabBar::tab:selected {
                background: #252c35;
                color: #ffffff;
                border-bottom: 2px solid #71d3ff;
            }
            QTableWidget, QTreeWidget {
                background: #101419;
                alternate-background-color: #171c22;
                border: 1px solid #343c46;
                gridline-color: #2b323b;
                selection-background-color: #24577d;
            }
            QHeaderView::section {
                background: #20262e;
                color: #eaf4ff;
                border: 0;
                border-right: 1px solid #343c46;
                padding: 7px;
                font-weight: 700;
            }
            QFrame#figureTile {
                background: #151a20;
                border: 1px solid #343c46;
                border-radius: 7px;
            }
            QLabel#figureTitle {
                color: #f5f8ff;
                font-size: 13px;
                font-weight: 700;
            }
            QLabel#emptyState {
                color: #aebdca;
                font-size: 15px;
                padding: 50px;
            }
            QToolBar, QStatusBar {
                background: #151a20;
                border: 0;
                color: #c9d6e2;
            }
            QToolButton {
                background: transparent;
                border: 1px solid transparent;
                padding: 6px;
            }
            QToolButton:hover {
                background: #252c35;
                border-color: #46505c;
                border-radius: 5px;
            }
            """
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Qt6 orbital workbench for validated ASTEROID-NEO run outputs.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Output directory containing report.json and the generated dynamics CSV tables.",
    )
    parser.add_argument("--no-autoplay", action="store_true", help="Open with trajectory playback paused.")
    parser.add_argument("--start-encounter", action="store_true", help="Open at the nearest 2029 CAD encounter.")
    parser.add_argument("--smoke-test", action="store_true", help="Render one offscreen frame and exit.")
    parser.add_argument(
        "--smoke-tab",
        choices=["trajectory", "analysis", "data"],
        default="trajectory",
        help="Workspace tab rendered by --smoke-test.",
    )
    parser.add_argument(
        "--smoke-screenshot",
        type=Path,
        default=Path("outputs/viewer_smoke_test.png"),
        help="Screenshot path used with --smoke-test.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    bundle = args.bundle if args.bundle is not None else find_default_bundle()
    data = load_run(bundle)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle(QStyleFactory.create("Fusion"))
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0d1117"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#eaf4ff"))
    app.setPalette(palette)
    window = MainWindow(data, autoplay=not args.no_autoplay and not args.smoke_test)
    window.show()
    if args.start_encounter or args.smoke_test:
        window._jump_close_approach()
    if args.smoke_test:
        window.workspace_tabs.setCurrentIndex(
            {"trajectory": 0, "analysis": 1, "data": 2}[args.smoke_tab]
        )
        for _ in range(4):
            app.processEvents()
        target = args.smoke_screenshot.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not window.grab().save(str(target), "PNG"):
            raise RuntimeError(f"Could not write smoke-test screenshot: {target}")
        print(f"viewer smoke test wrote {target}")
        window.close()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
