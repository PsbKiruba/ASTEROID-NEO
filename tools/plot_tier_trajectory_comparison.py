#!/usr/bin/env python3
"""Create Tier A/B/C trajectory comparison figures from benchmark outputs."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_asteroid_neo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec


AU_KM = 149_597_870.700
LUNAR_DISTANCE_KM = 384_400.0


@dataclass(frozen=True)
class Bundle:
    label: str
    short_label: str
    folder: Path
    color: str
    linestyle: str
    linewidth: float
    alpha: float


def _float(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_report(folder: Path) -> dict[str, Any]:
    with (folder / "report.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def _load_bundle(bundle: Bundle) -> dict[str, Any]:
    timeseries = pd.read_csv(bundle.folder / "table_dynamical_integrator_timeseries.csv")
    anchors = pd.read_csv(bundle.folder / "table_dynamical_integrator_anchor_validation.csv")
    report = _load_report(bundle.folder)
    return {"bundle": bundle, "timeseries": timeseries, "anchors": anchors, "report": report}


def _diagnostics(item: dict[str, Any]) -> dict[str, Any]:
    return item.get("report", {}).get("dynamics", {}).get("numerical_diagnostics", {})


def _nearest_cad_jd(loaded: list[dict[str, Any]]) -> float:
    rows = []
    for item in loaded:
        anchors = item["anchors"]
        if {"cad_jd_tdb", "cad_distance_km"}.issubset(anchors.columns):
            rows.extend(anchors[["cad_jd_tdb", "cad_distance_km"]].dropna().to_dict("records"))
    if not rows:
        raise ValueError("No CAD anchor rows found.")
    row = min(rows, key=lambda r: float(r["cad_distance_km"]))
    return float(row["cad_jd_tdb"])


def _metrics(item: dict[str, Any]) -> dict[str, Any]:
    report = item["report"]
    dynamics = report.get("dynamics", {})
    diagnostics = _diagnostics(item)
    return {
        "tier": diagnostics.get("forecast_tier", ""),
        "trust": diagnostics.get("trust_claim", dynamics.get("trust_claim", "")),
        "rmse_km": _float(dynamics.get("validation_rmse_km")),
        "cad_rmse_km": _float(diagnostics.get("cad_anchor_integrated_rmse_km")),
        "nearest_cad_error_km": _float(dynamics.get("cad_validation_error_km")),
        "fit_rms_arcsec": _float(diagnostics.get("astrometry_fit_rms_arcsec")),
        "holdout_rms_arcsec": _float(diagnostics.get("astrometry_fit_holdout_rms_arcsec")),
        "branch_status": diagnostics.get("astrometry_branch_ambiguity_status", ""),
        "branch_pos_km": _float(diagnostics.get("astrometry_branch_cutoff_position_spread_km"), 0.0),
        "branch_vel_m_s": _float(diagnostics.get("astrometry_branch_cutoff_velocity_spread_m_s"), 0.0),
        "failure_mode": diagnostics.get("tier_c_forecast_failure_mode", ""),
    }


def _downsample(frame: pd.DataFrame, limit: int = 900) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame
    idx = np.unique(np.linspace(0, len(frame) - 1, limit).astype(int))
    return frame.iloc[idx]


def _set_equal_3d(ax: Any, xs: list[np.ndarray], ys: list[np.ndarray], zs: list[np.ndarray]) -> None:
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = np.concatenate(zs)
    cx, cy, cz = np.nanmean(x), np.nanmean(y), np.nanmean(z)
    span = max(np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y), np.nanmax(z) - np.nanmin(z))
    radius = max(span / 2.0, 0.1)
    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius, cy + radius)
    ax.set_zlim(cz - radius, cz + radius)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass


def _format_ratio(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if value >= 100:
        return f"{value:.0f}x"
    if value >= 10:
        return f"{value:.1f}x"
    return f"{value:.2f}x"


def _range_rate_km_s(frame: pd.DataFrame) -> np.ndarray:
    jd = frame["jd_tdb"].to_numpy(float)
    distance_km = frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM
    if len(jd) < 2:
        return np.full_like(distance_km, np.nan)
    return np.gradient(distance_km, jd * 86_400.0)


def _speed_km_s(frame: pd.DataFrame) -> np.ndarray:
    vx = frame["integrated_helio_vx_au_d"].to_numpy(float)
    vy = frame["integrated_helio_vy_au_d"].to_numpy(float)
    vz = frame["integrated_helio_vz_au_d"].to_numpy(float)
    return np.sqrt(vx * vx + vy * vy + vz * vz) * AU_KM / 86_400.0


def _load_optional_csv(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def create_peer_figure(loaded: list[dict[str, Any]], output: Path) -> None:
    nearest_cad = _nearest_cad_jd(loaded)
    main = [item for item in loaded if item["bundle"].short_label in {"Tier A", "Tier B", "Tier C"}]
    c_main = next(item for item in main if item["bundle"].short_label == "Tier C")
    c_metric = _metrics(c_main)
    c_folder = c_main["bundle"].folder
    c_residuals = _load_optional_csv(c_folder, "table_tier_c_astrometry_residuals.csv")
    c_covariance = _load_optional_csv(c_folder, "table_tier_c_od_covariance_forecast.csv")

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "figure.facecolor": "#f7f7f4",
            "axes.facecolor": "#fbfbf8",
            "savefig.facecolor": "#f7f7f4",
            "axes.edgecolor": "#2b2b2b",
            "axes.grid": True,
            "grid.alpha": 0.22,
        }
    )

    fig = plt.figure(figsize=(19.5, 13.2), constrained_layout=False)
    gs = GridSpec(3, 3, figure=fig, width_ratios=[1.38, 1.0, 1.0], height_ratios=[1.0, 1.0, 0.96], wspace=0.28, hspace=0.38)
    ax3d = fig.add_subplot(gs[0:2, 0], projection="3d")
    ax_range = fig.add_subplot(gs[0, 1])
    ax_residual = fig.add_subplot(gs[0, 2])
    ax_rate = fig.add_subplot(gs[1, 1])
    ax_speed = fig.add_subplot(gs[1, 2])
    ax_od = fig.add_subplot(gs[2, 0])
    ax_cov = fig.add_subplot(gs[2, 1])
    ax_anchor = fig.add_subplot(gs[2, 2])

    fig.suptitle("Apophis Tier A/B/C Peer Trajectory Diagnostics", fontsize=18, y=0.985)
    fig.text(
        0.5,
        0.957,
        "Extra curves: CAD anchors, forecast cutoff, range rate, Tier C-minus-B range deviation, OD residuals, OD covariance width, and CAD-anchor residuals.",
        ha="center",
        fontsize=10.5,
        color="#3a3a3a",
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    xyz = ([], [], [])
    ax3d.plot(np.cos(theta), np.sin(theta), np.zeros_like(theta), color="#9aa0a6", lw=0.9, ls=":", label="1 au")
    ax3d.scatter([0.0], [0.0], [0.0], s=105, color="#f4b942", edgecolor="#503b00", linewidth=0.7, label="Sun")
    c_full = c_main["timeseries"]
    c_full_resid = np.abs(c_full["integrated_minus_horizons_km"].to_numpy(float))
    c_max_resid_i = int(np.nanargmax(c_full_resid))
    for item in loaded:
        bundle = item["bundle"]
        frame = _downsample(item["timeseries"], 850)
        x = frame["integrated_helio_x_au"].to_numpy(float)
        y = frame["integrated_helio_y_au"].to_numpy(float)
        z = frame["integrated_helio_z_au"].to_numpy(float)
        jd = frame["jd_tdb"].to_numpy(float)
        xyz[0].append(x)
        xyz[1].append(y)
        xyz[2].append(z)
        alpha = bundle.alpha if bundle.short_label in {"Tier A", "Tier B", "Tier C"} else 0.34
        ax3d.plot(x, y, z, color=bundle.color, lw=bundle.linewidth, ls=bundle.linestyle, alpha=alpha, label=bundle.short_label)
        cad_i = int(np.nanargmin(np.abs(jd - nearest_cad)))
        ax3d.scatter([x[cad_i]], [y[cad_i]], [z[cad_i]], s=35, color=bundle.color, edgecolor="black", linewidth=0.45, alpha=alpha)
        cutoff = _float(_metrics(item).get("forecast_cutoff_jd_tdb"), math.nan)
        if not math.isfinite(cutoff):
            cutoff = _float(item["report"].get("dynamics", {}).get("numerical_diagnostics", {}).get("forecast_cutoff_jd_tdb"))
        if math.isfinite(cutoff):
            cut_i = int(np.nanargmin(np.abs(jd - cutoff)))
            ax3d.scatter([x[cut_i]], [y[cut_i]], [z[cut_i]], s=26, marker="s", color=bundle.color, edgecolor="#111111", linewidth=0.4, alpha=alpha)
        if bundle.short_label == "Tier C":
            full = item["timeseries"]
            max_jd = float(c_full.iloc[c_max_resid_i]["jd_tdb"])
            max_i = int(np.nanargmin(np.abs(jd - max_jd)))
            ax3d.scatter(
                [x[max_i]],
                [y[max_i]],
                [z[max_i]],
                s=72,
                marker="X",
                color="#9c1c1c",
                edgecolor="white",
                linewidth=0.55,
                alpha=0.98,
                label="Tier C max deviation",
            )
            ax3d.text(x[max_i], y[max_i], z[max_i] + 0.045, "max Tier C\nresidual", color="#8a1f1f", fontsize=8)
    _set_equal_3d(ax3d, xyz[0] + [np.cos(theta)], xyz[1] + [np.sin(theta)], xyz[2] + [np.zeros_like(theta)])
    ax3d.set_title("Integrated Heliocentric Paths")
    ax3d.set_xlabel("X (au)")
    ax3d.set_ylabel("Y (au)")
    ax3d.set_zlabel("Z (au)")
    ax3d.view_init(elev=23, azim=-52)
    ax3d.legend(loc="upper left", frameon=True)

    anchor_union = pd.concat([item["anchors"] for item in main], ignore_index=True)
    anchor_union = anchor_union.drop_duplicates(subset=["cad_jd_tdb", "cad_distance_km"]).sort_values("cad_jd_tdb")
    cad_x = anchor_union["cad_jd_tdb"].to_numpy(float) - nearest_cad
    cad_ld = anchor_union["cad_distance_km"].to_numpy(float) / LUNAR_DISTANCE_KM

    b_main = next(item for item in main if item["bundle"].short_label == "Tier B")
    b_frame = b_main["timeseries"]
    b_jd = b_frame["jd_tdb"].to_numpy(float)
    b_range_km = b_frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM

    for item in loaded:
        bundle = item["bundle"]
        frame = item["timeseries"]
        x_days = frame["jd_tdb"].to_numpy(float) - nearest_cad
        mask = (x_days >= -560) & (x_days <= 560)
        if not np.any(mask):
            continue
        integrated_ld = frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
        ax_range.plot(x_days[mask], integrated_ld[mask], color=bundle.color, lw=bundle.linewidth, ls=bundle.linestyle, alpha=bundle.alpha, label=bundle.short_label)
        if bundle.short_label == "Tier B":
            horizons_ld = frame["horizons_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
            ax_range.plot(x_days[mask], horizons_ld[mask], color="#202020", lw=1.05, ls="--", alpha=0.78, label="Horizons range")
        rate = _range_rate_km_s(frame)
        ax_rate.plot(x_days[mask], rate[mask], color=bundle.color, lw=bundle.linewidth, ls=bundle.linestyle, alpha=bundle.alpha, label=bundle.short_label)
        if bundle.short_label.startswith("Tier C"):
            c_jd = frame["jd_tdb"].to_numpy(float)
            comparable = (c_jd >= np.nanmin(b_jd)) & (c_jd <= np.nanmax(b_jd))
            if np.any(comparable):
                c_range_km = frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM
                b_interp_km = np.interp(c_jd[comparable], b_jd, b_range_km)
                delta_km = c_range_km[comparable] - b_interp_km
                delta_x = c_jd[comparable] - nearest_cad
                ax_speed.plot(
                    delta_x,
                    delta_km,
                    color=bundle.color,
                    lw=bundle.linewidth,
                    ls=bundle.linestyle,
                    alpha=bundle.alpha,
                    label=bundle.short_label,
                )

        residual = np.maximum(np.abs(frame["integrated_minus_horizons_km"].to_numpy(float)), 1.0)
        ax_residual.plot(x_days, residual, color=bundle.color, lw=bundle.linewidth, ls=bundle.linestyle, alpha=bundle.alpha, label=bundle.short_label)

    visible_anchor = (cad_x >= -560) & (cad_x <= 560)
    ax_range.scatter(cad_x[visible_anchor], cad_ld[visible_anchor], s=42, color="#111111", marker="D", edgecolor="white", linewidth=0.45, zorder=8, label="CAD anchors")
    cutoff = _float(_diagnostics(c_main).get("forecast_cutoff_jd_tdb"))
    cutoff_x = cutoff - nearest_cad if math.isfinite(cutoff) else math.nan
    for ax in (ax_range, ax_residual, ax_rate, ax_speed):
        ax.axvline(0.0, color="#202020", lw=0.9, ls=":")
        if math.isfinite(cutoff_x):
            ax.axvline(cutoff_x, color="#4a5568", lw=0.85, ls="--", alpha=0.82)
    ax_range.axhline(1.0, color="#777777", lw=0.85, ls=":", label="Moon distance")
    if math.isfinite(cutoff_x):
        ax_range.axvspan(cutoff_x, 560, color="#c44536", alpha=0.035, zorder=0)
        ax_range.annotate(
            "Tier C forecast window",
            xy=(cutoff_x, 9.0e2),
            xytext=(cutoff_x + 55, 9.0e2),
            arrowprops={"arrowstyle": "->", "color": "#4a5568", "lw": 0.8},
            color="#4a5568",
            fontsize=8,
        )
    ax_range.set_yscale("log")
    ax_range.set_xlim(-560, 560)
    ax_range.set_ylim(0.05, 1.5e3)
    ax_range.set_title("Earth Range and CAD Anchors")
    ax_range.set_xlabel("Days from nearest CAD epoch")
    ax_range.set_ylabel("Distance (lunar distances)")
    ax_range.legend(loc="upper right", frameon=True, ncol=1)

    ax_residual.axhspan(500_000.0, max(c_full_resid.max() * 2.2, 1.0e6), color="#c44536", alpha=0.055, zorder=0)
    ax_residual.axhline(500_000.0, color="#9c3f2e", lw=0.9, ls=":", label="Tier B/C RMSE gate")
    c_x = c_full["jd_tdb"].to_numpy(float) - nearest_cad
    fail_mask = c_full_resid > 500_000.0
    if np.any(fail_mask):
        first_i = int(np.flatnonzero(fail_mask)[0])
        max_i = int(np.nanargmax(c_full_resid))
        for idx, label, text_offset in [
            (first_i, "Tier C crosses\n500,000 km gate", (50, 1.9)),
            (max_i, f"max Tier C residual\n{c_full_resid[max_i] / 1.0e6:.0f}M km", (-290, 0.42)),
        ]:
            ax_residual.scatter([c_x[idx]], [c_full_resid[idx]], s=48, marker="X", color="#9c1c1c", edgecolor="white", linewidth=0.45, zorder=9)
            ax_residual.annotate(
                label,
                xy=(c_x[idx], c_full_resid[idx]),
                xytext=(c_x[idx] + text_offset[0], c_full_resid[idx] * text_offset[1]),
                arrowprops={"arrowstyle": "->", "color": "#9c1c1c", "lw": 0.85},
                color="#8a1f1f",
                fontsize=8,
            )
    ax_residual.set_yscale("log")
    ax_residual.set_title("Forecast Residual vs Horizons")
    ax_residual.set_xlabel("Days from nearest CAD epoch")
    ax_residual.set_ylabel("|integrated - Horizons| (km)")
    ax_residual.legend(loc="lower left", frameon=True)

    ax_rate.axhline(0.0, color="#202020", lw=0.8)
    ax_rate.set_xlim(-560, 560)
    ax_rate.set_title("Signed Geocentric Range Rate")
    ax_rate.set_xlabel("Days from nearest CAD epoch")
    ax_rate.set_ylabel("d(range)/dt (km/s)")

    ax_speed.axhline(0.0, color="#202020", lw=0.85)
    ax_speed.axhline(500_000.0, color="#9c3f2e", lw=0.85, ls=":", label="+/- 500,000 km")
    ax_speed.axhline(-500_000.0, color="#9c3f2e", lw=0.85, ls=":")
    ax_speed.set_yscale("symlog", linthresh=10_000.0, linscale=0.75)
    ax_speed.set_xlim(-560, 560)
    ax_speed.set_title("Tier C Range Deviation from Tier B")
    ax_speed.set_xlabel("Days from nearest CAD epoch")
    ax_speed.set_ylabel("C - B range (km)")
    ax_speed.legend(loc="upper left", frameon=True)

    if not c_residuals.empty:
        t0 = float(c_residuals["jd_tdb"].min())
        x_obs = c_residuals["jd_tdb"].to_numpy(float) - t0
        retained = c_residuals["retained_for_fit"].astype(str).str.lower().eq("true").to_numpy()
        held = c_residuals["held_out"].astype(str).str.lower().eq("true").to_numpy()
        rejected = c_residuals["rejected"].astype(str).str.lower().eq("true").to_numpy()
        residual = c_residuals["residual_arcsec"].to_numpy(float)
        ax_od.scatter(x_obs[retained], residual[retained], s=22, color="#287c71", alpha=0.82, label="fit retained")
        ax_od.scatter(x_obs[held], residual[held], s=34, color="#335c9b", marker="s", alpha=0.9, label="holdout")
        if np.any(rejected):
            ax_od.scatter(x_obs[rejected], residual[rejected], s=34, color="#c44536", marker="x", alpha=0.9, label="rejected")
        ax_od.axhline(2.0, color="#9c3f2e", lw=0.9, ls=":")
        ax_od.axhline(-2.0, color="#9c3f2e", lw=0.9, ls=":")
        ax_od.text(
            0.02,
            0.95,
            "OD gate passes;\nforecast still diverges",
            transform=ax_od.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color="#246b60",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#eef8f4", "ec": "#287c71", "alpha": 0.9},
        )
        ax_od.set_title(
            f"Tier C Astrometry Residuals ({c_metric['fit_rms_arcsec']:.3f}\" fit, {c_metric['holdout_rms_arcsec']:.3f}\" holdout)"
        )
        ax_od.set_xlabel("Days since first pre-cutoff observation")
        ax_od.set_ylabel("Residual (arcsec)")
        ax_od.legend(loc="upper right", frameon=True)
    else:
        ax_od.text(0.5, 0.5, "No Tier C residual table", ha="center", va="center")
        ax_od.set_axis_off()

    if not c_covariance.empty:
        x_cov = c_covariance["jd_tdb"].to_numpy(float) - nearest_cad
        width = np.maximum(c_covariance["od_covariance_width90_km"].to_numpy(float), 1.0)
        nominal = np.maximum(c_covariance["nominal_integrated_distance_km"].to_numpy(float), 1.0)
        c_frame = c_main["timeseries"]
        x_c = c_frame["jd_tdb"].to_numpy(float) - nearest_cad
        resid_c = np.maximum(np.abs(c_frame["integrated_minus_horizons_km"].to_numpy(float)), 1.0)
        resid_on_cov = np.interp(c_covariance["jd_tdb"].to_numpy(float), c_frame["jd_tdb"].to_numpy(float), resid_c)
        ax_cov.plot(x_c, resid_c, color=c_main["bundle"].color, lw=1.7, label="Tier C residual")
        ax_cov.plot(x_cov, width, color="#6f4e9a", lw=1.45, label="OD width90")
        ax_cov.plot(x_cov, nominal, color="#777777", lw=0.9, ls=":", alpha=0.85, label="nominal range")
        exceed = resid_on_cov > width
        if np.any(exceed):
            ax_cov.fill_between(
                x_cov,
                width,
                resid_on_cov,
                where=exceed,
                color="#c44536",
                alpha=0.16,
                interpolate=True,
                label="error beyond OD width",
            )
            ratio = np.nanmax(resid_on_cov / np.maximum(width, 1.0))
            ratio_i = int(np.nanargmax(resid_on_cov / np.maximum(width, 1.0)))
            ax_cov.annotate(
                f"forecast error exceeds\nOD width by up to {ratio:,.0f}x",
                xy=(x_cov[ratio_i], resid_on_cov[ratio_i]),
                xytext=(x_cov[ratio_i] - 300, resid_on_cov[ratio_i] * 0.18),
                arrowprops={"arrowstyle": "->", "color": "#9c1c1c", "lw": 0.85},
                color="#8a1f1f",
                fontsize=8,
            )
        ax_cov.axvline(0.0, color="#202020", lw=0.9, ls=":")
        ax_cov.set_yscale("log")
        ax_cov.set_title("Tier C OD Covariance Under-Covers Forecast Error")
        ax_cov.set_xlabel("Days from nearest CAD epoch")
        ax_cov.set_ylabel("km")
        ax_cov.legend(loc="lower left", frameon=True)
    else:
        ax_cov.text(0.5, 0.5, "No Tier C covariance table", ha="center", va="center")
        ax_cov.set_axis_off()

    anchor_rows = []
    for item in main:
        bundle = item["bundle"]
        anchors = item["anchors"].copy()
        anchors["tier"] = bundle.short_label
        anchors["color"] = bundle.color
        anchor_rows.append(anchors)
    anchor_frame = pd.concat(anchor_rows, ignore_index=True)
    anchor_frame = anchor_frame[anchor_frame["in_forecast_validation_window"].astype(str).str.lower().eq("true")]
    if not anchor_frame.empty:
        labels = sorted(anchor_frame["cad_date_tdb"].unique())
        x_base = np.arange(len(labels))
        width = 0.23
        offsets = {"Tier A": -width, "Tier B": 0.0, "Tier C": width}
        for item in main:
            tier = item["bundle"].short_label
            rows = anchor_frame[anchor_frame["tier"] == tier].set_index("cad_date_tdb")
            values = [max(abs(float(rows.loc[label, "integrated_minus_cad_km"])), 1.0) if label in rows.index else np.nan for label in labels]
            bars = ax_anchor.bar(x_base + offsets[tier], values, width=width, color=item["bundle"].color, alpha=0.84, label=tier)
            if tier == "Tier C":
                for bar, value in zip(bars, values):
                    if math.isfinite(value) and value > 25_000.0:
                        ax_anchor.text(
                            bar.get_x() + bar.get_width() / 2,
                            value * 1.18,
                            f"{value / 25_000.0:.0f}x",
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                            color="#8a1f1f",
                            rotation=0,
                        )
        ax_anchor.axhline(25_000.0, color="#9c3f2e", lw=0.9, ls=":", label="B/C CAD gate")
        ax_anchor.axhline(2_000.0, color="#287c71", lw=0.9, ls=":", label="A CAD gate")
        ax_anchor.set_yscale("log")
        ax_anchor.set_xticks(x_base)
        ax_anchor.set_xticklabels([label.replace(" ", "\n") for label in labels], rotation=0, ha="center")
        ax_anchor.set_title("Forecast-Window CAD Anchor Residuals")
        ax_anchor.set_ylabel("|integrated - CAD| (km)")
        ax_anchor.legend(loc="upper left", frameon=True, ncol=2)
    else:
        ax_anchor.text(0.5, 0.5, "No forecast-window CAD anchors", ha="center", va="center")
        ax_anchor.set_axis_off()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def create_static_figure(loaded: list[dict[str, Any]], output: Path) -> None:
    nearest_cad = _nearest_cad_jd(loaded)
    main = [item for item in loaded if item["bundle"].short_label in {"Tier A", "Tier B", "Tier C"}]
    c_variants = [item for item in loaded if item["bundle"].short_label.startswith("Tier C ")]
    c_main = next(item for item in main if item["bundle"].short_label == "Tier C")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.facecolor": "#f7f7f4",
            "axes.facecolor": "#fbfbf8",
            "savefig.facecolor": "#f7f7f4",
            "axes.edgecolor": "#2b2b2b",
            "axes.grid": True,
            "grid.alpha": 0.22,
        }
    )

    fig = plt.figure(figsize=(17.5, 10.5), constrained_layout=False)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.4, 1.0, 1.0], height_ratios=[1.05, 0.95], wspace=0.28, hspace=0.32)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_dist = fig.add_subplot(gs[0, 1])
    ax_resid = fig.add_subplot(gs[0, 2])
    ax_ratio = fig.add_subplot(gs[1, 1])
    ax_note = fig.add_subplot(gs[1, 2])

    fig.suptitle("Apophis Tier A/B/C Trajectory Diagnostics", fontsize=18, y=0.985)
    fig.text(
        0.5,
        0.952,
        "A = reconstruction with future refreshes; B = Horizons pre-cutoff forecast; C = astrometry-only pre-cutoff forecast.",
        ha="center",
        fontsize=10.5,
        color="#3a3a3a",
    )

    xyz = ([], [], [])
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    ax3d.plot(np.cos(theta), np.sin(theta), np.zeros_like(theta), color="#9aa0a6", lw=0.9, ls=":", label="1 au reference")
    ax3d.scatter([0.0], [0.0], [0.0], s=95, color="#f4b942", edgecolor="#503b00", linewidth=0.7, label="Sun")

    for item in loaded:
        bundle = item["bundle"]
        frame = _downsample(item["timeseries"])
        x = frame["integrated_helio_x_au"].to_numpy(float)
        y = frame["integrated_helio_y_au"].to_numpy(float)
        z = frame["integrated_helio_z_au"].to_numpy(float)
        xyz[0].append(x)
        xyz[1].append(y)
        xyz[2].append(z)
        visible_alpha = bundle.alpha if item in main else 0.32
        ax3d.plot(x, y, z, color=bundle.color, ls=bundle.linestyle, lw=bundle.linewidth, alpha=visible_alpha, label=bundle.short_label)
        cad_idx = int(np.nanargmin(np.abs(frame["jd_tdb"].to_numpy(float) - nearest_cad)))
        ax3d.scatter([x[cad_idx]], [y[cad_idx]], [z[cad_idx]], s=30, color=bundle.color, edgecolor="black", linewidth=0.4, alpha=visible_alpha)

    _set_equal_3d(ax3d, xyz[0] + [np.cos(theta)], xyz[1] + [np.sin(theta)], xyz[2] + [np.zeros_like(theta)])
    ax3d.set_title("Integrated Heliocentric Trajectories")
    ax3d.set_xlabel("X (au)")
    ax3d.set_ylabel("Y (au)")
    ax3d.set_zlabel("Z (au)")
    ax3d.view_init(elev=22, azim=-52)
    ax3d.legend(loc="upper left", frameon=True)

    horizons_plotted = False
    all_x_days: list[np.ndarray] = []
    all_residuals: list[np.ndarray] = []
    for item in loaded:
        bundle = item["bundle"]
        frame = item["timeseries"]
        x_days = frame["jd_tdb"].to_numpy(float) - nearest_cad
        integrated_ld = frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
        horizons_ld = frame["horizons_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
        mask = (x_days >= -520) & (x_days <= 520)
        if not np.any(mask):
            continue
        ax_dist.plot(x_days[mask], integrated_ld[mask], color=bundle.color, ls=bundle.linestyle, lw=bundle.linewidth, alpha=bundle.alpha, label=bundle.short_label)
        if not horizons_plotted and bundle.short_label == "Tier B":
            ax_dist.plot(x_days[mask], horizons_ld[mask], color="#202020", lw=1.0, ls="--", alpha=0.82, label="Horizons sampled range")
            horizons_plotted = True

    ax_dist.axvline(0.0, color="#2b2b2b", lw=0.85, ls=":")
    cutoff = _float(_diagnostics(c_main).get("forecast_cutoff_jd_tdb"))
    cutoff_x = cutoff - nearest_cad if math.isfinite(cutoff) else math.nan
    if math.isfinite(cutoff_x):
        ax_dist.axvline(cutoff_x, color="#4a5568", lw=0.85, ls="--", alpha=0.82)
        ax_dist.axvspan(cutoff_x, 520, color="#c44536", alpha=0.035, zorder=0)
    ax_dist.axhline(1.0, color="#777777", lw=0.85, ls=":", label="Moon distance")
    ax_dist.set_yscale("log")
    ax_dist.set_xlim(-520, 520)
    ax_dist.set_ylim(0.05, 1.2e3)
    ax_dist.set_title("Earth Range Around 2029 CAD")
    ax_dist.set_xlabel("Days from nearest CAD epoch")
    ax_dist.set_ylabel("Earth distance (lunar distances)")
    ax_dist.legend(loc="upper right", frameon=True)

    for item in loaded:
        bundle = item["bundle"]
        frame = item["timeseries"]
        x_days = frame["jd_tdb"].to_numpy(float) - nearest_cad
        resid = np.maximum(np.abs(frame["integrated_minus_horizons_km"].to_numpy(float)), 1.0)
        ax_resid.plot(x_days, resid, color=bundle.color, ls=bundle.linestyle, lw=bundle.linewidth, alpha=bundle.alpha, label=bundle.short_label)
    c_frame = c_main["timeseries"]
    c_x = c_frame["jd_tdb"].to_numpy(float) - nearest_cad
    c_resid = np.maximum(np.abs(c_frame["integrated_minus_horizons_km"].to_numpy(float)), 1.0)
    ax_resid.axhspan(500_000.0, max(c_resid.max() * 2.0, 1.0e6), color="#c44536", alpha=0.055, zorder=0)
    ax_resid.axhline(500_000.0, color="#9c3f2e", lw=0.9, ls=":", label="forecast RMSE gate scale")
    ax_resid.axvline(0.0, color="#2b2b2b", lw=0.85, ls=":")
    if math.isfinite(cutoff_x):
        ax_resid.axvline(cutoff_x, color="#4a5568", lw=0.85, ls="--", alpha=0.82)
    fail_mask = c_resid > 500_000.0
    if np.any(fail_mask):
        first_i = int(np.flatnonzero(fail_mask)[0])
        max_i = int(np.nanargmax(c_resid))
        ax_resid.scatter([c_x[first_i]], [c_resid[first_i]], s=45, marker="X", color="#9c1c1c", edgecolor="white", linewidth=0.45, zorder=9)
        ax_resid.annotate(
            "Tier C crosses gate",
            xy=(c_x[first_i], c_resid[first_i]),
            xytext=(c_x[first_i] + 60, c_resid[first_i] * 2.1),
            arrowprops={"arrowstyle": "->", "color": "#9c1c1c", "lw": 0.85},
            color="#8a1f1f",
            fontsize=8,
        )
        ax_resid.scatter([c_x[max_i]], [c_resid[max_i]], s=45, marker="X", color="#9c1c1c", edgecolor="white", linewidth=0.45, zorder=9)
    ax_resid.set_yscale("log")
    ax_resid.set_title("Integrated Minus Horizons")
    ax_resid.set_xlabel("Days from nearest CAD epoch")
    ax_resid.set_ylabel("Absolute range residual (km)")
    ax_resid.legend(loc="lower left", frameon=True)

    metric_names = ["RMSE", "CAD anchor", "Nearest CAD"]
    ratio_values = []
    ratio_labels = []
    colors = []
    for item in main:
        metric = _metrics(item)
        tier = item["bundle"].short_label
        if tier == "Tier A":
            limits = [100.0, 2_000.0, 5_000.0]
        else:
            limits = [500_000.0, 25_000.0, 5_000.0]
        values = [metric["rmse_km"], metric["cad_rmse_km"], metric["nearest_cad_error_km"]]
        for name, value, limit in zip(metric_names, values, limits):
            ratio_values.append(max(value / limit, 1e-6))
            ratio_labels.append(f"{tier}\n{name}")
            colors.append(item["bundle"].color)
    bars = ax_ratio.bar(range(len(ratio_values)), ratio_values, color=colors, alpha=0.86, edgecolor="#272727", linewidth=0.55)
    for bar, value in zip(bars, ratio_values):
        ax_ratio.text(bar.get_x() + bar.get_width() / 2, value * 1.08, _format_ratio(value), ha="center", va="bottom", fontsize=8, rotation=0)
    ax_ratio.axhline(1.0, color="#202020", lw=1.0, ls="--")
    ax_ratio.set_yscale("log")
    ax_ratio.set_ylim(1e-3, max(ratio_values) * 8)
    ax_ratio.set_xticks(range(len(ratio_labels)))
    ax_ratio.set_xticklabels(ratio_labels, rotation=45, ha="right")
    ax_ratio.set_title("Gate Ratios (below 1 passes)")
    ax_ratio.set_ylabel("Observed error / gate")

    ax_note.axis("off")
    c_metric = _metrics(c_main)
    b_main = next(item for item in main if item["bundle"].short_label == "Tier B")
    b_metric = _metrics(b_main)
    note = (
        "What the tiers say\n\n"
        f"Tier A reconstructs tightly: RMSE { _metrics(main[0])['rmse_km']:.2f} km.\n\n"
        f"Tier B forecasts from a pre-cutoff Horizons state and passes: "
        f"RMSE {b_metric['rmse_km']:,.0f} km, nearest CAD {b_metric['nearest_cad_error_km']:,.0f} km.\n\n"
        f"Tier C fits astrometry cleanly but fails the future forecast: "
        f"fit {c_metric['fit_rms_arcsec']:.3f} arcsec, holdout {c_metric['holdout_rms_arcsec']:.3f} arcsec, "
        f"branch {c_metric['branch_status']} ({c_metric['branch_pos_km']:.3f} km spread), "
        f"forecast RMSE {c_metric['rmse_km'] / 1.0e6:.1f} million km.\n\n"
        f"Failure mode: {c_metric['failure_mode'] or 'not reported'}."
    )
    ax_note.text(0.02, 0.98, note, ha="left", va="top", fontsize=10.5, linespacing=1.35, color="#202020")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def create_interactive_html(loaded: list[dict[str, Any]], output: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    nearest_cad = _nearest_cad_jd(loaded)
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
        column_widths=[0.55, 0.45],
        row_heights=[0.5, 0.5],
        horizontal_spacing=0.04,
        vertical_spacing=0.12,
        subplot_titles=("3D integrated heliocentric trajectory", "Earth range around 2029 CAD", "Forecast residual vs Horizons"),
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    fig.add_trace(
        go.Scatter3d(
            x=np.cos(theta),
            y=np.sin(theta),
            z=np.zeros_like(theta),
            mode="lines",
            line={"color": "#9aa0a6", "width": 2, "dash": "dot"},
            name="1 au reference",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", marker={"size": 7, "color": "#f4b942"}, name="Sun"),
        row=1,
        col=1,
    )

    horizons_plotted = False
    all_x_days: list[np.ndarray] = []
    all_residuals: list[np.ndarray] = []
    for item in loaded:
        bundle = item["bundle"]
        frame = item["timeseries"]
        metric = _metrics(item)
        hover = [
            f"{bundle.label}<br>JD {jd:.2f}<br>range {rng * AU_KM / LUNAR_DISTANCE_KM:.3f} LD<br>residual {resid:,.0f} km"
            for jd, rng, resid in zip(
                frame["jd_tdb"].to_numpy(float),
                frame["integrated_geocentric_distance_au"].to_numpy(float),
                frame["integrated_minus_horizons_km"].to_numpy(float),
            )
        ]
        fig.add_trace(
            go.Scatter3d(
                x=frame["integrated_helio_x_au"],
                y=frame["integrated_helio_y_au"],
                z=frame["integrated_helio_z_au"],
                mode="lines",
                line={"color": bundle.color, "width": max(2, int(bundle.linewidth * 2.5))},
                opacity=bundle.alpha,
                name=bundle.short_label,
                text=hover,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        x_days = frame["jd_tdb"].to_numpy(float) - nearest_cad
        integrated_ld = frame["integrated_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
        residual = np.maximum(np.abs(frame["integrated_minus_horizons_km"].to_numpy(float)), 1.0)
        all_x_days.append(x_days)
        all_residuals.append(residual)
        fig.add_trace(
            go.Scatter(
                x=x_days,
                y=integrated_ld,
                mode="lines",
                line={"color": bundle.color, "width": bundle.linewidth + 0.7, "dash": "solid" if bundle.linestyle == "-" else "dash"},
                opacity=bundle.alpha,
                name=f"{bundle.short_label} range",
                showlegend=False,
                hovertemplate=f"{bundle.label}<br>days=%{{x:.2f}}<br>range=%{{y:.4g}} LD<extra></extra>",
            ),
            row=1,
            col=2,
        )
        if not horizons_plotted and bundle.short_label == "Tier B":
            horizons_ld = frame["horizons_geocentric_distance_au"].to_numpy(float) * AU_KM / LUNAR_DISTANCE_KM
            fig.add_trace(
                go.Scatter(
                    x=x_days,
                    y=horizons_ld,
                    mode="lines",
                    line={"color": "#202020", "width": 1.5, "dash": "dash"},
                    name="Horizons sampled range",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
            horizons_plotted = True
        fig.add_trace(
            go.Scatter(
                x=x_days,
                y=residual,
                mode="lines",
                line={"color": bundle.color, "width": bundle.linewidth + 0.7, "dash": "solid" if bundle.linestyle == "-" else "dash"},
                opacity=bundle.alpha,
                name=f"{bundle.short_label} residual",
                showlegend=False,
                hovertemplate=f"{bundle.label}<br>days=%{{x:.2f}}<br>residual=%{{y:,.0f}} km<br>RMSE={metric['rmse_km']:,.0f} km<extra></extra>",
            ),
            row=2,
            col=2,
        )

    x_min = float(np.nanmin(np.concatenate(all_x_days)))
    x_max = float(np.nanmax(np.concatenate(all_x_days)))
    resid_max = float(np.nanmax(np.concatenate(all_residuals)))
    fig.add_trace(
        go.Scatter(x=[0.0, 0.0], y=[0.05, 1.2e3], mode="lines", line={"color": "#333333", "width": 1, "dash": "dot"}, showlegend=False, hoverinfo="skip"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=[-520.0, 520.0], y=[1.0, 1.0], mode="lines", line={"color": "#777777", "width": 1, "dash": "dot"}, showlegend=False, hoverinfo="skip"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=[0.0, 0.0], y=[1.0, max(resid_max, 1.0e6)], mode="lines", line={"color": "#333333", "width": 1, "dash": "dot"}, showlegend=False, hoverinfo="skip"),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=[x_min, x_max], y=[500_000.0, 500_000.0], mode="lines", line={"color": "#9c3f2e", "width": 1, "dash": "dot"}, showlegend=False, hoverinfo="skip"),
        row=2,
        col=2,
    )

    fig.update_yaxes(type="log", title_text="Earth distance (lunar distances)", range=[math.log10(0.05), math.log10(1.2e3)], row=1, col=2)
    fig.update_xaxes(title_text="Days from nearest CAD epoch", range=[-520, 520], row=1, col=2)
    fig.update_yaxes(type="log", title_text="Absolute residual (km)", row=2, col=2)
    fig.update_xaxes(title_text="Days from nearest CAD epoch", row=2, col=2)
    fig.update_layout(
        title={
            "text": "Apophis Tier A/B/C Trajectory Diagnostics",
            "x": 0.5,
            "xanchor": "center",
        },
        template="plotly_white",
        height=880,
        legend={"orientation": "h", "y": -0.04, "x": 0.0},
        margin={"l": 20, "r": 20, "t": 80, "b": 70},
        scene={
            "xaxis_title": "X (au)",
            "yaxis_title": "Y (au)",
            "zaxis_title": "Z (au)",
            "aspectmode": "cube",
        },
        annotations=[
            {
                "text": "Rotate the 3D plot and toggle tiers in the legend. Tier C can fit held-out astrometry while still diverging in future range.",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 1.045,
                "showarrow": False,
                "font": {"size": 12, "color": "#444"},
            }
        ],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output, include_plotlyjs=True, full_html=True)


def default_bundles(root: Path) -> list[Bundle]:
    apophis = root / "apophis"
    return [
        Bundle("Tier A reconstruction", "Tier A", apophis / "tier_a_reconstruct_30d", "#287c71", "-", 2.4, 0.95),
        Bundle("Tier B Horizons holdout", "Tier B", apophis / "tier_b_horizons_holdout_730d", "#335c9b", "-", 2.4, 0.95),
        Bundle("Tier C astrometry holdout", "Tier C", apophis / "tier_c_astrometry_holdout_730d", "#c44536", "-", 2.6, 0.95),
        Bundle("Tier C dense cadence", "Tier C dense", apophis / "tier_c_astrometry_dense_cadence_730d", "#c99700", "--", 1.7, 0.58),
        Bundle("Tier C tight tolerance", "Tier C tight", apophis / "tier_c_astrometry_tight_tolerance_730d", "#6f4e9a", ":", 1.9, 0.58),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/apophis_tier_c_branch_diagnostics_20260709"),
        help="Benchmark output root containing apophis/tier_* folders.",
    )
    parser.add_argument("--output-name", default="fig_tier_abc_trajectory_comparison", help="Base filename for generated outputs.")
    args = parser.parse_args()

    bundles = default_bundles(args.root)
    missing = [str(bundle.folder) for bundle in bundles if not (bundle.folder / "report.json").exists()]
    if missing:
        raise FileNotFoundError("Missing benchmark report folders:\n" + "\n".join(missing))
    loaded = [_load_bundle(bundle) for bundle in bundles]
    output_base = args.root / args.output_name
    create_static_figure(loaded, output_base.with_suffix(".png"))
    create_interactive_html(loaded, output_base.with_suffix(".html"))
    peer_base = args.root / "fig_tier_abc_peer_diagnostics"
    create_peer_figure(loaded, peer_base.with_suffix(".png"))
    print(output_base.with_suffix(".png"))
    print(output_base.with_suffix(".svg"))
    print(output_base.with_suffix(".pdf"))
    print(output_base.with_suffix(".html"))
    print(peer_base.with_suffix(".png"))
    print(peer_base.with_suffix(".svg"))
    print(peer_base.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
