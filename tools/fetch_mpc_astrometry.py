#!/usr/bin/env python3
"""Fetch MPC optical astrometry and write a Tier C-compatible CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import asteroid_neo as neo  # noqa: E402


MPC_OBSERVATIONS_API = "https://data.minorplanetcenter.net/api/get-obs"
MPC_OBSCODES_API = "https://data.minorplanetcenter.net/api/obscodes"
EARTH_RADIUS_AU = 6378.137 / neo.AU_KM


def _get_json(url: str, payload: dict[str, Any]) -> Any:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "asteroid-neo-tier-c/1.0 (+https://minorplanetcenter.net)",
        },
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _time_to_jd(text: str) -> float:
    try:
        from astropy.time import Time  # type: ignore
    except Exception as exc:
        raise RuntimeError("Tier C MPC ingestion requires astropy.time.Time") from exc
    return float(Time(str(text), scale="utc").tdb.jd)


def _site_vector_gcrs_au(obscode: dict[str, Any], jd_tdb: float) -> tuple[float, float, float]:
    try:
        import astropy.units as u  # type: ignore
        from astropy.coordinates import CartesianRepresentation, GCRS, ITRS  # type: ignore
        from astropy.time import Time  # type: ignore
    except Exception as exc:
        raise RuntimeError("Tier C MPC ingestion requires astropy coordinates") from exc

    lon = math.radians(float(obscode["longitude"]))
    rho_cosphi = float(obscode["rhocosphi"])
    rho_sinphi = float(obscode["rhosinphi"])
    xyz_au = (
        rho_cosphi * math.cos(lon) * EARTH_RADIUS_AU,
        rho_cosphi * math.sin(lon) * EARTH_RADIUS_AU,
        rho_sinphi * EARTH_RADIUS_AU,
    )
    rep = CartesianRepresentation(*(value * u.au for value in xyz_au))
    obstime = Time(float(jd_tdb), format="jd", scale="tdb")
    gcrs = ITRS(rep, obstime=obstime).transform_to(GCRS(obstime=obstime))
    cart = gcrs.cartesian.xyz.to_value(u.au)
    ecliptic = neo._equatorial_to_ecliptic((float(cart[0]), float(cart[1]), float(cart[2])))
    return float(ecliptic[0]), float(ecliptic[1]), float(ecliptic[2])


def _fetch_observations(designation: str) -> list[dict[str, Any]]:
    response = _get_json(
        MPC_OBSERVATIONS_API,
        {"desigs": [designation], "output_format": ["ADES_DF"], "ades_version": "2022"},
    )
    rows: list[dict[str, Any]] = []
    for item in response if isinstance(response, list) else [response]:
        if isinstance(item, dict):
            rows.extend(item.get("ADES_DF") or [])
    return rows


def _fetch_obscode(code: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if code in cache:
        return cache[code]
    try:
        data = _get_json(MPC_OBSCODES_API, {"obscode": code})
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("longitude"):
        return None
    cache[code] = data
    return data


def _selected_observations(
    rows: list[dict[str, Any]],
    cutoff_jd: float,
    max_observations: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("Obstype") or row.get("obstype") or "").lower() != "optical":
            continue
        if row.get("deprecated"):
            continue
        if not row.get("ra") or not row.get("dec") or not row.get("obstime") or not row.get("stn"):
            continue
        try:
            jd = _time_to_jd(str(row["obstime"]))
            if jd > cutoff_jd:
                continue
            row = dict(row)
            row["_jd_tdb"] = jd
            selected.append(row)
        except Exception:
            continue
    selected.sort(key=lambda item: float(item["_jd_tdb"]))
    if max_observations > 0 and len(selected) > max_observations:
        selected = selected[-max_observations:]
    return selected


def build_tier_c_csv(
    designation: str,
    cutoff_date: str,
    output_path: Path,
    dynamics_frame: str,
    max_observations: int,
    horizons_step: str,
) -> dict[str, Any]:
    cutoff_jd = neo._iso_date_to_jd(cutoff_date)
    rows = _selected_observations(_fetch_observations(designation), cutoff_jd, max_observations)
    if not rows:
        raise RuntimeError(f"No usable pre-cutoff optical MPC observations found for {designation}")

    jd_values = [float(row["_jd_tdb"]) for row in rows]
    date_min = neo._jd_to_iso_date(min(jd_values) - 2.0)
    date_max = neo._jd_to_iso_date(max(jd_values) + 2.0)
    center = "500@0" if dynamics_frame == "barycentric" else "500@10"
    earth = neo.fetch_horizons_vectors("399", center, date_min, date_max, horizons_step)
    earth_state = neo._interp_state_on_grid(earth, jd_values)

    cache: dict[str, dict[str, Any]] = {}
    out_rows: list[dict[str, Any]] = []
    skipped_codes: set[str] = set()
    for row, earth_row in zip(rows, earth_state):
        code = str(row["stn"])
        obscode = _fetch_obscode(code, cache)
        if obscode is None or str(obscode.get("observations_type", "optical")).lower() == "roving":
            skipped_codes.add(code)
            continue
        site = _site_vector_gcrs_au(obscode, float(row["_jd_tdb"]))
        observer = [float(earth_row[i]) + site[i] for i in range(3)]
        sigma = float(row.get("rmsra") or row.get("rmsdec") or row.get("precra") or row.get("precdec") or 1.0)
        out_rows.append(
            {
                "jd_tdb": f"{float(row['_jd_tdb']):.9f}",
                "date_tdb": row["obstime"],
                "ra_deg": f"{float(row['ra']):.8f}",
                "dec_deg": f"{float(row['dec']):.8f}",
                "observer_x_au": f"{observer[0]:.15e}",
                "observer_y_au": f"{observer[1]:.15e}",
                "observer_z_au": f"{observer[2]:.15e}",
                "sigma_arcsec": f"{max(sigma, 0.05):.6g}",
                "stn": code,
                "obsid": row.get("obsid") or "",
                "astcat": row.get("astcat") or "",
                "source": "IAU MPC Observations API + MPC Observatory Codes API + JPL Horizons Earth vector",
            }
        )
    if not out_rows:
        raise RuntimeError(f"No usable fixed-site pre-cutoff observations remained for {designation}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(out_rows[0].keys())
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return {
        "designation": designation,
        "cutoff_date": cutoff_date,
        "cutoff_jd_tdb": cutoff_jd,
        "output": str(output_path),
        "selected_observations": len(rows),
        "written_observations": len(out_rows),
        "observatory_codes": sorted(cache),
        "skipped_observatory_codes": sorted(skipped_codes),
        "source_urls": [MPC_OBSERVATIONS_API, MPC_OBSCODES_API, earth.source.url],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch real MPC astrometry for Tier C forecasts.")
    parser.add_argument("--target", required=True, help="MPC designation/name, e.g. 99942 or 101955.")
    parser.add_argument("--cutoff-date", required=True, help="Forecast cutoff date YYYY-MM-DD.")
    parser.add_argument("--output", type=Path, required=True, help="Tier C CSV output path.")
    parser.add_argument("--dynamics-frame", choices=["barycentric", "heliocentric"], default="barycentric")
    parser.add_argument("--max-observations", type=int, default=256, help="Use the latest N pre-cutoff observations; 0 means all.")
    parser.add_argument("--horizons-step", default="1d", help="Earth-vector cadence used for observer state interpolation.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    summary = build_tier_c_csv(
        args.target,
        args.cutoff_date,
        args.output.expanduser(),
        args.dynamics_frame,
        args.max_observations,
        args.horizons_step,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
