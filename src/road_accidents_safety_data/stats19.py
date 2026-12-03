#!/usr/bin/env python3

"""Localize data from the STATS19 collision reporting system."""

import argparse
import asyncio
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict
from xml.sax.saxutils import escape

import aiohttp
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm import tqdm

DFT_ROOT = "https://data.dft.gov.uk/road-accidents-safety-data/"
COLLISIONS_CSV = "dft-road-casualty-statistics-collision-1979-latest-published-year.csv"
VEHICLES_CSV = "dft-road-casualty-statistics-vehicle-1979-latest-published-year.csv"

SOURCES = {
    "collisions": {"url": f"{DFT_ROOT}{COLLISIONS_CSV}", "filename": COLLISIONS_CSV},
    "vehicles": {"url": f"{DFT_ROOT}{VEHICLES_CSV}", "filename": VEHICLES_CSV},
}

SEVERITY_MAP = {1: "Fatal", 2: "Serious", 3: "Slight"}

JUNCTION_MAP = {
    0: "Not at junction",
    1: "Roundabout",
    2: "Mini-roundabout",
    3: "T / staggered",
    5: "Slip road",
    6: "Crossroads",
    7: ">4 arms",
    8: "Private drive",
    9: "Other junction",
    99: "Unknown",
    -1: "Missing",
}

VEHICLE_TYPE_MAP = {
    1: "Pedal cycle",
    2: "Motorcycle <=50cc",
    3: "Motorcycle <=125cc",
    4: "Motorcycle <=500cc",
    5: "Motorcycle >500cc",
    8: "Taxi",
    9: "Car",
    10: "Minibus",
    11: "Bus/coach",
    16: "Ridden horse",
    17: "Agricultural vehicle",
    18: "Tram",
    19: "Van <=3.5t",
    20: "Goods 3.5-7.5t",
    21: "Goods >=7.5t",
    22: "Mobility scooter",
    23: "Electric motorcycle",
    90: "Other vehicle",
    97: "Motorcycle (unknown cc)",
    98: "Goods (unknown weight)",
}


class KmlStyle(TypedDict):
    """KML polygon/line style configuration."""

    radius_m: float
    fill: str
    line: str


# KML styles by severity: radius (m), fill (AABBGGRR), outline (AABBGGRR)
KML_STYLES: dict[str, KmlStyle] = {
    "Fatal": {"radius_m": 18.0, "fill": "880000ff", "line": "ff0000ff"},
    "Serious": {"radius_m": 12.0, "fill": "880080ff", "line": "ff0080ff"},
    "Slight": {"radius_m": 8.0, "fill": "8800ffff", "line": "ff00ccff"},
    "Unknown": {"radius_m": 8.0, "fill": "88cccccc", "line": "ff999999"},
}


def _to_int(val: Any) -> int | None:
    """Convert a pandas/numpy scalar to int, returning None if missing."""
    if val is None or pd.isna(val):
        return None
    return int(val)


def _as_int(val: Any) -> int:
    """Convert a known-present pandas/numpy scalar to int."""
    return int(val)


def _as_float(val: Any) -> float:
    """Convert a known-present pandas/numpy scalar to float."""
    return float(val)


def parse_lat_lon(value: str) -> tuple[float, float]:
    """Parse 'lat,lon' string with optional whitespace."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Expected 'lat,lon' pair separated by a comma, got: {value!r}"
        )
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid coordinates {value!r}: {e}")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise argparse.ArgumentTypeError(f"Coordinates out of range: lat={lat}, lon={lon}")
    return lat, lon


def parse_iso_date(value: str) -> pd.Timestamp:
    """Parse YYYY-MM-DD date string."""
    try:
        return pd.Timestamp(datetime.strptime(value.strip(), "%Y-%m-%d"))
    except ValueError as e:
        msg = f"Invalid date {value!r}; expected YYYY-MM-DD."
        raise argparse.ArgumentTypeError(msg) from e


def preprocess_argv(argv: list[str]) -> list[str]:
    """Ensure negative coordinates after '--center' are not misread as flags."""
    out = []
    i = 0
    while i < len(argv):
        if argv[i] == "--center" and i + 1 < len(argv):
            out.append(f"--center={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


async def download_file(
    session: aiohttp.ClientSession,
    name: str,
    url: str,
    dest: Path,
    position: int,
) -> None:
    """Stream a single file asynchronously with a tqdm progress bar."""
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    async with session.get(url) as resp:
        resp.raise_for_status()
        content_length = resp.headers.get("Content-Length")
        total = int(content_length) if content_length and content_length.isdigit() else None

        with (
            open(tmp_path, "wb") as f,  # noqa: ASYNC230
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {name}",
                position=position,
                leave=True,
            ) as progress_bar,
        ):
            async for chunk in resp.content.iter_chunked(1024 * 256):
                f.write(chunk)
                progress_bar.update(len(chunk))

    tmp_path.replace(dest)


async def fetch_sources(data_dir: Path, force: bool) -> dict[str, Path]:
    """Download missing or refreshed STATS19 CSVs concurrently."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: data_dir / v["filename"] for k, v in SOURCES.items()}
    to_fetch = [
        (idx, name, SOURCES[name]["url"], paths[name])
        for idx, name in enumerate(SOURCES)
        if force or not paths[name].exists()
    ]

    if not to_fetch:
        return paths

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [download_file(session, name, url, dest, pos) for pos, name, url, dest in to_fetch]
        await asyncio.gather(*tasks)

    return paths


def haversine_metres(
    lat1: float,
    lon1: float,
    lat2: NDArray[np.float64],
    lon2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized great-circle distance in metres (WGS84)."""
    r = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = np.radians(lat2)
    d_phi = np.radians(lat2 - lat1)
    d_lambda = np.radians(lon2 - lon1)

    a = np.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2.0) ** 2
    return np.asarray(2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)), dtype=np.float64)


def circle_ring_coords(lat: float, lon: float, radius_m: float, segments: int = 32) -> str:
    """Generate a closed KML coordinate ring ('lon,lat,0 ...') for a circle."""
    r_earth = 6_371_000.0
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    ang_dist = radius_m / r_earth

    coords = []
    for i in range(segments + 1):
        bearing = 2.0 * math.pi * (i % segments) / segments
        sin_lat = math.sin(lat_rad) * math.cos(ang_dist) + math.cos(lat_rad) * math.sin(
            ang_dist
        ) * math.cos(bearing)
        p_lat = math.asin(max(-1.0, min(1.0, sin_lat)))
        p_lon = lon_rad + math.atan2(
            math.sin(bearing) * math.sin(ang_dist) * math.cos(lat_rad),
            math.cos(ang_dist) - math.sin(lat_rad) * math.sin(p_lat),
        )
        coords.append(f"{math.degrees(p_lon):.6f},{math.degrees(p_lat):.6f},0")
    return " ".join(coords)


def load_matching_collisions(
    csv_path: Path,
    center_lat: float,
    center_lon: float,
    max_dist: float,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> pd.DataFrame:
    """Filter Collisions CSV by bounding box, Haversine distance, and date."""
    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    idx_col = "collision_index" if "collision_index" in header_cols else "accident_index"
    sev_col = "collision_severity" if "collision_severity" in header_cols else "accident_severity"

    usecols = [
        idx_col,
        "date",
        "time",
        "latitude",
        "longitude",
        sev_col,
        "number_of_vehicles",
        "number_of_casualties",
        "junction_detail",
    ]

    lat_margin = max_dist / 111_000.0
    lon_margin = max_dist / (111_000.0 * max(math.cos(math.radians(center_lat)), 1e-6))
    min_lat, max_lat = center_lat - lat_margin, center_lat + lat_margin
    min_lon, max_lon = center_lon - lon_margin, center_lon + lon_margin

    matches = []
    chunks = pd.read_csv(
        csv_path,
        usecols=usecols,
        dtype={idx_col: "string", "date": "string", "time": "string"},
        chunksize=250_000,
        low_memory=False,
    )

    for chunk in chunks:
        lat = pd.to_numeric(chunk["latitude"], errors="coerce").to_numpy()
        lon = pd.to_numeric(chunk["longitude"], errors="coerce").to_numpy()

        bbox_mask = (lat >= min_lat) & (lat <= max_lat) & (lon >= min_lon) & (lon <= max_lon)
        if not np.any(bbox_mask):
            continue

        cand_lat = lat[bbox_mask]
        cand_lon = lon[bbox_mask]
        dists = haversine_metres(center_lat, center_lon, cand_lat, cand_lon)
        within = dists <= max_dist
        if not np.any(within):
            continue

        sub = chunk.loc[bbox_mask].iloc[within].copy()
        sub["distance_m"] = dists[within]
        sub["latitude"] = cand_lat[within]
        sub["longitude"] = cand_lon[within]
        sub["parsed_date"] = pd.to_datetime(sub["date"], dayfirst=True, errors="coerce")

        if start_date is not None:
            sub = sub[sub["parsed_date"] >= start_date]
        if end_date is not None:
            sub = sub[sub["parsed_date"] <= end_date]

        if not sub.empty:
            matches.append(sub)

    if not matches:
        return pd.DataFrame()

    df = pd.concat(matches, ignore_index=True)
    df = df.rename(columns={idx_col: "collision_index", sev_col: "severity_code"})
    df["_sort_dt"] = pd.to_datetime(
        df["date"].fillna("") + " " + df["time"].fillna("00:00"),
        dayfirst=True,
        errors="coerce",
    )
    return df.sort_values("_sort_dt", kind="mergesort").drop(columns=["_sort_dt"])


def load_vehicle_summaries(vehicles_path: Path, collision_indices: set[str]) -> dict[str, str]:
    """Extract readable vehicle & incident summaries for matched collision indices."""
    if not collision_indices or not vehicles_path.exists():
        return {}

    header_cols = pd.read_csv(vehicles_path, nrows=0).columns.tolist()
    idx_col = "collision_index" if "collision_index" in header_cols else "accident_index"
    wanted = [
        c
        for c in [
            idx_col,
            "vehicle_type",
            "skidding_and_overturning",
            "vehicle_leaving_carriageway",
        ]
        if c in header_cols
    ]

    matched_rows = []
    chunks = pd.read_csv(
        vehicles_path,
        usecols=wanted,
        dtype={idx_col: "string"},
        chunksize=250_000,
        low_memory=False,
    )
    for chunk in chunks:
        sub = chunk[chunk[idx_col].isin(collision_indices)]
        if not sub.empty:
            matched_rows.append(sub)

    if not matched_rows:
        return {}

    vdf = pd.concat(matched_rows, ignore_index=True)
    summaries: dict[str, str] = {}

    for cid, group in vdf.groupby(idx_col):
        vtypes = []
        flags = set()
        for row in group.itertuples(index=False):
            vt = _to_int(getattr(row, "vehicle_type", None))
            if vt is not None:
                vtypes.append(VEHICLE_TYPE_MAP.get(vt, f"Type {vt}"))
            skid = _to_int(getattr(row, "skidding_and_overturning", None))
            if skid in (1, 2, 3, 4, 5):
                flags.add("Skidded/overturned")
            left = _to_int(getattr(row, "vehicle_leaving_carriageway", None))
            if left in (1, 2, 3, 4, 5, 6, 7, 8):
                flags.add("Left carriageway")

        parts = []
        if vtypes:
            parts.append(", ".join(vtypes))
        if flags:
            parts.append("[" + "; ".join(sorted(flags)) + "]")
        summaries[str(cid)] = " ".join(parts)

    return summaries


def write_kml(
    output_path: Path,
    df: pd.DataFrame,
    vehicle_summaries: dict[str, str],
    center_lat: float,
    center_lon: float,
    search_distance: float,
) -> None:
    """Write KML with search boundary and severity-scaled accident circles."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        (
            f"  <name>STATS19 Collisions ({center_lat:.6f},{center_lon:.6f} /"
            f" {search_distance:.0f}m)</name>"
        ),
        '  <Style id="search_area">',
        "    <LineStyle><color>ccff8800</color><width>2</width></LineStyle>",
        "    <PolyStyle><color>15ff8800</color></PolyStyle>",
        "  </Style>",
    ]

    for sev, cfg in KML_STYLES.items():
        lines.extend(
            [
                f'  <Style id="sev_{sev.lower()}">',
                f"    <LineStyle><color>{cfg['line']}</color><width>2</width></LineStyle>",
                f"    <PolyStyle><color>{cfg['fill']}</color></PolyStyle>",
                "  </Style>",
            ]
        )

    # Search radius boundary
    search_ring = circle_ring_coords(center_lat, center_lon, search_distance, segments=64)
    lines.extend(
        [
            "  <Folder>",
            "    <name>Search Area</name>",
            "    <Placemark>",
            f"      <name>Search Radius ({search_distance:.0f} m)</name>",
            "      <styleUrl>#search_area</styleUrl>",
            "      <Polygon><outerBoundaryIs><LinearRing>",
            f"        <coordinates>{search_ring}</coordinates>",
            "      </LinearRing></outerBoundaryIs></Polygon>",
            "    </Placemark>",
            "  </Folder>",
        ]
    )

    # Group accidents by severity
    for sev_label in ["Fatal", "Serious", "Slight", "Unknown"]:
        sub = df[df["severity_label"] == sev_label]
        if sub.empty:
            continue

        cfg = KML_STYLES[sev_label]
        lines.append("  <Folder>")
        lines.append(f"    <name>{sev_label} ({len(sub)})</name>")

        for row in sub.itertuples(index=False):
            veh_info = vehicle_summaries.get(str(row.collision_index), "")
            num_veh = _as_int(row.number_of_vehicles)
            num_cas = _as_int(row.number_of_casualties)
            lat = _as_float(row.latitude)
            lon = _as_float(row.longitude)
            dist_m = _as_float(row.distance_m)

            type_label = f"{sev_label} - {num_veh}v/{num_cas}c"
            if veh_info:
                type_label += f" ({veh_info})"

            name_text = escape(f"{type_label} | {row.date}")
            desc_text = escape(
                f"Date: {row.date} {row.time}\n"
                f"Severity: {sev_label}\n"
                f"Vehicles: {num_veh} | "
                f"Casualties: {num_cas}\n"
                f"Junction: {row.junction_label}\n"
                f"Details: {veh_info or 'N/A'}\n"
                f"Distance from centre: {dist_m:.1f} m\n"
                f"Coords: {lat:.6f},{lon:.6f}\n"
                f"Collision Index: {row.collision_index}"
            )
            ring = circle_ring_coords(lat, lon, cfg["radius_m"], segments=24)

            lines.extend(
                [
                    "    <Placemark>",
                    f"      <name>{name_text}</name>",
                    f"      <description>{desc_text}</description>",
                    f"      <styleUrl>#sev_{sev_label.lower()}</styleUrl>",
                    "      <MultiGeometry>",
                    "        <Point>",
                    f"          <coordinates>{lon:.6f},{lat:.6f},0</coordinates>",
                    "        </Point>",
                    "        <Polygon><outerBoundaryIs><LinearRing>",
                    f"          <coordinates>{ring}</coordinates>",
                    "        </LinearRing></outerBoundaryIs></Polygon>",
                    "      </MultiGeometry>",
                    "    </Placemark>",
                ]
            )

        lines.append("  </Folder>")

    lines.extend(["</Document>", "</kml>"])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Parser STATS19 data and re-format with localization."""
    parser = argparse.ArgumentParser(
        description="Query UK STATS19 collisions by proximity and date, with optional KML export."
    )
    parser.add_argument(
        "--center",
        type=parse_lat_lon,
        required=True,
        help="Centre coordinate as 'lat,lon' (spaces allowed, e.g. '52.366842, -0.073523').",
    )
    parser.add_argument(
        "--distance",
        type=float,
        required=True,
        help="Search radius in metres.",
    )
    parser.add_argument(
        "--start-date",
        type=parse_iso_date,
        default=None,
        help="Start date inclusive (YYYY-MM-DD). Defaults to earliest available.",
    )
    parser.add_argument(
        "--end-date",
        type=parse_iso_date,
        default=None,
        help="End date inclusive (YYYY-MM-DD). Defaults to latest available.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        default=False,
        help="Force refresh of Collisions and Vehicles CSVs from DfT.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("stats19_data"),
        help="Directory for cached STATS19 CSV files (default: ./stats19_data).",
    )
    parser.add_argument(
        "--kml",
        type=Path,
        default=None,
        help="Optional output path for KML file.",
    )

    args = parser.parse_args(preprocess_argv(sys.argv[1:]))
    center_lat, center_lon = args.center

    paths = asyncio.run(fetch_sources(args.data_dir, force=args.download))

    df = load_matching_collisions(
        paths["collisions"],
        center_lat,
        center_lon,
        args.distance,
        args.start_date,
        args.end_date,
    )

    if df.empty:
        print(f"No collisions found within {args.distance:.1f} m.")
        return

    df["severity_label"] = df["severity_code"].map(
        lambda v: SEVERITY_MAP.get(int(v), "Unknown") if pd.notna(v) else "Unknown"
    )
    df["junction_label"] = df["junction_detail"].map(
        lambda v: JUNCTION_MAP.get(int(v), str(v)) if pd.notna(v) else "Unknown"
    )

    vehicle_summaries = load_vehicle_summaries(
        paths["vehicles"], set(df["collision_index"].astype(str))
    )

    print(
        f"{'Date':<12} {'Time':<6} {'Dist(m)':>7}  {'Lat,Long':<22} "
        f"{'Severity':<8} {'Veh':>3} {'Cas':>3}  {'Junction':<16} {'Vehicle Details'}"
    )
    print("-" * 116)
    for row in df.itertuples(index=False):
        lat = _as_float(row.latitude)
        lon = _as_float(row.longitude)
        dist_m = _as_float(row.distance_m)
        coords = f"{lat:.6f},{lon:.6f}"
        veh_info = vehicle_summaries.get(str(row.collision_index), "")
        print(
            f"{row.date:<12} {row.time:<6} {dist_m:>7.1f}  "
            f"{coords:<22} {row.severity_label:<8} "
            f"{_as_int(row.number_of_vehicles):>3} {_as_int(row.number_of_casualties):>3}  "
            f"{row.junction_label:<16} {veh_info}"
        )

    if args.kml:
        write_kml(args.kml, df, vehicle_summaries, center_lat, center_lon, args.distance)
        print(f"\nKML written to {args.kml}")


if __name__ == "__main__":
    main()
