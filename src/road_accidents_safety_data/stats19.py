"""Localize data from the STATS19 collision reporting system."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from xml.sax.saxutils import escape

import aiohttp
import numpy as np
import pandas as pd
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

DFT_ROOT = "https://data.dft.gov.uk/road-accidents-safety-data/"
COLLISIONS_CSV = "dft-road-casualty-statistics-collision-1979-latest-published-year.csv"
VEHICLES_CSV = "dft-road-casualty-statistics-vehicle-1979-latest-published-year.csv"

SOURCES: dict[str, dict[str, str]] = {
    "collisions": {"url": f"{DFT_ROOT}{COLLISIONS_CSV}", "filename": COLLISIONS_CSV},
    "vehicles": {"url": f"{DFT_ROOT}{VEHICLES_CSV}", "filename": VEHICLES_CSV},
}

EARTH_RADIUS_METRES = 6_371_000.0
METRES_PER_DEGREE_LAT = 111_000.0
MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0
MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0
EXPECTED_COORD_PARTS = 2

CSV_CHUNK_SIZE = 250_000
DOWNLOAD_CHUNK_SIZE = 256 * 1024
SEARCH_RING_SEGMENTS = 64
COLLISION_RING_SEGMENTS = 24


class CollisionSeverity(IntEnum):
    """STATS19 collision severity codes."""

    FATAL = 1
    SERIOUS = 2
    SLIGHT = 3


class JunctionDetail(IntEnum):
    """STATS19 junction detail codes."""

    MISSING = -1
    NOT_AT_JUNCTION = 0
    ROUNDABOUT = 1
    MINI_ROUNDABOUT = 2
    T_OR_STAGGERED = 3
    SLIP_ROAD = 5
    CROSSROADS = 6
    MORE_THAN_FOUR_ARMS = 7
    PRIVATE_DRIVE = 8
    OTHER_JUNCTION = 9
    UNKNOWN = 99


class VehicleType(IntEnum):
    """STATS19 vehicle type codes."""

    PEDAL_CYCLE = 1
    MOTORCYCLE_50CC = 2
    MOTORCYCLE_125CC = 3
    MOTORCYCLE_500CC = 4
    MOTORCYCLE_OVER_500CC = 5
    TAXI = 8
    CAR = 9
    MINIBUS = 10
    BUS_OR_COACH = 11
    RIDDEN_HORSE = 16
    AGRICULTURAL_VEHICLE = 17
    TRAM = 18
    VAN_UP_TO_3_5T = 19
    GOODS_3_5_TO_7_5T = 20
    GOODS_OVER_7_5T = 21
    MOBILITY_SCOOTER = 22
    ELECTRIC_MOTORCYCLE = 23
    OTHER_VEHICLE = 90
    MOTORCYCLE_UNKNOWN_CC = 97
    GOODS_UNKNOWN_WEIGHT = 98


class SkiddingCode(IntEnum):
    """STATS19 skidding and overturning codes indicating loss of control."""

    SKIDDED = 1
    SKIDDED_AND_OVERTURNED = 2
    JACKKNIFED = 3
    JACKKNIFED_AND_OVERTURNED = 4
    OVERTURNED = 5


class LeavingCarriagewayCode(IntEnum):
    """STATS19 vehicle leaving carriageway codes."""

    NEARSIDE = 1
    NEARSIDE_REBOUND = 2
    STRAIGHT_AHEAD = 3
    OFFSIDE_ON_CROSSING = 4
    OFFSIDE_REBOUND = 5
    OFFSIDE_CENTRAL_RESERVE = 6
    OFFSIDE_CENTRAL_RESERVE_REBOUND = 7
    OFFSIDE = 8


SEVERITY_LABELS: dict[int, str] = {
    CollisionSeverity.FATAL: "Fatal",
    CollisionSeverity.SERIOUS: "Serious",
    CollisionSeverity.SLIGHT: "Slight",
}

JUNCTION_LABELS: dict[int, str] = {
    JunctionDetail.NOT_AT_JUNCTION: "Not at junction",
    JunctionDetail.ROUNDABOUT: "Roundabout",
    JunctionDetail.MINI_ROUNDABOUT: "Mini-roundabout",
    JunctionDetail.T_OR_STAGGERED: "T / staggered",
    JunctionDetail.SLIP_ROAD: "Slip road",
    JunctionDetail.CROSSROADS: "Crossroads",
    JunctionDetail.MORE_THAN_FOUR_ARMS: ">4 arms",
    JunctionDetail.PRIVATE_DRIVE: "Private drive",
    JunctionDetail.OTHER_JUNCTION: "Other junction",
    JunctionDetail.UNKNOWN: "Unknown",
    JunctionDetail.MISSING: "Missing",
}

VEHICLE_TYPE_LABELS: dict[int, str] = {
    VehicleType.PEDAL_CYCLE: "Pedal cycle",
    VehicleType.MOTORCYCLE_50CC: "Motorcycle <=50cc",
    VehicleType.MOTORCYCLE_125CC: "Motorcycle <=125cc",
    VehicleType.MOTORCYCLE_500CC: "Motorcycle <=500cc",
    VehicleType.MOTORCYCLE_OVER_500CC: "Motorcycle >500cc",
    VehicleType.TAXI: "Taxi",
    VehicleType.CAR: "Car",
    VehicleType.MINIBUS: "Minibus",
    VehicleType.BUS_OR_COACH: "Bus/coach",
    VehicleType.RIDDEN_HORSE: "Ridden horse",
    VehicleType.AGRICULTURAL_VEHICLE: "Agricultural vehicle",
    VehicleType.TRAM: "Tram",
    VehicleType.VAN_UP_TO_3_5T: "Van <=3.5t",
    VehicleType.GOODS_3_5_TO_7_5T: "Goods 3.5-7.5t",
    VehicleType.GOODS_OVER_7_5T: "Goods >=7.5t",
    VehicleType.MOBILITY_SCOOTER: "Mobility scooter",
    VehicleType.ELECTRIC_MOTORCYCLE: "Electric motorcycle",
    VehicleType.OTHER_VEHICLE: "Other vehicle",
    VehicleType.MOTORCYCLE_UNKNOWN_CC: "Motorcycle (unknown cc)",
    VehicleType.GOODS_UNKNOWN_WEIGHT: "Goods (unknown weight)",
}

SKIDDING_CODES = frozenset(int(code) for code in SkiddingCode)
LEAVING_CARRIAGEWAY_CODES = frozenset(int(code) for code in LeavingCarriagewayCode)


class KmlStyle(TypedDict):
    """KML polygon and line style configuration."""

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


@dataclass(frozen=True)
class GeoPoint:
    """Represent a WGS84 latitude and longitude coordinate."""

    latitude: float
    longitude: float

    @classmethod
    def from_string(cls, value: str) -> GeoPoint:
        """Parse a comma-separated 'lat,lon' string with optional whitespace."""
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != EXPECTED_COORD_PARTS:
            msg = f"Expected 'lat,lon' pair separated by a comma, got: {value!r}"
            raise argparse.ArgumentTypeError(msg)

        try:
            (latitude, longitude) = (float(parts[0]), float(parts[1]))
        except ValueError as err:
            msg = f"Invalid coordinates {value!r}: {err}"
            raise argparse.ArgumentTypeError(msg) from err

        if not (
            MIN_LATITUDE <= latitude <= MAX_LATITUDE and MIN_LONGITUDE <= longitude <= MAX_LONGITUDE
        ):
            msg = f"Coordinates out of range: lat={latitude}, lon={longitude}"
            raise argparse.ArgumentTypeError(msg)

        return cls(latitude=latitude, longitude=longitude)

    def circle_ring(self, radius_m: float, segments: int = 32) -> str:
        """Generate a closed KML coordinate ring ('lon,lat,0 ...') around this point."""
        lat_rad = math.radians(self.latitude)
        lon_rad = math.radians(self.longitude)
        angular_distance = radius_m / EARTH_RADIUS_METRES

        coords: list[str] = []
        for index in range(segments + 1):
            bearing = 2.0 * math.pi * (index % segments) / segments
            sin_lat = math.sin(lat_rad) * math.cos(angular_distance) + math.cos(lat_rad) * math.sin(
                angular_distance,
            ) * math.cos(bearing)
            point_lat = math.asin(max(-1.0, min(1.0, sin_lat)))
            point_lon = lon_rad + math.atan2(
                math.sin(bearing) * math.sin(angular_distance) * math.cos(lat_rad),
                math.cos(angular_distance) - math.sin(lat_rad) * math.sin(point_lat),
            )
            coords.append(f"{math.degrees(point_lon):.6f},{math.degrees(point_lat):.6f},0")

        return " ".join(coords)

    def __str__(self) -> str:
        """Return comma-separated coordinates without spaces."""
        return f"{self.latitude:.6f},{self.longitude:.6f}"

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        class_name = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return f"{class_name}(latitude={self.latitude}, longitude={self.longitude})"


@dataclass(frozen=True)
class DateRange:
    """Represent an optional inclusive date filter range."""

    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None


@dataclass(frozen=True)
class CollisionRecord:
    """Represent a localized STATS19 collision record."""

    collision_index: str
    date: str
    time: str
    location: GeoPoint
    distance_m: float
    severity_code: int
    num_vehicles: int
    num_casualties: int
    junction_code: int
    vehicle_summary: str = ""

    @property
    def severity_label(self) -> str:
        """str: Human-readable severity classification."""
        return SEVERITY_LABELS.get(self.severity_code, "Unknown")

    @property
    def junction_label(self) -> str:
        """str: Human-readable junction classification."""
        if self.junction_code == JunctionDetail.MISSING:
            return "Unknown"
        return JUNCTION_LABELS.get(self.junction_code, str(self.junction_code))

    @property
    def kml_title(self) -> str:
        """str: Concise KML placemark title."""
        summary = f"{self.severity_label} - {self.num_vehicles}v/{self.num_casualties}c"
        if self.vehicle_summary:
            summary = f"{summary} ({self.vehicle_summary})"
        return f"{summary} | {self.date}"

    @property
    def kml_description(self) -> str:
        """str: Multi-line KML placemark description."""
        return (
            f"Date: {self.date} {self.time}\n"
            f"Severity: {self.severity_label}\n"
            f"Vehicles: {self.num_vehicles} | Casualties: {self.num_casualties}\n"
            f"Junction: {self.junction_label}\n"
            f"Details: {self.vehicle_summary or 'N/A'}\n"
            f"Distance from centre: {self.distance_m:.1f} m\n"
            f"Coords: {self.location}\n"
            f"Collision Index: {self.collision_index}"
        )


def haversine_metres(
    origin: GeoPoint,
    latitudes: NDArray[np.float64],
    longitudes: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return vectorized great-circle distances in metres (WGS84)."""
    phi1 = math.radians(origin.latitude)
    phi2 = np.radians(latitudes)
    d_phi = np.radians(latitudes - origin.latitude)
    d_lambda = np.radians(longitudes - origin.longitude)

    a = np.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2.0) ** 2
    return np.asarray(
        2.0 * EARTH_RADIUS_METRES * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)),
        dtype=np.float64,
    )


class Stats19Store:
    """Manage cached STATS19 CSV files and spatial collision queries."""

    def __init__(self, data_dir: Path) -> None:
        """Initialize the instance state."""
        self._data_dir = data_dir
        self._sources = {key: data_dir / meta["filename"] for key, meta in SOURCES.items()}
        self._collisions: list[CollisionRecord] = []

    @property
    def collisions(self) -> list[CollisionRecord]:
        """list[CollisionRecord]: Matched collision records sorted chronologically."""
        return self._collisions

    def __len__(self) -> int:
        """Return the number of matched collision records."""
        return len(self._collisions)

    def __iter__(self) -> Iterator[CollisionRecord]:
        """Return an iterator over matched collision records."""
        return iter(self._collisions)

    def __getitem__(self, index: int) -> CollisionRecord:
        """Return the matched collision record at the given index."""
        return self._collisions[index]

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        class_name = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return f"{class_name}(data_dir='{self._data_dir}', records={len(self._collisions)})"

    def download(self, force: bool = False) -> None:
        """Ensure required STATS19 CSV files are present locally."""
        asyncio.run(self._fetch_sources(force=force))

    async def _fetch_sources(self, force: bool) -> None:
        """Download missing or refreshed STATS19 CSVs concurrently."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        pending = [
            (position, name, self._sources[name])
            for position, name in enumerate(SOURCES)
            if force or not self._sources[name].exists()
        ]
        if not pending:
            return

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = [
                self._download_file(session, name, dest, position)
                for position, name, dest in pending
            ]
            await asyncio.gather(*tasks)

    async def _download_file(
        self,
        session: aiohttp.ClientSession,
        name: str,
        dest: Path,
        position: int,
    ) -> None:
        """Stream a single file asynchronously with a tqdm progress bar."""
        url = SOURCES[name]["url"]
        tmp_path = dest.with_suffix(f"{dest.suffix}.part")
        async with session.get(url) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            total = int(content_length) if content_length and content_length.isdigit() else None

            with (
                open(tmp_path, "wb") as handle,  # noqa: ASYNC230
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
                async for chunk in response.content.iter_chunked(DOWNLOAD_CHUNK_SIZE):
                    handle.write(chunk)
                    progress_bar.update(len(chunk))

        tmp_path.replace(dest)

    def query(
        self,
        center: GeoPoint,
        max_distance: float,
        date_range: DateRange | None = None,
    ) -> list[CollisionRecord]:
        """Filter STATS19 collisions by proximity and date, enriched with vehicle data."""
        matched_df = self._load_matching_collisions(center, max_distance, date_range)
        if matched_df.empty:
            self._collisions = []
            return self._collisions

        indices = set(matched_df["collision_index"].astype(str).tolist())
        vehicle_summaries = self._load_vehicle_summaries(indices)
        self._collisions = self._records_from_dataframe(matched_df, vehicle_summaries)
        return self._collisions

    def _load_matching_collisions(
        self,
        center: GeoPoint,
        max_distance: float,
        date_range: DateRange | None,
    ) -> pd.DataFrame:
        """Filter the Collisions CSV by bounding box, Haversine distance, and date."""
        csv_path = self._sources["collisions"]
        header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
        idx_col = "collision_index" if "collision_index" in header_cols else "accident_index"
        sev_col = (
            "collision_severity" if "collision_severity" in header_cols else "accident_severity"
        )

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

        lat_margin = max_distance / METRES_PER_DEGREE_LAT
        cos_lat = max(math.cos(math.radians(center.latitude)), 1e-6)
        lon_margin = max_distance / (METRES_PER_DEGREE_LAT * cos_lat)
        min_lat, max_lat = center.latitude - lat_margin, center.latitude + lat_margin
        min_lon, max_lon = center.longitude - lon_margin, center.longitude + lon_margin

        matches: list[pd.DataFrame] = []
        chunks = pd.read_csv(
            csv_path,
            usecols=usecols,
            dtype={idx_col: "string", "date": "string", "time": "string"},
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        )

        for chunk in chunks:
            lat = pd.to_numeric(chunk["latitude"], errors="coerce").to_numpy(dtype=np.float64)
            lon = pd.to_numeric(chunk["longitude"], errors="coerce").to_numpy(dtype=np.float64)

            bbox_mask = (lat >= min_lat) & (lat <= max_lat) & (lon >= min_lon) & (lon <= max_lon)
            if not np.any(bbox_mask):
                continue

            cand_lat = lat[bbox_mask]
            cand_lon = lon[bbox_mask]
            distances = haversine_metres(center, cand_lat, cand_lon)
            within_radius = distances <= max_distance
            if not np.any(within_radius):
                continue

            subset = chunk.loc[bbox_mask].iloc[within_radius].copy()
            subset["distance_m"] = distances[within_radius]
            subset["latitude"] = cand_lat[within_radius]
            subset["longitude"] = cand_lon[within_radius]
            subset["parsed_date"] = pd.to_datetime(subset["date"], dayfirst=True, errors="coerce")

            if date_range is not None and date_range.start is not None:
                subset = subset[subset["parsed_date"] >= date_range.start]
            if date_range is not None and date_range.end is not None:
                subset = subset[subset["parsed_date"] <= date_range.end]

            if not subset.empty:
                matches.append(subset)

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

    def _load_vehicle_summaries(self, collision_indices: set[str]) -> dict[str, str]:
        """Extract readable vehicle and incident summaries for matched collision indices."""
        vehicles_path = self._sources["vehicles"]
        if not collision_indices or not vehicles_path.exists():
            return {}

        header_cols = pd.read_csv(vehicles_path, nrows=0).columns.tolist()
        idx_col = "collision_index" if "collision_index" in header_cols else "accident_index"
        wanted = [
            col
            for col in (
                idx_col,
                "vehicle_type",
                "skidding_and_overturning",
                "vehicle_leaving_carriageway",
            )
            if col in header_cols
        ]

        matched_rows: list[pd.DataFrame] = []
        chunks = pd.read_csv(
            vehicles_path,
            usecols=wanted,
            dtype={idx_col: "string"},
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        )
        for chunk in chunks:
            subset = chunk[chunk[idx_col].isin(collision_indices)]
            if not subset.empty:
                matched_rows.append(subset)

        if not matched_rows:
            return {}

        vehicles_df = pd.concat(matched_rows, ignore_index=True)
        summaries: dict[str, str] = {}

        for collision_id, group in vehicles_df.groupby(idx_col):
            vtypes = self._extract_int_column(group, "vehicle_type")
            skids = self._extract_int_column(group, "skidding_and_overturning")
            departures = self._extract_int_column(group, "vehicle_leaving_carriageway")

            vehicle_names = [
                VEHICLE_TYPE_LABELS.get(code, f"Type {code}") for code in vtypes if code >= 0
            ]
            flags: set[str] = set()
            if any(code in SKIDDING_CODES for code in skids):
                flags.add("Skidded/overturned")
            if any(code in LEAVING_CARRIAGEWAY_CODES for code in departures):
                flags.add("Left carriageway")

            parts: list[str] = []
            if vehicle_names:
                parts.append(", ".join(vehicle_names))
            if flags:
                parts.append(f"[{'; '.join(sorted(flags))}]")
            summaries[str(collision_id)] = " ".join(parts)

        return summaries

    @staticmethod
    def _extract_int_column(df: pd.DataFrame, column: str, default: int = -1) -> list[int]:
        """Extract a DataFrame column as a typed list of Python integers."""
        if column not in df.columns:
            return [default] * len(df)
        series = pd.to_numeric(df[column], errors="coerce").fillna(default)
        return series.to_numpy(dtype=np.int64).tolist()

    def _records_from_dataframe(
        self,
        df: pd.DataFrame,
        vehicle_summaries: dict[str, str],
    ) -> list[CollisionRecord]:
        """Convert filtered collision rows into typed CollisionRecord objects."""
        indices = df["collision_index"].astype(str).tolist()
        dates = df["date"].fillna("").astype(str).tolist()
        times = df["time"].fillna("").astype(str).tolist()
        latitudes = df["latitude"].to_numpy(dtype=np.float64).tolist()
        longitudes = df["longitude"].to_numpy(dtype=np.float64).tolist()
        distances = df["distance_m"].to_numpy(dtype=np.float64).tolist()
        severities = self._extract_int_column(df, "severity_code")
        vehicles = self._extract_int_column(df, "number_of_vehicles", default=0)
        casualties = self._extract_int_column(df, "number_of_casualties", default=0)
        junctions = self._extract_int_column(df, "junction_detail")

        records: list[CollisionRecord] = []
        for (
            collision_index,
            date_str,
            time_str,
            latitude,
            longitude,
            distance_m,
            severity_code,
            num_vehicles,
            num_casualties,
            junction_code,
        ) in zip(
            indices,
            dates,
            times,
            latitudes,
            longitudes,
            distances,
            severities,
            vehicles,
            casualties,
            junctions,
            strict=True,
        ):
            records.append(
                CollisionRecord(
                    collision_index=collision_index,
                    date=date_str,
                    time=time_str,
                    location=GeoPoint(latitude=latitude, longitude=longitude),
                    distance_m=distance_m,
                    severity_code=severity_code,
                    num_vehicles=num_vehicles,
                    num_casualties=num_casualties,
                    junction_code=junction_code,
                    vehicle_summary=vehicle_summaries.get(collision_index, ""),
                ),
            )
        return records


class KmlExporter:
    """Export localized STATS19 collision records to a KML document."""

    def __init__(self, center: GeoPoint, search_distance: float) -> None:
        """Initialize the instance state."""
        self._center = center
        self._search_distance = search_distance

    def write(self, output_path: Path, collisions: list[CollisionRecord]) -> None:
        """Write a KML document with search boundary and severity-scaled circles."""
        output_path.write_text(self.render(collisions), encoding="utf-8")

    def render(self, collisions: list[CollisionRecord]) -> str:
        """Render the complete KML XML string."""
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<kml xmlns="http://www.opengis.net/kml/2.2">',
            "<Document>",
            f"  <name>STATS19 Collisions ({self._center} / {self._search_distance:.0f}m)</name>",
            '  <Style id="search_area">',
            "    <LineStyle><color>ccff8800</color><width>2</width></LineStyle>",
            "    <PolyStyle><color>15ff8800</color></PolyStyle>",
            "  </Style>",
        ]

        for severity, style in KML_STYLES.items():
            lines.extend(
                [
                    f'  <Style id="sev_{severity.lower()}">',
                    f"    <LineStyle><color>{style['line']}</color><width>2</width></LineStyle>",
                    f"    <PolyStyle><color>{style['fill']}</color></PolyStyle>",
                    "  </Style>",
                ],
            )

        search_ring = self._center.circle_ring(
            self._search_distance,
            segments=SEARCH_RING_SEGMENTS,
        )
        lines.extend(
            [
                "  <Folder>",
                "    <name>Search Area</name>",
                "    <Placemark>",
                f"      <name>Search Radius ({self._search_distance:.0f} m)</name>",
                "      <styleUrl>#search_area</styleUrl>",
                "      <Polygon><outerBoundaryIs><LinearRing>",
                f"        <coordinates>{search_ring}</coordinates>",
                "      </LinearRing></outerBoundaryIs></Polygon>",
                "    </Placemark>",
                "  </Folder>",
            ],
        )

        for severity_label in ["Fatal", "Serious", "Slight", "Unknown"]:
            group = [rec for rec in collisions if rec.severity_label == severity_label]
            if not group:
                continue

            style = KML_STYLES[severity_label]
            lines.append("  <Folder>")
            lines.append(f"    <name>{severity_label} ({len(group)})</name>")
            for record in group:
                lines.extend(self._build_placemark(record, style))
            lines.append("  </Folder>")

        lines.extend(["</Document>", "</kml>"])
        return "\n".join(lines)

    @staticmethod
    def _build_placemark(record: CollisionRecord, style: KmlStyle) -> list[str]:
        """Build KML lines for a single collision placemark."""
        ring = record.location.circle_ring(style["radius_m"], segments=COLLISION_RING_SEGMENTS)
        lon = record.location.longitude
        lat = record.location.latitude
        return [
            "    <Placemark>",
            f"      <name>{escape(record.kml_title)}</name>",
            f"      <description>{escape(record.kml_description)}</description>",
            f"      <styleUrl>#sev_{record.severity_label.lower()}</styleUrl>",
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


def parse_iso_date(value: str) -> pd.Timestamp:
    """Parse a YYYY-MM-DD date string into a pandas Timestamp."""
    try:
        return pd.Timestamp(datetime.strptime(value.strip(), "%Y-%m-%d"))
    except ValueError as err:
        msg = f"Invalid date {value!r}; expected YYYY-MM-DD."
        raise argparse.ArgumentTypeError(msg) from err


def preprocess_argv(argv: list[str]) -> list[str]:
    """Ensure negative coordinates after '--center' are not misread as flags."""
    normalized: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--center" and index + 1 < len(argv):
            normalized.append(f"--center={argv[index + 1]}")
            index += 2
        else:
            normalized.append(argv[index])
            index += 1
    return normalized


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Query UK STATS19 collisions by proximity and date, with optional KML export.",
    )
    parser.add_argument(
        "--center",
        type=GeoPoint.from_string,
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
        default=Path("data"),
        help="Directory for cached STATS19 CSV files (default: ./data).",
    )
    parser.add_argument(
        "--kml",
        type=Path,
        default=None,
        help="Optional output path for KML file.",
    )
    return parser.parse_args(preprocess_argv(argv))


def main() -> None:
    """Parse STATS19 data and output localized collision summaries."""
    args = _parse_args(sys.argv[1:])
    center: GeoPoint = args.center
    date_range = DateRange(start=args.start_date, end=args.end_date)

    store = Stats19Store(data_dir=args.data_dir)
    store.download(force=args.download)
    collisions = store.query(center=center, max_distance=args.distance, date_range=date_range)

    if not collisions:
        print(f"No collisions found within {args.distance:.1f} m.")
        return

    print(
        f"{'Date':<12} {'Time':<6} {'Dist(m)':>7}  {'Lat,Long':<22} "
        f"{'Severity':<8} {'Veh':>3} {'Cas':>3}  {'Junction':<16} {'Vehicle Details'}",
    )
    print("-" * 116)
    for record in collisions:
        print(
            f"{record.date:<12} {record.time:<6} {record.distance_m:>7.1f}  "
            f"{record.location!s:<22} {record.severity_label:<8} "
            f"{record.num_vehicles:>3} {record.num_casualties:>3}  "
            f"{record.junction_label:<16} {record.vehicle_summary}",
        )

    if args.kml is not None:
        exporter = KmlExporter(center=center, search_distance=args.distance)
        exporter.write(output_path=args.kml, collisions=collisions)
        print(f"\nKML written to {args.kml}")


if __name__ == "__main__":
    main()
