from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REVIEW = ROOT / "data" / "review"
MAPS = ROOT / "outputs" / "maps"
METRIC_CRS = "EPSG:26918"
WEB_CRS = "EPSG:4326"
ACS_YEAR = 2024
REGION_METERS = 12_000


def osm_input():
    folder = RAW / "transportation"
    wider = folder / "study_area_osm.pbf"
    if wider.exists():
        return wider
    return folder / "Philadelphia.osm.pbf"


def configure_gdal():
    if os.environ.get("GDAL_DATA"):
        return
    prefix = Path(sys.prefix)
    for directory in (prefix / "Library/share/gdal", prefix / "share/gdal"):
        if (directory / "osmconf.ini").is_file():
            os.environ["GDAL_DATA"] = str(directory)
            break


configure_gdal()
