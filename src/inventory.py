from hashlib import file_digest
from pathlib import Path
from datetime import datetime
import pandas as pd

from .common import RAW, REVIEW, ROOT, osm_input
from .source_catalog import (
    ACS_EXPORT, CENSUS_API, CMS_CATALOG, CITY_CATALOG, DOWNLOADS, DVRPC, HRSA_CATALOG,
    NPPES, OVERTURE, PASDA_CATALOG, TIGER_CATALOG,
)

HUBS = {
    "city": CITY_CATALOG, "hrsa": HRSA_CATALOG, "cms": CMS_CATALOG,
    "tracts": TIGER_CATALOG, "city_boundary": TIGER_CATALOG,
    "gtfs": "https://opendataphilly.org/datasets/septa-gtfs/",
    "osm": "https://download.bbbike.org/osm/bbbike/Philadelphia/",
    "acs_export": "https://www.census.gov/programs-surveys/acs/data/summary-file.2024.html",
}
CITY_SHP = "healthcare/Health_Centers-shp.zip"

DESCRIPTIONS = {
    "city": ("City of Philadelphia", "Philadelphia", "Existing local export 2026-10-31",
             "Site locations, names, operators, contact", "Philadelphia open data terms"),
    "hrsa": ("HRSA", "United States, regional subset used", "Current snapshot",
             "Sites, operating status, location type, contact", "No published usage limitation"),
    "cms": ("CMS", "United States, regional subset planned", "2026-11-12",
            "Hospital validation, ownership, emergency services", "Public federal resource"),
    "tracts": ("Census Bureau", "Pennsylvania, Philadelphia County subset", "2024",
               "Tract geometry and land area", "Public Census geography"),
    "city_boundary": ("Census Bureau", "Pennsylvania, Philadelphia place selected", "2024",
                      "Incorporated place geometry", "Public Census geography"),
    "gtfs": ("SEPTA", "SEPTA network", "See GTFS review table",
             "Schedule, stops, routes, trips and calendar", "Catalog license unspecified"),
    "osm": ("OpenStreetMap contributors via BBBike", "Philadelphia area", "Current snapshot",
            "Healthcare points and polygons, network geometry and road tags", "ODbL 1.0"),
    "acs_export": ("Census Bureau via Census Reporter", "Philadelphia County tracts", "2020–2024",
                   "Estimates and MOEs from seven detailed ACS tables", "Public Census estimates"),
}


def write_inventory():
    rows = []
    for key, (relative, url) in DOWNLOADS.items():
        home = HUBS.get(key, PASDA_CATALOG)
        provider, area, vintage, attributes, license_text = DESCRIPTIONS.get(key, (
            "Pennsylvania Department of Health via PASDA", "Pennsylvania",
            Path(relative).stem[-6:], "Facility name, location, service type and available contact",
            "Consult source metadata before publication",
        ))
        if key == "city" and not (RAW / relative).exists() and (RAW / CITY_SHP).exists():
            relative = CITY_SHP
        path = osm_input() if key == "osm" else RAW / relative
        if key == "osm" and path.name == "study_area_osm.pbf":
            home = "https://download.geofabrik.de/north-america/us-northeast.html"
            url = "https://download.geofabrik.de/north-america/us-northeast-261114.osm.pbf"
            provider = "OpenStreetMap contributors via Geofabrik"
            area = "Philadelphia regional rectangle; extracted from US Northeast"
            vintage = "2026-11-14"
        digest = None
        if path.exists():
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        rows.append({
            "source_id": key, "provider": provider, "catalog_url": home, "download_url": url,
            "local_file": path.relative_to(ROOT).as_posix(), "format": path.suffix.lstrip("."),
            "coverage": area, "vintage": vintage, "attributes_or_use": attributes, "license_note": license_text,
            "retrieval_method": ("Existing local shapefile" if relative == CITY_SHP else "Public download"),
            "api_key_required": False,
            "retrieved": datetime.fromtimestamp(path.stat().st_mtime).date().isoformat() if digest else None,
            "status": "present" if digest else "not_retrieved", "sha256": digest,
            "bytes": path.stat().st_size if digest else None,
        })
    extra = [
        ("acs_api", "Census Bureau", CENSUS_API, "Philadelphia tracts", "2020–2024", "Optional direct copy of ACS",
         "Public Census estimates", "Optional direct API", True),
        ("overture", "Overture Maps", OVERTURE, "Philadelphia region", "Pending confirmation", "General healthcare POIs",
         "Verify release and source attribution", "Official Overture CLI", False),
        ("dvrpc", "DVRPC", DVRPC, "Delaware Valley region", "Pending confirmation", "Regional Overture comparison",
         "Catalog indicates unrestricted use, check underlying source licenses", "ArcGIS query", False),
        ("nppes", "CMS", NPPES, "Philadelphia organizations", "Pending confirmation", "Organization practice-location evidence",
         "Public registry, official provider status requires verification", "Public API", False),
        ("google", "Google Maps", "https://developers.google.com/maps/documentation/places/web-service/policies",
         "Optional enrichment", "", "Optional operating hours and contact data", "Extraction and reuse restrictions",
         "", False),
        ("provider_websites", "Official healthcare providers", None, "Selected Philadelphia area facilities", "",
         "Verification of services and contact fields", "Review each official source", "Individual verification", False),
    ]
    optional_files = {
        "overture": RAW / "healthcare/overture_places.geojson",
        "dvrpc": RAW / "healthcare/dvrpc_places_query.geojson",
        "nppes": RAW / "healthcare/nppes_organization_candidates.json",
        "provider_websites": ROOT / "references/provider_site_verification.csv",
    }
    for key, provider, url, area, vintage, attrs, license_text, method, key_required in extra:
        path = optional_files.get(key)
        digest = None
        if path is not None and path.exists():
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        rows.append({
            "source_id": key, "provider": provider, "catalog_url": url, "download_url": url,
            "coverage": area, "vintage": vintage, "attributes_or_use": attrs,
            "license_note": license_text, "retrieval_method": method, "api_key_required": key_required,
            "local_file": path.relative_to(ROOT).as_posix() if path else None,
            "format": path.suffix.lstrip(".") if path else None,
            "status": "present" if digest else ("excluded_terms" if key == "google" else "not_retrieved"),
            "sha256": digest, "bytes": path.stat().st_size if digest else None,
        })
    cbh = RAW / "healthcare/cbh_outpatient_access_2026_03_extracted.csv"
    if cbh.exists():
        with cbh.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        rows.append({
            "source_id": "cbh_outpatient_survey", "provider": "Community Behavioral Health",
            "catalog_url": "https://cbhphilly.org/members/provider-directory/",
            "download_url": "https://cbhphilly.org/wp-content/uploads/2022/10/CBH_Outpatient-Access-Availability_2026-03-02.pdf",
            "local_file": cbh.relative_to(ROOT).as_posix(), "format": "csv",
            "coverage": "CBH network outpatient providers, including Philadelphia and surrounding areas",
            "vintage": "March 2026", "attributes_or_use": "Provider and program name, address, identifier",
            "license_note": "Check redistribution conditions before publication",
            "retrieval_method": "Transcribed from the full indexed PDF text",
            "api_key_required": False, "retrieved": "2026-11-15", "status": "present_for_review",
            "sha256": digest, "bytes": cbh.stat().st_size,
        })
    pd.DataFrame(rows).to_csv(REVIEW / "healthcare_source_inventory.csv", index=False)

