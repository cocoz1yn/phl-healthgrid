from collections import Counter
import json
import re

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from .common import METRIC_CRS, RAW, REVIEW, ROOT, WEB_CRS, osm_input

HEALTH = RAW / "healthcare"
UNCLASSIFIED = "unclassified"
RANK = {"city": 0, "pasda": 1, "hrsa": 2, "cms": 3, "osm": 4, "overture": 5}
FIELDS = ("name", "category", "ownership", "operator", "address", "city", "state", "zip",
          "website", "phone", "operating_hours", "status")
TAGS = re.compile(r'"([^"]+)"=>"((?:[^"\\]|\\.)*)"')
OSM_SCOPE = {"hospital", "pharmacy", "clinic", "doctors", "birthing_center",
             "mental_health", "psychotherapist", "psychiatrist", "counselling",
             "urgent_care", "family_planning", "family_medicine", "general_practice"}
PRIMARY = {"general", "general_practice", "family", "family_medicine", "primary_care"}
MENTAL = {"psychiatry", "psychotherapy", "psychology", "mental_health"}
REPRODUCTIVE = {"family_planning", "gynaecology", "gynecology", "obstetrics",
                "obstetrics_and_gynaecology", "obgyn", "reproductive_health", "fertility"}
OVERTURE_CATEGORY = {
    "hospital": "hospital", "general_hospital": "hospital", "childrens_hospital": "hospital",
    "urgent_care": "urgent_care", "urgent_care_center": "urgent_care", "walk_in_clinic": "urgent_care",
    "primary_care_clinic": "primary_care", "family_medicine": "primary_care",
    "family_practice": "primary_care", "general_practice": "primary_care",
    "community_health_center": "primary_care",
    "mental_health_clinic": "mental_health", "mental_health_service": "mental_health",
    "mental_health_center": "mental_health", "psychiatric_hospital": "hospital",
    "family_planning_center": "reproductive_health", "reproductive_health_services": "reproductive_health",
    "birth_center": "reproductive_health", "fertility_clinic": "reproductive_health",
    "pharmacy": "retail_pharmacy", "drugstore": "retail_pharmacy",
}


def clean(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def row_entry(source, source_id, source_file, geometry, **data):
    if geometry is not None and geometry.is_empty:
        geometry = None
    row = {key: clean(data.get(key)) for key in FIELDS}
    return {
        **row,
        "source": source,
        "source_id": str(source_id),
        "source_file": source_file,
        "source_category": clean(data.get("source_category")),
        "source_ownership": clean(data.get("source_ownership")),
        "review_reason": clean(data.get("review_reason")),
        "verification_url": None,
        "verified_date": None,
        "geometry": geometry,
    }


def city_rows(path):
    data = gpd.read_file(path).to_crs(WEB_CRS)
    data = data.rename(columns={k: k.upper() for k in data.columns if k != data.geometry.name})
    for row in data.to_dict("records"):
        name = clean(row["NAME"]) or ""
        if re.search(r"women.?s health|ob/gyn", name, re.I):
            category = "reproductive_health"
        elif re.search(r"dental|podiatry|pediatrics", name, re.I):
            category = UNCLASSIFIED
        else:
            category = "primary_care"
        yield row_entry(
            "city", row["OBJECTID"], path.name, row["geometry"], name=name,
            category=category, operator=row.get("ORGANIZATION", row.get("ORGANIZATI")),
            ownership="public" if row.get("ORGANIZATION", row.get("ORGANIZATI")) == "PDPH" else None,
            address=row.get("FULL_ADDRESS", row.get("FULL_ADDRE")),
            city="Philadelphia", state="PA", zip=row["ZIP"],
            website=row["WEBSITE"], phone=row["PHONE"],
            source_category="City Health Centers inventory", source_ownership=row.get("ORGANIZATION", row.get("ORGANIZATI")),
            review_reason="Verify service scope" if category == UNCLASSIFIED else None,
        )


def hrsa_rows(path, bounds):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    delivery = raw[raw["Site State Abbreviation"].isin(["PA", "NJ", "DE"])]
    for r in delivery.to_dict("records"):
        lon = pd.to_numeric(r["Geocoding Artifact Address Primary X Coordinate"], errors="coerce")
        lat = pd.to_numeric(r["Geocoding Artifact Address Primary Y Coordinate"], errors="coerce")
        county = r["State and County Federal Information Processing Standard Code"]
        if pd.isna(lon) or pd.isna(lat):
            if county != "42101":
                continue
            geometry = None
        else:
            if not (bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]):
                if county != "42101":
                    continue
                geometry = None
            else:
                geometry = Point(lon, lat)
        setting = r["Health Center Service Delivery Site Location Setting Description"]
        site_type = r["Health Center Location Type Description"]
        status = r["Site Status Description"]
        if "domestic violence" in setting.lower():
            continue
        review = None
        if site_type != "Permanent":
            review = "Check whether the nonpermanent site belongs in a fixed-site directory"
        elif "all other clinic" not in setting.lower():
            review = f"Verify public eligibility at {setting or 'this site'}"
        elif status.strip().lower() != "active":
            review = "Verify current operation"
        kind = r["Grantee Organization Type Description"]
        ownership = None
        if r["Health Center Operator Description"] == "Health Center/Applicant":
            if "Federal Tax Exempt" in kind:
                ownership = "nonprofit"
            elif re.search(r"government|public agency", kind, re.I):
                ownership = "public"
        yield row_entry(
            "hrsa", r["BPHC Assigned Number"] or r["Health Center Location Identification Number"],
            path.name, geometry, name=r["Site Name"], category="primary_care",
            operator=r["Health Center Name"], ownership=ownership, address=r["Site Address"],
            city=r["Site City"], state=r["Site State Abbreviation"], zip=r["Site Postal Code"],
            website=r["Site Web Address"], phone=r["Site Telephone Number"], status=status,
            source_category=f"{site_type} / {setting}", source_ownership=kind, review_reason=review,
        )


PASDA = {
    "DOH_Hospitals202511.zip": ("hospital", None),
    "DOH_CommunityMentalHealthCenters202509.zip": ("mental_health", None),
    "DOH_StateHealthCenters202512.zip": (UNCLASSIFIED, "Verify direct primary care services"),
    "DOH_BirthCenters202609.zip": ("reproductive_health", None),
    "DOH_PsychiatricResidentialTreatFacilities202512.zip": (
        "mental_health", "Residential care site, verify directory and analysis eligibility"),
}


def pasda_rows(path):
    category, reason = PASDA[path.name]
    data = gpd.read_file(path).to_crs(WEB_CRS)
    for index, row in enumerate(data.to_dict("records")):
        name = next((row[key] for key in ("NAME", "FACILITY_N", "FACILITY", "FACILITY_NAME") if key in row), None)
        if name is None:
            raise ValueError(f"{path.name}: could not identify the facility name field")
        yield row_entry(
            "pasda", row.get("ID_NUMBER", row.get("ID", row.get("OBJECTID", index + 1))), path.name,
            row["geometry"], name=name, category=category, address=row.get("ADDRESS", row.get("STREET")),
            city=row.get("CITY"), state=row.get("STATE", "PA"), zip=row.get("ZIP_CODE"),
            phone=row.get("TELEPHONE", row.get("TELEPHONE_")), website=row.get("WEBSITE"),
            source_category=path.stem, review_reason=reason,
        )


def osm_category(amenity, health, specialties):
    secondary = set()
    if specialties & MENTAL or health in {"mental_health", "psychiatrist"}:
        secondary.add("mental_health")
    if specialties & REPRODUCTIVE or health in {"birthing_center", "family_planning"}:
        secondary.add("reproductive_health")
    if specialties & PRIMARY or health in PRIMARY:
        secondary.add("primary_care")
    if "hospital" in (amenity, health):
        return "hospital", sorted(secondary)
    if "pharmacy" in (amenity, health):
        return "retail_pharmacy", []
    if "urgent_care" in (amenity, health) or "urgent_care" in specialties:
        return "urgent_care", sorted(secondary)
    if len(secondary) == 1:
        return secondary.pop(), []
    return UNCLASSIFIED, sorted(secondary)


def osm_rows(path):
    if not path.exists():
        return
    from osgeo import gdal

    # Iterate once. Per-layer reads would repeatedly decode the city PBF.
    gdal.UseExceptions()
    dataset = gdal.OpenEx(str(path), gdal.OF_VECTOR)
    if dataset is None:
        raise ValueError(f"Cannot open {path.name} as OSM")
    from shapely import from_wkb

    while True:
        feature, layer = dataset.GetNextFeature()[:2]
        if feature is None:
            break
        kind = layer.GetName()
        if kind not in {"points", "multipolygons"}:
            continue
        other = feature.GetField("other_tags") or ""
        if kind == "points" and '"amenity"=>' not in other and '"healthcare"=>' not in other:
            continue
        if kind == "multipolygons" and feature.GetField("amenity") not in OSM_SCOPE and '"healthcare"=>' not in other:
            continue
        fields = feature.items()
        tags = dict(TAGS.findall(other))
        amenity = fields.get("amenity") or tags.get("amenity")
        health = tags.get("healthcare")
        if amenity not in OSM_SCOPE and health not in OSM_SCOPE:
            continue
        if not feature.GetGeometryRef():
            continue
        geometry = from_wkb(bytes(feature.GetGeometryRef().ExportToWkb()))
        name = fields.get("name")
        category, secondary = osm_category(amenity, health, set((tags.get("healthcare:speciality") or "").split(";")))
        source_id = fields.get("osm_way_id")
        if source_id:
            source_id = f"way/{source_id}"
        else:
            source_id = f"{'node' if kind == 'points' else 'relation'}/{fields['osm_id']}"
        house, street = tags.get("addr:housenumber"), tags.get("addr:street")
        address = f"{house} {street}" if house and street else None
        review = None
        if category == UNCLASSIFIED:
            review = "Generic clinic or doctor tag. Verify service and whether this is a separate facility."
        elif tags.get("access") in {"private", "no", "customers"}:
            review = "Verify eligibility and site access"
        elif tags.get("disused") == "yes" or tags.get("abandoned") == "yes":
            review = "Verify current operation"
        row = row_entry(
            "osm", source_id, path.name, geometry, name=name, category=category,
            operator=tags.get("operator"), address=address, city=tags.get("addr:city"),
            state=tags.get("addr:state"), zip=tags.get("addr:postcode"),
            website=tags.get("contact:website") or tags.get("website"),
            phone=tags.get("contact:phone") or tags.get("phone"),
            operating_hours=tags.get("opening_hours"), source_category=json.dumps({
                "amenity": amenity, "healthcare": health, "specialty": tags.get("healthcare:speciality")
            }), review_reason=review,
        )
        row["secondary"] = secondary
        yield row


def normalize_name(text):
    return " ".join(re.findall(r"[^\W_]+", (clean(text) or "").casefold()))


def normalize_address(text):
    # Keep unit, floor, and direction to avoid merging distinct colocated services.
    replacements = {"st": "street", "ave": "avenue", "blvd": "boulevard", "rd": "road",
                    "dr": "drive", "n": "north", "s": "south", "e": "east", "w": "west"}
    words = normalize_name(text).split()
    return " ".join(replacements.get(word, word) for word in words)


def street_number(text):
    match = re.match(r"(\d+[a-z]?)\b", text or "")
    return match.group(1) if match else None


def phone_digits(text):
    digits = re.sub(r"\D", "", clean(text) or "")
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def cms_rows(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    regional = raw[raw["State"].isin(["PA", "NJ", "DE"])]
    for r in regional.to_dict("records"):
        ownership = r.get("Hospital Ownership")
        kind = (ownership or "").casefold()
        classification = next((label for prefix, label in (
            ("government", "public"), ("voluntary non-profit", "nonprofit"),
            ("proprietary", "private"),
        ) if kind.startswith(prefix)), None)
        yield row_entry(
            "cms", r["Facility ID"], path.name, None, name=r["Facility Name"],
            category="hospital", ownership=classification, address=r["Address"],
            city=r["City/Town"], state=r["State"], zip=r["ZIP Code"],
            phone=r.get("Telephone Number"), source_category=r.get("Hospital Type"),
            source_ownership=ownership, review_reason="Requires independently sourced coordinates",
        )


def source_counts(records):
    return pd.DataFrame(Counter(r["source_file"] for r in records).items(), columns=["source_file", "raw_rows_inspected"])


def apply_provider_verification(records):
    path = ROOT / "references" / "provider_site_verification.csv"
    if not path.exists():
        return
    official = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("source_id", verify_integrity=True)
    outcomes = {}
    for row in records:
        source_id = row["source_id"]
        if row["source"] != "osm" or source_id not in official.index:
            continue
        verified = official.loc[source_id]
        if normalize_name(row["name"]) != normalize_name(verified.expected_name) or (
            verified.expected_osm_address and normalize_address(row["address"]) != normalize_address(verified.expected_osm_address)
        ):
            outcomes[source_id] = "source name or address changed, reconfirm match"
            continue
        row["verification_url"] = verified.official_url
        row["verified_date"] = verified.verified_date
        row["status"] = verified.verified_status
        if verified.verified_status == "closed":
            row["review_reason"] = "Official provider reports site is closed"
        elif verified.verified_category:
            row["category"] = verified.verified_category
            row["review_reason"] = None
        outcomes[source_id] = "applied"
    official["outcome"] = [outcomes.get(key, "source record missing") for key in official.index]
    official.to_csv(REVIEW / "provider_site_verification_results.csv")


def overture_rows(path):
    from shapely.geometry import shape

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection":
        raise ValueError("Expected an official Overture GeoJSON feature collection.")
    for feature in data["features"]:
        fields = feature["properties"]
        taxonomy = fields.get("taxonomy") or fields.get("categories") or {}
        basic = fields.get("basic_category")
        categories = [taxonomy.get("primary"), basic, *(taxonomy.get("alternate") or [])]
        categories = [item for item in categories if item]
        categories = list(dict.fromkeys(categories))
        service_types = list(dict.fromkeys(OVERTURE_CATEGORY[k] for k in categories if k in OVERTURE_CATEGORY))
        if not service_types and not any(re.search(r"health|pharm|hospital|doctor|clinic|psychiatr|medical", k) for k in categories):
            continue
        category = service_types[0] if service_types else UNCLASSIFIED
        addresses = fields.get("addresses") or [{}]
        address = addresses[0]
        websites, phones = fields.get("websites") or [], fields.get("phones") or []
        point = shape(feature["geometry"]) if feature.get("geometry") else None
        row = row_entry(
            "overture", feature.get("id") or fields.get("id"), path.name, point,
            name=(fields.get("names") or {}).get("primary"), category=category,
            address=address.get("freeform"), city=address.get("locality"),
            state=address.get("region"), zip=address.get("postcode"),
            website=websites[0] if websites else None, phone=phones[0] if phones else None,
            source_category=json.dumps({"taxonomy": categories, "confidence": fields.get("confidence")}),
            review_reason="Verify Overture healthcare service" if category == UNCLASSIFIED else None,
        )
        row["secondary"] = service_types[1:]
        yield row


def points_from_sources(city, region):
    all_rows = []
    for city_file in ("health_centers.geojson", "Health_Centers-shp.zip"):
        if (path := HEALTH / city_file).exists():
            all_rows.extend(city_rows(path))
            break
    if (path := HEALTH / "Health_Center_Service_Delivery_and_LookAlike_Sites.csv").exists():
        all_rows.extend(hrsa_rows(path, region.bounds))
    for filename in PASDA:
        if (path := HEALTH / filename).exists():
            all_rows.extend(pasda_rows(path))
    if (path := HEALTH / "Hospital_General_Information_2.csv").exists():
        all_rows.extend(cms_rows(path))
    if (path := HEALTH / "overture_places.geojson").exists():
        all_rows.extend(overture_rows(path))
    all_rows.extend(osm_rows(osm_input()))
    if not all_rows:
        raise FileNotFoundError("No healthcare facility input data found")
    apply_provider_verification(all_rows)
    source_counts(all_rows).to_csv(REVIEW / "source_rows_before_geographic_filter.csv", index=False)
    sites = gpd.GeoDataFrame(all_rows, geometry="geometry", crs=WEB_CRS)
    sites["source_key"] = sites["source"].str.cat(sites["source_file"], sep=":").str.cat(sites["source_id"], sep=":")
    sites["geometry_type"] = sites.geom_type
    polygons = sites[sites.geom_type.isin(["Polygon", "MultiPolygon"])]
    if not polygons.empty:
        interim = RAW.parent / "interim"
        interim.mkdir(parents=True, exist_ok=True)
        polygons[["source_key", "name", "geometry"]].to_file(interim / "facility_site_polygons.gpkg", index=False)
    projected = sites.to_crs(METRIC_CRS)
    projected.geometry = projected.geometry.representative_point()
    sites.geometry = projected.to_crs(WEB_CRS).geometry
    has_point = sites.geometry.notna() & ~sites.geometry.is_empty
    within_region = has_point & sites.geometry.intersects(region)
    without_point = ~has_point & (
        sites["city"].str.casefold().eq("philadelphia") |
        sites["zip"].fillna("").str.startswith(("191", "190", "080", "081"))
    )
    sites = sites.loc[within_region | without_point].reset_index(drop=True)
    sites["in_philadelphia"] = sites.geometry.intersects(city).where(sites.geometry.notna())
    return sites

