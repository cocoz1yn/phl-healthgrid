from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
import re

import geopandas as gpd
import pandas as pd

from .common import METRIC_CRS, PROCESSED, REVIEW, WEB_CRS
from .facilities import FIELDS, RANK, UNCLASSIFIED, normalize_address, normalize_name, phone_digits, street_number

OUTPUT = {
    "name": "facility_name", "category": "facility_category", "ownership": "ownership_type",
    "operator": "operator_name", "address": "address", "city": "city", "state": "state",
    "zip": "zip_code", "website": "website", "phone": "phone",
    "operating_hours": "operating_hours", "status": "operating_status",
}
REVIEW_FIELDS = ["left_source_key", "right_source_key", "left_name", "right_name",
                 "left_category", "right_category", "left_address", "right_address",
                 "distance_m", "name_similarity", "identical_phone", "decision", "reason"]


def category_compatible(left, right):
    return left == right or UNCLASSIFIED in (left, right)


def pair_candidates(rows):
    spatial = rows[["geometry"]].dropna().to_crs(METRIC_CRS)
    spatial = spatial[~spatial.geometry.is_empty]
    joined = spatial.sjoin(spatial, predicate="dwithin", distance=100, how="inner")
    candidates = {(i, j) for i, j in zip(joined.index, joined["index_right"]) if i < j}
    for field in ("normalized_name", "normalized_address", "normalized_phone", "source_key"):
        for key, group in rows.groupby(field, sort=False):
            if key and len(group) > 1:
                candidates.update(combinations(sorted(group.index), 2))
    return sorted(candidates), spatial.geometry


def classify_pair(a, b, distance):
    if a.source_key == b.source_key:
        return "merge", "same provider-issued source record identifier", 1.0
    if not a.normalized_name or not b.normalized_name:
        return "ignore", "", 0.0
    ratio = SequenceMatcher(a=a.normalized_name, b=b.normalized_name, autojunk=False).ratio()
    same_name = a.normalized_name == b.normalized_name
    same_address = bool(a.normalized_address and a.normalized_address == b.normalized_address)
    same_phone = bool(len(a.normalized_phone) >= 10 and a.normalized_phone == b.normalized_phone)
    close = distance is not None and distance <= 55
    if not (same_address or (close and ratio >= .67) or (same_name and (close or same_phone or same_address))
            or (distance is not None and distance <= 100 and ratio >= .86)):
        return "ignore", "", ratio
    if not category_compatible(a.category, b.category):
        return "review", "different documented categories at similar locations or addresses", ratio
    if a.normalized_address and b.normalized_address and not same_address:
        if street_number(a.normalized_address) != street_number(b.normalized_address):
            return "review", "addresses have different street numbers", ratio
        if re.search(r"\b(unit|suite|floor|fl|ste|apt)\b", a.normalized_address + " " + b.normalized_address):
            return "review", "addresses differ and include suite or floor details", ratio
    if distance is not None and distance > 100:
        return "review", "matching identity evidence but conflicting coordinates", ratio
    if same_name and same_address:
        return "merge", "identical normalized name and address", ratio
    # An address prefix alone can hide a floor, shared campus, or different suite.
    if same_name and close and (not a.normalized_address or not b.normalized_address):
        return "merge", "identical normalized name within 55 meters with an incomplete address", ratio
    if same_name and same_phone and close:
        return "merge", "identical normalized name and phone within 55 meters", ratio
    return "review", "similar identity evidence requires manual review", ratio


def group_sites(rows):
    rows["normalized_name"] = rows["name"].map(normalize_name)
    rows["normalized_address"] = rows["address"].map(normalize_address)
    rows["normalized_phone"] = rows["phone"].map(phone_digits)
    candidates, projected = pair_candidates(rows)
    decisions = {}
    for i, j in candidates:
        a, b = rows.loc[i], rows.loc[j]
        distance = float(projected[i].distance(projected[j])) if i in projected.index and j in projected.index else None
        action, reason, ratio = classify_pair(a, b, distance)
        if action != "ignore":
            decisions[i, j] = {
                "left_source_key": a.source_key, "right_source_key": b.source_key,
                "left_name": a["name"], "right_name": b["name"],
                "left_category": a.category, "right_category": b.category,
                "left_address": a.address, "right_address": b.address,
                "distance_m": round(distance, 1) if distance is not None else None,
                "name_similarity": round(ratio, 3),
                "identical_phone": bool(a.normalized_phone and a.normalized_phone == b.normalized_phone),
                "decision": action, "reason": reason,
            }
    eligible_pairs = {pair for pair, record in decisions.items() if record["decision"] == "merge"}
    owner = dict(enumerate(rows.index))
    groups = {i: {i} for i in rows.index}
    for i, j in sorted(eligible_pairs):
        first, second = owner[i], owner[j]
        if first == second:
            continue
        if not all(tuple(sorted((a, b))) in eligible_pairs for a in groups[first] for b in groups[second]):
            decisions[i, j]["decision"] = "review"
            decisions[i, j]["reason"] = "ambiguous link through a third record"
            continue
        for member in groups.pop(second):
            owner[member] = first
            groups[first].add(member)
    pd.DataFrame(list(decisions.values()), columns=REVIEW_FIELDS).to_csv(REVIEW / "facility_duplicate_review.csv", index=False)
    return list(groups.values())


def choose_site(rows):
    ranked = rows.assign(rank=rows["source"].map(RANK), no_geometry=rows.geometry.isna())
    ranked = ranked.sort_values(["rank", "no_geometry", "source_key"], kind="stable")
    located = ranked[ranked.geometry.notna()]
    eligible = ranked[
        ranked.geometry.notna() & ranked["name"].notna() &
        ranked["category"].ne(UNCLASSIFIED) & ranked["review_reason"].isna()
    ]
    primary = eligible.iloc[0] if not eligible.empty else ranked.iloc[0]
    geometry_source = located.iloc[0] if not located.empty else primary
    if not eligible.empty:
        geometry_source = eligible.iloc[0]
    record_ids = sorted(set(ranked.source_key))
    facility_id = "phl-" + sha256(record_ids[0].encode()).hexdigest()[:16]
    source_values, discrepancies = {}, []
    site = {
        "facility_id": facility_id,
        "primary_source": primary.source,
        "all_sources": json.dumps(sorted(set(ranked.source))),
        "source_record_ids": json.dumps(record_ids),
        "location_source": geometry_source.source_key,
        "in_philadelphia": geometry_source.in_philadelphia,
        "eligible_for_analysis": bool(len(eligible)),
        "verification_status": "multiple_source_records" if ranked.source.nunique() > 1 else "single_source_record",
        "last_verified": None,
        "geometry": geometry_source.geometry,
    }
    for field in FIELDS:
        valid = ranked[ranked[field].notna()]
        if valid.empty:
            site[OUTPUT[field]] = "unknown" if field == "ownership" else None
            continue
        chosen = primary if field in {"name", "category"} and pd.notna(primary[field]) else valid.iloc[0]
        site[OUTPUT[field]] = chosen[field]
        official = chosen.verification_url if field in {"category", "status"} else None
        source_values[OUTPUT[field]] = official if pd.notna(official) else chosen.source_key
        if pd.notna(official):
            site["last_verified"] = max(site["last_verified"] or "", chosen.verified_date)
            site["verification_status"] = "provider_verified_field"
        normalize = {
            "name": normalize_name, "address": normalize_address, "phone": phone_digits,
        }.get(field, lambda text: text.casefold().strip().rstrip("/"))
        if valid[field].map(normalize).nunique() > 1:
            discrepancies.append({
                "facility_id": facility_id, "field": OUTPUT[field], "selected_value": chosen[field],
                "selected_source_key": chosen.source_key,
                "observed_values": json.dumps(dict(zip(valid.source_key, valid[field]))),
            })
    categories = set()
    for alternatives in ranked.get("secondary", pd.Series(dtype=object)).dropna():
        categories.update(alternatives)
    categories.discard(site["facility_category"])
    site["secondary_categories"] = json.dumps(sorted(categories))
    site["field_sources"] = json.dumps(source_values, sort_keys=True)
    return site, discrepancies, record_ids


def integrate(rows):
    rows = rows.sort_values(["source_key", "name"], kind="stable").reset_index(drop=True)
    membership, data, conflicts = {}, [], []
    for group in group_sites(rows):
        site, discrepancies, records = choose_site(rows.loc[sorted(group)])
        data.append(site)
        conflicts.extend(discrepancies)
        membership.update({key: site["facility_id"] for key in records})
    rows["facility_id"] = rows["source_key"].map(membership)
    gdf = gpd.GeoDataFrame(data, geometry="geometry", crs=WEB_CRS)
    gdf["longitude"] = gdf.geometry.x
    gdf["latitude"] = gdf.geometry.y
    pd.DataFrame(conflicts, columns=["facility_id", "field", "selected_value",
                                    "selected_source_key", "observed_values"]).to_csv(
        REVIEW / "facility_attribute_conflicts.csv", index=False)
    inspection = rows.drop(columns=["geometry", "normalized_name", "normalized_address", "normalized_phone"])
    inspection["longitude"] = rows.geometry.x
    inspection["latitude"] = rows.geometry.y
    inspection.to_csv(REVIEW / "facility_source_records.csv", index=False)
    pending = rows["review_reason"].notna() | rows["name"].isna() | rows.geometry.isna()
    inspection.loc[pending].to_csv(REVIEW / "facility_classification_review.csv", index=False)
    for flag, filename in [(True, "healthcare_facilities"), (False, "surrounding_healthcare_facilities")]:
        selection = gdf.loc[gdf["eligible_for_analysis"] & gdf["in_philadelphia"].eq(flag)].copy()
        selection["in_philadelphia"] = selection["in_philadelphia"].astype(bool)
        selection.drop(columns="geometry").to_csv(PROCESSED / f"{filename}.csv", index=False)
        if len(selection):
            selection.to_file(PROCESSED / f"{filename}.gpkg", layer="facilities", index=False)
    gdf.drop(columns="geometry").to_csv(REVIEW / "all_integrated_facility_candidates.csv", index=False)
    return rows, gdf

