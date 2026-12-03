from collections import Counter
from io import BytesIO, TextIOWrapper
import csv
import json
import zipfile

from .common import MAPS, METRIC_CRS, PROCESSED, RAW, REGION_METERS, REVIEW, WEB_CRS, osm_input

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import Polygon, box

from .acs import build_acs
from .facilities import points_from_sources
from .integrate import integrate
from .inventory import write_inventory
from .service_chart import build_service_chart
from .cbh_review import review_cbh


def build_boundaries():
    boundary_dir = RAW / "boundaries"
    state_tracts = gpd.read_file(boundary_dir / "tl_2024_42_tract.zip")
    tracts = state_tracts.loc[state_tracts["COUNTYFP"].eq("101"), ["GEOID", "NAME", "ALAND", "geometry"]]
    tracts = tracts.rename(columns={"GEOID": "geoid", "NAME": "tract_name", "ALAND": "land_area_m2"})
    tracts = tracts.to_crs(WEB_CRS)
    tracts["land_area_km2"] = tracts["land_area_m2"] / 1_000_000
    if tracts["geoid"].duplicated().any() or not tracts["geoid"].str.fullmatch(r"42101\d{6}").all():
        raise ValueError("Invalid or duplicate Philadelphia tract GEOIDs.")
    places = gpd.read_file(boundary_dir / "tl_2024_42_place.zip")
    city = places.loc[places["GEOID"].eq("4260000"), ["GEOID", "NAME", "geometry"]].to_crs(WEB_CRS)
    city = city.reset_index(drop=True)
    if len(city) != 1 or not city.is_valid.all() or not tracts.is_valid.all():
        raise ValueError("Expected one valid municipal polygon and valid tract polygons.")
    region = gpd.GeoSeries(city.to_crs(METRIC_CRS).buffer(REGION_METERS), crs=METRIC_CRS).to_crs(WEB_CRS)
    city.to_file(PROCESSED / "philadelphia_boundary.gpkg", layer="municipality", index=False)
    gpd.GeoDataFrame({"buffer_m": [REGION_METERS]}, geometry=region).to_file(
        PROCESSED / "routing_destination_region.gpkg", layer="destination_region", index=False)
    tracts.to_file(PROCESSED / "census_tracts.gpkg", layer="tracts", index=False)
    return tracts, city, region


def gtfs_check():
    source = RAW / "transportation" / "gtfs_public.zip"
    if not source.exists():
        return []
    feeds = []
    expected = {"agency.txt", "stops.txt", "routes.txt", "trips.txt", "stop_times.txt",
                "calendar.txt", "calendar_dates.txt"}
    with zipfile.ZipFile(source) as package:
        for filename in package.namelist():
            if not filename.endswith(".zip"):
                continue
            with zipfile.ZipFile(BytesIO(package.read(filename))) as feed:
                if missing := expected.difference(feed.namelist()):
                    raise ValueError(f"{filename} missing GTFS tables: {sorted(missing)}")
                record = {"feed": filename}
                for file in sorted(expected | ({"feed_info.txt"} & set(feed.namelist()))):
                    with TextIOWrapper(feed.open(file), encoding="utf-8-sig", newline="") as text:
                        reader = csv.DictReader(text)
                        record[file.removesuffix(".txt") + "_rows"] = sum(1 for _ in reader)
                with TextIOWrapper(feed.open("calendar.txt"), encoding="utf-8-sig", newline="") as text:
                    calendar = list(csv.DictReader(text))
                with TextIOWrapper(feed.open("routes.txt"), encoding="utf-8-sig", newline="") as text:
                    modes = Counter(row["route_type"] for row in csv.DictReader(text))
                record.update(
                    start_date=min(row["start_date"] for row in calendar),
                    end_date=max(row["end_date"] for row in calendar),
                    route_type_counts=json.dumps(dict(sorted(modes.items()))),
                )
                feeds.append(record)
    pd.DataFrame(feeds).to_csv(REVIEW / "gtfs_feed_inventory.csv", index=False)
    return feeds


def osm_footprint():
    # Provider boundary published with the exact named city extract.
    # https://download.bbbike.org/osm/bbbike/Philadelphia/Philadelphia.poly
    path = osm_input()
    if path.name == "Philadelphia.osm.pbf":
        geometry = box(-75.33, 39.83, -74.94, 40.05)
    else:
        vertices = []
        for line in path.with_suffix(".poly").read_text(encoding="utf-8").splitlines():
            if line.startswith((" ", "\t")) and len(line.split()) == 2:
                vertices.append(tuple(map(float, line.split())))
        geometry = Polygon(vertices)
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("The larger OSM extract needs a valid single-ring .poly extent file.")
    return gpd.GeoSeries([geometry], crs=WEB_CRS)


def review_osm_coverage(tracts, municipal, region):
    footprint = osm_footprint()
    clip = footprint.to_crs(METRIC_CRS).iloc[0]
    city = municipal.to_crs(METRIC_CRS).geometry.iloc[0]
    edge = region.to_crs(METRIC_CRS).iloc[0]
    census = tracts.to_crs(METRIC_CRS)
    coverage = census.geometry.intersection(clip).area / census.area
    table = census[["geoid"]].assign(osm_footprint_area_share=coverage.clip(0, 1))
    table.to_csv(REVIEW / "osm_footprint_by_tract.csv", index=False)
    stats = {
        "extract_bbox": footprint.total_bounds.tolist(),
        "study_bbox": region.total_bounds.tolist(),
        "city_geometry_area_share": city.intersection(clip).area / city.area,
        "regional_geometry_area_share": edge.intersection(clip).area / edge.area,
        "tracts_fully_outside_footprint": int(coverage.lt(0.000001).sum()),
        "tracts_partly_outside_footprint": int(((coverage >= 0.000001) & (coverage < .999999)).sum()),
    }
    (REVIEW / "osm_extract_coverage.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def review_data(rows, integrated, tracts, acs, feeds):
    inspected = rows.drop(columns="geometry").copy()
    inspected["mapped"] = rows.geometry.notna()
    inspected["requires_review"] = rows["review_reason"].notna() | rows["name"].isna() | rows.geometry.isna()
    inspected["geometry"] = rows.geometry.to_wkt()
    missing = ["geometry", "name", "address", "ownership", "website", "phone"]
    by_source = inspected.groupby("source").size().rename("study_area_rows").to_frame()
    by_source["records_without_name"] = inspected["name"].isna().groupby(inspected["source"]).sum()
    by_source["duplicate_source_identifiers"] = inspected["source_key"].duplicated().groupby(inspected["source"]).sum()
    for field in missing:
        by_source[f"missing_{field}"] = inspected[field].isna().groupby(inspected["source"]).sum()
    by_source["review_flagged_rows"] = inspected["requires_review"].groupby(inspected["source"]).sum()
    by_source["eligible_integrated_sites_as_primary_source"] = integrated[integrated.eligible_for_analysis].groupby(
        "primary_source").size().reindex(by_source.index, fill_value=0)
    by_source.to_csv(REVIEW / "facility_source_quality.csv")
    inspected.groupby("source", sort=True).head(4).to_csv(REVIEW / "facility_source_samples.csv", index=False)
    inspected.groupby(["source", "category"], dropna=False).size().rename("records").reset_index().to_csv(
        REVIEW / "facility_category_by_source.csv", index=False)
    column_info = [{"dataset": "harmonized_facility_records", "column": column, "type": str(dtype)}
                   for column, dtype in inspected.dtypes.items()]
    column_info += [{"dataset": "tract_socioeconomic", "column": column, "type": str(dtype)}
                    for column, dtype in acs.dtypes.items()]
    pd.DataFrame(column_info).to_csv(REVIEW / "review_schema.csv", index=False)
    acs.drop(columns="geometry").isna().sum().rename("missing").to_csv(REVIEW / "acs_missing_values.csv")
    eligible = integrated[integrated.eligible_for_analysis]
    by_area = eligible.groupby(["in_philadelphia", "facility_category"]).size().rename("facilities").reset_index()
    by_area.to_csv(REVIEW / "integrated_facility_categories.csv", index=False)
    city = eligible[eligible.in_philadelphia.eq(True)]
    summary = {
        "tracts": int(len(tracts)),
        "acs_records": int(len(acs)),
        "zero_population_tracts": int(acs.population.eq(0).sum()),
        "acs_source": str(acs.acs_source.iloc[0]),
        "source_records_in_study_area": int(len(rows)),
        "authority_or_source_rows_without_geometry": int(rows.geometry.isna().sum()),
        "integrated_candidates": int(len(integrated)),
        "eligible_facilities_in_philadelphia": int(len(city)),
        "eligible_facilities_outside_philadelphia": int(len(eligible) - len(city)),
        "source_rows_requiring_review": int(inspected["requires_review"].sum()),
        "city_sites_by_category": {str(k): int(v) for k, v in city.facility_category.value_counts().items()},
        "city_sites_by_ownership": {str(k): int(v) for k, v in city.ownership_type.value_counts().items()},
        "feeds": feeds,
    }
    (REVIEW / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return city, summary


def plot_review(rows, inputs_city, tracts, municipal):
    sources = sorted(rows["source"].unique())
    fig, axes = plt.subplots(1, len(sources), figsize=(3.65 * len(sources), 5.1), squeeze=False)
    boundary = municipal.to_crs(METRIC_CRS)
    for source, axis in zip(sources, axes.flat):
        inside = rows.loc[rows.source.eq(source) & rows.in_philadelphia.eq(True)].to_crs(METRIC_CRS)
        boundary.plot(ax=axis, color="#eef2eb", edgecolor="#c0c6bf", linewidth=.65)
        if source == "osm":
            footprint = osm_footprint().to_crs(METRIC_CRS)
            gpd.GeoSeries([boundary.geometry.iloc[0].difference(footprint.iloc[0])], crs=METRIC_CRS).plot(
                ax=axis, facecolor="#ffffff", edgecolor="#c0c6bf", hatch="///", linewidth=.35,
            )
        if len(inside):
            inside.plot(ax=axis, markersize=7, color="#1f6e70", alpha=.65)
        axis.set_title(f"{source.upper()} · {len(inside)} mapped records", fontsize=10)
        axis.set_axis_off()
    fig.suptitle("Healthcare facility records by source in Philadelphia", x=.06, ha="left", fontsize=15)
    fig.text(.06, .03, "Source records before duplicate review. Hatching shows areas outside the OSM extract.", fontsize=9)
    fig.text(.06, .008, "Sources: City of Philadelphia, HRSA, PASDA, and © OpenStreetMap contributors (ODbL).", fontsize=8)
    fig.savefig(MAPS / "phase1_healthcare_sources.png", dpi=210, bbox_inches="tight")
    plt.close(fig)

    names = {
        "retail_pharmacy": "Retail pharmacy", "hospital": "Hospital", "urgent_care": "Urgent care",
        "mental_health": "Mental health", "reproductive_health": "Reproductive health", "primary_care": "Primary care",
    }
    build_service_chart(inputs_city)

    fig, axis = plt.subplots(figsize=(7.5, 8), layout="constrained")
    tracts.to_crs(METRIC_CRS).plot(ax=axis, color="#eff1eb", edgecolor="#ffffff", linewidth=.32)
    palette = ["#236a73", "#b34342", "#9f671c", "#64418c", "#a8326b", "#386a3e"]
    for (category, label), color in zip(names.items(), palette):
        points = inputs_city[inputs_city.facility_category.eq(category)]
        if len(points):
            points.to_crs(METRIC_CRS).plot(ax=axis, color=color, markersize=17, alpha=.85, label=label)
    axis.legend(loc="lower left", fontsize=9, title="Primary category", frameon=False)
    axis.set_title("Preliminary healthcare facilities in Philadelphia", loc="left", fontsize=15)
    axis.set_axis_off()
    fig.text(.055, .01, "Sources: City of Philadelphia, HRSA, and © OpenStreetMap contributors (ODbL).", fontsize=7)
    fig.savefig(MAPS / "phase1_integrated_philadelphia.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def run():
    for directory in (PROCESSED, REVIEW, MAPS):
        directory.mkdir(parents=True, exist_ok=True)
    print("Checking source snapshots and Census geography", flush=True)
    write_inventory()
    tracts, municipal, region = build_boundaries()
    review_osm_coverage(tracts, municipal, region)
    acs = build_acs(tracts)
    acs.to_file(PROCESSED / "census_tract_socioeconomic.gpkg", layer="tract_socioeconomic", index=False)
    feeds = gtfs_check()
    print("Extracting and reviewing regional facility records", flush=True)
    facility_records = points_from_sources(municipal.geometry.iloc[0], region.iloc[0])
    print(f"Integrating {len(facility_records)} source records", flush=True)
    rows, integrated = integrate(facility_records)
    if (RAW / "healthcare" / "cbh_outpatient_access_2026_03_extracted.csv").exists():
        review_cbh()
    city, summary = review_data(rows, integrated, tracts, acs, feeds)
    plot_review(rows, city, tracts, municipal)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()

