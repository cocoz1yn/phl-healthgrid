"""Exploratory Philadelphia driving and scheduled SEPTA accessibility."""
from datetime import date
from io import BytesIO
from pathlib import Path
import json
import re
import sys
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .common import METRIC_CRS, PROCESSED, RAW, REVIEW, ROOT

OUTPUT = ROOT / "outputs" / "accessibility"
SERVICE_DATE = date(2026, 11, 17)
DEPARTURE = 9 * 3600
HORIZON = 60 * 60
WALK_SPEED = 1.2
WALK_FACTOR = 1.3
MAX_STOP_DISTANCE = 800
PROJECT = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
SPEED_MPH = {
    "motorway": 55, "trunk": 45, "primary": 30, "secondary": 30,
    "tertiary": 25, "unclassified": 25, "residential": 25,
    "living_street": 10, "service": 10,
    "motorway_link": 25, "trunk_link": 25, "primary_link": 20,
    "secondary_link": 20, "tertiary_link": 20,
}
SERVICES = ("primary_care", "mental_health")


def xy(points):
    return np.column_stack([points.x.to_numpy(), points.y.to_numpy()])


def load_inputs():
    tracts = gpd.read_file(PROCESSED / "census_tract_socioeconomic.gpkg").to_crs(METRIC_CRS)
    tracts = tracts.loc[tracts.population.gt(0)].sort_values("geoid").reset_index(drop=True)
    sites = gpd.read_file(PROCESSED / "healthcare_facilities.gpkg").to_crs(METRIC_CRS)
    nearby = gpd.read_file(PROCESSED / "surrounding_healthcare_facilities.gpkg").to_crs(METRIC_CRS)
    decisions = pd.read_csv(REVIEW / "facility_service_review_matches.csv")
    reviewed = pd.read_csv(REVIEW / "city_facility_services.csv")
    duplicate_pairs = pd.read_csv(REVIEW / "facility_duplicate_review.csv")
    omitted = decisions.loc[decisions.decision.isin(["exclude", "duplicate"])]
    omitted.to_csv(OUTPUT / "applied_facility_decisions.csv", index=False)
    sites = sites.loc[~sites.facility_id.isin(omitted.facility_id)]
    review_queue = duplicate_pairs.loc[duplicate_pairs.decision.eq("review")].copy()
    target_priority = review_queue.left_category.isin(SERVICES) | review_queue.right_category.isin(SERVICES)
    review_queue.assign(pilot_service_priority=target_priority).sort_values(
        ["pilot_service_priority", "identical_phone", "name_similarity"], ascending=False
    ).to_csv(OUTPUT / "facility_duplicate_queue.csv", index=False)
    frames = []
    for service in SERVICES:
        evidence = reviewed.loc[reviewed.service_id.eq(service), ["facility_id", "evidence_type", "evidence_refs"]]
        city = sites.merge(evidence, on="facility_id", validate="one_to_one").assign(scope="Philadelphia")
        regional = nearby.loc[nearby.facility_category.eq(service)].copy()
        regional = regional.assign(scope="Outside Philadelphia", evidence_type="regional primary category", evidence_refs=regional.source_record_ids)
        frames += [city.assign(service=service), regional.assign(service=service)]
    sites = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=METRIC_CRS)
    confirmed = pd.read_csv(ROOT / "references" / "pilot_mental_health_verification.csv", dtype=str)
    candidates = pd.read_csv(REVIEW / "cbh_osm_address_candidates.csv", dtype={"provider_id": str})
    additions = confirmed.merge(candidates, on=["provider_id", "osm_object"], validate="one_to_one")
    if len(additions) != len(confirmed):
        raise ValueError("A reviewed outpatient facility could not be located in the address candidates.")
    additions = gpd.GeoDataFrame(additions, geometry=gpd.points_from_xy(additions.longitude, additions.latitude),
                                 crs="EPSG:4326").to_crs(METRIC_CRS)
    additions = additions.assign(
        facility_id="cbh-" + additions.provider_id, scope="Philadelphia", service="mental_health",
        evidence_type="current CBH directory with matching OSM address",
        evidence_refs=additions.evidence_ref + "|" + additions.source_url,
        verification_status="provider directory and OSM address",
        address=additions.osm_address,
    )
    sites = gpd.GeoDataFrame(pd.concat([sites, additions], ignore_index=True), crs=METRIC_CRS)
    sites[["facility_id", "facility_name", "address", "scope", "service", "evidence_type",
           "verification_status", "longitude", "latitude", "evidence_refs"]].to_csv(OUTPUT / "pilot_destinations.csv", index=False)
    return tracts, sites


def driving_graph(*, control_delay=None, observed_speeds=None):
    try:
        import osmium
    except ModuleNotFoundError:
        sys.path.insert(0, str(ROOT / "data" / "interim" / "python_packages"))
        import osmium

    node_lookup, coordinates, local_nodes, links = {}, [], set(), {}
    controls = {}
    observed_speeds = observed_speeds if observed_speeds is not None else {}
    matched = set()

    class Roads(osmium.SimpleHandler):
        def node(self, node):
            if control_delay is None:
                return
            kind = node.tags.get("highway")
            if kind in control_delay:
                direction = node.tags.get(f"{kind}:direction", node.tags.get("direction", "both"))
                if direction in {"forward", "backward", "both"}:
                    controls[node.id] = (control_delay[kind], direction)

        def way(self, way):
            road = way.tags.get("highway")
            if road not in SPEED_MPH or way.tags.get("construction"):
                return
            access = next((way.tags[key] for key in ("motorcar", "motor_vehicle", "vehicle", "access")
                           if key in way.tags), "yes")
            if access in {"private", "no", "agricultural", "forestry", "customers", "delivery"}:
                return
            default = "yes" if road == "motorway" or way.tags.get("junction") == "roundabout" else "no"
            direction = way.tags.get("oneway:motor_vehicle", way.tags.get("oneway", default))
            if direction in {"reversible", "alternating"}:
                return
            speed = SPEED_MPH[road] * 0.44704
            limit = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mph|km/h)?", way.tags.get("maxspeed", "").strip())
            if limit and float(limit[1]) > 0:
                posted = float(limit[1]) * (0.44704 if limit[2] == "mph" else 1 / 3.6)
                speed = min(speed, posted)
            indices, positions = [], []
            for node in way.nodes:
                if not node.location.valid():
                    return
                pair = (node.lon, node.lat)
                idx = node_lookup.get(node.ref)
                if idx is None:
                    idx = len(coordinates)
                    node_lookup[node.ref] = idx
                    coordinates.append(pair)
                if road not in {"motorway", "motorway_link", "trunk", "trunk_link"}:
                    local_nodes.add(idx)
                indices.append(idx)
                positions.append(pair)
            refs = [node.ref for node in way.nodes]
            for left, right, a, b, left_id, right_id in zip(
                indices, indices[1:], positions, positions[1:], refs, refs[1:]
            ):
                if left == right or a == b:
                    continue
                dx = (a[0] - b[0]) * 85300
                dy = (a[1] - b[1]) * 111100
                distance = (dx * dx + dy * dy) ** .5
                seconds = distance / speed
                if direction not in {"-1", "reverse"}:
                    cost = edge_seconds(left_id, right_id, "forward", distance, seconds)
                    links[left, right] = min(cost, links.get((left, right), np.inf))
                if direction not in {"yes", "1", "true"}:
                    cost = edge_seconds(right_id, left_id, "backward", distance, seconds)
                    links[right, left] = min(cost, links.get((right, left), np.inf))

    def edge_seconds(origin, destination, direction, distance, base_seconds):
        pair = (origin, destination)
        if pair in observed_speeds:
            matched.add(pair)
            return distance / (observed_speeds[pair] / 3.6)
        delay, applies = controls.get(destination, (0, "both"))
        return base_seconds + (delay if applies in {"both", direction} else 0)

    road_path = RAW / "transportation" / "study_area_osm.pbf"
    print("Reading regional OpenStreetMap roads", flush=True)
    Roads().apply_file(str(road_path), locations=True, idx="flex_mem")
    raw_xy = np.asarray(coordinates)
    points = np.column_stack(PROJECT.transform(raw_xy[:, 0], raw_xy[:, 1]))
    edges = np.asarray(list(links), dtype=np.int32)
    graph = csr_matrix((list(links.values()), (edges[:, 0], edges[:, 1])), shape=(len(points), len(points)))
    local = np.asarray(sorted(local_nodes))
    if observed_speeds:
        if not matched:
            raise ValueError("No measured speed records matched a drivable directed edge in this OSM extract.")
        print(f"Measured speeds applied to {len(matched):,} of {graph.nnz:,} directed edges", flush=True)
    return graph, points, local


def drive(origins, destinations, *, control_delay=None, observed_speeds=None):
    graph, points, local = driving_graph(control_delay=control_delay, observed_speeds=observed_speeds)
    tree = cKDTree(points[local])
    start_distance, start = tree.query(origins)
    end_distance, end = tree.query(destinations)
    start, end = local[start], local[end]
    print(f"Routing across {len(points):,} OSM road nodes", flush=True)
    routed = np.empty((len(start), len(end)))
    if len(np.unique(start)) <= len(np.unique(end)):
        for first in range(0, len(start), 8):
            subset = slice(first, first + 8)
            routed[subset, :] = dijkstra(graph, indices=start[subset])[:, end]
    else:
        reverse = graph.T.tocsr()
        for first in range(0, len(end), 8):
            subset = slice(first, first + 8)
            routed[:, subset] = dijkstra(reverse, indices=end[subset])[:, start].T
    # Approximate access from each tract point and from the road to each site.
    routed += (start_distance[:, None] + end_distance) / (15 * .44704)
    routed[start_distance > 1000] = np.inf
    routed[:, end_distance > 1000] = np.inf
    return routed, start_distance, end_distance


def times_as_seconds(values):
    parts = values.str.split(":", expand=True).apply(pd.to_numeric, errors="coerce")
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def transit_timetable(departure=DEPARTURE):
    stops, schedules = [], []
    day = SERVICE_DATE.strftime("%Y%m%d")
    weekday = SERVICE_DATE.strftime("%A").lower()
    with zipfile.ZipFile(RAW / "transportation" / "gtfs_public.zip") as outer:
        for filename in outer.namelist():
            if not filename.endswith(".zip"):
                continue
            with zipfile.ZipFile(BytesIO(outer.read(filename))) as feed:
                def read(table, **kwargs):
                    return pd.read_csv(feed.open(table + ".txt"), dtype=str, **kwargs)
                calendar = read("calendar")
                active = set(calendar.loc[
                    calendar.start_date.le(day) & calendar.end_date.ge(day) & calendar[weekday].eq("1"),
                    "service_id",
                ])
                exceptions = read("calendar_dates").query("date == @day")
                active |= set(exceptions.loc[exceptions.exception_type.eq("1"), "service_id"])
                active -= set(exceptions.loc[exceptions.exception_type.eq("2"), "service_id"])
                trips = read("trips")
                trip_ids = set(trips.loc[trips.service_id.isin(active), "trip_id"])
                if "frequencies.txt" in feed.namelist():
                    trip_ids -= set(read("frequencies").trip_id)
                timetable = read("stop_times")
                timetable = timetable.loc[timetable.trip_id.isin(trip_ids)].copy()
                for column in ("arrival_time", "departure_time"):
                    timetable[column] = times_as_seconds(timetable[column])
                timetable = timetable.loc[timetable.departure_time.ge(departure)
                                          & timetable.arrival_time.le(departure + HORIZON)].copy()
                for col in ("pickup_type", "drop_off_type"):
                    timetable[col] = timetable.get(col, pd.Series("0", index=timetable.index)).fillna("0").eq("0")
                timetable["stop_sequence"] = pd.to_numeric(timetable.stop_sequence)
                timetable["trip_id"] = filename + ":" + timetable.trip_id
                timetable["stop_id"] = filename + ":" + timetable.stop_id
                station = read("stops", usecols=["stop_id", "stop_lon", "stop_lat"]).dropna()
                station["stop_id"] = filename + ":" + station.stop_id
                stops.append(station)
                schedules.append(timetable)
    events = pd.concat(schedules, ignore_index=True).sort_values(["trip_id", "stop_sequence"])
    stations = pd.concat(stops, ignore_index=True).set_index("stop_id")
    events = events.loc[events.stop_id.isin(stations.index)].copy()
    stations = stations.loc[events.stop_id.unique()]
    points = np.column_stack(PROJECT.transform(stations.stop_lon.astype(float), stations.stop_lat.astype(float)))
    return stations.index.get_indexer(events.stop_id), points, events


def transit(origins, destinations, departure=DEPARTURE):
    stop_id, stops, events = transit_timetable(departure)
    print(f"Routing {events.trip_id.nunique():,} scheduled SEPTA trips", flush=True)
    tree = cKDTree(stops)
    arr = events.arrival_time.to_numpy()
    dep = events.departure_time.to_numpy()
    can_board = events.pickup_type.to_numpy()
    can_exit = events.drop_off_type.to_numpy()
    event_no = np.arange(1, len(events) + 1)
    trip_start = events.trip_id.ne(events.trip_id.shift()).to_numpy()
    trip_lower = np.maximum.accumulate(np.where(trip_start, event_no, 0))
    transfer_pairs = tree.sparse_distance_matrix(tree, 250, output_type="coo_matrix")
    transfer_time = 180 + transfer_pairs.data * WALK_FACTOR / WALK_SPEED
    dest_walks = cKDTree(destinations).sparse_distance_matrix(tree, MAX_STOP_DISTANCE, output_type="coo_matrix")
    dest_time = dest_walks.data * WALK_FACTOR / WALK_SPEED
    routed = np.full((len(origins), len(destinations)), np.inf)
    for i, origin in enumerate(origins):
        initial = np.full(len(stops), np.inf)
        reachable = tree.query_ball_point(origin, MAX_STOP_DISTANCE)
        initial[reachable] = departure + np.linalg.norm(stops[reachable] - origin, axis=1) * WALK_FACTOR / WALK_SPEED

        def ride(ready):
            valid_board = can_board & (dep >= ready[stop_id])
            last_board = np.r_[0, np.maximum.accumulate(np.where(valid_board, event_no, 0))[:-1]]
            alight = (last_board >= trip_lower) & can_exit
            best = np.full(len(stops), np.inf)
            np.minimum.at(best, stop_id[alight], arr[alight])
            return best

        first = ride(initial)
        transfer_ready = np.full(len(stops), np.inf)
        np.minimum.at(transfer_ready, transfer_pairs.col, first[transfer_pairs.row] + transfer_time)
        best = np.minimum(first, ride(transfer_ready))
        np.minimum.at(routed[i], dest_walks.row, best[dest_walks.col] + dest_time - departure)
    routed[routed > HORIZON] = np.inf
    return routed


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tracts, sites = load_inputs()
    origins, destinations = xy(tracts.geometry.representative_point()), xy(sites.geometry)
    drive_times, origin_snap, destination_snap = drive(origins, destinations)
    transit_times = transit(origins, destinations)
    out = pd.DataFrame({"geoid": tracts.geoid, "drive_origin_snap_m": origin_snap})
    for service in SERVICES:
        for mode, matrix in (("drive", drive_times), ("septa", transit_times)):
            for scope in ("regional", "city"):
                mask = sites.service.eq(service)
                if scope == "city":
                    mask &= sites.scope.eq("Philadelphia")
                times = matrix[:, mask]
                nearest = times.min(axis=1)
                out[f"{service}_{mode}_{scope}_min"] = np.where(np.isfinite(nearest), nearest / 60, np.nan)
                out[f"{service}_{mode}_{scope}_count30"] = (times <= 30 * 60).sum(axis=1)
    out.to_csv(OUTPUT / "tract_accessibility.csv", index=False)
    counts = sites.groupby(["service", "scope"]).size().unstack().to_dict()
    metadata = {
        "tracts": len(tracts), "destinations": counts,
        "service_date": str(SERVICE_DATE), "departure_local": "09:00",
        "transit_horizon_min": HORIZON // 60, "maximum_transit_rides": 2,
        "max_origin_snap_m": float(origin_snap.max()),
        "max_destination_snap_m": float(destination_snap.max()),
    }
    (OUTPUT / "routing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    run()
