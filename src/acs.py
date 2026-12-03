import io
import json
import zipfile

import pandas as pd

from .common import ACS_YEAR, PROCESSED, RAW, REVIEW

TABLES = ("B01003", "B19013", "B17001", "B01001", "B27001", "B08201", "B15003")
FIELDS = {
    "population": ("B01003", [1], None),
    "median_household_income": ("B19013", [1], None),
    "poverty_pct": ("B17001", [2], 1),
    "age_65_plus_pct": ("B01001", [*range(20, 26), *range(44, 50)], 1),
    "uninsured_pct": ("B27001", [*range(5, 30, 3), *range(33, 58, 3)], 1),
    "no_vehicle_pct": ("B08201", [2], 1),
    "no_high_school_pct": ("B15003", list(range(2, 17)), 1),
    "bachelors_or_higher_pct": ("B15003", list(range(22, 26)), 1),
}


def field_names(table, numbers):
    return [f"{table}{i:03d}" for i in numbers]


def load_reporter(path):
    with zipfile.ZipFile(path) as archive:
        csv_name, = [name for name in archive.namelist() if name.endswith(".csv")]
        metadata_name, = [name for name in archive.namelist() if name.endswith("metadata.json")]
        raw = pd.read_csv(io.BytesIO(archive.read(csv_name)), dtype={"geoid": str})
        metadata = json.loads(archive.read(metadata_name))
    if not raw["geoid"].str.fullmatch(r"14000US42101\d{6}").all():
        raise ValueError("The Census Reporter archive must contain Philadelphia tracts only.")
    (REVIEW / "acs_export_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return raw.assign(geoid=raw["geoid"].str.removeprefix("14000US"))


def load_official_api(paths):
    tables = []
    for path, table in zip(paths, TABLES, strict=True):
        header, *rows = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.DataFrame(rows, columns=header)
        frame["geoid"] = frame["state"] + frame["county"] + frame["tract"]
        renamed = {
            col: col.replace("_", "")[:-1] + (", Error" if col.endswith("M") else "")
            for col in frame if col.startswith(f"{table}_") and col[-1] in "EM"
        }
        tables.append(frame.rename(columns=renamed)[["geoid", *renamed.values()]])
    combined = tables[0]
    for table in tables[1:]:
        if set(combined["geoid"]) != set(table["geoid"]):
            raise ValueError("The Census API tables do not share the same tract coverage.")
        combined = combined.merge(table, on="geoid", validate="one_to_one")
    return combined


def validate_columns(raw):
    needed = set()
    for table, numerators, denominator in FIELDS.values():
        numbers = numerators + ([denominator] if denominator else [])
        for field in field_names(table, numbers):
            needed.update((field, f"{field}, Error"))
    if missing := sorted(needed.difference(raw.columns)):
        raise ValueError(f"Census export misses required columns: {missing}")
    for column in needed:
        values = pd.to_numeric(raw[column], errors="coerce")
        raw[column] = values.where(values.ge(0))
    return raw


def aggregate(raw, variables):
    estimate = raw[variables].sum(axis=1, min_count=len(variables))
    moes = raw[[f"{v}, Error" for v in variables]]
    error = moes.pow(2).sum(axis=1, min_count=len(variables)).pow(0.5)
    return estimate, error


def proportion_moe(numerator, numerator_moe, denominator, denominator_moe):
    ratio = numerator / denominator.where(denominator.gt(0))
    difference = numerator_moe.pow(2) - (ratio * denominator_moe).pow(2)
    variance = difference.where(difference.ge(0), numerator_moe.pow(2) + (ratio * denominator_moe).pow(2))
    return ratio * 100, variance.pow(0.5) / denominator.where(denominator.gt(0)) * 100


def build_acs(tracts):
    folder = RAW / "census"
    paths = [folder / f"acs{ACS_YEAR}_{table.lower()}.json" for table in TABLES]
    if all(path.exists() for path in paths):
        raw = load_official_api(paths)
        source = "Census Bureau API"
    else:
        candidates = list(folder.glob(f"acs{ACS_YEAR}_5yr_*.zip"))
        if len(candidates) != 1:
            raise FileNotFoundError("Place one Census Reporter tract archive or the full set of Census API JSON files in data/raw/census.")
        raw = load_reporter(candidates[0])
        source = "Census Bureau ACS via Census Reporter"
    raw = validate_columns(raw)
    if raw["geoid"].duplicated().any():
        raise ValueError("The ACS export contains duplicate GEOIDs.")
    expected, observed = set(tracts["geoid"]), set(raw["geoid"])
    if expected != observed:
        raise ValueError(f"ACS/TIGER tract coverage mismatch: absent ACS {sorted(expected-observed)}, absent geometry {sorted(observed-expected)}")
    result = raw[["geoid"]].copy()
    result["acs_vintage"] = ACS_YEAR
    result["acs_source"] = source
    for output, (table, cells, denominator) in FIELDS.items():
        estimate, error = aggregate(raw, field_names(table, cells))
        if denominator is not None:
            base, base_moe = aggregate(raw, field_names(table, [denominator]))
            estimate, error = proportion_moe(estimate, error, base, base_moe)
        result[output] = estimate
        result[f"{output}_moe90"] = error
    raw.to_csv(REVIEW / "acs_input_tract_estimates_and_moes.csv", index=False)
    joined = tracts.merge(result, on="geoid", validate="one_to_one")
    land = joined["land_area_km2"].where(joined["land_area_km2"].gt(0))
    joined["population_density_per_km2"] = joined["population"] / land
    joined["population_density_per_km2_moe90"] = joined["population_moe90"] / land
    joined.drop(columns="geometry").to_csv(PROCESSED / "acs_socioeconomic_data.csv", index=False)
    return joined

