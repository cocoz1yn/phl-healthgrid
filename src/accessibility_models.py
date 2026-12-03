"""Tract-level facility availability and statistical models for Philadelphia."""
from itertools import combinations
from math import comb

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from .accessibility import OUTPUT, xy
from .common import METRIC_CRS, PROCESSED, REVIEW

FEATURES = {
    "median_household_income": ("Median household income", 10000, "$10,000"),
    "poverty_pct": ("Poverty rate", 10, "10 percentage points"),
    "population_density_per_km2": ("Population density", 1000, "1,000 residents/km²"),
    "uninsured_pct": ("Uninsured residents", 10, "10 percentage points"),
    "age_65_plus_pct": ("Residents age 65+", 10, "10 percentage points"),
    "no_vehicle_pct": ("Households without vehicles", 10, "10 percentage points"),
    "bachelors_or_higher_pct": ("Adults with a bachelor's degree or higher", 10, "10 percentage points"),
}
OUTCOMES = {
    "facilities_per_10000": ("Facilities per 10,000 residents", "facilities per 10,000"),
    "primary_care_drive_regional_min": ("Primary care by car", "minutes"),
    "primary_care_septa_regional_min": ("Primary care by SEPTA", "minutes"),
    "mental_health_drive_regional_min": ("Mental health by car", "minutes"),
    "mental_health_septa_regional_min": ("Mental health by SEPTA", "minutes"),
}


def build_tract_data():
    """Assign each eligible city location to one tract and retain zero-count tracts."""
    tracts = gpd.read_file(PROCESSED / "census_tract_socioeconomic.gpkg").to_crs(METRIC_CRS)
    tracts = tracts.sort_values("geoid").reset_index(drop=True)
    city = gpd.read_file(PROCESSED / "healthcare_facilities.gpkg").to_crs(METRIC_CRS)
    decisions = pd.read_csv(REVIEW / "facility_service_review_matches.csv")
    excluded = decisions.loc[decisions.decision.isin(["exclude", "duplicate"]), "facility_id"]
    city = city.loc[~city.facility_id.isin(excluded), ["facility_id", "facility_category", "geometry"]]
    destinations = pd.read_csv(OUTPUT / "pilot_destinations.csv")
    additions = destinations.loc[destinations.facility_id.str.startswith("cbh-")].copy()
    additions = gpd.GeoDataFrame(
        additions, geometry=gpd.points_from_xy(additions.longitude, additions.latitude), crs="EPSG:4326"
    ).to_crs(METRIC_CRS)
    additions = additions.assign(facility_category="mental_health")[city.columns]
    city = gpd.GeoDataFrame(pd.concat([city, additions], ignore_index=True), crs=METRIC_CRS)
    if city.facility_id.duplicated().any():
        raise ValueError("The city inventory should have one row per physical site.")

    # Prefer a strict interior match. Resolve exact shared boundaries consistently.
    polygons = tracts[["geoid", "geometry"]]
    interior = city.sjoin(polygons, how="inner", predicate="within")
    if interior.facility_id.duplicated().any():
        raise ValueError("Overlapping tract interiors produced ambiguous assignments.")
    edge = city.loc[~city.facility_id.isin(interior.facility_id)].sjoin(polygons, how="left", predicate="intersects")
    edge = edge.sort_values("geoid").drop_duplicates("facility_id")
    assignment = pd.concat([interior.assign(match="interior"), edge.assign(match="boundary")], ignore_index=True)
    assignment.loc[assignment.geoid.isna(), "match"] = "unassigned"
    assignment[["facility_id", "facility_category", "geoid", "match"]].to_csv(OUTPUT / "facility_tract_assignments.csv", index=False)
    tracts["facility_count"] = tracts.geoid.map(assignment.groupby("geoid").size()).fillna(0).astype(int)
    tracts["facilities_per_10000"] = tracts.facility_count * 10000 / tracts.population.where(tracts.population.gt(0))
    assert tracts.facility_count.sum() == assignment.geoid.notna().sum()
    routing = pd.read_csv(OUTPUT / "tract_accessibility.csv", dtype={"geoid": str})
    tracts = tracts.merge(routing, on="geoid", how="left", validate="one_to_one")
    tracts.drop(columns="geometry").to_csv(OUTPUT / "tract_analysis_data.csv", index=False)
    return tracts, assignment


def exact_shap(model, cases, background):
    """Compute interventional Shapley values for the empirical training background."""
    width = cases.shape[1]
    full = (1 << width) - 1
    values = np.empty((full + 1, len(cases)))
    values[0] = model.predict(background).mean()
    values[full] = model.predict(cases)
    subsets = [subset for size in range(1, width) for subset in combinations(range(width), size)]
    for first in range(0, len(subsets), 8):
        batch = subsets[first:first + 8]
        hybrid = np.tile(background, (len(batch), len(cases), 1))
        for i, subset in enumerate(batch):
            hybrid[i][:, subset] = np.repeat(cases[:, subset], len(background), axis=0)
        means = model.predict(hybrid.reshape(-1, width)).reshape(len(batch), len(cases), len(background)).mean(axis=2)
        for subset, mean in zip(batch, means, strict=True):
            values[sum(1 << col for col in subset)] = mean
    contributions = np.zeros_like(cases, dtype=float)
    for mask in range(full):
        weight = 1 / (width * comb(width - 1, mask.bit_count()))
        for j in range(width):
            bit = 1 << j
            if mask & bit == 0:
                contributions[:, j] += weight * (values[mask | bit] - values[mask])
    np.testing.assert_allclose(values[0] + contributions.sum(axis=1), values[full], atol=1e-9)
    return values[0], contributions


def ols_coefficients(X, y):
    """Fit OLS and compute heteroscedasticity-robust HC3 intervals."""
    design = np.column_stack([np.ones(len(X)), X])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("OLS design matrix has linearly dependent columns.")
    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    residual = y - design @ beta
    adjusted = inverse * (residual / (1 - leverage))
    se = np.sqrt(np.sum(adjusted ** 2, axis=1))
    critical = t.ppf(.975, df=len(y) - rank)
    return pd.DataFrame({
        "feature": ["intercept", *FEATURES],
        "coefficient": beta,
        "hc3_low_95": beta - critical * se,
        "hc3_high_95": beta + critical * se,
    })


def fit_models(tracts, outcome):
    """Compare the mean-only baseline, OLS and Random Forest on spatial holdouts."""
    frame = tracts.loc[tracts.population.gt(0)].dropna(subset=[*FEATURES, outcome])
    points = frame.geometry.representative_point()
    blocks = np.floor(xy(points) / 2000).astype(int)
    group = np.array([f"{x}-{y}" for x, y in blocks])
    X = frame[list(FEATURES)].to_numpy() / np.array([spec[1] for spec in FEATURES.values()])
    y = frame[outcome].to_numpy()
    predictions = pd.DataFrame({"geoid": frame.geoid.to_numpy(), "observed": y, "block": group})

    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, group), 1):
        forest = RandomForestRegressor(n_estimators=120, min_samples_leaf=8, random_state=42, n_jobs=2)
        forest.fit(X[train], y[train])
        ols = LinearRegression().fit(X[train], y[train])
        predictions.loc[test, "fold"] = fold
        predictions.loc[test, "baseline"] = y[train].mean()
        predictions.loc[test, "ols"] = ols.predict(X[test])
        predictions.loc[test, "random_forest"] = forest.predict(X[test])
        rng = np.random.default_rng(42 + fold)
        background = X[rng.choice(train, size=min(24, len(train)), replace=False)]
        base, shap = exact_shap(forest, X[test], background)
        predictions.loc[test, "shap_baseline"] = base
        for column, contributions in zip(FEATURES, shap.T, strict=True):
            predictions.loc[test, "shap_" + column] = contributions
    scores = []
    for name in ("baseline", "ols", "random_forest"):
        estimate = predictions[name]
        scores.append({
            "model": name, "tracts": len(frame), "spatial_blocks": len(np.unique(group)),
            "mae": mean_absolute_error(y, estimate), "rmse": root_mean_squared_error(y, estimate),
            "r2": r2_score(y, estimate),
        })
    return predictions, pd.DataFrame(scores), ols_coefficients(X, y)


def write_model_outputs(tracts):
    results = {"model_predictions_shap": [], "model_scores": [], "ols_slopes": []}
    for outcome, (label, unit) in OUTCOMES.items():
        print(f"Modeling {label}", flush=True)
        predictions, scores, slopes = fit_models(tracts, outcome)
        for key, frame in zip(results, (predictions, scores, slopes), strict=True):
            results[key].append(frame.assign(outcome=outcome, outcome_unit=unit))
    combined = {}
    for key, frames in results.items():
        combined[key] = pd.concat(frames, ignore_index=True)
        combined[key].to_csv(OUTPUT / f"{key}.csv", index=False)
    return tuple(combined.values())


if __name__ == "__main__":
    tracts, assignment = build_tract_data()
    print("Facility assignments:", assignment.match.value_counts().to_dict(), flush=True)
    write_model_outputs(tracts)
