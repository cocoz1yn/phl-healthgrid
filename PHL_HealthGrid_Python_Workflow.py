# -*- coding: utf-8 -*-
# PHL HealthGrid: Python workflow. Open in VS Code and use Run Cell.

# %% [markdown]
# # PHL HealthGrid: the complete Python workflow
#
# This notebook explains the work from data collection through statistical analysis and figures. It leaves out the website interface, HTML/CSS, web hosting, and JavaScript files.
#
# Open this file in VS Code, choose the **geospatial** Python kernel, and use **Run All**. The default run reads the existing project snapshots, rebuilds the tract calculations, fits the stepwise OLS models, checks saved random-forest predictions and SHAP values, and generates new PNG figures. It does **not** automatically contact external websites or refit the expensive forest/SHAP pipeline.
#
# The companion `PHL_HealthGrid_Python_Workflow.py` contains the same Python code and explanations with VS Code `# %%` cell markers. The notebook includes saved outputs; the Python file is easier to search as plain source.
#
# ## Workflow
#
# 1. Set up Python and identify the input files.
# 2. Download public datasets and query APIs.
# 3. Scrape official provider pages with Selenium and BeautifulSoup.
# 4. Read large source files and review missing fields.
# 5. Standardize names and addresses and identify duplicate candidates.
# 6. Prepare Census geography and ACS demographic indicators.
# 7. Assign facilities to tracts, calculate rates, and store spatial data.
# 8. Generate maps and exploratory charts in Python.
# 9. Prepare spatial validation folds and fit OLS in stages.
# 10. Fit a random forest and calculate held-out SHAP values.
# 11. Compare model performance, test OLS associations, and inspect diagnostics.
# 12. Plot SHAP, review travel-access outputs, and export the analysis files.
#
# **What is already collected?** The published facility directory and the modeling pilot use different inventory snapshots. This notebook follows the modeling pilot behind `outputs/accessibility/model_scores.csv`, not the 264-location website export. The newer provider scraper is implemented and locally tested, but no successful live run is documented in the available project outputs. New scraped candidates remain separate until reviewed.

# %% [markdown]
# ## 1. Python setup and run switches
#
# The project needs the Python environment in `environment.yml`, including pandas, GeoPandas, NumPy, SciPy, scikit-learn, Matplotlib, Selenium, and BeautifulSoup. GeoPandas also needs GDAL to read GeoPackages and OSM files.
#
# Keep the switches below at `False` for a reproducible review of the saved inputs. Turn a switch on only when you intend to redo that stage. A full source rebuild regenerates the project's original processed files. All new figures and analysis tables produced by this notebook go to `outputs/python_workflow/`.

# %%
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
from math import comb
from difflib import SequenceMatcher
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from IPython.display import Image, display
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import chi2, f as f_distribution, pearsonr, t
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

cwd = Path.cwd().resolve()
ROOT = next((p for p in [cwd, *cwd.parents] if (p / "src/accessibility_models.py").exists()), None)
if ROOT is None:
    raise FileNotFoundError("Open this notebook inside the full HealthGrid final folder.")
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
REVIEW = ROOT / "data/review"
PILOT = ROOT / "outputs/accessibility"
PHASE2 = ROOT / "outputs/phase2"
WORK = ROOT / "outputs/python_workflow"
FIGURES = WORK / "figures"
TABLES_OUT = WORK / "tables"
SPATIAL_OUT = WORK / "spatial"
for folder in [WORK, FIGURES, TABLES_OUT, SPATIAL_OUT]:
    folder.mkdir(parents=True, exist_ok=True)

METRIC_CRS = "EPSG:26918"
WEB_CRS = "EPSG:4326"
RUN_DOWNLOADS = False
RUN_EXTRA_API_QUERIES = False
RUN_CENSUS_API = False
RUN_PROVIDER_SCRAPING = False
REBUILD_SOURCE_PROCESSING = False
REBUILD_ROUTES = False
REFIT_FOREST_AND_SHAP = False

INK, NAVY, GREEN, WASH = "#01161e", "#2c3e50", "#68764b", "#e2e7e4"
SEQUENTIAL = LinearSegmentedColormap.from_list("healthgrid", ["#f3f5f4", "#b7c0bc", "#788e92", NAVY])
plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK})

def show_and_save(fig, name):
    destination = FIGURES / f"{name}.png"
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    display(Image(filename=str(destination)))
    plt.close(fig)
    return destination

print("Project:", ROOT)
print("Python:", sys.executable)
print("New outputs:", WORK)

# %% [markdown]
# ## 2. Data sources and public downloads
#
# HRSA, CMS, the City, and Pennsylvania facility layers contribute different kinds of records. Census sources supply neighborhood variables. OpenStreetMap and SEPTA supply the larger transportation inputs. A downloadable CSV or ZIP is a file download; an endpoint returning query results is an API. Provider HTML scraping is a separate step below.
#
# The source URLs come from the existing Python source catalog. `present` means a local file exists; it does not establish how that particular copy was originally obtained or whether every record is correct.

# %%
from src.source_catalog import DOWNLOADS, CITY_API, CENSUS_API, DVRPC, NPPES
from src.acs import TABLES

source_rows = []
for source, (relative, url) in DOWNLOADS.items():
    path = RAW / relative
    source_rows.append({"source": source, "local_file": relative,
                        "present": path.is_file(),
                        "size_MB": round(path.stat().st_size / 1e6, 3) if path.exists() else np.nan,
                        "source_url": url})
source_inventory = pd.DataFrame(source_rows)
source_inventory.to_csv(TABLES_OUT / "source_inventory.csv", index=False)
display(source_inventory)
print("The existing City input also includes Health_Centers-shp.zip.")

# %%

USER_AGENT = "PHLHealthGrid data retrieval"


def request(url, query=None):
    if query:
        url = f"{url}?{urlencode(query)}"
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=95)


def get_json(url, params=None):
    with request(url, params) as response:
        return json.load(response)


def fetch(url, destination):
    if destination.exists():
        print(f"Using existing snapshot {destination.relative_to(ROOT)}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with request(url) as response, NamedTemporaryFile(dir=destination.parent, delete=False) as output:
            kind = response.headers.get_content_type()
            if kind in {"text/html", "application/xhtml+xml"}:
                raise ValueError(f"Expected data, received {kind}")
            temp = Path(output.name)
            shutil.copyfileobj(response, output)
        if destination.suffix == ".zip" and not zipfile.is_zipfile(temp):
            raise ValueError("The response is not a ZIP archive")
        if destination.suffix == ".geojson":
            content = json.loads(temp.read_bytes())
            if content.get("type") != "FeatureCollection":
                raise ValueError("The response is not a GeoJSON feature collection")
        temp.replace(destination)
        print(f"Downloaded {destination.relative_to(ROOT)}")
    finally:
        if temp is not None and temp.exists():
            temp.unlink()

# %%
public_sources = ["acs_export", "tracts", "city_boundary", "city", "hrsa", "cms",
                  "pasda_1", "pasda_2", "pasda_3", "pasda_4", "pasda_5", "gtfs"]
collection_log = []
if RUN_DOWNLOADS:
    for name in public_sources:
        relative, url = DOWNLOADS[name]
        try:
            fetch(url, RAW / relative)
            collection_log.append({"source": name, "status": "available"})
        except Exception as error:
            collection_log.append({"source": name, "status": type(error).__name__})
    display(pd.DataFrame(collection_log))
else:
    print("Network downloads are off. The notebook uses existing snapshots.")

# %% [markdown]
# ### 2.1 Query the City health center API
#
# This Python example requests a GeoJSON FeatureCollection, checks its structure, converts it to a GeoDataFrame, and saves the response. The original City input used by the directory was a saved shapefile snapshot. The API code below is available for a new collection run and is not evidence that the earlier shapefile was scraped.

# %%
if RUN_DOWNLOADS:
    city_response = get_json(CITY_API)
    if city_response.get("type") != "FeatureCollection":
        raise ValueError("The City API did not return GeoJSON features.")
    city_api_points = gpd.GeoDataFrame.from_features(city_response["features"], crs=WEB_CRS)
    (WORK / "city_health_centers_api.geojson").write_text(json.dumps(city_response), encoding="utf-8")
    print("New City API records:", len(city_api_points))
    display(city_api_points.drop(columns="geometry").head())
else:
    print("City API request skipped. No new response is being claimed.")

# %% [markdown]
# ### 2.2 Optional Census, DVRPC, and NPPES API queries
#
# The official Census API retrieves ACS table groups by tract. The project can instead read the existing Census Reporter archive without a key. DVRPC uses an ArcGIS query with batches of object IDs. NPPES uses taxonomy filters and pagination to collect candidate organizations.
#
# Those optional candidates require location matching and review before entering the facility inventory. A registry organization is not automatically a unique public-facing care location. Keep a Census key in your local environment; this notebook never prints it.

# %%

def census_key():
    if key := os.environ.get("CENSUS_API_KEY"):
        return key
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name == "CENSUS_API_KEY":
                return value.strip().strip("'\"")
    return None


def fetch_census_api():
    key = census_key()
    if not key:
        raise ValueError("Missing local CENSUS_API_KEY. The separate ACS export needs no key.")
    for table in TABLES:
        path = RAW / "census" / f"acs{ACS_YEAR}_{table.lower()}.json"
        if path.exists():
            continue
        try:
            result = get_json(CENSUS_API, {
                "get": f"group({table})", "for": "tract:*", "in": "state:42 county:101", "key": key,
            })
            if not isinstance(result, list) or len(result) < 2 or "tract" not in result[0]:
                raise ValueError("Expected tract-level estimates and margins of error")
        except (HTTPError, URLError, ValueError) as error:
            # An HTTP exception may include the credential-bearing request URL.
            raise ValueError(f"Official Census API request for {table} failed ({type(error).__name__})") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
        print(f"Downloaded {table} with the Census API")


def study_bbox():
    import geopandas as gpd

    from src.common import METRIC_CRS, REGION_METERS, WEB_CRS
    path = RAW / "boundaries" / f"tl_{ACS_YEAR}_42_place.zip"
    city = gpd.read_file(path, where="GEOID = '4260000'").to_crs(METRIC_CRS)
    return city.buffer(REGION_METERS).to_crs(WEB_CRS).total_bounds


def fetch_dvrpc():
    path = RAW / "healthcare" / "dvrpc_places_query.geojson"
    if path.exists():
        return
    parents = get_json(DVRPC, {"f": "json"})
    layer, = parents.get("layers", [])
    url = f"{DVRPC}/{layer['id']}"
    meta = get_json(url, {"f": "json"})
    fields = {item["name"].lower(): item["name"] for item in meta["fields"]}
    category_fields = [fields[name] for name in ("basic_category", "primary_category", "alternate_category")
                       if name in fields]
    if not category_fields:
        raise ValueError("The DVRPC service has no documented Places category fields.")
    terms = ("health", "pharm", "hospital", "doctor", "clinic", "care", "psychiatr", "medical", "maternity")
    where = " OR ".join(f"LOWER({field}) LIKE '%{term}%'" for field in category_fields for term in terms)
    bbox = ",".join(str(coordinate) for coordinate in study_bbox())
    params = {"where": where, "geometry": bbox, "geometryType": "esriGeometryEnvelope",
              "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"}
    ids = get_json(f"{url}/query", {**params, "returnIdsOnly": "true", "f": "json"})
    identifiers = sorted(ids["objectIds"] or [])
    entries = []
    for start in range(0, len(identifiers), 150):
        batch = ",".join(map(str, identifiers[start:start + 150]))
        collection = get_json(f"{url}/query", {"objectIds": batch, "outFields": "*", "outSR": 4326, "f": "geojson"})
        entries.extend(collection["features"])
    if len(identifiers) != len(entries):
        raise ValueError("The DVRPC service returned incomplete feature batches")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": entries}), encoding="utf-8")


def fetch_nppes():
    path = RAW / "healthcare" / "nppes_organization_candidates.json"
    if path.exists():
        return
    queries = ("Clinic/Center", "Urgent Care", "Federally Qualified Health Center (FQHC)",
               "Mental Health (Including Community Mental Health Center)", "Family Planning, Non-Surgical")
    results = {}
    clipped = []
    for taxonomy in queries:
        for skip in range(0, 1001, 200):
            response = get_json(NPPES, {"version": "2.1", "enumeration_type": "NPI-2",
                                       "address_purpose": "LOCATION", "state": "PA", "city": "Philadelphia",
                                       "taxonomy_description": taxonomy, "limit": 200, "skip": skip})
            if "Errors" in response:
                raise ValueError(f"NPPES did not accept the organization query for {taxonomy}.")
            records = response.get("results", [])
            for record in records:
                key = str(record["number"])
                # Save only organization and physical practice information relevant to this work.
                results[key] = {
                    "npi": key, "organization": record.get("basic", {}).get("organization_name"),
                    "locations": [address for address in record.get("addresses", [])
                                  if address.get("address_purpose") == "LOCATION"],
                    "taxonomies": [item.get("code") for item in record.get("taxonomies", [])],
                }
            if len(records) < 200:
                break
        else:
            clipped.append(taxonomy)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"potentially_truncated_queries": clipped, "records": results}, indent=2),
                    encoding="utf-8")

# %%
if RUN_CENSUS_API:
    fetch_census_api()
else:
    print("Official Census API request off; use the existing ACS archive below.")

if RUN_EXTRA_API_QUERIES:
    for label, collect in [("DVRPC", fetch_dvrpc), ("NPPES", fetch_nppes)]:
        try:
            collect()
            print(label, "query completed or existing candidate file reused")
        except Exception as error:
            print(label, "query failed:", type(error).__name__)
else:
    print("DVRPC and NPPES collection off.")

# %% [markdown]
# ## 3. Provider web scraping with Python
#
# The provider scraping workflow uses Selenium to open official pages, BeautifulSoup to parse the rendered HTML, CSS selectors to identify fields, formatting functions to clean strings, and a loop to build a pandas table.
#
# The input review file contains 11 provider URLs. Expected names and addresses are comparison fields, not values presented as scraped results. The code below is Python, including Selenium's wait condition. It does not contain an authored JavaScript page script.
#
# The scraping step is off by default. There are no saved successful live runs in the project at the time this notebook was assembled. Local parser tests establish extraction behavior, not that all provider pages have been collected.

# %%
TARGETS = ROOT / "references/provider_site_verification.csv"
SCRAPE_OUTPUT = RAW / "provider_scraping"

# %%

COLUMNS = ["source_id", "expected_name", "expected_address", "scraped_name",
           "page_title", "address_candidates", "phone_candidates", "service_excerpts",
           "source_url", "final_url", "retrieved_at_utc", "html_file", "html_sha256",
           "status", "review_note", "error_type"]


PHONE = re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")


SERVICE = re.compile(r"urgent care|primary care|mental health|behavioral health|counsel"
                     r"|substance use|reproductive|abortion|contracept|vaccin|immuniz"
                     r"|x-ray|lab test|physical exam|psychiatr", re.I)


BLOCKED = re.compile(r"access denied|verify (?:you are|you're) human|just a moment"
                     r"|page not found|404 not found|privacy error", re.I)


def format_text(value):
    """Clean extracted strings."""
    return re.sub(r"\s+", " ", value or "").strip()


def format_phone(value):
    digits = re.sub(r"\D", "", value.partition(";")[0])
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}" if len(digits) == 10 else ""


def load_targets(path=TARGETS, limit=None):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"source_id", "expected_name", "expected_osm_address", "official_url"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing target fields: {sorted(missing)}")
    for url in frame.official_url:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("Each provider target needs a public HTTPS URL")
    frame = frame.drop_duplicates(["source_id", "official_url"]).reset_index(drop=True)
    return frame.head(limit) if limit else frame


def create_driver(driver_path=None):
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service

    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--window-size=1440,1100")
    options.add_argument("--disable-notifications")
    service = Service(executable_path=str(driver_path)) if driver_path else Service()
    driver = webdriver.Chrome(options=options, service=service)
    driver.set_page_load_timeout(30)
    return driver

# %%
def load_page(driver, url, timeout=20):
    # Selenium and its Python expected conditions wait for a rendered heading.
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait
    driver.get(url)
    WebDriverWait(driver, timeout).until(EC.presence_of_element_located(
        (By.CSS_SELECTOR, "main h1, [role='main'] h1, article h1, #content h1, h1")))
    return driver.page_source

# %%

def extract_provider(html):
    # Parse HTML and select provider fields.
    soup = BeautifulSoup(html, "html.parser")
    title = format_text(soup.title.get_text(" ", strip=True) if soup.title else "")
    heading = soup.select_one("h1")
    name = format_text(heading.get_text(" ", strip=True) if heading else "")
    if BLOCKED.search(title + " " + name):
        raise ValueError("The provider page is missing or blocked")
    # Do not collect contact details from an unrelated global footer/navigation.
    content = (soup.select_one("main") or soup.select_one("[role='main']")
               or soup.select_one("article") or soup.select_one("#content"))
    if content is None:
        raise ValueError("No main content container; inspect this provider's HTML selectors")
    for element in content.select("nav, header, footer, script, style, noscript, form"):
        element.decompose()
    if not name or len(content.get_text(" ", strip=True)) < 30:
        raise ValueError("No usable provider heading/content; check page rendering")

    addresses = [format_text(tag.get_text(" ", strip=True))
                 for tag in content.select("address, [itemprop='address']")]
    lines = [format_text(line) for line in content.get_text("\n", strip=True).splitlines()]
    # Plain-text addresses are candidates only. Preserve neighboring lines
    # because street, city and ZIP are often separate elements.
    street = re.compile(r"^\d{1,6}\s+.+\b(?:street|st|avenue|ave|road|rd|boulevard|blvd"
                        r"|pike|drive|dr|lane|ln|way)\b", re.I)
    for index, line in enumerate(lines):
        if street.search(line):
            address = line
            for following in lines[index + 1:index + 3]:
                if re.search(r"\b(?:PA|NJ|DE)\s+\d{5}(?:-\d{4})?\b", following):
                    address += " " + following
                    break
            addresses.append(address)
    phones = [format_phone(tag.get("href", "")[4:])
              for tag in content.select("a[href^='tel:']")]
    phones.extend(format_phone(match.group())
                  for match in PHONE.finditer(content.get_text(" ", strip=True)))
    # Keep the original wording, including negations such as 'no abortion'.
    # A keyword mention is not a verified service classification.
    excerpts = []
    for tag in content.select("p, li"):
        text = format_text(tag.get_text(" ", strip=True))
        if SERVICE.search(text):
            excerpts.append(text)
    addresses = sorted(set(filter(None, addresses)))
    phones = sorted(set(filter(None, phones)))
    notes = ["Confirm page identity and location-specific services before integration."]
    if not addresses:
        notes.append("Address not extracted.")
    if not phones:
        notes.append("Phone not extracted.")
    if len(addresses) > 1:
        notes.append("Multiple address candidates; match the correct location.")
    return {"scraped_name": name, "page_title": title,
            "address_candidates": " | ".join(addresses),
            "phone_candidates": " | ".join(phones),
            "service_excerpts": json.dumps(list(dict.fromkeys(excerpts)), ensure_ascii=False),
            "status": "needs_review", "review_note": " ".join(notes)}


def scrape_providers(targets=None, *, output_root=SCRAPE_OUTPUT, delay=2, driver=None,
                     driver_path=None):
    """Collect the review list, saving rendered HTML and both successes/errors."""
    if delay < 0:
        raise ValueError("Delay must be nonnegative")
    targets = load_targets() if targets is None else targets
    if targets.empty:
        raise ValueError("No provider targets selected")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    folder = Path(output_root) / run_id
    (folder / "html").mkdir(parents=True, exist_ok=False)
    owns_driver = driver is None
    results = []
    startup_error = None
    try:
        if owns_driver:
            try:
                driver = create_driver(driver_path)
            except Exception as error:
                startup_error = type(error).__name__
        # Collect results from each provider page.
        for index, target in enumerate(targets.to_dict("records")):
            row = dict.fromkeys(COLUMNS, "")
            row.update(source_id=target["source_id"], expected_name=target["expected_name"],
                       expected_address=target["expected_osm_address"],
                       source_url=target["official_url"], status="failed")
            try:
                if startup_error:
                    row["error_type"] = startup_error
                    row["review_note"] = "Browser could not start; no provider page was collected."
                    continue
                html = load_page(driver, target["official_url"])
                row["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
                row["final_url"] = driver.current_url
                raw = html.encode("utf-8")
                html_path = folder / "html" / f"page_{index + 1:03d}.html"
                html_path.write_bytes(raw)
                row.update(html_file=str(html_path.relative_to(folder)),
                           html_sha256=hashlib.sha256(raw).hexdigest())
                row.update(extract_provider(html))
            except Exception as error:
                row["error_type"] = type(error).__name__
                row["review_note"] = "Page load or extraction failed; inspect the source and selectors."
            finally:
                results.append(pd.DataFrame([row], columns=COLUMNS))
                print(f"{index + 1}/{len(targets)} {target['expected_name']}: {row['status']}")
                if not startup_error and index + 1 < len(targets):
                    sleep(delay)
    finally:
        if owns_driver and driver is not None:
            try:
                driver.quit()
            except Exception:
                pass  # Preserve the evidence tables even if browser cleanup fails.
        frame = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=COLUMNS)
        frame = frame.drop_duplicates(["source_id", "source_url"]).reset_index(drop=True)
        frame.to_csv(folder / "provider_page_candidates.csv", index=False)
        manifest = {"run_id": run_id, "workflow": "Provider page scraping",
                    "targets": len(targets), "collected": int(frame.status.eq("needs_review").sum()),
                    "failed": int(frame.status.eq("failed").sum()),
                    "note": "New collection run; not evidence of historical scraping or verified services."}
        (folder / "run_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return frame, folder

# %%
provider_targets = load_targets()
display(provider_targets[["expected_name", "expected_osm_address", "official_url"]])
if RUN_PROVIDER_SCRAPING:
    provider_results, provider_run = scrape_providers(provider_targets.head(3))
    display(provider_results[["expected_name", "scraped_name", "address_candidates",
                              "phone_candidates", "status", "error_type"]])
    print("New collection evidence:", provider_run)
else:
    print("Live scraping off. Set RUN_PROVIDER_SCRAPING=True to collect the first three pages.")

summaries = []
for summary_file in sorted(SCRAPE_OUTPUT.glob("*/run_summary.json")):
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summaries.append({"run": summary_file.parent.name, **summary})
if summaries:
    display(pd.DataFrame(summaries))
else:
    print("No saved live scraping run summaries are available.")

# %% [markdown]
# ## 4. Read large datasets and inspect their contents
#
# National/state files are filtered to the study region during processing. The OSM PBF is a binary map extract, not a CSV. The project reads its healthcare features with Python/GDAL and uses its roads in the routing stage. SEPTA GTFS is a ZIP containing schedule tables.
#
# The following cells inspect existing data without loading the whole regional PBF into a pandas table or redownloading it. `src/extract_osm.py` documents the earlier regional clip; that optional preprocessing step invokes the external `osmium-tool` utility from Python. The facility extraction and analysis remain in Python.

# %%
large_files = [RAW / "healthcare/Health_Center_Service_Delivery_and_LookAlike_Sites.csv",
               RAW / "healthcare/Hospital_General_Information_2.csv",
               RAW / "transportation/study_area_osm.pbf", RAW / "transportation/gtfs_public.zip"]
display(pd.DataFrame([{"file": str(p.relative_to(ROOT)), "size_MB": round(p.stat().st_size / 1e6, 2)}
                      for p in large_files if p.exists()]))

hrsa_path = large_files[0]
hrsa_columns = pd.read_csv(hrsa_path, nrows=0).columns.tolist()
hrsa_count = sum(len(chunk) for chunk in pd.read_csv(hrsa_path, chunksize=25_000, low_memory=False))
print("HRSA source rows:", hrsa_count, "columns:", len(hrsa_columns))
display(pd.read_csv(hrsa_path, nrows=3).iloc[:, :8])

gtfs_path = RAW / "transportation/gtfs_public.zip"
with zipfile.ZipFile(gtfs_path) as archive:
    print("SEPTA archive members:", archive.namelist()[:12])
    # Some SEPTA releases package the main and rail feeds as nested ZIP files.
    schedule_counts = []
    for name in archive.namelist():
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as feed:
                if "stop_times.txt" in feed.namelist():
                    with feed.open("stop_times.txt") as handle:
                        rows = sum(1 for _ in handle) - 1
                    schedule_counts.append({"feed": name, "stop_time_rows": rows})
    display(pd.DataFrame(schedule_counts))

# %% [markdown]
# ## 5. Standardize facility records and review possible duplicates
#
# Names, addresses, and phone numbers need consistent formats before comparing sources. The original pipeline considers nearby records and matching identity fields together. Being within 100 meters creates a pair to inspect; it does not prove the pair is the same facility.
#
# The next cell shows the actual matching rules from the project. Suite/floor differences, incompatible categories, or conflicting street numbers trigger review. The saved source and candidate tables retain the audit trail.

# %%
from src.facilities import normalize_address, normalize_name, phone_digits, street_number, UNCLASSIFIED

source_records = pd.read_csv(REVIEW / "facility_source_records.csv", dtype=str, keep_default_na=False)
for field in ["longitude", "latitude"]:
    source_records[field] = pd.to_numeric(source_records[field], errors="coerce")
source_records["normalized_name"] = source_records["name"].map(normalize_name)
source_records["normalized_address"] = source_records["address"].map(normalize_address)
source_records["normalized_phone"] = source_records["phone"].map(phone_digits)
valid = source_records.longitude.notna() & source_records.latitude.notna()
source_points = gpd.GeoDataFrame(source_records.loc[valid].copy(),
    geometry=gpd.points_from_xy(source_records.loc[valid, "longitude"], source_records.loc[valid, "latitude"]),
    crs=WEB_CRS)
display(source_records[["source", "name", "address", "normalized_name", "normalized_address"]].head())
display(source_records.groupby("source").size().rename("records").to_frame())

# %%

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

# %%
candidates, projected_points = pair_candidates(source_points)
pair_preview = []
for left, right in candidates[:40]:
    a, b = source_points.loc[left], source_points.loc[right]
    distance = float(projected_points.loc[left].distance(projected_points.loc[right]))
    decision, reason, similarity = classify_pair(a, b, distance)
    pair_preview.append({"left": a["name"], "right": b["name"], "distance_m": round(distance, 1),
                         "name_similarity": similarity, "decision": decision, "reason": reason})
print("Possible pairs to compare:", len(candidates))
display(pd.DataFrame(pair_preview))

integrated_candidates = pd.read_csv(REVIEW / "all_integrated_facility_candidates.csv", keep_default_na=False)
display(integrated_candidates[["facility_id", "facility_name", "facility_category", "ownership_type",
                                "eligible_for_analysis", "verification_status"]].head())

if REBUILD_SOURCE_PROCESSING:
    # The original Python orchestrator reads raw files, standardizes records,
    # merges reviewed identities, builds GeoPackages, and produces source-review maps.
    from src.phase1 import run as rebuild_phase1
    rebuild_phase1()
else:
    print("Original source rebuild off; existing review tables remain in place.")

# %% [markdown]
# ### 5.1 Missing fields and classification checks
#
# Facility type, services, and ownership are separate concepts. A location may offer several services. New scraped service mentions must be checked at that address before they update the reviewed inventory. Missing ownership remains unknown rather than being guessed.

# %%
quality_fields = ["name", "address", "phone", "website", "ownership"]
missing_source = source_records[quality_fields].replace("", np.nan).isna().sum().sort_values()
missing_source.to_csv(TABLES_OUT / "source_missing_fields.csv", header=["missing_records"])
fig, ax = plt.subplots(figsize=(7, 3.4))
missing_source.plot.barh(ax=ax, color=NAVY)
ax.set(title="Missing fields in source records", xlabel="Records with no value", ylabel="")
show_and_save(fig, "01_source_missing_fields")

reviewed_services = pd.read_csv(REVIEW / "city_facility_services.csv", dtype=str)
display(reviewed_services.head())

# %% [markdown]
# ## 6. Build Philadelphia tract boundaries and ACS indicators
#
# Read Pennsylvania TIGER tracts, select Philadelphia County (`101`), and keep GEOIDs as strings. ACS tables join to polygons on GEOID, not by row order. The indicators include population, income, poverty, age, insurance, vehicles, and education. Negative Census sentinel values become missing, and percentage denominators must be positive.
#
# ACS margins of error stay with the estimates. They describe uncertainty in the survey values; they are different from the prediction errors calculated later.

# %%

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

# %%
tract_source = gpd.read_file(RAW / "boundaries/tl_2024_42_tract.zip")
tract_shapes = tract_source.loc[tract_source.COUNTYFP.eq("101"), ["GEOID", "NAME", "ALAND", "geometry"]].copy()
tract_shapes = tract_shapes.rename(columns={"GEOID": "geoid", "NAME": "tract_name", "ALAND": "land_area_m2"})
tract_shapes["geoid"] = tract_shapes.geoid.astype(str)
tract_shapes["land_area_km2"] = tract_shapes.land_area_m2 / 1_000_000
tract_shapes = tract_shapes.to_crs(METRIC_CRS).sort_values("geoid").reset_index(drop=True)
assert tract_shapes.geoid.is_unique and tract_shapes.is_valid.all()

api_paths = [RAW / "census" / f"acs2024_{table.lower()}.json" for table in TABLES]
if all(p.exists() for p in api_paths):
    raw_acs = load_official_api(api_paths)
    acs_input_source = "Census Bureau API table groups"
else:
    archives = list((RAW / "census").glob("acs2024_5yr_*.zip"))
    if len(archives) != 1:
        raise ValueError("Provide the Census Reporter archive or all seven Census API JSON tables.")
    with zipfile.ZipFile(archives[0]) as archive:
        csv_name, = [n for n in archive.namelist() if n.endswith(".csv")]
        raw_acs = pd.read_csv(io.BytesIO(archive.read(csv_name)), dtype={"geoid": str})
    raw_acs["geoid"] = raw_acs.geoid.str.removeprefix("14000US")
    acs_input_source = "Census Bureau ACS via saved Census Reporter export"
assert raw_acs.geoid.is_unique
assert set(raw_acs.geoid) == set(tract_shapes.geoid)
print("Philadelphia tract polygons:", len(tract_shapes))
print("ACS records:", len(raw_acs))
print("ACS input:", acs_input_source)

# %%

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

# %%
needed = set()
for table, numerator_cells, denominator_cell in FIELDS.values():
    numbers = numerator_cells + ([denominator_cell] if denominator_cell is not None else [])
    for variable in field_names(table, numbers):
        needed.update([variable, f"{variable}, Error"])
if missing := needed.difference(raw_acs.columns):
    raise ValueError(f"ACS fields missing: {sorted(missing)}")
for variable in needed:
    numeric = pd.to_numeric(raw_acs[variable], errors="coerce")
    raw_acs[variable] = numeric.where(numeric.ge(0))

acs = raw_acs[["geoid"]].copy()
for output_name, (table, numerators, denominator) in FIELDS.items():
    estimate, margin = aggregate(raw_acs, field_names(table, numerators))
    if denominator is not None:
        base, base_margin = aggregate(raw_acs, field_names(table, [denominator]))
        estimate, margin = proportion_moe(estimate, margin, base, base_margin)
    acs[output_name] = estimate
    acs[f"{output_name}_moe90"] = margin

tracts = tract_shapes.merge(acs, on="geoid", validate="one_to_one")
tracts["population_density_per_km2"] = tracts.population / tracts.land_area_km2.where(tracts.land_area_km2.gt(0))
acs.to_csv(TABLES_OUT / "acs_demographic_indicators.csv", index=False)
display(tracts[["geoid", "population", "median_household_income", "poverty_pct", "uninsured_pct"]].head())
print("Zero-population tracts:", int(tracts.population.eq(0).sum()))

# %% [markdown]
# ## 7. Assign the modeling inventory to tracts and calculate facility rates
#
# This follows the pilot's inventory selection: read processed city facilities, exclude records marked duplicate/excluded in the service review, and include the CBH additions recorded in `pilot_destinations.csv`. This is not the later website directory export.
#
# A point-in-polygon join assigns interior locations to tracts. Exact boundary points are handled consistently using an intersects match and sorted GEOID. Zero-count tracts remain in the table. Zero-population tracts have an undefined rate.
#
# Small-population tracts can have very large per-capita rates, so keep the population denominator when interpreting the maps.
#
# **Facility rate = facility count / tract population × 10,000.**

# %%
city = gpd.read_file(PROCESSED / "healthcare_facilities.gpkg").to_crs(METRIC_CRS)
review = pd.read_csv(REVIEW / "facility_service_review_matches.csv")
excluded_ids = review.loc[review.decision.isin(["exclude", "duplicate"]), "facility_id"]
city = city.loc[~city.facility_id.isin(excluded_ids), ["facility_id", "facility_category", "geometry"]].copy()
pilot_destinations = pd.read_csv(PILOT / "pilot_destinations.csv")
additions = pilot_destinations.loc[pilot_destinations.facility_id.str.startswith("cbh-")].copy()
additions = gpd.GeoDataFrame(additions,
    geometry=gpd.points_from_xy(additions.longitude, additions.latitude), crs=WEB_CRS).to_crs(METRIC_CRS)
additions = additions.assign(facility_category="mental_health")[city.columns]
city = gpd.GeoDataFrame(pd.concat([city, additions], ignore_index=True), crs=METRIC_CRS)
assert city.facility_id.is_unique

polygons = tracts[["geoid", "geometry"]]
interior = city.sjoin(polygons, how="inner", predicate="within")
assert interior.facility_id.is_unique, "Check overlapping tract interiors."
edges = city.loc[~city.facility_id.isin(interior.facility_id)].sjoin(polygons, how="left", predicate="intersects")
edges = edges.sort_values("geoid").drop_duplicates("facility_id")
assignments = pd.concat([interior.assign(match="interior"), edges.assign(match="boundary")], ignore_index=True)
assignments.loc[assignments.geoid.isna(), "match"] = "unassigned"
tracts["facility_count"] = tracts.geoid.map(assignments.groupby("geoid").size()).fillna(0).astype(int)
tracts["facilities_per_10000"] = 10_000 * tracts.facility_count / tracts.population.where(tracts.population.gt(0))
assert tracts.facility_count.sum() == assignments.geoid.notna().sum()

assignments[["facility_id", "facility_category", "geoid", "match"]].to_csv(TABLES_OUT / "facility_tract_assignments.csv", index=False)
routing = pd.read_csv(PILOT / "tract_accessibility.csv", dtype={"geoid": str})
tracts = tracts.merge(routing, on="geoid", how="left", validate="one_to_one")
tracts.drop(columns="geometry").to_csv(TABLES_OUT / "tract_analysis_data.csv", index=False)
tracts.to_file(SPATIAL_OUT / "tract_analysis.gpkg", layer="tract_analysis", driver="GPKG", index=False)
city.to_file(SPATIAL_OUT / "modeling_facilities.gpkg", layer="facilities", driver="GPKG", index=False)
print("Modeling inventory sites:", len(city))
print("Assigned to tracts:", int(assignments.geoid.notna().sum()))
print("Populated tracts with no inventoried facility:", int((tracts.population.gt(0) & tracts.facility_count.eq(0)).sum()))

# %% [markdown]
# ## 8. Make maps and exploratory figures in Python
#
# GeoPandas draws the spatial layers, and Matplotlib generates PNG images. These are ordinary Python analysis figures, independent of the website. Gray shading indicates missing values or an undefined rate, not a measured zero.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
tracts.plot(ax=axes[0], color="#f3f5f4", edgecolor="#dce1df", linewidth=.25)
for index, (category, points) in enumerate(city.groupby("facility_category")):
    points.plot(ax=axes[0], markersize=10, alpha=.8, color=plt.get_cmap("tab10")(index),
                label=category.replace("_", " "))
axes[0].legend(loc="lower right", fontsize=7, frameon=False)
axes[0].set_title("Facilities in the modeling inventory")
tracts.plot(column="facilities_per_10000", ax=axes[1], cmap=SEQUENTIAL,
            legend=True, legend_kwds={"label": "Facilities per 10,000", "shrink": .6},
            missing_kwds={"color": "#d3d6d5"}, edgecolor="white", linewidth=.2)
axes[1].set_title("Tract facility rates")
for ax in axes: ax.set_axis_off()
show_and_save(fig, "02_facility_locations_and_rates")

fig, axes = plt.subplots(1, 3, figsize=(13, 7))
for ax, field, title in zip(axes, ["poverty_pct", "uninsured_pct", "no_vehicle_pct"],
                           ["Poverty (%)", "Uninsured residents (%)", "Households without vehicles (%)"]):
    tracts.plot(column=field, ax=ax, cmap=SEQUENTIAL, legend=True,
                legend_kwds={"shrink": .55}, missing_kwds={"color": "#d3d6d5"},
                edgecolor="white", linewidth=.15)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
show_and_save(fig, "03_neighborhood_demographics")

# %% [markdown]
# ## 9. Prepare the model sample and geographic validation
#
# The outcome is facilities per 10,000 residents. The seven predictors are income, poverty, density, insurance, age, vehicle access, and educational attainment. Select positive-population tracts with complete predictor/outcome values.
#
# Tracts are grouped into 2 km blocks in a projected coordinate system. `GroupKFold` holds out whole blocks. All staged OLS comparisons below use the same sample and folds so changes in performance can be compared fairly. `analysis1.ipynb` also contains a random-fold comparison; those scores are a separate validation setup.

# %%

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

# %%
def xy(geometry):
    return np.column_stack([geometry.x.to_numpy(), geometry.y.to_numpy()])

outcome = "facilities_per_10000"
features = list(FEATURES)
frame = tracts.loc[tracts.population.gt(0)].dropna(subset=[*features, outcome]).sort_values("geoid").reset_index(drop=True)
X = frame[features].to_numpy() / np.array([FEATURES[name][1] for name in features])
y = frame[outcome].to_numpy()
block_xy = np.floor(xy(frame.geometry.representative_point()) / 2000).astype(int)
groups = np.array([f"{x}-{y}" for x, y in block_xy])
folds = list(GroupKFold(n_splits=5).split(X, y, groups=groups))
print("Tracts:", len(frame), "predictors:", len(features), "spatial blocks:", len(np.unique(groups)))
display(frame[features].isna().sum().rename("missing_in_model_sample").to_frame())

model_variables = frame[[*features, outcome]]
model_variables.describe().T.to_csv(TABLES_OUT / "descriptive_statistics.csv")
correlations = model_variables.corr()
correlations.to_csv(TABLES_OUT / "correlations.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.35, 1]})
short = ["Income", "Poverty", "Density", "Uninsured", "Age 65+", "No vehicle", "Bachelor's+", "Facility rate"]
image = axes[0].imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].set_xticks(range(8), short, rotation=55, ha="right", fontsize=8)
axes[0].set_yticks(range(8), short, fontsize=8)
fig.colorbar(image, ax=axes[0], shrink=.7)
axes[0].set_title("Pearson correlations")
axes[1].hist(y, bins=25, color=NAVY)
axes[1].set(title="Distribution of tract facility rates", xlabel="Facilities per 10,000", ylabel="Tracts")
show_and_save(fig, "04_exploratory_statistics")

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, name in zip(axes.flat, features):
    ax.scatter(frame[name] / FEATURES[name][1], y, s=12, alpha=.45, color=GREEN)
    ax.set(title=FEATURES[name][0], xlabel=FEATURES[name][2], ylabel="Facilities per 10,000")
    ax.title.set_fontsize(9)
axes.flat[-1].set_axis_off()
fig.tight_layout()
show_and_save(fig, "05_predictor_scatterplots")

# %% [markdown]
# ## 10. Fit OLS in stages and track changes in performance
#
# Start with a training-mean baseline, then add one predictor at a time in the requested order. For each stage calculate in-sample fit and predictions for held-out geographic blocks. R² measures predictive fit; MAE is the average absolute error; RMSE gives larger errors more weight. MAE/RMSE have units of facilities per 10,000 residents.
#
# Lower error is better. Higher held-out R² is better. R² is not a p-value, so a low R² does not establish that coefficients are statistically nonsignificant.

# %%
def score(actual, predicted):
    return {"r2": r2_score(actual, predicted), "mae": mean_absolute_error(actual, predicted),
            "rmse": root_mean_squared_error(actual, predicted)}

stage_rows = []
stage_predictions = []
for count in range(len(features) + 1):
    prediction = np.empty(len(y))
    if count == 0:
        fitted = np.full(len(y), y.mean())
    else:
        fitted = LinearRegression().fit(X[:, :count], y).predict(X[:, :count])
    for fold_no, (train, test) in enumerate(folds, 1):
        if count == 0:
            prediction[test] = y[train].mean()
        else:
            estimator = LinearRegression().fit(X[train, :count], y[train])
            prediction[test] = estimator.predict(X[test, :count])
    stage_rows.append({"stage": count,
        "predictor_added": "Training-mean baseline" if count == 0 else FEATURES[features[count - 1]][0],
        **{f"fit_{name}": value for name, value in score(y, fitted).items()},
        **{f"heldout_{name}": value for name, value in score(y, prediction).items()}})
    stage_predictions.append(pd.DataFrame({"geoid": frame.geoid, "stage": count,
                                           "observed": y, "predicted": prediction}))
stages = pd.DataFrame(stage_rows)
for metric in ["r2", "mae", "rmse"]:
    stages[f"change_heldout_{metric}"] = stages[f"heldout_{metric}"].diff()
stages.to_csv(TABLES_OUT / "ols_stages_spatial_validation.csv", index=False)
pd.concat(stage_predictions, ignore_index=True).to_csv(TABLES_OUT / "ols_stage_predictions.csv", index=False)
display(stages.round(4))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, metric in zip(axes, ["r2", "mae", "rmse"]):
    ax.plot(stages.stage, stages[f"heldout_{metric}"], marker="o", color=GREEN)
    ax.set(title=f"Held-out {metric.upper()}", xlabel="Number of predictors", xticks=range(8))
show_and_save(fig, "06_ols_model_stages")

# %% [markdown]
# ## 11. Random forest and exact held-out SHAP
#
# The forest uses 120 trees, a minimum leaf size of 8, and a fixed random seed. Each forest is trained on four folds and predicts the remaining geographic fold.
#
# The project calculates empirical interventional Shapley values directly in Python. With seven predictors, all 128 feature subsets can be evaluated. A background sample of up to 24 training tracts supplies the values for predictors not in a subset. The held-out tract supplies the included predictors. This computes exact Shapley values for that chosen empirical background; it is not an estimate of causal effects.
#
# The full implementation is visible below. Refitting the forest and recomputing SHAP can take several minutes. By default the next cell loads and validates the project's saved out-of-fold predictions/SHAP values. It labels them as reused results rather than claiming a new fit.

# %%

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

# %%
if REFIT_FOREST_AND_SHAP:
    predictions, model_scores, model_slopes = fit_models(tracts, outcome)
    predictions["outcome"] = outcome
    model_scores["outcome"] = outcome
    model_slopes["outcome"] = outcome
    model_result_source = "New spatially validated forest/SHAP fit from this notebook"
else:
    saved_predictions = pd.read_csv(PILOT / "model_predictions_shap.csv", dtype={"geoid": str})
    predictions = saved_predictions.loc[saved_predictions.outcome.eq(outcome)].copy()
    model_scores = pd.read_csv(PILOT / "model_scores.csv").query("outcome == @outcome").copy()
    model_slopes = pd.read_csv(PILOT / "ols_slopes.csv").query("outcome == @outcome").copy()
    saved_inputs = pd.read_csv(PILOT / "tract_analysis_data.csv", dtype={"geoid": str})
    check = saved_inputs.set_index("geoid").loc[frame.geoid]
    np.testing.assert_allclose(check[features].to_numpy(), frame[features].to_numpy(), rtol=1e-8)
    predictions = predictions.set_index("geoid").loc[frame.geoid].reset_index()
    np.testing.assert_allclose(predictions.observed, y, rtol=1e-8)
    model_result_source = "Existing saved spatially validated predictions and SHAP (not newly refitted)"

print(model_result_source)
predictions.to_csv(TABLES_OUT / "model_predictions_shap.csv", index=False)
model_scores.to_csv(TABLES_OUT / "model_scores.csv", index=False)
model_slopes.to_csv(TABLES_OUT / "ols_slopes.csv", index=False)
display(model_scores[["model", "tracts", "spatial_blocks", "mae", "rmse", "r2"]].round(4))

# Verify the defining SHAP identity for every held-out case.
shap_columns = [f"shap_{name}" for name in features]
np.testing.assert_allclose(predictions.shap_baseline + predictions[shap_columns].sum(axis=1),
                           predictions.random_forest, atol=1e-8)
np.testing.assert_allclose(stages.iloc[-1].heldout_r2,
    model_scores.loc[model_scores.model.eq("ols"), "r2"].iloc[0], rtol=1e-7)
print("Saved/model outputs match the current tract sample; SHAP additivity verified.")

# %% [markdown]
# ### 11.1 Model comparison and prediction error figures
#
# The table compares the same held-out sample. Small differences in MAE do not mean that a model explains much variation. For the saved facility-rate pilot, OLS has held-out R² near 0.099 and random forest near 0.050. Both have MAE near 2.29. These are exploratory predictions.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, metric in zip(axes, ["r2", "mae", "rmse"]):
    ax.bar(model_scores.model, model_scores[metric], color=["#b7c0bc", NAVY, GREEN])
    ax.set_title(f"Held-out {metric.upper()}")
    ax.tick_params(axis="x", rotation=20)
show_and_save(fig, "07_model_comparison")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
upper = max(predictions.observed.max(), predictions.random_forest.max())
for ax, model in zip(axes, ["ols", "random_forest"]):
    ax.scatter(predictions.observed, predictions[model], color=GREEN, alpha=.5, s=15)
    ax.plot([0, upper], [0, upper], color=NAVY, linestyle="--", linewidth=1)
    ax.set(title=model.replace("_", " ").upper(), xlabel="Observed rate", ylabel="Held-out predicted rate")
show_and_save(fig, "08_observed_and_predicted")

# %% [markdown]
# ## 12. OLS coefficients, F-tests, p-values, and diagnostics
#
# Prediction scores answer how well the model works on held-out tracts. The following tests describe associations in the full fitted sample. HC3 standard errors account for unequal residual variance. Conventional and HC3 robust overall F-tests are reported separately.
#
# At a 0.05 threshold, a p-value below 0.05 is conventionally statistically significant; a value above 0.05 is not significant at that threshold. These tests do not establish causation, and nearby tracts may still have correlated residuals. Density also shares population with the facility-rate denominator.

# %%
design = np.column_stack([np.ones(len(X)), X])
beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
assert rank == design.shape[1]
residual = y - design @ beta
df_model, df_error = len(features), len(y) - rank
sse, sst = residual @ residual, ((y - y.mean()) ** 2).sum()
conventional_f = ((sst - sse) / df_model) / (sse / df_error)

inverse_xtx = np.linalg.inv(design.T @ design)
leverage = np.sum((design @ inverse_xtx) * design, axis=1)
weighted_design = design * (residual / (1 - leverage))[:, None]
hc3_covariance = inverse_xtx @ (weighted_design.T @ weighted_design) @ inverse_xtx
hc3_se = np.sqrt(np.diag(hc3_covariance))
hc3_p = 2 * t.sf(np.abs(beta / hc3_se), df_error)
robust_f = float(beta[1:] @ np.linalg.solve(hc3_covariance[1:, 1:], beta[1:]) / df_model)
f_tests = pd.DataFrame([
    {"test": "Conventional F", "F": conventional_f, "p_value": f_distribution.sf(conventional_f, df_model, df_error)},
    {"test": "HC3 robust joint F", "F": robust_f, "p_value": f_distribution.sf(robust_f, df_model, df_error)},
]).assign(df_model=df_model, df_error=df_error)
coefficient_tests = pd.DataFrame({"feature": features,
    "indicator": [FEATURES[name][0] for name in features],
    "increment": [FEATURES[name][2] for name in features],
    "coefficient": beta[1:], "hc3_standard_error": hc3_se[1:], "hc3_p_value": hc3_p[1:]})
critical = t.ppf(.975, df_error)
coefficient_tests["lower_95"] = beta[1:] - critical * hc3_se[1:]
coefficient_tests["upper_95"] = beta[1:] + critical * hc3_se[1:]
coefficient_tests["significant_at_0_05"] = coefficient_tests.hc3_p_value.lt(.05)
f_tests.to_csv(TABLES_OUT / "ols_f_tests.csv", index=False)
coefficient_tests.to_csv(TABLES_OUT / "ols_predictor_p_values.csv", index=False)
display(f_tests)
display(coefficient_tests)

# %%

def spatial_autocorrelation(values, points, neighbors=6, permutations=999):
    """Global Moran's I with row-standardized nearest-neighbor weights."""
    n = len(values)
    indices = cKDTree(points).query(points, k=neighbors + 1)[1]
    neighbors_by_row = np.array([row[row != i][:neighbors] for i, row in enumerate(indices)])
    weights = csr_matrix(
        (np.full(n * neighbors, 1.0 / neighbors), (np.repeat(np.arange(n), neighbors), neighbors_by_row.ravel())),
        shape=(n, n),
    )
    centered = values - values.mean()
    denominator = centered @ centered
    observed = centered @ (weights @ centered) / denominator
    expected = -1 / (n - 1)
    rng = np.random.default_rng(42)
    simulated = np.column_stack([rng.permutation(centered) for _ in range(permutations)])
    null = (simulated * (weights @ simulated)).sum(axis=0) / denominator
    p_value = (1 + np.count_nonzero(np.abs(null - expected) >= abs(observed - expected))) / (permutations + 1)
    return observed, expected, p_value


def diagnose(frame, outcome):
    columns = list(FEATURES)
    X = frame[columns].to_numpy() / np.array([spec[1] for spec in FEATURES.values()])
    y = frame[outcome].to_numpy()
    design = np.column_stack([np.ones(len(X)), X])
    n, parameters = design.shape
    coefficients = ols_coefficients(X, y)
    fitted = design @ coefficients.coefficient.to_numpy()
    residual = y - fitted
    full_r2 = r2_score(y, fitted)
    adjusted_r2 = 1 - (1 - full_r2) * (n - 1) / (n - parameters)
    se = (coefficients.hc3_high_95 - coefficients.coefficient) / t.ppf(.975, n - parameters)
    coefficients["hc3_standard_error"] = se
    coefficients["hc3_p_value"] = t.sf(abs(coefficients.coefficient / se), n - parameters) * 2

    # Koenker version of the Breusch–Pagan test uses n times R² from an auxiliary regression.
    squared_residual = residual ** 2
    aux_beta = np.linalg.lstsq(design, squared_residual, rcond=None)[0]
    bp_stat = n * r2_score(squared_residual, design @ aux_beta)
    bp_p = chi2.sf(bp_stat, parameters - 1)

    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    variance = (residual @ residual) / (n - parameters)
    cooks = (squared_residual / (parameters * variance)) * leverage / (1 - leverage) ** 2
    diagnostics = pd.DataFrame({
        "geoid": frame.geoid.to_numpy(), "observed": y, "fitted": fitted, "residual": residual,
        "leverage": leverage, "cooks_distance": cooks, "cook_over_4_n": cooks > 4 / n,
    })

    vif = []
    for i, name in enumerate(columns):
        other_predictors = np.delete(design, i + 1, axis=1)
        target = X[:, i]
        related = other_predictors @ np.linalg.lstsq(other_predictors, target, rcond=None)[0]
        vif.append((name, 1 / (1 - r2_score(target, related))))
    vif = pd.DataFrame(vif, columns=["feature", "vif"])
    moran, expected, moran_p = spatial_autocorrelation(residual, xy(frame.geometry.representative_point()))
    summary = {
        "n": n, "r2_in_sample": full_r2, "adjusted_r2": adjusted_r2,
        "koenker_bp_lm": bp_stat, "koenker_bp_p": bp_p, "max_vif": vif.vif.max(),
        "cook_over_4_n": int(diagnostics.cook_over_4_n.sum()), "residual_moran_i": moran,
        "residual_moran_expected": expected, "residual_moran_permutation_p": moran_p,
    }
    return coefficients, diagnostics, vif, summary

# %%
diagnostic_coefficients, diagnostic_rows, vif, diagnostic_summary = diagnose(frame, outcome)
display(pd.DataFrame([diagnostic_summary]))
display(vif)
diagnostic_rows.to_csv(TABLES_OUT / "ols_tract_diagnostics.csv", index=False)
vif.to_csv(TABLES_OUT / "vif.csv", index=False)
pd.DataFrame([diagnostic_summary]).to_csv(TABLES_OUT / "ols_diagnostic_summary.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].scatter(diagnostic_rows.fitted, diagnostic_rows.residual, color=GREEN, s=14, alpha=.5)
axes[0].axhline(0, color=NAVY, linewidth=.8)
axes[0].set(title="Residuals versus fitted", xlabel="Fitted rate", ylabel="Observed minus fitted")
axes[1].hist(diagnostic_rows.residual, bins=25, color=NAVY)
axes[1].set(title="OLS residual distribution", xlabel="Residual", ylabel="Tracts")
axes[2].scatter(diagnostic_rows.leverage, diagnostic_rows.cooks_distance, color=GREEN, s=14, alpha=.5)
axes[2].axhline(4 / len(frame), color=NAVY, linestyle="--")
axes[2].set(title="Potentially influential tracts", xlabel="Leverage", ylabel="Cook's distance")
show_and_save(fig, "09_ols_diagnostics")

# %% [markdown]
# ## 13. Explain random-forest predictions with SHAP figures
#
# A positive SHAP value pushes a prediction above that fold's background prediction; a negative value pushes it below. Mean absolute SHAP summarizes contribution size across tracts, not direction. The distribution plot retains the individual contributions and colors them by the feature-value rank.
#
# The local example checks that **background prediction + all feature contributions = forest prediction**. These contributions explain the fitted forest, even when its predictive performance is weak.

# %%
shap_values = predictions[shap_columns].copy()
shap_values.columns = features
importance = shap_values.abs().mean().sort_values()
importance.rename("mean_absolute_shap").to_csv(TABLES_OUT / "shap_importance.csv")
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh([FEATURES[name][0] for name in importance.index], importance.values, color=GREEN)
ax.set(title="Random forest: mean absolute held-out SHAP", xlabel="Contribution magnitude (facilities per 10,000)")
show_and_save(fig, "10_shap_importance")

fig, ax = plt.subplots(figsize=(9, 5))
rng = np.random.default_rng(42)
for row, name in enumerate(importance.index):
    contribution = shap_values[name].to_numpy()
    value_rank = frame[name].rank(pct=True).to_numpy()
    jitter = rng.uniform(-.25, .25, size=len(frame))
    dots = ax.scatter(contribution, row + jitter, c=value_rank, cmap=SEQUENTIAL,
                      vmin=0, vmax=1, s=13, alpha=.7, edgecolors="none")
ax.axvline(0, color="#82908a", linewidth=.8)
ax.set_yticks(range(len(features)), [FEATURES[name][0] for name in importance.index])
ax.set(title="Held-out SHAP distributions", xlabel="Contribution to predicted facilities per 10,000")
fig.colorbar(dots, ax=ax, label="Feature value rank (low to high)", shrink=.7)
show_and_save(fig, "11_shap_distribution")

top = importance.nlargest(3).index.tolist()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, name in zip(axes, top):
    ax.scatter(frame[name], shap_values[name], s=14, alpha=.5, color=GREEN)
    ax.axhline(0, color=NAVY, linewidth=.7)
    ax.set(title=FEATURES[name][0], xlabel="Observed predictor value", ylabel="SHAP contribution")
    ax.title.set_fontsize(9)
show_and_save(fig, "12_shap_dependence")

example = predictions.sort_values("random_forest").iloc[-1]
local = example[shap_columns].astype(float)
local.index = features
local = local.sort_values()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh([FEATURES[name][0] for name in local.index], local.values,
        color=[GREEN if value >= 0 else NAVY for value in local])
ax.axvline(0, color="#82908a", linewidth=.8)
ax.set(title=f"Example tract {example.geoid}: SHAP contributions", xlabel="Facilities per 10,000")
show_and_save(fig, "13_shap_local_example")
print("Background:", round(example.shap_baseline, 4), "+ contributions:", round(local.sum(), 4),
      "= forest prediction:", round(example.random_forest, 4))

# %% [markdown]
# ## 14. Travel-access analysis in Python
#
# The wider project also estimates travel to the nearest inventoried primary care and mental health site. `src/accessibility.py` builds a directed road network from OSM and uses assumed road speeds. Its transit function reads SEPTA GTFS, includes walking/waiting, and allows up to two rides within the modeled time window. These are modeled times, not measured door-to-door travel times.
#
# The functions below show the routing calculations. By default, this notebook reads the existing route table rather than rebuilding the networks. The driving sensitivity analysis adds mapped intersection delays; its saved outputs stay separate from the original routing run.

# %%
from src.accessibility import run as rebuild_routes

if REBUILD_ROUTES:
    rebuild_routes()
    routing = pd.read_csv(PILOT / "tract_accessibility.csv", dtype={"geoid": str})

# Open these Python functions directly in VS Code for their complete implementations:
# src/accessibility.py: load_inputs, drive, transit_timetable, transit
# src/driving_review.py: run
travel_rows = []
for service in ["primary_care", "mental_health"]:
    for mode in ["drive", "septa"]:
        field = f"{service}_{mode}_regional_min"
        values = routing[field]
        travel_rows.append({"service": service, "mode": mode, "tracts_with_estimate": values.notna().sum(),
                            "median_minutes": values.median(), "p90_minutes": values.quantile(.9)})
travel_summary = pd.DataFrame(travel_rows)
travel_summary.to_csv(TABLES_OUT / "travel_access_summary.csv", index=False)
display(travel_summary.round(2))

travel_map = tracts[["geoid", "geometry"]].merge(routing, on="geoid", validate="one_to_one")
fig, axes = plt.subplots(1, 2, figsize=(10, 7))
for ax, mode in zip(axes, ["drive", "septa"]):
    travel_map.plot(column=f"primary_care_{mode}_regional_min", ax=ax, cmap=SEQUENTIAL,
                    legend=True, legend_kwds={"label": "Modeled minutes", "shrink": .55},
                    edgecolor="white", linewidth=.2, missing_kwds={"color": "#d3d6d5"})
    ax.set_title(f"Primary care: {mode}")
    ax.set_axis_off()
show_and_save(fig, "14_primary_care_travel_access")

# %% [markdown]
# ### 14.1 Read the routing implementation as Python
#
# The next cell displays the existing Python function bodies without running them. This keeps the slow network-routing stage visible in the same document. The road/GTFS helpers and constants remain in the accompanying `src/accessibility.py` module.

# %%
import inspect
from src.accessibility import drive, transit, transit_timetable
for function in [drive, transit_timetable, transit]:
    print(inspect.getsource(function))

# %% [markdown]
# ## 15. Exported files and limits
#
# The figures above were generated by Python/Matplotlib. The tables were generated by pandas and the spatial layers by GeoPandas. None requires the website code.
#
# Keep the distinctions below when presenting the results:
#
# - The modeling inventory and the published directory are different snapshots.
# - Saved RF/SHAP results are reused unless the refit switch is on.
# - Implemented scraping code does not establish a successful live collection. Review new candidates before integration.
# - The CBH survey enters as an existing extracted CSV; this notebook does not reproduce its earlier PDF extraction. Overture acquisition is optional and is not presented as a completed source here.
# - A facility count measures recorded supply, not appointments, insurance acceptance, or service quality.
# - A significant fitted association and a useful held-out prediction are different findings.
# - Missing/undefined rates and missing routes are different from measured zeros.
#
# This notebook documents the available workflow. It does not fabricate missing API responses, scraping results, or geocodes. To change the original processing rules, edit the Python modules listed below and rerun the affected stage.

# %%
manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
    "model_outcome": outcome, "model_tracts": len(frame), "spatial_blocks": len(np.unique(groups)),
    "model_result_source": model_result_source,
    "run_switches": {"downloads": RUN_DOWNLOADS, "extra_apis": RUN_EXTRA_API_QUERIES,
                     "census_api": RUN_CENSUS_API, "provider_scraping": RUN_PROVIDER_SCRAPING,
                     "source_processing": REBUILD_SOURCE_PROCESSING, "routing": REBUILD_ROUTES,
                     "forest_shap_refit": REFIT_FOREST_AND_SHAP},
    "figures": [str(p.relative_to(ROOT)) for p in sorted(FIGURES.glob("*.png"))]}
(WORK / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
display(pd.DataFrame([{"file": str(p.relative_to(ROOT)), "size_KB": round(p.stat().st_size / 1024, 1)}
                      for p in sorted(WORK.rglob("*")) if p.is_file()]))
print("Python workflow complete. Output folder:", WORK)

