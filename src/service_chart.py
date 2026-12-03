import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import MAPS, PROCESSED, REVIEW, ROOT

CORE = {
    "primary_care": "Primary care",
    "retail_pharmacy": "Retail pharmacy",
    "urgent_care": "Urgent care",
    "emergency": "Emergency departments",
    "mental_health": "Mental health",
    "substance_use": "Substance use treatment",
    "reproductive_health": "Reproductive & maternity care",
    "pediatrics": "Pediatrics",
    "dental": "Dental & oral care",
    "eye_care": "Eye care",
}
SPECIALTY = {
    "blood": "Blood disorders",
    "cancer": "Cancer care",
    "cardiology": "Heart & vascular care",
    "diagnostics": "Imaging & diagnostics",
    "digestive": "Digestive & liver care",
    "endocrinology": "Endocrinology & diabetes",
    "ent": "Ear, nose & throat",
    "general_surgery": "General & specialty surgery",
    "home_palliative": "Home & palliative care",
    "infectious": "Infectious disease",
    "kidney_urology": "Kidney & urinary care",
    "long_term_acute": "Long-term acute care",
    "neurology": "Neurology & stroke care",
    "orthopedics": "Orthopedics & sports medicine",
    "pain": "Pain care & anesthesiology",
    "patient_pharmacy": "Other on-site pharmacy",
    "rehabilitation": "Rehabilitation & therapy",
    "respiratory": "Lung & respiratory care",
    "skin": "Skin care",
    "transplant": "Transplant care",
    "wound_burn": "Wound & burn care",
}
SERVICES = {**CORE, **SPECIALTY}
FIELDS = ["facility_id", "facility_name", "address", "setting", "service_id",
          "service", "evidence_type", "evidence_refs"]
SOURCE_URLS = {
    "city": "https://opendataphilly.org/datasets/health-centers/",
    "hrsa": "https://data.hrsa.gov/data/download?titleFilter=Health+Center",
    "osm": "https://www.openstreetmap.org/",
    "pasda": "https://www.pasda.psu.edu/download/padoh/",
    "cms": "https://data.cms.gov/provider-data/dataset/xubh-q36u",
    "overture": "https://docs.overturemaps.org/guides/places/",
}


def refs_for_original_service(site, service):
    key = "facility_category" if service == site.facility_category else "secondary_categories"
    evidence = json.loads(site.field_sources).get(key) if pd.notna(site.field_sources) and site.field_sources else None
    if evidence and evidence.startswith(("https://", "http://")):
        return "targeted provider verification", evidence
    ids = json.loads(site.source_record_ids or "[]")
    links = []
    for record_id in ids:
        source, _, feature = record_id.split(":", 2)
        if source == "osm" and "/" in feature:
            links.append("https://www.openstreetmap.org/" + feature)
        elif source in SOURCE_URLS:
            links.append(SOURCE_URLS[source])
    return "facility inventory classification", "|".join(dict.fromkeys(links))


def build_service_inventory(sites, decisions):
    if sites.facility_id.duplicated().any() or decisions.facility_id.duplicated().any():
        raise ValueError("Facility IDs must be unique in both the inventory and the service review.")
    decisions = decisions.set_index("facility_id")
    site_ids = set(sites.facility_id)
    reviewed_care_sites = set(decisions.index[decisions.setting.isin(["hospital", "other"])])
    records, audit = [], []
    for site in sites.itertuples(index=False):
        if site.facility_id in decisions.index:
            decision = decisions.loc[site.facility_id]
            kind = decision.setting
            services = [value for value in decision.services.split("|") if value]
            evidence_note = decision.review_note
            if kind == "duplicate" and decision.same_site_as not in site_ids & reviewed_care_sites:
                kind, evidence_note = "pending", "Canonical site for duplicate needs rematching"
            urls = decision.source_urls
            audit.append((site.facility_id, site.facility_name, kind, urls, evidence_note, decision.same_site_as))
            if kind in {"pending", "exclude", "duplicate"}:
                continue
            if kind not in {"hospital", "other"} or not services or not urls:
                raise ValueError(f"Incomplete service review for {site.facility_id}.")
            if unknown := set(services).difference(SERVICES):
                raise ValueError(f"Unknown reviewed services for {site.facility_id}: {sorted(unknown)}")
            evidence = {service: ("location service review", urls) for service in services}
        else:
            if site.facility_category == "hospital":
                audit.append((site.facility_id, site.facility_name, "pending", "", "Hospital service review pending", ""))
                continue
            kind = "other"
            services = {site.facility_category, *json.loads(site.secondary_categories or "[]")}
            evidence = {service: refs_for_original_service(site, service) for service in services if service in SERVICES}
        for service, (evidence_type, links) in sorted(evidence.items()):
            records.append((site.facility_id, site.facility_name, site.address, kind, service,
                            SERVICES[service], evidence_type, links))
    for facility_id in sorted(set(decisions.index).difference(sites.facility_id)):
        decision = decisions.loc[facility_id]
        audit.append((facility_id, "", "pending", decision.source_urls, "Facility ID needs rematching", ""))
    catalog = pd.DataFrame(records, columns=FIELDS)
    audit_frame = pd.DataFrame(audit, columns=["facility_id", "facility_name", "decision",
                                              "source_urls", "review_note", "same_site_as"])
    return catalog, audit_frame


def plot_counts(counts, sites, coverage):
    paper, ink, subdued = "#fbfaf7", "#182a2d", "#455457"
    colors = ["#126766", "#a7c7c0"]
    fig = plt.figure(figsize=(14.8, 11.7), facecolor=paper)
    left = fig.add_axes([.20, .20, .30, .57], facecolor=paper)
    right = fig.add_axes([.69, .14, .275, .65], facecolor=paper)
    fig.text(.055, .945, "What care is offered across Philadelphia?", fontsize=28, weight="bold", color=ink)
    fig.text(.055, .908, f"Documented services at {sites} sites in the preliminary inventory.", fontsize=14, color=subdued)
    fig.text(.055, .881, "Each site counts once per service. A site can appear in several rows.",
             fontsize=13, color=subdued)
    legend = [plt.Rectangle((0, 0), 1, 1, facecolor=color) for color in colors]
    fig.legend(legend, ["Hospital campuses", "Other care sites"], loc="upper left", bbox_to_anchor=(.05, .857),
               frameon=False, ncol=2, fontsize=12, labelcolor=ink)

    for axis, codes, title in ((left, CORE, "Common care services"), (right, SPECIALTY, "Specialty and support services")):
        section = counts.loc[list(codes)]
        positions = list(range(len(section)))
        max_count = int(section["total"].max())
        axis.set_title(title, loc="left", pad=15, fontsize=15, fontweight="bold", color=ink)
        if "mental_health" in section.index:
            position = section.index.get_loc("mental_health")
            axis.axhspan(position - .43, position + .43, color="#eee9d7", zorder=0)
        axis.barh(positions, section.hospital, color=colors[0], height=.55, zorder=3)
        axis.barh(positions, section.other, left=section.hospital, color=colors[1], height=.55, zorder=3)
        for pos, value in zip(positions, section.total, strict=True):
            axis.text(value + max(0.45, max_count * .025), pos, str(int(value)),
                      color=ink, fontsize=11, fontweight="bold", va="center")
        axis.set_yticks(positions, list(codes.values()), fontsize=11, color=ink)
        axis.invert_yaxis()
        axis.set_xlim(0, max_count * 1.20)
        axis.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        axis.set_xlabel("Sites with a documented service", fontsize=10, labelpad=10, color=subdued)
        axis.tick_params(axis="both", length=0, labelcolor=subdued)
        axis.grid(axis="x", linewidth=.7, color="#dedfd8", zorder=0)
        axis.spines[:].set_visible(False)

    fig.text(.055, .071, f"Coverage is incomplete. The OpenStreetMap extract missed {coverage['tracts_fully_outside_footprint']} tracts entirely.",
             fontsize=11, fontweight="bold", color=ink)
    fig.text(.055, .050, "Verification varies by service. The two panels use different scales.", fontsize=10, color=subdued)
    fig.text(.055, .031, "Sources: OpenDataPhilly, HRSA, OpenStreetMap contributors (ODbL), and location-specific care directories.",
             fontsize=10, color=subdued)
    fig.savefig(MAPS / "phase1_healthcare_categories.png", dpi=180, facecolor=paper)
    plt.close(fig)


def build_service_chart(sites):
    decisions = pd.read_csv(ROOT / "references" / "facility_service_review.csv", dtype=str, keep_default_na=False)
    # A newly merged provider can change the generated facility ID. Preserve
    # reviewed evidence by rematching the original source identifiers.
    source_to_site = {}
    for site in sites.itertuples(index=False):
        for source_id in json.loads(site.source_record_ids or "[]"):
            source_to_site[source_id] = site.facility_id
            source, _, record_id = source_id.split(":", 2)
            if source == "osm":
                source_to_site[f"osm::{record_id}"] = site.facility_id
    old_to_new = {}
    for decision in decisions.itertuples(index=False):
        original_sources = json.loads(decision.source_record_ids or "[]")
        source_keys = []
        for key in original_sources:
            source, _, record_id = key.split(":", 2)
            source_keys.append(f"osm::{record_id}" if source == "osm" else key)
        found = {source_to_site[key] for key in source_keys if key in source_to_site}
        if len(found) == 1:
            old_to_new[decision.facility_id] = found.pop()
    decisions["facility_id"] = decisions.facility_id.map(lambda value: old_to_new.get(value, value))
    decisions["same_site_as"] = decisions.same_site_as.map(lambda value: old_to_new.get(value, value))
    if decisions.facility_id.duplicated().any():
        raise ValueError("Reviewed sites merged together. Reconcile the service decisions before plotting.")
    inventory, audit = build_service_inventory(sites, decisions)
    if inventory.empty:
        raise ValueError("No documented services to chart.")
    counts = inventory.groupby(["service_id", "setting"]).facility_id.nunique().unstack(fill_value=0)
    counts = counts.reindex(index=list(SERVICES), columns=["hospital", "other"], fill_value=0)
    counts["total"] = counts.hospital + counts.other
    counts["service"] = counts.index.map(SERVICES)
    inventory.to_csv(REVIEW / "city_facility_services.csv", index=False)
    audit.to_csv(REVIEW / "facility_service_review_matches.csv", index=False)
    counts.to_csv(REVIEW / "city_service_counts.csv")
    coverage = json.loads((REVIEW / "osm_extract_coverage.json").read_text(encoding="utf-8"))
    plot_counts(counts, inventory.facility_id.nunique(), coverage)
    return counts


if __name__ == "__main__":
    facilities = pd.read_csv(PROCESSED / "healthcare_facilities.csv", dtype=str, keep_default_na=False)
    print(build_service_chart(facilities)[["hospital", "other", "total"]].to_string())
