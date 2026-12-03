import re

import pandas as pd

from .common import RAW, REVIEW
from .facilities import normalize_address


def review_cbh():
    source = RAW / "healthcare" / "cbh_outpatient_access_2026_03_extracted.csv"
    records = pd.read_csv(source, dtype=str, keep_default_na=False)
    candidates = pd.read_csv(REVIEW / "facility_source_records.csv", dtype=str, keep_default_na=False)
    candidates = candidates[candidates.longitude.ne("") & candidates.latitude.ne("")].copy()
    candidates["address_key"] = candidates.address.map(normalize_address)
    candidates = candidates[candidates.address_key.ne("")]
    matches = []
    for row in records.itertuples(index=False):
        street = re.split(r"\bPHILADELPHIA\b", row.address_raw, flags=re.IGNORECASE)[0].strip(" ,")
        key = normalize_address(street)
        options = candidates[candidates.address_key.eq(key)] if key else candidates.iloc[0:0]
        if options.empty:
            matches.append({"provider_id": row.provider_id, "provider_name": row.provider_name,
                            "address_raw": row.address_raw, "source_key": "", "facility_name": "",
                            "candidate_longitude": "", "candidate_latitude": "",
                            "review_reason": "No exact address match in existing mapped source records"})
        else:
            for option in options.itertuples(index=False):
                matches.append({"provider_id": row.provider_id, "provider_name": row.provider_name,
                                "address_raw": row.address_raw, "source_key": option.source_key,
                                "facility_name": option.name, "candidate_longitude": option.longitude,
                                "candidate_latitude": option.latitude,
                                "review_reason": "Address match only; verify provider, program, and location"})
    pd.DataFrame(matches).to_csv(REVIEW / "cbh_outpatient_location_review.csv", index=False)
    return records, pd.DataFrame(matches)


if __name__ == "__main__":
    records, candidates = review_cbh()
    print(f"{len(records)} outpatient provider/program records; "
          f"{candidates.loc[candidates.source_key.ne(''), 'provider_id'].nunique()} "
          "have exact-address candidates for review")
