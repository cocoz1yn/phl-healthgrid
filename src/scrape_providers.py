"""Provider-page scraping adapted from Assignment 4, Part 2.

Selenium -> rendered HTML -> BeautifulSoup/CSS selectors -> formatting ->
page loop -> pandas DataFrame. Results are evidence candidates for review;
they do not overwrite the published directory or historical model inputs.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlsplit
from uuid import uuid4

from bs4 import BeautifulSoup
import pandas as pd

from .common import RAW, ROOT

TARGETS = ROOT / "references" / "provider_site_verification.csv"
OUTPUT = RAW / "provider_scraping"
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
    """Like Assignment 4's format_* functions, clean extracted strings."""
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


def load_page(driver, url, timeout=20):
    from selenium.webdriver.support.ui import WebDriverWait

    # Assignment 4 section 2.1: driver.get(url). Wait for rendered content
    # instead of assuming that a fixed five-second sleep always suffices.
    driver.get(url)
    WebDriverWait(driver, timeout).until(
        lambda browser: browser.execute_script("return document.readyState") == "complete")
    WebDriverWait(driver, timeout).until(
        lambda browser: BeautifulSoup(browser.page_source, "html.parser").select_one(
            "main h1, [role='main'] h1, article h1, #content h1, h1"))
    return driver.page_source


def extract_provider(html):
    # Assignment 4 sections 2.2-2.4: parse HTML, then select fields.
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


def scrape_providers(targets=None, *, output_root=OUTPUT, delay=2, driver=None,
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
        # Assignment 4 section 2.6: loop over pages and collect tabular results.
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
        manifest = {"run_id": run_id, "workflow": "Adapted from Assignment 4, Part 2",
                    "targets": len(targets), "collected": int(frame.status.eq("needs_review").sum()),
                    "failed": int(frame.status.eq("failed").sum()),
                    "note": "New collection run; not evidence of historical scraping or verified services."}
        (folder / "run_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return frame, folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=TARGETS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=2)
    parser.add_argument("--driver-path", type=Path, help="Optional matching ChromeDriver executable")
    parser.add_argument("--dry-run", action="store_true", help="List targets without opening a browser")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.delay < 0:
        parser.error("--delay must be nonnegative")
    targets = load_targets(args.targets, args.limit)
    if args.dry_run:
        print(targets[["expected_name", "official_url"]].to_string(index=False))
        return 0
    frame, folder = scrape_providers(targets, delay=args.delay, driver_path=args.driver_path)
    print(f"Evidence saved to {folder}")
    return int(frame.status.eq("failed").any())


if __name__ == "__main__":
    raise SystemExit(main())
