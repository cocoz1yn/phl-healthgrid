"""Offline fixtures test extraction; they are not live collection evidence."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.scrape_providers import extract_provider, format_phone, scrape_providers


HTML = """<html><title>Example Health Center</title><body>
<nav><a href="tel:9999999999">Other branch</a></nav>
<main><h1>Example Health Center</h1>
<address>123 Example Street, Philadelphia, PA 19104</address>
<a href="tel:+12155550123">(215) 555-0123</a>
<p>Primary care is available here. No abortion services at this location.</p>
<footer><address>900 Other Street, Philadelphia, PA 19101</address>
<a href="tel:9999999999">Corporate office</a></footer></main></body></html>"""


class ProviderScrapingTests(unittest.TestCase):
    def test_extracts_contacts_without_footer_and_preserves_negation(self):
        result = extract_provider(HTML)
        self.assertEqual(result["scraped_name"], "Example Health Center")
        self.assertEqual(result["phone_candidates"], "215-555-0123")
        self.assertNotIn("Other Street", result["address_candidates"])
        self.assertIn("No abortion services", json.loads(result["service_excerpts"])[0])
        self.assertEqual(result["status"], "needs_review")

    def test_missing_contact_fields_are_flagged_not_filled_from_expected_data(self):
        result = extract_provider("<main><h1>Example clinic</h1><p>Primary care appointments "
                                  "are available at this location.</p></main>")
        self.assertEqual(result["address_candidates"], "")
        self.assertEqual(result["phone_candidates"], "")
        self.assertIn("Address not extracted", result["review_note"])

    def test_phone_format_and_blocked_page(self):
        self.assertEqual(format_phone("+1 (215) 555-0123"), "215-555-0123")
        self.assertEqual(format_phone("215"), "")
        with self.assertRaises(ValueError):
            extract_provider("<title>Access denied</title><main><h1>Access denied</h1></main>")

    def test_loop_keeps_success_and_failure_with_raw_evidence(self):
        targets = pd.DataFrame([
            {"source_id": "test-a", "expected_name": "Example", "expected_osm_address": "123 Example St",
             "official_url": "https://example.invalid/a"},
            {"source_id": "test-b", "expected_name": "Broken", "expected_osm_address": "",
             "official_url": "https://example.invalid/b"},
        ])

        class Driver:
            current_url = "https://example.invalid/a"

        with tempfile.TemporaryDirectory() as directory:
            with patch("src.scrape_providers.load_page", side_effect=[HTML, TimeoutError()]):
                frame, folder = scrape_providers(targets, output_root=directory, delay=0, driver=Driver())
            self.assertEqual(frame.status.tolist(), ["needs_review", "failed"])
            self.assertTrue((folder / frame.iloc[0].html_file).is_file())
            self.assertEqual(len(frame.iloc[0].html_sha256), 64)
            self.assertEqual(frame.iloc[1].retrieved_at_utc, "")
            summary = json.loads((folder / "run_summary.json").read_text())
            self.assertEqual((summary["collected"], summary["failed"]), (1, 1))

    def test_browser_start_failure_still_writes_honest_run_summary(self):
        targets = pd.DataFrame([{"source_id": "a", "expected_name": "Example",
                                 "expected_osm_address": "", "official_url": "https://example.invalid"}])
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.scrape_providers.create_driver", side_effect=RuntimeError("offline")):
                frame, folder = scrape_providers(targets, output_root=directory, delay=0)
            self.assertEqual(frame.iloc[0].status, "failed")
            self.assertEqual(frame.iloc[0].html_file, "")
            self.assertEqual(json.loads((folder / "run_summary.json").read_text())["collected"], 0)


if __name__ == "__main__":
    unittest.main()
