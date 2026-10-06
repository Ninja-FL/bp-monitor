"""Published evidence must remain readable without local experimental artifacts."""

import csv
import hashlib
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "docs/results/track1"


class PortableReportTests(unittest.TestCase):
    def test_maintained_markdown_links_resolve_in_public_tree(self):
        documents = [ROOT / "README.md", ROOT / "PROJECT_OVERVIEW.md", ROOT / "scripts/README.md"]
        documents += list((ROOT / "docs").rglob("*.md"))
        documents += list((ROOT / "reproducibility").rglob("*.md"))
        errors = []
        for document in documents:
            content = re.sub(r"```[\s\S]*?```", "", document.read_text())
            links = re.findall(r"!?\[[^\]\n]*\]\(([^)\n]+)\)", content)
            links += re.findall(r"^\[[^\]\n]+\]:\s*(\S+)", content, flags=re.MULTILINE)
            for link in links:
                url = urlsplit(link.strip().strip("<>"))
                if url.scheme in {"http", "https", "mailto"} or not url.path:
                    continue
                target = Path(unquote(url.path))
                if target.is_absolute():
                    errors.append(f"{document.relative_to(ROOT)}: absolute link {link}")
                    continue
                target = (document.parent / target).resolve()
                try:
                    relative = target.relative_to(ROOT)
                except ValueError:
                    errors.append(f"{document.relative_to(ROOT)}: link escapes checkout {link}")
                    continue
                if relative.parts[0] in {"data", "results", "runs", "reports"} or not target.exists():
                    errors.append(f"{document.relative_to(ROOT)}: unavailable published link {link}")
        self.assertEqual(errors, [], "\n".join(errors))

    def test_curated_exports_match_manifests_and_exclude_record_level_csvs(self):
        manifests = sorted(EXPORTS.rglob("manifest.json"))
        self.assertEqual(len(manifests), 5)
        for path in manifests:
            metadata = json.loads(path.read_text())
            self.assertTrue(metadata["source_artifacts"])
            for name, expected in metadata["exported_files"].items():
                artifact = path.parent / name
                self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), expected, str(artifact))
        for path in EXPORTS.rglob("*.csv"):
            with path.open(newline="") as handle:
                header = next(csv.reader(handle))
            self.assertFalse({"ID", "subject_id", "SBP", "DBP", "True_SBP", "True_DBP"} & set(header), str(path))

    def test_published_comparison_coverage_and_versioned_manifest_identity(self):
        study = EXPORTS / "feat2lab_study/20261006_101137_376986"
        for name, count in (("all_trials.csv", 385), ("comparison.csv", 21)):
            with (study / name).open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), count)
            self.assertTrue(all(row["status"] == "complete" for row in rows))
        provenance_dir = ROOT / "reproducibility/track1"
        lock = json.loads((provenance_dir / "provenance.json").read_text())
        for name, expected in lock["file_sha256"].items():
            self.assertEqual(hashlib.sha256((provenance_dir / name).read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
