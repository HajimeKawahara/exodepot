"""Registration and discovery require no scientific dependencies."""

import tempfile
import unittest
from pathlib import Path

from depot import search


class SearchTest(unittest.TestCase):
    def test_method_contract_is_searchable_and_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = root / "methods" / "atom"
            (entry / "uses").mkdir(parents=True)
            (entry / "README.md").write_text("# Atom")
            (entry / "uses" / "old.yaml").write_text("study: cooling")
            (hit,) = search(root, [], missing_mceg=True)
            self.assertIsNone(hit["mceg"])
            path = "mceg/contracts/atom.yaml"
            contract = root / path
            contract.parent.mkdir(parents=True)
            contract.write_text("claim: thermal balance")
            (hit,) = search(root, ["cooling", "thermal"])
            self.assertEqual(hit["mceg"], path)
            self.assertEqual(hit["matches"], [path, "uses/old.yaml"])
            self.assertFalse(list(search(root, [], missing_mceg=True)))

    def test_independent_entries_and_later_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "methods" / "old"
            old.mkdir(parents=True)
            (old / "README.md").write_text("# A retired experiment")
            (old / "model.py").write_text("raise RuntimeError('do not import')")
            new = root / "methods" / "chords"
            (new / "uses").mkdir(parents=True)
            (new / "README.md").write_text("# Chords\nHα transfer", encoding="utf-8")
            self.assertEqual(len(list(search(root, []))), 2)
            self.assertFalse(list(search(root, ["Hα", "sphere"])))

            (new / "uses" / "example.md").write_text("Uniform sphere")
            (hit,) = search(root, ["hα", "SPHERE"])
            self.assertEqual(hit["path"], "methods/chords")
            self.assertEqual(hit["matches"], ["README.md", "uses/example.md"])
            self.assertFalse(hit["candidate"])
            (new / "UPSTREAM.md").write_text("Consider ExoJAX after convergence tests.")
            self.assertEqual([e["title"] for e in search(root, [], True)], ["Chords"])
