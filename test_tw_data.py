import unittest
from copy import deepcopy
from unittest.mock import patch

from tw_data import apply_mapping_patch, tw_servant_forms


class TaiwanTraitTest(unittest.TestCase):
    def setUp(self):
        self.jp = {
            "id": 600700,
            "collectionNo": 81,
            "cost": 7,
            "traits": [{"id": 105}, {"id": 2780}],
            "extraAssets": {"faces": {"ascension": {str(i): str(i) for i in range(1, 6)},
                                      "costume": {"600730": "costume"}}},
            "profile": {"costume": {"600730": {"name": "Red Hood"}}},
        }
        self.tw = deepcopy(self.jp)
        self.tw["profile"]["costume"]["600730"].update(id=11, costumeCollectionNo=149)
        self.tw["traitAdd"] = [
            {"idx": 1, "trait": [{"id": 2821}], "limitCount": 11,
             "startedAt": 100, "endedAt": 200},
            {"idx": 2, "trait": [{"id": 999}], "limitCount": 4, "condType": "svtLimit",
             "condId": 600700, "condNum": 4, "startedAt": 100, "endedAt": 200},
        ]

    @staticmethod
    def bond_bonus(form, required_trait):
        return 20 if required_trait in form["traits"] else 0

    def test_jekyll_release_and_form_specific_bond_eligibility(self):
        mappings = {
            "svt_trait_release": {"2780": {"TW": [81], "CN": [81]}, "2821": {"CN": [81]}},
            "costume_release": {"TW": []},
        }
        with patch("tw_data.load_tw_mappings", return_value=mappings):
            # Even the JP base 2780 must be removed when the patched list excludes No. 81.
            apply_mapping_patch(mappings, {"svt_trait_release": {"2780": {"TW": []}}})
            before = tw_servant_forms(self.jp, self.tw, 99)
            self.assertNotIn("600730", before)
            self.assertEqual(self.bond_bonus(before["default"], 2780), 0)
            self.assertEqual(mappings["svt_trait_release"]["2780"]["CN"], [81])

            # Synthetic future data: the costume and 2780 are released for No. 81.
            apply_mapping_patch(mappings, {
                "svt_trait_release": {"2780": {"TW": [81]}},
                "costume_release": {"TW": [600730]},
            })
            self.assertEqual(self.bond_bonus(tw_servant_forms(self.jp, self.tw, 99)["600730"], 2821), 0)
            active = tw_servant_forms(self.jp, self.tw, 100)
            self.assertEqual(self.bond_bonus(active["default"], 2780), 20)
            self.assertEqual(self.bond_bonus(active["600730"], 2821), 20)
            self.assertEqual(self.bond_bonus(active["default"], 2821), 0)
            self.assertEqual(self.bond_bonus(active["asc3"], 2821), 0)
            self.assertNotIn(999, active["asc3"]["traits"])
            self.assertIn(999, active["asc4"]["traits"])
            self.assertNotIn(999, active["600730"]["traits"])
            self.assertEqual(self.bond_bonus(tw_servant_forms(self.jp, self.tw, 201)["600730"], 2821), 0)

    def test_missing_region_data_never_applies_jp_timed_addition(self):
        self.jp["traitAdd"] = self.tw["traitAdd"]
        with patch("tw_data.load_tw_mappings", return_value={}):
            forms = tw_servant_forms(self.jp, None, 150)
        self.assertNotIn("600730", forms)
        self.assertEqual(self.bond_bonus(forms["default"], 2821), 0)
        self.assertIn(105, forms["default"]["traits"])


if __name__ == "__main__":
    unittest.main()
