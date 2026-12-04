from __future__ import annotations

import unittest

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None

from reli.data.sampling import SamplingError, build_sampling_plan, image_fingerprint


def _row(query: str, color: tuple[int, int, int]) -> dict[str, object]:
    assert Image is not None
    return {"query": query, "image": Image.new("RGB", (4, 4), color)}


def _plan(rows, **overrides):
    kwargs = {
        "source_name": "example",
        "dataset_id": "example/data",
        "dataset_revision": "0123456789abcdef",
        "dataset_fingerprint": None,
        "target_pages": 2,
        "seed": 42,
    }
    kwargs.update(overrides)
    return build_sampling_plan(rows, **kwargs)


@unittest.skipIf(Image is None, "Pillow is not installed")
class ImageFingerprintTest(unittest.TestCase):
    def test_matches_original_solid_red_test_vector(self) -> None:
        image = Image.new("RGB", (4, 4), (255, 0, 0))
        self.assertEqual(
            image_fingerprint(image),
            "cdb1dce7d432c3a003d25308a743187b",
        )

    def test_rgb_conversion_is_part_of_the_fingerprint(self) -> None:
        rgb = Image.new("RGB", (4, 4), (32, 32, 32))
        grayscale = Image.new("L", (4, 4), 32)
        self.assertEqual(image_fingerprint(rgb), image_fingerprint(grayscale))


@unittest.skipIf(Image is None, "Pillow is not installed")
class SamplingPlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            _row("red-a", (255, 0, 0)),
            _row("blue-a", (0, 0, 255)),
            _row("red-b", (255, 0, 0)),
            _row("green-a", (0, 255, 0)),
            _row("blue-b", (0, 0, 255)),
            _row("yellow-a", (255, 255, 0)),
            _row("green-b", (0, 255, 0)),
        ]

    def test_preserves_quota_duplicate_and_qrels_semantics(self) -> None:
        plan = _plan(
            self.rows,
            max_queries_per_target_page=1,
        )
        self.assertEqual([page.source_row for page in plan.pages], [1, 3])
        self.assertEqual([query.source_row for query in plan.queries], [1, 3, 4])
        self.assertEqual(
            plan.qrels,
            {
                "example:query:0": {"example:page:0": 1},
                "example:query:1": {"example:page:1": 1},
                "example:query:2": {"example:page:0": 1},
            },
        )
        self.assertTrue(plan.reached_page_quota)
        self.assertEqual(plan.rows_scanned, 4)

    def test_same_seed_produces_same_plan_and_hash(self) -> None:
        first = _plan(self.rows, target_pages=3, seed=7)
        second = _plan(self.rows, target_pages=3, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first.semantic_hash, second.semantic_hash)
        self.assertNotIn("text", first.to_dict()["queries"][0])
        self.assertIn("text", first.to_dict(include_query_text=True)["queries"][0])

    def test_empty_query_is_skipped(self) -> None:
        rows = [_row("", (255, 0, 0)), _row("kept", (0, 0, 255))]
        plan = _plan(rows, target_pages=1, seed=0)
        self.assertEqual([query.text for query in plan.queries], ["kept"])

    def test_compatibility_policy_records_invalid_rows(self) -> None:
        rows = [
            {"query": "missing image"},
            _row("kept", (0, 0, 255)),
        ]
        plan = _plan(rows, target_pages=1, seed=0, invalid_row_policy="skip")
        self.assertEqual(len(plan.pages), 1)
        self.assertEqual(len(plan.skipped_rows), 1)
        self.assertEqual(plan.skipped_rows[0].error_type, "KeyError")

    def test_error_policy_fails_closed(self) -> None:
        with self.assertRaises(SamplingError):
            _plan(
                [{"query": "missing image"}],
                target_pages=1,
                invalid_row_policy="error",
            )

    def test_invalid_identity_and_limits_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan(self.rows, target_pages=0)
        with self.assertRaises(ValueError):
            _plan(
                self.rows,
                target_pages=1,
                max_queries_per_target_page=0,
            )
        with self.assertRaises(ValueError):
            build_sampling_plan(
                self.rows,
                source_name="example",
                dataset_id="example/data",
                dataset_revision=None,
                dataset_fingerprint=None,
                target_pages=1,
            )


if __name__ == "__main__":
    unittest.main()
