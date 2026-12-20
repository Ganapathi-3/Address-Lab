import csv
import io
from pathlib import Path
import unittest

import httpx

from addresslab.api import app
from addresslab.batch import MAX_BYTES, MAX_ROWS
from addresslab.model import AddressModel, REVIEW_THRESHOLD
from addresslab.synthetic import LABELS

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "addresses.csv"


class PredictionTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        # The in-process ASGI transport doesn't start the server lifespan.
        app.state.model = AddressModel()
        cls.addClassCleanup(delattr, app.state, "model")

    async def asyncSetUp(self):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.client = await self.enterAsyncContext(client)

    async def predict(self, address):
        return await self.client.post("/predict", json={"property_address": address})

    async def batch(self, data, output="json"):
        return await self.client.post(
            "/predict/batch", params={"output": output}, files={"file": ("sample.csv", data, "text/csv")}
        )

    async def test_service_and_report(self):
        health = (await self.client.get("/health")).json()
        report = (await self.client.get("/model")).json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(report["version"], health["version"])
        self.assertEqual(report["data"], "synthetic")
        self.assertEqual(report["labels"], list(LABELS))
        matrix = report["confusion_matrix"]
        self.assertEqual([sum(row) for row in matrix], [100] * 5)
        correct = sum(row[i] for i, row in enumerate(matrix))
        self.assertEqual(report["accuracy"], correct / report["test_rows"])
        self.assertEqual(report["errors"], report["test_rows"] - correct)
        self.assertLessEqual(report["flagged_errors"], min(report["errors"], report["flagged_rows"]))

    async def test_single_prediction_explains_winner(self):
        response = await self.predict("Flat 204, Cedar Heights, Lakeview Road")
        self.assertEqual(response.status_code, 200)
        row = response.json()
        self.assertEqual(row["categories"], "flat")
        self.assertEqual(set(row["probabilities"]), set(LABELS))
        self.assertAlmostEqual(sum(row["probabilities"].values()), 1)
        self.assertEqual(row["confidence"], max(row["probabilities"].values()))
        self.assertIn("flat", row["signals"])
        self.assertFalse(row["needs_review"])

    async def test_ambiguous_example_goes_to_review(self):
        row = (await self.predict("Unit 12, Pine Square")).json()
        self.assertLess(row["confidence"], REVIEW_THRESHOLD)
        self.assertTrue(row["needs_review"])

    async def test_invalid_addresses_rejected(self):
        for address in ("", "  \u200b ", "!!", "A" * 501, None):
            with self.subTest(address=address):
                self.assertEqual((await self.predict(address)).status_code, 422)

    async def test_batch_matches_single_and_both_downloads(self):
        raw = SAMPLE.read_bytes()
        result = (await self.batch(raw)).json()
        rows = result["rows"]
        self.assertEqual(result["total"], 12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(result["review_count"], sum(row["needs_review"] for row in rows))
        self.assertEqual({row["categories"] for row in rows}, set(LABELS))
        expected = list(csv.DictReader(io.StringIO(raw.decode())))
        for record, row in zip(expected, rows, strict=True):
            single = (await self.predict(record["property_address"])).json()
            self.assertEqual(row["id"], record["id"])
            self.assertEqual(row["categories"], single["categories"])
            self.assertAlmostEqual(row["confidence"], single["confidence"])
            self.assertEqual(row["needs_review"], single["needs_review"])
        for output in ("csv", "labels"):
            download = await self.batch(raw, output)
            self.assertTrue(download.headers["content-type"].startswith("text/csv"))
            reader = csv.DictReader(io.StringIO(download.text))
            columns = ["id", "categories"]
            if output == "csv":
                columns += ["confidence", "needs_review"]
            self.assertEqual(reader.fieldnames, columns)
            for line, row in zip(reader, rows, strict=True):
                self.assertEqual((line["id"], line["categories"]), (row["id"], row["categories"]))
                if output == "csv":
                    self.assertAlmostEqual(float(line["confidence"]), row["confidence"], places=6)
                    self.assertEqual(line["needs_review"], str(row["needs_review"]).lower())

    async def test_ids_survive_bom_quotes_and_line_breaks(self):
        raw = ('id,property_address,source\n001,"Flat 1,\nCedar",a\n'
               '001,Shop 3,b\nNA,Plot 8,c\n"ID,04",Villa 7,d\n').encode("utf-8-sig")
        rows = (await self.batch(raw)).json()["rows"]
        self.assertEqual([r["id"] for r in rows], ["001", "001", "NA", "ID,04"])

    async def test_batch_survives_chunk_boundary(self):
        ids = [f"{i:05d}" for i in range(270)]
        raw = "id,property_address\n" + "".join(f"{i},Flat 3\n" for i in ids)
        rows = (await self.batch(raw.encode())).json()["rows"]
        self.assertEqual([r["id"] for r in rows], ids)

    async def test_bad_csv_does_not_return_partial_results(self):
        for raw in (b"id,address\n1,Flat\n", b"id,property_address\n", b"\xff",
                    b"id,property_address\n1,Flat\n2,   \n",
                    b"id,property_address\n1,Flat 1,Cedar\n", b'id,property_address\n1,"Shop',
                    b"id,property_address\n  =1+2,Villa\n"):
            with self.subTest(raw=raw):
                response = await self.batch(raw)
                self.assertEqual(response.status_code, 422)
                self.assertIn("detail", response.json())

    async def test_file_and_row_limits(self):
        self.assertEqual((await self.batch(b"x" * (MAX_BYTES + 1))).status_code, 413)
        raw = b"id,property_address\n" + b"1,Villa\n" * (MAX_ROWS + 1)
        self.assertEqual((await self.batch(raw)).status_code, 422)
