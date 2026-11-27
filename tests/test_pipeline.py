import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import ezdxf
import pymupdf
from PIL import Image


SCRIPTS = Path(__file__).resolve().parents[1] / "plugins" / "engineering-drawing" / "skills" / "engineering-drawing" / "scripts"
PT = 72 / 25.4
sys.path.insert(0, str(SCRIPTS))
from box_projections import project


class Pipeline(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_tool(self, name, *args, fail=False):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(SCRIPTS / (name + ".py")), *map(str, args)],
            capture_output=True, encoding="utf-8",
        )
        if fail:
            self.assertNotEqual(result.returncode, 0)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def job(self, sheet):
        path = self.root / "job.json"
        path.write_text(json.dumps({"sheets": [sheet]}, ensure_ascii=False), encoding="utf-8")
        return path

    def test_a4_pdf_and_dxf_preserve_geometry_and_scale(self):
        rect = [[35, 50], [95, 50], [95, 85], [35, 85]]
        job = self.job(dict(size_mm=[210, 297], scale=0.5, frame=True, entities=[
            dict(kind="polyline", points=rect, closed=True),
            dict(kind="circle", center=[60, 72], radius=6),
            dict(kind="arc", center=[60, 72], radius=8, start=25, sweep=90),
            dict(kind="ellipse", center=[135, 72], major=[20, 9], ratio=0.5),
            dict(kind="line", a=[35, 67], b=[95, 67], layer="axis"),
            dict(kind="line", a=[44, 54], b=[44, 76], layer="hidden"),
            dict(kind="text", at=[65, 111], text="Разрез А–А", height=4, align="center"),
            dict(kind="dimension", a=[35, 50], b=[95, 50], offset=-11, label=120),
            dict(kind="hatch", loops=[rect, [[53, 63], [68, 63], [68, 81], [53, 81]]],
                 angle=45, spacing=2, layer="hatch"),
        ]))
        pdf, dxf = self.root / "готово.pdf", self.root / "готово.dxf"
        self.run_tool("render_drawing", job, "--pdf", pdf, "--dxf", dxf)
        with pymupdf.open(pdf) as doc:
            self.assertEqual(len(doc), 1)
            self.assertAlmostEqual(doc[0].rect.width / PT, 210, places=3)
            self.assertAlmostEqual(doc[0].rect.height / PT, 297, places=3)
            self.assertIn("120", doc[0].get_text())
            self.assertIn("Разрез А–А", doc[0].get_text())
            self.assertFalse(doc[0].get_image_info())
            self.assertTrue(any("0.708" in str(item["width"]) for item in doc[0].get_drawings()))
        cad = ezdxf.readfile(dxf)
        layout = cad.paperspace()
        self.assertEqual(cad.units, 4)
        self.assertEqual(len(layout.query("DIMENSION CIRCLE ARC ELLIPSE HATCH")), 5)
        self.assertEqual(layout.query("DIMENSION").first.dxf.text, "120")
        self.assertFalse(cad.audit().has_errors)

    def test_overlay_keeps_other_page_and_original_file(self):
        source = self.root / "оригинал.pdf"
        with pymupdf.open() as doc:
            first = doc.new_page(width=210 * PT, height=297 * PT)
            first.insert_text((60, 100), "Theory")
            second = doc.new_page(width=210 * PT, height=297 * PT)
            second.insert_text((60, 100), "Reference")
            second.set_rotation(90)
            doc.set_toc([[1, "Theory", 1], [1, "Reference", 2]])
            doc.save(source)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        pages = self.run_tool("inspect_input", source, "--page", 2, "--out", self.root / "preview")["selected"]
        self.assertEqual(pages[0]["rotation"], 90)
        self.assertEqual(pages[0]["text"], "Reference")
        job = self.job(dict(page=2, size_mm=[pages[0]["width_mm"], pages[0]["height_mm"]],
                            ink="green", entities=[dict(kind="line", a=[50, 45], b=[95, 67])]))
        output = self.root / "тетрадь.pdf"
        self.run_tool("render_drawing", job, "--source", source, "--pdf", output)
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_hash)
        with pymupdf.open(source) as before, pymupdf.open(output) as after:
            self.assertEqual(len(after), 2)
            self.assertEqual(after.get_toc(), before.get_toc())
            self.assertEqual(after[0].get_pixmap().samples, before[0].get_pixmap().samples)
            self.assertEqual(after[1].rect, before[1].rect)
            self.assertEqual(after[1].get_text().strip(), "Reference")
            self.assertEqual(len(after[1].get_drawings()), 1)
            self.assertGreater(after[1].get_drawings()[0]["color"][1], 0.4)

    def test_rotated_scan_preview_maps_back_to_source_sheet(self):
        source = self.root / "sideways.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=210 * PT, height=297 * PT)
            page.draw_line((40, 90), (120, 90))
            doc.save(source)
        page = self.run_tool("inspect_input", source, "--page", 1, "--out",
                             self.root / "preview", "--rotate-preview", 90)["selected"][0]
        self.assertEqual(page["rotation"], 0)
        self.assertEqual(page["preview_rotation"], 90)
        self.assertGreater(page["preview_px"][0], page["preview_px"][1])
        a, b, c, d, tx, ty = page["preview_px_to_sheet_mm"]
        width, height = page["preview_px"]
        self.assertAlmostEqual(tx, 0, delta=0.2)
        self.assertAlmostEqual(ty, 0, delta=0.2)
        self.assertAlmostEqual(a * width + tx, 0, delta=0.2)
        self.assertAlmostEqual(b * width + ty, 297, delta=0.2)
        self.assertAlmostEqual(c * height + tx, 210, delta=0.2)
        self.assertAlmostEqual(d * height + ty, 0, delta=0.2)

    def test_false_nominal_writes_no_output(self):
        job = self.job(dict(size_mm=[210, 297], entities=[
            dict(kind="dimension", a=[35, 50], b=[95, 50], offset=-10, label=61)
        ]))
        pdf = self.root / "drawing.pdf"
        self.assertIn("measures 60", self.run_tool("render_drawing", job, "--pdf", pdf, fail=True))
        self.assertFalse(pdf.exists())

    def test_photo_scale_requires_calibration(self):
        source = self.root / "photo.png"
        Image.new("RGB", (900, 1000), "white").save(source)
        image = self.run_tool("inspect_input", source)
        self.assertEqual(image["scale"], "unverified")
        result = self.run_tool("inspect_input", source, "--dpi", 254, "--quad",
                               110, 60, 810, 100, 840, 890, 65, 900,
                               "--rect-mm", 70, 80, "--out", self.root / "preview")
        self.assertEqual(result["preview_px"], [700, 800])
        self.assertEqual(result["scale"], "calibrated-to-supplied-rectangle")
        self.assertIn("convex", self.run_tool("inspect_input", source, "--quad",
                                              110, 60, 810, 100, 65, 900, 840, 890,
                                              "--rect-mm", 70, 80, fail=True))

    def test_projection_distinguishes_open_and_hidden_notches(self):
        grid = ((0, 10, 20, 40, 60), (0, 10, 15, 25, 30, 40), (0, 10, 15, 30))
        cells = [(i, j, k) for i, j, k in product(range(4), range(5), range(3))
                 if k == 0 and not (i == 0 and j in (1, 2, 3))
                 or i == 2 and (k == 1 or k == 2 and j != 2)]
        self.assertIn(((10, 0), (10, 10), "hidden"), project(grid, cells, "front"))
        self.assertIn(((20, 15), (40, 15), "hidden"), project(grid, cells, "front"))
        self.assertIn(((0, 10), (10, 10), "outline"), project(grid, cells, "top"))
        self.assertTrue(all(layer == "outline" for _, _, layer in project(grid, cells, "isometric")))

    def test_export_preserves_existing_file(self):
        job = self.job(dict(size_mm=[210, 297], entities=[
            dict(kind="line", a=[35, 50], b=[95, 50])
        ]))
        pdf = self.root / "drawing.pdf"
        pdf.write_bytes(b"existing artifact")
        self.assertIn("preserve existing files", self.run_tool("render_drawing", job, "--pdf", pdf, fail=True))
        self.assertEqual(pdf.read_bytes(), b"existing artifact")


if __name__ == "__main__":
    unittest.main()
