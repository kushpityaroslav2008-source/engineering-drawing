"""Render checked sheet geometry to a vector PDF, editable DXF, or PDF overlay."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import pymupdf


PT = 72 / 25.4
LAYERS = {
    "outline": (0.5, ()), "hidden": (0.25, (4, -1.5)),
    "axis": (0.25, (10, -2, 0.6, -2)), "construction": (0.18, ()),
    "dimension": (0.25, ()), "hatch": (0.25, ()), "frame": (0.5, ()),
    "thin": (0.25, ()), "cut": (0.7, ()), "text": (0.25, ()),
}
ARITY = {
    "line": {"a", "b"}, "polyline": {"points"}, "circle": {"center", "radius"},
    "arc": {"center", "radius", "start", "sweep"},
    "ellipse": {"center", "major", "ratio"}, "text": {"at", "text", "height"},
    "hatch": {"loops", "angle", "spacing"}, "dimension": {"a", "b", "offset"},
}
OPTIONAL = {
    "polyline": {"closed"}, "text": {"align", "angle"},
    "dimension": {"mode", "label", "height", "tolerance", "marker"},
}


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def mul(a, value):
    return a[0] * value, a[1] * value


def sub(a, b):
    return add(a, mul(b, -1))


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected an XY pair, got {value!r}.")
    return tuple(number(v) for v in value)


def number(value, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}.")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"Number outside [{minimum}, {maximum}]: {value}.")
    return value


def direction(angle):
    radians = math.radians(angle)
    return math.cos(radians), math.sin(radians)


def boxes(sheet):
    width, height = sheet.size
    return ((20, 5), (width - 5, 5), (width - 5, height - 5), (20, height - 5))


def dim_shape(item, scale):
    a, b = point(item["a"]), point(item["b"])
    span = sub(b, a)
    mode = item.get("mode", "aligned")
    if mode not in ("aligned", "horizontal", "vertical"):
        raise ValueError(f"Unknown dimension mode {mode!r}.")
    if mode == "horizontal":
        axis = (1, 0)
    elif mode == "vertical":
        axis = (0, 1)
    else:
        length = math.hypot(*span)
        if length < 1e-8:
            raise ValueError("Coincident points in dimension.")
        axis = mul(span, 1 / length)
        if axis[0] < -1e-8 or (abs(axis[0]) <= 1e-8 and axis[1] < 0):
            axis = mul(axis, -1)
    orth = (-axis[1], axis[0])
    offset = number(item["offset"])
    if abs(offset) < 0.2:
        raise ValueError("A dimension needs a nonzero offset.")
    ends = [add(a, mul(orth, offset)), add(a, add(mul(orth, offset), mul(axis, dot(span, axis))))]
    if dot(span, axis) < 0:
        a, b = b, a
        ends.reverse()
    p, q = ends
    measured = math.dist(p, q) / scale
    if measured < 1e-8:
        raise ValueError("The selected dimension projection is zero.")
    tolerance = number(item.get("tolerance", 0.01), 0, 1)
    expected = item.get("label")
    if expected is not None and abs(number(expected, 0) - measured) > tolerance + 1e-9:
        raise ValueError(f"Dimension declares {expected:g} mm but measures {measured:.5g} mm.")
    value = f"{expected if expected is not None else measured:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return a, b, p, q, axis, orth, value


def hatch_lines(loops, angle, spacing):
    axis = direction(angle)
    orth = (-axis[1], axis[0])
    rings = [[(dot(p, axis), dot(p, orth)) for p in loop] for loop in loops]
    levels = [y for ring in rings for _, y in ring]
    for index in range(math.ceil(min(levels) / spacing), math.ceil(max(levels) / spacing)):
        height = index * spacing
        intersections = []
        for ring in rings:
            for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
                if min(y1, y2) <= height < max(y1, y2):
                    intersections.append(x1 + (x2 - x1) * (height - y1) / (y2 - y1))
        intersections.sort()
        for u, v in zip(intersections[::2], intersections[1::2]):
            if v - u > 1e-7:
                yield add(mul(axis, u), mul(orth, height)), add(mul(axis, v), mul(orth, height))


class Sheet:
    def __init__(self, data):
        self.size = point(data["size_mm"])
        for extent in self.size:
            number(extent, 10, 3000)
        self.name = data.get("name", "Лист 1")
        self.scale = number(data.get("scale", 1), 0.001, 1000)
        self.page = data.get("page")
        self.ink = data.get("ink", "black")
        if self.ink not in ("black", "green"):
            raise ValueError("Ink must be black or green.")
        self.primitives = list(data["entities"])
        if data.get("frame"):
            self.primitives.insert(0, dict(kind="polyline", layer="frame", closed=True, points=boxes(self)))
        if not self.primitives:
            raise ValueError("A sheet needs at least one drawing entity.")
        for item in self.primitives:
            self.validate(item)

    def bounded(self, p):
        x, y = point(p)
        if not (-0.001 <= x <= self.size[0] + 0.001 and -0.001 <= y <= self.size[1] + 0.001):
            raise ValueError(f"Point {x:g}, {y:g} outside sheet {self.size}.")
        return x, y

    def validate(self, item):
        k = item["kind"]
        if k not in ARITY:
            raise ValueError(f"Unknown entity {k!r}.")
        layer = item.get("layer", "outline")
        if layer not in LAYERS:
            raise ValueError(f"Unknown layer {layer!r}.")
        fields = set(item) - {"kind", "layer"}
        if not ARITY[k] <= fields <= ARITY[k] | OPTIONAL.get(k, set()):
            raise ValueError(f"Invalid fields for {k}: {sorted(fields)}.")
        if k in ("line", "dimension"):
            a, b = (self.bounded(item[key]) for key in ("a", "b"))
            if math.dist(a, b) < 1e-8:
                raise ValueError(f"Zero-length {k}.")
            if k == "dimension":
                if item.get("marker", "arrow") not in ("arrow", "tick"):
                    raise ValueError("Dimension marker must be arrow or tick.")
                _, _, first, second, _, _, _ = dim_shape(item, self.scale)
                self.bounded(first)
                self.bounded(second)
                number(item.get("height", 3.5), 1, 40)
        if k in ("polyline", "hatch"):
            loops = item["loops"] if k == "hatch" else [item["points"]]
            minimum = 3 if k == "hatch" or item.get("closed") else 2
            if not loops or any(len(loop) < minimum for loop in loops):
                raise ValueError(f"Not enough vertices for {k}.")
            for loop in loops:
                for p in loop:
                    self.bounded(p)
            if k == "hatch":
                number(item["angle"], -360, 360)
                number(item["spacing"], 0.2, 100)
        if k in ("circle", "arc", "ellipse"):
            center = self.bounded(item["center"])
            if k == "ellipse":
                major = point(item["major"])
                ratio = number(item["ratio"], 0.001, 1)
                minor = mul((-major[1], major[0]), ratio)
                extent = tuple(math.hypot(a, b) for a, b in zip(major, minor))
                if min(extent) < 1e-8:
                    raise ValueError("An ellipse needs a nonzero major axis.")
            else:
                r = number(item["radius"], 0.001, 3000)
                extent = (r, r)
            if k == "arc":
                start = number(item["start"])
                sweep = number(item["sweep"], 0.001, 359.999)
                angles = [start, start + sweep]
                angles.extend(a for a in (0, 90, 180, 270) if (a - start) % 360 <= sweep)
                for a in angles:
                    self.bounded(add(center, mul(direction(a), r)))
            else:
                self.bounded(sub(center, extent))
                self.bounded(add(center, extent))
        if k == "text":
            self.bounded(item["at"])
            number(item["height"], 1, 40)
            number(item.get("angle", 0), -360, 360)
            if item.get("align", "left") not in ("left", "center", "right"):
                raise ValueError("Text alignment must be left, center or right.")
            if not isinstance(item["text"], str) or not item["text"] or any(ord(c) < 32 for c in item["text"]):
                raise ValueError("Text must be a single nonempty line.")


def curve_segments(center, major, minor, start=0, sweep=360):
    def vectors(angle):
        x, y = direction(angle)
        return add(center, add(mul(major, x), mul(minor, y))), add(mul(major, -y), mul(minor, x))

    count = math.ceil(sweep / 90)
    step = sweep / count
    coefficient = 4 / 3 * math.tan(math.radians(step) / 4)
    for n in range(count):
        first, tangent = vectors(start + n * step)
        last, last_tangent = vectors(start + (n + 1) * step)
        yield first, add(first, mul(tangent, coefficient)), sub(last, mul(last_tangent, coefficient)), last


def load_font(specified):
    requested = specified or os.getenv("ENGINEERING_DRAWING_FONT")
    candidates = [Path(requested)] if requested else [
        Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts/GOST2304A.ttf",
        Path.home() / "AppData/Local/Microsoft/Windows/Fonts/GOST2304A.ttf",
    ]
    path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    if requested and path is None:
        raise ValueError(f"Font does not exist: {requested}")
    return (pymupdf.Font(fontfile=str(path)) if path else pymupdf.Font("cjk")), path


def cap_height(path):
    if path:
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.ttLib import TTFont

        with TTFont(path) as font:
            glyphs = font.getGlyphSet()
            pen = BoundsPen(glyphs)
            glyphs[font.getBestCmap()[ord("H")]].draw(pen)
            return (pen.bounds[3] - pen.bounds[1]) / font["head"].unitsPerEm
    return 0.72


class PDFPen:
    def __init__(self, page, sheet, font, path):
        self.page = page
        self.sheet = sheet
        self.font = font
        self.height = page.rect.height
        self.font_name = "DrawingFont" if path else "figo"
        if path:
            page.insert_font(fontname=self.font_name, fontfile=str(path))
        else:
            page.insert_font(fontname=self.font_name, fontbuffer=font.buffer)
        self.cap_height = cap_height(path)
        self.color = (0, 0, 0) if sheet.ink == "black" else (0, 0.43, 0.16)

    def xy(self, p):
        return pymupdf.Point(p[0] * PT, self.height - p[1] * PT)

    def path(self, layer, compose, fill=False, close=False):
        width, dash = LAYERS[layer]
        dashes = "[" + " ".join(f"{abs(v) * PT:.4f}" for v in dash) + "] 0" if dash else None
        shape = self.page.new_shape()
        compose(shape)
        shape.finish(width=width * PT, color=self.color, dashes=dashes, closePath=close,
                     fill=self.color if fill else None, lineJoin=1)
        shape.commit(overlay=True)

    def line(self, a, b, layer):
        self.sheet.bounded(a)
        self.sheet.bounded(b)
        self.path(layer, lambda shape: shape.draw_line(self.xy(a), self.xy(b)))

    def polyline(self, points, layer, close=False, fill=False):
        for p in points:
            self.sheet.bounded(p)
        self.path(layer, lambda shape: shape.draw_polyline([self.xy(p) for p in points]), fill, close)

    def text(self, p, value, height, align, angle):
        if any(not self.font.has_glyph(ord(c), fallback=False) for c in value if not c.isspace()):
            missing = "".join(sorted({c for c in value if not c.isspace() and not self.font.has_glyph(ord(c), fallback=False)}))
            raise ValueError(f"Drawing font is missing glyphs: {missing!r}. Select a font that contains them.")
        size = height * PT / self.cap_height
        width = self.font.text_length(value, fontsize=size)
        shift = {"left": 0, "center": 0.5, "right": 1}[align] * width
        axis = direction(angle)
        orth = (-axis[1], axis[0])
        for u in (-shift / PT, (width - shift) / PT):
            for v in (-height * 0.3, height):
                self.sheet.bounded(add(p, add(mul(axis, u), mul(orth, v))))
        anchor = self.xy(p)
        baseline = pymupdf.Point(anchor.x - shift, anchor.y)
        matrix = pymupdf.Matrix(angle)
        self.page.insert_text(baseline, value, fontname=self.font_name, fontsize=size,
                              color=self.color, morph=(anchor, matrix), overlay=True)

    def draw(self, item):
        k, layer = item["kind"], item.get("layer", "outline")
        if k == "line":
            self.line(item["a"], item["b"], layer)
        elif k == "polyline":
            self.polyline(item["points"], layer, item.get("closed", False))
        elif k in ("circle", "arc", "ellipse"):
            c = item["center"]
            if k == "circle":
                self.path(layer, lambda shape: shape.draw_circle(self.xy(c), item["radius"] * PT))
                return
            if k == "ellipse":
                major = item["major"]
                minor = mul((-major[1], major[0]), item["ratio"])
                curves = curve_segments(c, major, minor)
            else:
                radius = item["radius"]
                curves = curve_segments(c, (radius, 0), (0, radius), item["start"], item["sweep"])

            def draw_curves(shape):
                for segment in curves:
                    shape.draw_bezier(*(self.xy(p) for p in segment))

            self.path(layer, draw_curves)
        elif k == "text":
            self.text(item["at"], item["text"], item["height"], item.get("align", "left"), item.get("angle", 0))
        elif k == "hatch":
            lines = list(hatch_lines([list(map(point, ring)) for ring in item["loops"]], item["angle"], item["spacing"]))
            if lines:
                def draw_lines(shape):
                    for a, b in lines:
                        shape.draw_line(self.xy(a), self.xy(b))

                self.path(layer, draw_lines)
        elif k == "dimension":
            a, b, p, q, axis, orth, value = dim_shape(item, self.sheet.scale)
            for origin, foot in ((a, p), (b, q)):
                sign = 1 if dot(sub(foot, origin), orth) >= 0 else -1
                self.line(add(origin, mul(orth, 0.6 * sign)), add(foot, mul(orth, 2 * sign)), "dimension")
            if item.get("marker") == "tick":
                self.line(sub(p, mul(axis, 2)), add(q, mul(axis, 2)), "dimension")
                half_tick = mul(add(axis, orth), 1.5 / math.sqrt(2))
                for foot in (p, q):
                    self.line(sub(foot, half_tick), add(foot, half_tick), "outline")
            else:
                short = math.dist(p, q) < 12
                self.line(add(p, mul(axis, -4)) if short else p, add(q, mul(axis, 4)) if short else q, "dimension")
                for tip, side in ((p, 1), (q, -1)):
                    base = add(tip, mul(axis, side * (-1 if short else 1) * 2.6))
                    self.polyline([tip, add(base, mul(orth, 0.47)), sub(base, mul(orth, 0.47))], "dimension", True, True)
            anchor = add(mul(add(p, q), 0.5), mul(orth, 0.9))
            self.text(anchor, value, item.get("height", 3.5), "center", math.degrees(math.atan2(axis[1], axis[0])))


def export_pdf(sheets, source, output, font, font_path):
    with pymupdf.open(source) if source else pymupdf.open() as doc:
        if doc.needs_pass:
            raise ValueError("Supply an unlocked source PDF.")
        for sheet in sheets:
            w, h = (extent * PT for extent in sheet.size)
            if source:
                if type(sheet.page) is not int or not 1 <= sheet.page <= len(doc):
                    raise ValueError(f"Overlay page must be between 1 and {len(doc)}.")
                page = doc[sheet.page - 1]
                if abs(page.rect.width - w) > 0.02 or abs(page.rect.height - h) > 0.02:
                    raise ValueError(f"Sheet dimensions do not match source page {sheet.page}.")
                if page.rotation:
                    page.remove_rotation()
            else:
                page = doc.new_page(width=w, height=h)
            pen = PDFPen(page, sheet, font, font_path)
            for item in sheet.primitives:
                pen.draw(item)
            if page.get_contents() == []:
                raise ValueError("No page content was rendered.")
        if font_path and not source:
            doc.subset_fonts()
        page_count = len(doc)
        doc.save(output, garbage=3, deflate=True)
    with pymupdf.open(output) as finalized:
        if len(finalized) != page_count:
            raise ValueError("Exported PDF lost pages.")
        for index, sheet in enumerate(sheets):
            page = finalized[sheet.page - 1 if source else index]
            width, height = sheet.size
            if abs(page.rect.width / PT - width) > 0.01 or abs(page.rect.height / PT - height) > 0.01:
                raise ValueError("Exported PDF sheet size does not match the drawing.")
            for block in page.get_text("blocks") if not source else []:
                if not page.rect.contains(pymupdf.Rect(block[:4])):
                    raise ValueError("A text block falls outside the exported drawing.")


def export_dxf(sheets, output, font_path):
    import ezdxf
    from ezdxf import units
    from ezdxf.enums import TextEntityAlignment

    document = ezdxf.new("R2013")
    document.units = units.MM
    document.header["$MEASUREMENT"] = 1
    document.header["$LWDISPLAY"] = True
    document.styles.add("DrawingFont", font=font_path.name if font_path else "Arial.ttf")
    for name, (width, dash) in LAYERS.items():
        if dash:
            document.linetypes.add(name, pattern=[sum(map(abs, dash)), *dash])
        document.layers.add(name, lineweight=round(width * 100), linetype=name if dash else "Continuous")
    alignments = dict(left=TextEntityAlignment.LEFT, center=TextEntityAlignment.CENTER, right=TextEntityAlignment.RIGHT)
    for i, sheet in enumerate(sheets, start=1):
        layout = document.layouts.get("Layout1") if i == 1 else document.layouts.new(f"Sheet {i}")
        layout.page_setup(size=sheet.size, margins=(0, 0, 0, 0), units="mm", scale=(1, 1))
        for item in sheet.primitives:
            k = item["kind"]
            attributes = {"layer": item.get("layer", "outline")}
            if sheet.ink == "green":
                attributes["true_color"] = ezdxf.colors.rgb2int((0, 110, 41))
            if k == "line":
                layout.add_line(item["a"], item["b"], dxfattribs=attributes)
            elif k == "polyline":
                layout.add_lwpolyline(item["points"], close=item.get("closed", False), dxfattribs=attributes)
            elif k == "circle":
                layout.add_circle(item["center"], item["radius"], dxfattribs=attributes)
            elif k == "arc":
                layout.add_arc(item["center"], item["radius"], item["start"], (item["start"] + item["sweep"]) % 360, dxfattribs=attributes)
            elif k == "ellipse":
                layout.add_ellipse(item["center"], major_axis=item["major"], ratio=item["ratio"], dxfattribs=attributes)
            elif k == "text":
                attributes.update(height=item["height"], style="DrawingFont", rotation=item.get("angle", 0))
                layout.add_text(item["text"], dxfattribs=attributes).set_placement(
                    item["at"], align=alignments[item.get("align", "left")])
            elif k == "hatch":
                hatch = layout.add_hatch(dxfattribs=attributes)
                hatch.set_pattern_definition([(item["angle"], (0, 0), mul(direction(item["angle"] + 90), item["spacing"]), [])])
                hatch.dxf.pattern_name = "SECTION"
                hatch.dxf.solid_fill = 0
                for index, ring in enumerate(item["loops"]):
                    hatch.paths.add_polyline_path(ring, is_closed=True, flags=1 if index == 0 else 0)
            elif k == "dimension":
                a, b, p, _, axis, _, label = dim_shape(item, sheet.scale)
                attributes["layer"] = "dimension"
                marker = dict(dimblk="OBLIQUE", dimdle=2, dimasz=3) if item.get("marker") == "tick" else dict(dimasz=2.6)
                dimension = layout.add_linear_dim(
                    p, a, b, angle=math.degrees(math.atan2(axis[1], axis[0])), text=label, dxfattribs=attributes,
                    override=dict(dimtxt=item.get("height", 3.5), dimtxsty="DrawingFont",
                                  dimexo=0.6, dimexe=2, dimlfac=1 / sheet.scale, dimgap=0.9, **marker),
                )
                dimension.render()
    document.layouts.set_active_layout("Layout1")
    document.saveas(output)
    reopened = ezdxf.readfile(output)
    audit = reopened.audit()
    if audit.has_errors or audit.has_fixes:
        raise ValueError(f"DXF audit found errors or repairs: {len(audit.errors)}/{len(audit.fixes)}.")


def make_files(job, source, pdf, dxf, dwg, specified_font):
    outputs = [path.resolve() for path in (pdf, dxf, dwg) if path]
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError("Set one or more distinct output paths.")
    for path, suffix in ((pdf, ".pdf"), (dxf, ".dxf"), (dwg, ".dwg")):
        if path and path.suffix.lower() != suffix:
            raise ValueError(f"Expected a {suffix} output path.")
    if source and (dxf or dwg):
        raise ValueError("An overlay preserves the source PDF. Export a separate sheet for CAD.")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Choose new output paths to preserve existing files.")
    sheets = [Sheet(data) for data in job["sheets"]]
    if not sheets:
        raise ValueError("Provide at least one sheet.")
    if source and len({sheet.page for sheet in sheets}) != len(sheets):
        raise ValueError("Combine construction for each source page into a single sheet.")
    font, font_path = load_font(specified_font)
    if dwg:
        from ezdxf.addons import odafc
        if not odafc.is_installed():
            raise ValueError("ODA File Converter is unavailable. Export PDF and DXF separately.")
    published = []
    with tempfile.TemporaryDirectory(prefix="drawing-export-") as scratch:
        temporary = Path(scratch)
        if pdf:
            export_pdf(sheets, source, temporary / "drawing.pdf", font, font_path)
        if dxf or dwg:
            export_dxf(sheets, temporary / "drawing.dxf", font_path)
        if dwg:
            import ezdxf
            document = ezdxf.readfile(temporary / "drawing.dxf")
            target = temporary / "drawing.dwg"
            odafc.export_dwg(document, target, version="R2013", audit=True)
            dwg_check = odafc.readfile(target)
            if dwg_check.audit().has_errors or len(dwg_check.layouts) != len(document.layouts):
                raise ValueError("Converted DWG failed auditing or lost layouts.")
        try:
            for path in outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    published.append(path)
                    with (temporary / ("drawing" + path.suffix.lower())).open("rb") as built:
                        while data := built.read(1024 * 1024):
                            stream.write(data)
        except OSError:
            for path in published:
                path.unlink(missing_ok=True)
            raise
    return {"files": list(map(str, outputs)), "font": font_path.name if font_path else None,
            "checks": {"geometry_bounds": "passed", "pdf_reopen": "passed" if pdf else None,
                       "dxf_audit": "passed" if dxf or dwg else None,
                       "dwg_roundtrip": "passed" if dwg else None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    for key in ("pdf", "dxf", "dwg", "source", "font"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8-sig"))
    result = make_files(job, args.source, args.pdf, args.dxf, args.dwg, args.font)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        raise SystemExit(str(error))
