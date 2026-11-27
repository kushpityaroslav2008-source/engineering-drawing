"""Inspect an attachment and render selected PDF pages or a rectified photograph."""

import argparse
import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps


POINTS_PER_MM = 72 / 25.4
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def create_image(path, image):
    with path.open("xb") as file:
        image.save(file, format="PNG")


def preview_to_sheet(matrix, pixmap, page_height):
    inverse = ~matrix

    def sheet_coordinates(x, y):
        p = pymupdf.Point(pixmap.x + x, pixmap.y + y) * inverse
        return p.x / POINTS_PER_MM, (page_height - p.y) / POINTS_PER_MM

    x0, y0 = sheet_coordinates(0, 0)
    x1, y1 = sheet_coordinates(1, 0)
    x2, y2 = sheet_coordinates(0, 1)
    return [x1 - x0, y1 - y0, x2 - x0, y2 - y0, x0, y0]


def inspect_pdf(source, page_numbers, output_dir, dpi, preview_rotation=0):
    with pymupdf.open(source) as document:
        if document.needs_pass:
            raise ValueError("The PDF is encrypted. Supply an unlocked copy.")
        numbers = list(dict.fromkeys(page_numbers or [1]))
        if not numbers or any(not 1 <= n <= len(document) for n in numbers):
            raise ValueError(f"Page numbers must be between 1 and {len(document)}.")
        selected = []
        for number in numbers:
            page = document[number - 1]
            rect = page.rect
            text = page.get_textpage().extractText().strip()
            images = page.get_image_info()
            vectors = page.get_cdrawings()
            entry = {
                "page": number,
                "label": page.get_label(),
                "rotation": page.rotation,
                "width_mm": round(rect.width / POINTS_PER_MM, 4),
                "height_mm": round(rect.height / POINTS_PER_MM, 4),
                "raster_items": len(images),
                "vector_paths": len(vectors or []),
                "text": text,
            }
            if output_dir:
                factor = min(dpi / 72, 4600 / max(rect.width, rect.height))
                matrix = pymupdf.Matrix(factor, factor).prerotate(preview_rotation)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                target = output_dir / f"{source.stem}-page-{number:03d}.png"
                with target.open("xb") as file:
                    file.write(pixmap.tobytes("png"))
                entry.update(preview=str(target), preview_px=[pixmap.width, pixmap.height],
                             preview_rotation=preview_rotation,
                             preview_px_to_sheet_mm=preview_to_sheet(matrix, pixmap, rect.height))
            selected.append(entry)
        return {"kind": "pdf", "pages": len(document), "selected": selected}


def correct_perspective(image, quad, physical_size, dpi):
    import numpy as np

    width, height = (round(length * dpi / 25.4) for length in physical_size)
    if min(width, height) < 2 or max(width, height) > 8000:
        raise ValueError("Corrected image dimensions must be 2–8000 pixels.")
    base = [(0, 0), (width, 0), (width, height), (0, height)]
    corners = list(zip(quad[::2], quad[1::2]))
    for x, y in corners:
        if not (0 <= x <= image.width and 0 <= y <= image.height):
            raise ValueError("Calibration corners must be inside the oriented image.")
    for index, (x, y) in enumerate(corners):
        bx, by = corners[(index + 1) % 4]
        cx, cy = corners[(index + 2) % 4]
        if (bx - x) * (cy - by) - (by - y) * (cx - bx) <= 0:
            raise ValueError("Use a convex rectangle in TL TR BR BL order.")
    rows, values = [], []
    for (u, v), (x, y) in zip(base, corners):
        rows.extend(((u, v, 1, 0, 0, 0, -x * u, -x * v),
                     (0, 0, 0, u, v, 1, -y * u, -y * v)))
        values.extend((x, y))
    coefficients = np.linalg.solve(rows, values).tolist()
    corrected = image.transform((width, height), Image.Transform.PERSPECTIVE,
                                coefficients, Image.Resampling.BICUBIC, fillcolor="white")
    return corrected, coefficients


def inspect_image(source, output_dir, quad, physical_size, dpi):
    with Image.open(source) as raw:
        oriented = ImageOps.exif_transpose(raw).convert("RGBA")
        image = Image.new("RGB", oriented.size, "white")
        image.paste(oriented, mask=oriented.getchannel("A"))
    result = {"kind": "image", "oriented_px": list(image.size), "scale": "unverified"}
    if quad:
        image, coefficients = correct_perspective(image, quad, physical_size, dpi)
        result.update(scale="calibrated-to-supplied-rectangle", rect_mm=physical_size,
                      quad_px=quad, rectified_to_source=coefficients)
    else:
        image.thumbnail((4600, 4600), Image.Resampling.LANCZOS)
    if output_dir:
        target = output_dir / f"{source.stem}-{'rectified' if quad else 'oriented'}.png"
        create_image(target, image)
        result.update(preview=str(target), preview_px=list(image.size))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--page", type=int, action="append")
    parser.add_argument("--out", type=Path, help="Write previews to this folder.")
    parser.add_argument("--dpi", type=int, default=180, choices=range(72, 601), metavar="72–600")
    parser.add_argument("--rotate-preview", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Clockwise rotation of a PDF preview, without modifying the PDF.")
    parser.add_argument("--quad", nargs=8, type=float, metavar="PX", help="Original EXIF-oriented pixels in TL TR BR BL order.")
    parser.add_argument("--rect-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    suffix = source.suffix.lower()
    if bool(args.quad) != bool(args.rect_mm):
        parser.error("--quad and --rect-mm are used together.")
    if args.rotate_preview and (suffix != ".pdf" or not args.out):
        parser.error("--rotate-preview requires a PDF and --out.")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        args.out = args.out.resolve()
    if suffix == ".pdf" and not args.quad:
        result = inspect_pdf(source, args.page, args.out, args.dpi, args.rotate_preview)
    elif suffix in IMAGE_TYPES and not args.page:
        result = inspect_image(source, args.out, args.quad, args.rect_mm, args.dpi)
    else:
        parser.error("Choose a supported PDF or raster image with matching options.")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error))
