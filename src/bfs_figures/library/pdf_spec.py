"""Inspect finished PDFs against the measurable CRM artwork specifications.

This is independent of matplotlib settings: imported panels and per-artist
exceptions must satisfy the same requirements after placement on the page.
"""

from __future__ import annotations

from collections import Counter
from math import hypot
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import ContentStream

from bfs_figures.library.pdf_text import IDENTITY, _multiply, text_sizes
from bfs_figures.settings import figures as spec


def inspect_pdf(path: Path) -> dict:
    reader = PdfReader(path)
    strokes, images, fonts, colors = [], [], {}, set()

    def color_space(value, resources):
        value = value.get_object() if hasattr(value, "get_object") else value
        if isinstance(value, list):
            if value[0] == "/Indexed":
                return "Indexed " + color_space(value[1], resources)
            if value[0] == "/ICCBased":
                return "ICC N=" + str(value[1].get_object().get("/N"))
            return str(value[0])
        named = resources.get("/ColorSpace", {}).get(value)
        if named is not None:
            return color_space(named, {})
        return str(value)

    def font_info(value):
        font = value.get_object()
        name = str(font.get("/BaseFont", "unknown"))
        descendants = font.get("/DescendantFonts", [font])
        embedded = []
        for item in descendants:
            item = item.get_object()
            descriptor = (
                item.get("/FontDescriptor", {}).get_object() if item.get("/FontDescriptor") else {}
            )
            embedded.append(any(k in descriptor for k in ("/FontFile", "/FontFile2", "/FontFile3")))
        fonts[name] = {"embedded": all(embedded), "type": str(font.get("/Subtype"))}

    def walk(stream, resources, ctm=IDENTITY, width=1.0, alpha=1.0, depth=0):
        if depth > 32:
            raise ValueError("PDF form nesting exceeds 32; cannot verify artwork")
        stack = []
        path_started = False
        for operands, op in ContentStream(stream, reader).operations:
            if op == b"q":
                stack.append((ctm, width, alpha))
            elif op == b"Q":
                ctm, width, alpha = stack.pop()
            elif op == b"cm":
                ctm = _multiply(tuple(map(float, operands)), ctm)
            elif op == b"w":
                width = float(operands[0])
            elif op == b"gs":
                state = resources.get("/ExtGState", {}).get(operands[0])
                if state is not None:
                    state = state.get_object()
                    alpha = float(state.get("/CA", alpha))
                    width = float(state.get("/LW", width))
            elif op in (b"m", b"l", b"c", b"v", b"y", b"re"):
                path_started = True
            elif op in (b"S", b"s", b"B", b"B*", b"b", b"b*"):
                if path_started and alpha > 0:
                    scales = (hypot(*ctm[:2]), hypot(*ctm[2:4]))
                    strokes.extend(round(width * v, 6) for v in scales)
                path_started = False
            elif op in (b"n", b"f", b"F", b"f*"):
                path_started = False
            elif op in (b"k", b"K"):
                colors.add("/DeviceCMYK")
            elif op in (b"rg", b"RG"):
                colors.add("/DeviceRGB")
            elif op in (b"g", b"G"):
                colors.add("/DeviceGray")
            elif op in (b"cs", b"CS"):
                colors.add(color_space(operands[0], resources))
            elif op == b"Tf":
                font_info(resources["/Font"][operands[0]])
            elif op == b"Do":
                obj = resources["/XObject"][operands[0]].get_object()
                if obj.get("/Subtype") == "/Form":
                    matrix = tuple(map(float, obj.get("/Matrix", IDENTITY)))
                    walk(
                        obj,
                        obj.get("/Resources", resources),
                        _multiply(matrix, ctm),
                        width,
                        alpha,
                        depth + 1,
                    )
                elif obj.get("/Subtype") == "/Image":
                    widths = (hypot(*ctm[:2]), hypot(*ctm[2:4]))
                    if not all(widths):
                        raise ValueError("Degenerate PDF image placement")
                    cs = color_space(obj.get("/ColorSpace", "/DeviceGray"), resources)
                    colors.add(cs)
                    source_cs = obj.get("/ColorSpace")
                    monochrome = cs == "/DeviceGray" and obj.get("/BitsPerComponent") == 1
                    if isinstance(source_cs, list) and source_cs[0] == "/Indexed":
                        lut = source_cs[3].get_object()
                        # A short palette is written as a PDF string, not a stream.
                        if hasattr(lut, "get_data"):
                            palette = lut.get_data()
                        elif hasattr(lut, "original_bytes"):
                            palette = lut.original_bytes
                        else:
                            palette = bytes(lut)
                        # A one-colour black backing is a fill, not binary line art.
                        monochrome = (
                            source_cs[1] == "/DeviceRGB"
                            and int(source_cs[2]) == 1
                            and set(palette[i : i + 3] for i in range(0, len(palette), 3))
                            == {b"\x00\x00\x00", b"\xff\xff\xff"}
                        )
                    images.append(
                        {
                            "pixels": [int(obj["/Width"]), int(obj["/Height"])],
                            "ppi": [
                                float(obj["/Width"]) * 72 / widths[0],
                                float(obj["/Height"]) * 72 / widths[1],
                            ],
                            "colorspace": cs,
                            "bits": int(obj.get("/BitsPerComponent", 1)),
                            "monochrome": monochrome,
                        }
                    )

    dimensions = []
    for page in reader.pages:
        unit = float(page.get("/UserUnit", 1))
        dimensions.append(
            [
                float(page.mediabox.width) * unit * 25.4 / 72,
                float(page.mediabox.height) * unit * 25.4 / 72,
            ]
        )
        walk(page.get_contents(), page["/Resources"], (unit, 0, 0, unit, 0, 0))
    sizes = [size for size, _ in text_sizes(path)]
    return {
        "file": str(path),
        "bytes": path.stat().st_size,
        "pages_mm": dimensions,
        "min_font_pt": min(sizes, default=None),
        "max_font_pt": max(sizes, default=None),
        "stroke_widths_pt": dict(Counter(strokes)),
        "fonts": fonts,
        "colorspaces": sorted(colors),
        "images": images,
    }


def check_pdf_spec(
    path: Path, *, profile="initial", graphical_abstract=False, expected_pages=1
) -> dict:
    """Return evidence and failures; review profile relaxes only page/byte limits.

    Semantic requirements (truthful processing, legends, scale calibration,
    panel labels and submission item counts) also require editorial inspection.
    """
    if profile not in {"initial", "production", "review"}:
        raise ValueError(f"Unknown artwork profile: {profile}")
    result = inspect_pdf(path)
    errors = []
    if len(result["pages_mm"]) != expected_pages:
        errors.append(f"Artwork must contain exactly {expected_pages} page(s)")
    for width, height in result["pages_mm"]:
        if graphical_abstract:
            expected = 1200 / 300 * 25.4
            if max(abs(width - expected), abs(height - expected)) > 0.1:
                errors.append("Graphical abstract must be 101.6 mm square (1200 px at 300 dpi)")
        elif profile != "review":
            if width > 215.9 + 0.01 or height > 279.4 + 0.01:
                errors.append(f"Page {width:.1f} × {height:.1f} mm exceeds 8.5 × 11 in")
            if min(abs(width - value) for value in spec.COLUMN_WIDTHS_MM.values()) > 0.1:
                errors.append(f"Width {width:.1f} mm is not a configured journal column width")
    limit = 3_000_000 if profile == "initial" else 20_000_000
    exceeds_limit = result["bytes"] >= limit if profile == "initial" else result["bytes"] > limit
    if profile != "review" and exceeds_limit:
        errors.append(
            f"PDF is {result['bytes'] / 1e6:.2f} MB; {profile} limit is {limit / 1e6:g} MB"
        )
    floor = 12 if graphical_abstract else spec.FONTSIZE_MIN
    if result["min_font_pt"] is not None and result["min_font_pt"] < floor - 0.01:
        errors.append(f"Smallest text {result['min_font_pt']:.2f} pt is below {floor:g} pt")
    if graphical_abstract and result["max_font_pt"] is not None and result["max_font_pt"] > 16.01:
        errors.append("Graphical abstract text exceeds 16 pt")
    bad_strokes = [v for v in result["stroke_widths_pt"] if v < 0.4999 or v > 1.5001]
    if bad_strokes:
        errors.append(f"Painted strokes outside 0.5–1.5 pt: {sorted(bad_strokes)}")
    for name, font in result["fonts"].items():
        if not font["embedded"]:
            errors.append(f"Font is not embedded: {name}")
        if not any(
            x in name for x in ("Arial", "Avenir", "Helvetica", "LiberationSans", "NimbusSans")
        ):
            errors.append(f"Font is outside the approved sans-serif set: {name}")
    for cs in result["colorspaces"]:
        if cs not in {
            "/DeviceRGB",
            "/DeviceGray",
            "Indexed /DeviceRGB",
            "Indexed /DeviceGray",
            "ICC N=3",
            "ICC N=1",
        }:
            errors.append(f"Unapproved or unverified colour space: {cs}")
    for im in result["images"]:
        required = 500 if im["monochrome"] else 300
        if min(im["ppi"]) < required - 0.1:
            errors.append(f"Embedded image is {min(im['ppi']):.1f} ppi; requires {required}")
    result.update(profile=profile, errors=errors)
    return result


def require_pdf_spec(path: Path, **kwargs) -> dict:
    result = check_pdf_spec(path, **kwargs)
    if result["errors"]:
        raise ValueError(
            f"CRM specification failure for {path.name}:\n  " + "\n  ".join(result["errors"])
        )
    return result


def require_abstract_tiff(path: Path) -> dict:
    """Validate the separate final RGB graphical-abstract image."""
    from PIL import Image

    with Image.open(path) as im:
        dpi = tuple(float(v) for v in im.info.get("dpi", ()))
        result = {"pixels": im.size, "mode": im.mode, "dpi": dpi, "frames": im.n_frames}
        if im.size != (1200, 1200) or im.mode != "RGB" or im.n_frames != 1:
            raise ValueError("Graphical abstract TIFF must be a single 1200 × 1200 RGB image")
        if len(dpi) != 2 or any(abs(v - 300) > 0.1 for v in dpi):
            raise ValueError("Graphical abstract TIFF must record 300 dpi")
    if path.stat().st_size > 20_000_000:
        raise ValueError("Graphical abstract TIFF exceeds 20 MB")
    return result
