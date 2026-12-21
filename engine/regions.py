"""Areas of interest (regions) and side-by-side compare for AI Gaze.

Regions are boxes a user draws on a creative (logo, claim, price, pack shot).
They are stored as fractions of the canvas (0..1), so the same box lines up on
the original upload, the down-scaled analysis canvas and every overlay.

Scoring reads the saliency map saved with each analysis run, so drawing or
editing regions and comparing variants never re-runs the attention model.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .core import (
    _calibrated_prob,
    FPDF_AVAILABLE,
    ElasticTreePDF,
    _pdf_brand_header_banner,
    _pdf_place_image_fit,
    _pdf_safe,
    plt,
)

MAX_REGIONS = 12
MAX_LABEL = 40
MIN_SIDE = 0.005  # 0.5% of the canvas edge
MAX_VARIANTS = 4
CLOSE_CALL_POINTS = 2.0  # key-region share gap (points) treated as too close to call

# Tier colours (RGB) shared by the overlay and the PDF.
_TIER_RGB = {
    "HIGH": (230, 57, 70),
    "MEDIUM": (245, 166, 35),
    "LOW": (56, 189, 248),
}
# Variant colours for the compare chart: navy, amber, teal, sky.
_VARIANT_RGB = [(16, 52, 102), (232, 168, 32), (45, 212, 191), (56, 189, 248)]


# ── Validation ────────────────────────────────────────────────


def clean_regions(raw: Any) -> list[dict[str, Any]]:
    """Validate regions sent by the studio.

    Each region is {label, x, y, w, h} with x/y/w/h as fractions of the canvas.
    Boxes are clipped to the canvas; labels are trimmed and must be unique.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("Regions must be a list")
    if len(raw) > MAX_REGIONS:
        raise ValueError(f"Up to {MAX_REGIONS} regions per creative")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise ValueError("Each region needs a name and a box")
        label = " ".join(str(r.get("label") or "").split())[:MAX_LABEL]
        if not label:
            label = f"Region {i + 1}"
        try:
            x, y, w, h = (float(r.get(k)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            raise ValueError(f"Region '{label}' has an invalid box") from None
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"Region '{label}' has an invalid box")
        x0, y0 = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        x1, y1 = min(max(x + w, 0.0), 1.0), min(max(y + h, 0.0), 1.0)
        if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
            raise ValueError(f"Region '{label}' is too small")
        key = label.casefold()
        if key in seen:
            raise ValueError(f"Two regions are called '{label}'. Give each one its own name.")
        seen.add(key)
        out.append(
            {
                "label": label,
                "x": round(x0, 5),
                "y": round(y0, 5),
                "w": round(x1 - x0, 5),
                "h": round(y1 - y0, 5),
            }
        )
    return out


# ── Saliency storage ──────────────────────────────────────────


def saliency_to_png(sal: np.ndarray) -> bytes:
    """Store a 0..1 saliency map as an 8-bit greyscale PNG."""
    s = np.nan_to_num(np.asarray(sal, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    s = np.clip(s, 0.0, 1.0)
    buf = io.BytesIO()
    Image.fromarray(np.round(s * 255.0).astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def saliency_from_png(raw: bytes | None) -> np.ndarray | None:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    return img.astype(np.float32) / 255.0


# ── Scoring ───────────────────────────────────────────────────


def gaze_strength(point: dict[str, Any], sal: np.ndarray | None) -> float | None:
    """Strength % of a stored gaze point, as get_gaze_sequence reports it."""
    prob = point.get("prob")
    if isinstance(prob, (int, float)) and math.isfinite(prob):
        return float(prob)
    if sal is None:
        return None
    h, w = sal.shape[:2]
    x = min(max(int(point.get("x", 0)), 0), w - 1)
    y = min(max(int(point.get("y", 0)), 0), h - 1)
    local = sal[max(0, y - 8): min(h, y + 9), max(0, x - 8): min(w, x + 9)].flatten()
    return _calibrated_prob(sal, sal[y, x], local)


def _tier(seen: float) -> str:
    return "HIGH" if seen >= 70 else "MEDIUM" if seen >= 40 else "LOW"


def _box_px(r: dict[str, Any], W: int, H: int) -> tuple[int, int, int, int]:
    x1 = int(round(float(r["x"]) * W))
    y1 = int(round(float(r["y"]) * H))
    x2 = int(round((float(r["x"]) + float(r["w"])) * W))
    y2 = int(round((float(r["y"]) + float(r["h"])) * H))
    x1 = max(0, min(x1, W - 1))
    y1 = max(0, min(y1, H - 1))
    x2 = max(x1 + 1, min(x2, W))
    y2 = max(y1 + 1, min(y2, H))
    return x1, y1, x2, y2


def score_regions(sal_map: np.ndarray, regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score each region on a saved saliency map.

    seen   — chance the region is noticed (same formula as the PDF's AOI table)
    peak   — calibrated peak salience inside the region
    share  — share of all predicted attention on the canvas that falls inside it
    area   — share of the canvas the region covers
    index  — share / area x 100; 100 means it gets attention in line with its size
    """
    sal = np.clip(np.asarray(sal_map, dtype=np.float32), 0.0, 1.0)
    if sal.ndim != 2 or sal.size == 0:
        return []
    H, W = sal.shape
    total = float(sal.sum())
    vals_sorted = np.sort(sal.ravel())
    n_vals = max(len(vals_sorted), 1)
    out: list[dict[str, Any]] = []
    for r in regions or []:
        x1, y1, x2, y2 = _box_px(r, W, H)
        roi = sal[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        mean_sal = float(np.mean(roi))
        seen = (
            0.45 * mean_sal
            + 0.20 * float(np.mean(roi >= 0.35))
            + 0.20 * float(np.mean(roi >= 0.55))
            + 0.15 * float(np.mean(roi >= 0.75))
        ) * 100.0
        seen = float(np.clip(seen, 0.0, 100.0))
        # Same calibration as core._calibrated_prob, with the sort done once.
        peak_val = float(np.max(roi))
        rank = float(np.searchsorted(vals_sorted, peak_val, side="right")) / n_vals
        peak = 0.55 * rank * 100.0 + 0.30 * peak_val * 100.0 + 0.15 * float(np.percentile(roi, 90)) * 100.0
        peak = float(np.clip(peak, 1.0, 98.0))
        share = float(roi.sum()) / total * 100.0 if total > 1e-8 else 0.0
        area = (x2 - x1) * (y2 - y1) / float(W * H) * 100.0
        index = share / area * 100.0 if area > 0 else 0.0
        out.append(
            {
                "label": r["label"],
                "x": r["x"],
                "y": r["y"],
                "w": r["w"],
                "h": r["h"],
                "box": [x1, y1, x2, y2],
                "seen": round(seen, 1),
                "peak": round(peak, 1),
                "share": round(share, 1),
                "area": round(area, 1),
                "index": int(round(index)),
                "tier": _tier(seen),
            }
        )
    return out


def regions_for_pdf(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shape scored regions for core.export_pdf's AOI section."""
    return [
        {
            "label": r["label"],
            "box": tuple(r["box"]),
            "prob": r["seen"],
            "peak": r["peak"],
            "share": r["share"],
            "area": r["area"],
            "index": r["index"],
        }
        for r in scored
    ]


def _ascii(text: str) -> str:
    return _pdf_safe(str(text)).encode("ascii", "replace").decode("ascii")


def draw_regions(img_rgb: np.ndarray, scored: list[dict[str, Any]]) -> np.ndarray:
    """Draw labelled boxes (name and attention share) on an RGB image."""
    out = np.ascontiguousarray(img_rgb.astype(np.uint8).copy())
    H, W = out.shape[:2]
    thick = max(2, int(round(max(H, W) / 400)))
    scale = max(0.45, min(1.2, max(H, W) / 1400))
    for r in scored:
        # Boxes come from the stored fractions so they fit whatever image is drawn on.
        x1, y1, x2, y2 = _box_px(r, W, H) if "x" in r else r["box"]
        color = _TIER_RGB.get(r.get("tier") or "LOW", _TIER_RGB["LOW"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{_ascii(r['label'])}  {r['share']:.0f}%"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
        ty = y1 - 6 if y1 - th - 10 >= 0 else min(H - 2, y1 + th + 10)
        top = ty - th - 6
        cv2.rectangle(out, (x1, top), (min(W - 1, x1 + tw + 10), ty + base), color, -1)
        cv2.putText(
            out, text, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
            (10, 20, 40), max(1, thick - 1), cv2.LINE_AA,
        )
    return out


# ── Compare ───────────────────────────────────────────────────


def build_compare(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank 2-4 variants.

    Each variant: {id, name, runId, clarity, regions: scored regions}.
    Regions are matched across variants by name (case-insensitive). Variants are
    ranked on the total attention share of the regions every variant has, then
    on clarity. With no region common to all, clarity alone decides.
    """
    labels: list[str] = []
    keys: list[str] = []
    for v in variants:
        for r in v.get("regions") or []:
            k = r["label"].casefold()
            if k not in keys:
                keys.append(k)
                labels.append(r["label"])
    by_key = [{r["label"].casefold(): r for r in (v.get("regions") or [])} for v in variants]
    common = [k for k in keys if all(k in m for m in by_key)]

    rows = []
    for k, label in zip(keys, labels):
        values = []
        for m in by_key:
            r = m.get(k)
            values.append(
                None if r is None else {"share": r["share"], "seen": r["seen"], "index": r["index"], "tier": r["tier"]}
            )
        present = [(i, val["share"]) for i, val in enumerate(values) if val is not None]
        best = max((s for _, s in present), default=None)
        rows.append(
            {
                "label": label,
                "inAll": k in common,
                "valuesById": {variants[i]["id"]: val for i, val in enumerate(values)},
                "best": [variants[i]["id"] for i, s in present if best is not None and len(present) > 1 and s == best],
            }
        )

    ranked = []
    for v, m in zip(variants, by_key):
        key_share = round(sum(m[k]["share"] for k in common), 1) if common else None
        strongest = max(v.get("regions") or [], key=lambda r: r["share"], default=None)
        ranked.append(
            {
                **v,
                "keyShare": key_share,
                "strongest": strongest["label"] if strongest else None,
            }
        )
    basis = "regions" if common else "clarity"
    ranked.sort(
        key=lambda v: (
            (v["keyShare"] or 0.0) if basis == "regions" else 0.0,
            float(v.get("clarity") or 0.0),
        ),
        reverse=True,
    )
    for i, v in enumerate(ranked, start=1):
        v["rank"] = i

    close = False
    if len(ranked) >= 2:
        if basis == "regions":
            close = (ranked[0]["keyShare"] or 0) - (ranked[1]["keyShare"] or 0) < CLOSE_CALL_POINTS
        else:
            close = float(ranked[0].get("clarity") or 0) - float(ranked[1].get("clarity") or 0) < CLOSE_CALL_POINTS

    common_labels = [labels[keys.index(k)] for k in common]
    winner = ranked[0] if ranked else None
    if not winner:
        summary = ""
    elif basis == "regions":
        names = ", ".join(common_labels)
        lead = f"{winner['name']} puts the most predicted attention on {names} ({winner['keyShare']:.1f}% of all attention)."
        summary = lead + (" The top two are within 2 points, so treat this as too close to call." if close else "")
    else:
        lead = f"No region is marked on every variant, so the ranking uses clarity. {winner['name']} has the clearest focus."
        summary = lead + (" The top two are within 2 points, so treat this as too close to call." if close else "")

    return {
        "variants": ranked,
        "regions": rows,
        "commonLabels": common_labels,
        "rankBasis": basis,
        "closeCall": close,
        "winnerId": winner["id"] if winner else None,
        "summary": summary,
    }


# ── Compare PDF ───────────────────────────────────────────────


def export_compare_pdf(compare: dict[str, Any], images: dict[str, np.ndarray]) -> bytes | None:
    """Branded PDF for a compare. `images` maps variant id -> heatmap RGB with boxes."""
    if not FPDF_AVAILABLE:
        return None
    variants = compare.get("variants") or []
    rows = compare.get("regions") or []
    n = len(variants)

    pdf = ElasticTreePDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=22)
    pdf.alias_nb_pages()
    content_top = 25.0
    tmp: list[str] = []

    def _save_png(arr: np.ndarray) -> str:
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        f.close()
        Image.fromarray(arr.astype(np.uint8)).save(f.name)
        tmp.append(f.name)
        return f.name

    def new_page() -> None:
        pdf.add_page()
        _pdf_brand_header_banner(pdf)
        pdf.set_xy(12, content_top)

    def heading(title: str, subtitle: str = "") -> None:
        y0 = max(content_top, pdf.get_y())
        pdf.set_xy(12, y0)
        pdf.set_draw_color(200, 208, 224)
        pdf.set_line_width(0.25)
        pdf.line(12, y0, 198, y0)
        pdf.ln(3)
        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(24, 30, 42)
        pdf.cell(0, 7, _pdf_safe(title), ln=True)
        if subtitle:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(96, 106, 122)
            pdf.cell(0, 5, _pdf_safe(subtitle), ln=True)
        pdf.ln(3)

    def body(txt: str) -> None:
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(55, 65, 80)
        pdf.set_x(12)
        pdf.multi_cell(186, 5.6, _pdf_safe(txt), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    def fit(text: str, width: float) -> str:
        t = _pdf_safe(text)
        while t and pdf.get_string_width(t) > width - 2:
            t = t[:-2] + "."
            if len(t) <= 2:
                break
        return t

    def th(w: float, txt: str, last: bool = False) -> None:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(240, 243, 250)
        pdf.set_text_color(45, 55, 72)
        pdf.cell(w, 7, fit(txt, w), border=1, fill=True, ln=1 if last else 0)

    # ── Page 1: summary and ranking ──
    new_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(61, 53, 135)
    pdf.cell(0, 9, _pdf_safe("AI Gaze - Side-by-side Compare"), ln=True)
    pdf.set_x(12)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(96, 106, 122)
    when = datetime.now(timezone.utc).strftime("%d %b %Y  %H:%M UTC")
    pdf.cell(0, 6, _pdf_safe(f"{n} variants  |  {when}"), ln=True)
    pdf.ln(3)
    if compare.get("summary"):
        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(24, 30, 42)
        pdf.multi_cell(186, 6, _pdf_safe(compare["summary"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    heading(
        "Ranking",
        "By attention share on the regions every variant has, then clarity"
        if compare.get("rankBasis") == "regions"
        else "By clarity (no region is marked on every variant)",
    )
    widths = [14, 72, 34, 26, 40]
    pdf.set_x(12)
    th(widths[0], "Rank")
    th(widths[1], "Variant")
    th(widths[2], "Key regions share")
    th(widths[3], "Clarity")
    th(widths[4], "Strongest region", last=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(45, 55, 72)
    for v in variants:
        pdf.set_x(12)
        ks = v.get("keyShare")
        cl = v.get("clarity")
        pdf.set_font("Helvetica", "B" if v["rank"] == 1 else "", 9)
        pdf.cell(widths[0], 6.5, str(v["rank"]), border=1)
        pdf.cell(widths[1], 6.5, fit(v["name"], widths[1]), border=1)
        pdf.cell(widths[2], 6.5, f"{ks:.1f}%" if isinstance(ks, (int, float)) else "-", border=1)
        pdf.cell(widths[3], 6.5, f"{float(cl):.0f}" if isinstance(cl, (int, float)) else "-", border=1)
        pdf.cell(widths[4], 6.5, fit(v.get("strongest") or "-", widths[4]), border=1, ln=1)
    pdf.ln(5)

    if rows:
        heading("Attention share by region", "Share of all predicted attention on the creative. Best per region in bold.")
        label_w = 50.0
        col_w = (186.0 - label_w) / max(n, 1)
        pdf.set_x(12)
        th(label_w, "Region")
        for i, v in enumerate(variants):
            th(col_w, v["name"], last=(i == n - 1))
        for row in rows:
            pdf.set_x(12)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(45, 55, 72)
            pdf.cell(label_w, 6.5, fit(row["label"] + ("" if row["inAll"] else " *"), label_w), border=1)
            for i, v in enumerate(variants):
                val = row["valuesById"].get(v["id"])
                txt = "-" if not val else f"{val['share']:.1f}%  (seen {val['seen']:.0f}%)"
                pdf.set_font("Helvetica", "B" if v["id"] in row["best"] else "", 9)
                pdf.cell(col_w, 6.5, fit(txt, col_w), border=1, ln=1 if i == n - 1 else 0)
        if any(not r["inAll"] for r in rows):
            pdf.set_x(12)
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(96, 106, 122)
            pdf.cell(0, 5, _pdf_safe("* Not marked on every variant, so not used in the ranking."), ln=True)
        pdf.ln(3)

        # Grouped bar chart
        try:
            fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=160)
            labels = [r["label"] for r in rows]
            x = np.arange(len(labels))
            bw = 0.8 / max(n, 1)
            for i, v in enumerate(variants):
                vals = [((r["valuesById"].get(v["id"]) or {}).get("share") or 0.0) for r in rows]
                color = tuple(c / 255 for c in _VARIANT_RGB[i % len(_VARIANT_RGB)])
                ax.bar(x + (i - (n - 1) / 2) * bw, vals, bw * 0.92, label=_pdf_safe(v["name"])[:28], color=color)
            ax.set_xticks(x)
            ax.set_xticklabels([_pdf_safe(lbl)[:18] for lbl in labels], fontsize=8)
            ax.set_ylabel("Attention share (%)", fontsize=8)
            ax.tick_params(axis="y", labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(
                fontsize=7, frameon=False, ncol=min(n, 4),
                loc="lower center", bbox_to_anchor=(0.5, 1.0),
            )
            fig.tight_layout()
            chart = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            chart.close()
            fig.savefig(chart.name)
            plt.close(fig)
            tmp.append(chart.name)
            if pdf.get_y() > 200:
                new_page()
            _wu, hu = _pdf_place_image_fit(pdf, chart.name, 12, 186, pdf.get_y(), 80)
            pdf.set_y(pdf.get_y() + hu + 4)
        except Exception:
            pass

    # ── Page 2: heatmaps side by side ──
    new_page()
    heading("Heatmaps with regions", "Box colour: red = high, amber = medium, blue = low chance of being seen")
    gap = 6.0
    slot_w = (186.0 - gap) / 2.0
    slot_h = 98.0 if n > 2 else 150.0
    y_row = pdf.get_y()
    for start in range(0, n, 2):
        row_h = 0.0
        for col, v in enumerate(variants[start:start + 2]):
            x_slot = 12 + col * (slot_w + gap)
            pdf.set_xy(x_slot, y_row)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(24, 30, 42)
            pdf.cell(slot_w, 5, fit(f"#{v['rank']}  {v['name']}", slot_w), ln=0)
            img = images.get(v["id"])
            if img is not None:
                path = _save_png(img)
                _, used_h = _pdf_place_image_fit(pdf, path, x_slot, slot_w, y_row + 6, slot_h)
                row_h = max(row_h, used_h)
        # Next row starts under the taller image of this row, not a fixed slot.
        y_row += 6 + max(row_h, 20.0) + 10

    # ── Notes ──
    new_page()
    heading("How to read this compare")
    body(
        "Attention share is the part of all predicted attention on the creative that falls inside a region. "
        "Shares across regions add up to less than 100% because attention also lands outside the boxes."
    )
    body(
        "Seen % estimates the chance that a viewer's gaze passes through the region in the first few seconds. "
        "70% and above is high, 40% to 69% is medium, below 40% is low."
    )
    body(
        "Share vs size compares a region's attention share with the space it takes up. 100 means it gets "
        "attention in line with its size; 200 means twice as much."
    )
    body(
        "Regions are matched across variants by name, so give the same element the same name on every variant. "
        "Only regions marked on every variant count towards the ranking. Differences under 2 points are too close to call."
    )
    body(
        "These are model predictions of first-glance attention, not a substitute for a study with real respondents."
    )

    out = pdf.output(dest="S")
    for f in tmp:
        try:
            os.unlink(f)
        except OSError:
            pass
    if isinstance(out, str):
        return bytes(out, "latin-1")
    return bytes(out)
