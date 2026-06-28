"""Generate Figure 3 and Figure 4 for the CAST-MERC paper.

The script intentionally has no NumPy/Matplotlib dependency. The local Windows
Python environment used for this draft has a broken NumPy DLL, so the renderer
uses Pillow only. Figure 3 is generated from the main-text table values. Figure
4 recomputes paired confidence shifts from the saved JSONL prediction files.

Run from the paper directory:

    python scripts/generate_figures_3_4.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PAPER_DIR.parents[1]
PIC_DIR = PAPER_DIR / "pic"

STRICT_RUN = ROOT_DIR / "runs" / "cast_m3net_robust_eta5_seed2026"
DAMP_RUN = ROOT_DIR / "runs" / "cast_m3net_robust_eta5_seed2026_gamma0.3"


COLORS = {
    "ink": "#263238",
    "muted": "#5f6b7a",
    "grid": "#e7ebf1",
    "blue": "#4c78a8",
    "orange": "#f58518",
    "green": "#54a24b",
    "purple": "#b279a2",
    "red": "#e45756",
    "bg": "#ffffff",
}


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT = {
    "title": font(28, True),
    "subtitle": font(22, True),
    "label": font(19),
    "small": font(17),
    "tiny": font(15),
    "bold": font(19, True),
    "big": font(24, True),
}


def text(draw: ImageDraw.ImageDraw, xy: Tuple[float, float], value: str, *, fill: str = "ink", f: str = "label") -> None:
    draw.text((int(xy[0]), int(xy[1])), value, fill=COLORS.get(fill, fill), font=FONT[f])


def line(draw: ImageDraw.ImageDraw, points: Sequence[Tuple[float, float]], fill: str, width: int = 3) -> None:
    draw.line([(int(x), int(y)) for x, y in points], fill=COLORS.get(fill, fill), width=width, joint="curve")


def sx(x: float, xmin: float, xmax: float, left: float, width: float) -> float:
    return left + (x - xmin) / (xmax - xmin) * width


def sy(y: float, ymin: float, ymax: float, top: float, height: float) -> float:
    return top + height - (y - ymin) / (ymax - ymin) * height


def draw_axes(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    xlabel: str,
    ylabel: str,
    *,
    xticks: Sequence[float] = (),
    yticks: Sequence[float] = (),
    xlim: Tuple[float, float] = (0.0, 1.0),
    ylim: Tuple[float, float] = (0.0, 1.0),
    xfmt: str = "{:.1f}",
    yfmt: str = "{:.0f}",
) -> None:
    left, top, width, height = box
    for tick in yticks:
        y = sy(tick, ylim[0], ylim[1], top, height)
        line(draw, [(left, y), (left + width, y)], "grid", width=2)
        text(draw, (left - 46, y - 10), yfmt.format(tick), fill="muted", f="tiny")

    line(draw, [(left, top + height), (left + width, top + height)], "ink", width=3)
    line(draw, [(left, top), (left, top + height)], "ink", width=3)

    for tick in xticks:
        x = sx(tick, xlim[0], xlim[1], left, width)
        line(draw, [(x, top + height), (x, top + height + 8)], "ink", width=2)
        label = xfmt.format(tick)
        text(draw, (x - 28, top + height + 14), label, fill="muted", f="tiny")

    text(draw, (left - 4, top - 48), title, f="subtitle")
    if xlabel:
        text(draw, (left + width / 2 - 150, top + height + 54), xlabel, fill="muted", f="small")
    if ylabel:
        # Pillow rotation support is clunky; use compact horizontal y-label.
        text(draw, (left - 4, top - 22), ylabel, fill="muted", f="tiny")


def draw_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    color: str,
    radius: int = 10,
    *,
    outline: str = "white",
    outline_width: int = 3,
) -> None:
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=COLORS[color],
        outline=COLORS.get(outline, outline),
        width=outline_width,
    )


def clip_polyline_to_box(
    points: Sequence[Tuple[float, float]], box: Tuple[int, int, int, int]
) -> List[Tuple[float, float]]:
    left, top, width, height = box
    right = left + width
    bottom = top + height
    clipped: List[Tuple[float, float]] = []
    for x, y in points:
        clipped.append((min(max(x, left), right), min(max(y, top), bottom)))
    return clipped


def draw_figure3() -> Path:
    img = Image.new("RGB", (1800, 820), COLORS["bg"])
    draw = ImageDraw.Draw(img)

    text(draw, (70, 36), "Figure 3. Clean evaluation hides reliability failures", f="title")

    left_box = (125, 165, 690, 460)
    draw_axes(
        draw,
        left_box,
        "A. Similar clean W-F1, different ECE",
        "Clean W-F1 (%)",
        "Clean ECE (%)",
        xticks=[65.0, 65.5, 66.0, 66.5],
        yticks=[0, 5, 10, 15, 20, 25],
        xlim=(64.8, 66.9),
        ylim=(0, 25),
        xfmt="{:.1f}",
    )

    points = [
        (65.19, 22.12, 0.00, "M3Net", "blue", 14, -26, None),
        (66.19, 19.91, 0.00, "CMERC", "orange", 14, -24, None),
        # CAST strict and CIR-damp have almost identical clean coordinates.
        # Use a small visual dodge so both markers remain visible.
        (66.60, 3.94, -0.045, "CAST strict", "green", -142, -44, "green"),
        (66.60, 3.87, 0.045, "CAST + CIR-damp", "purple", 24, 2, "purple"),
    ]
    for xval, yval, x_dodge, label, color, dx, dy, leader_color in points:
        x = sx(xval + x_dodge, 64.8, 66.9, *left_box[:1], left_box[2])
        y = sy(yval, 0, 25, left_box[1], left_box[3])
        draw_marker(draw, x, y, color)
        if leader_color:
            label_x = x + dx
            label_y = y + dy
            line(
                draw,
                [(x + (8 if dx > 0 else -8), y), (label_x + (0 if dx > 0 else 122), label_y + 16)],
                leader_color,
                width=2,
            )
        text(draw, (x + dx, y + dy), label, fill="ink", f="small")

    right_box = (1030, 165, 590, 460)
    draw_axes(
        draw,
        right_box,
        "B. CIR-damp lowers CIR; W-F1 is unchanged",
        "",
        "Seen CIR (%)",
        yticks=[0, 10, 20, 30, 40, 50],
        ylim=(0, 55),
    )

    bars = [
        ("CAST strict", 44.21, "green"),
        ("CAST + CIR-damp", 38.89, "purple"),
    ]
    bar_width = 138
    for i, (label, value, color) in enumerate(bars):
        x = right_box[0] + 125 + i * 245
        y = sy(value, 0, 55, right_box[1], right_box[3])
        draw.rounded_rectangle(
            (x, y, x + bar_width, right_box[1] + right_box[3]),
            radius=8,
            fill=COLORS[color],
        )
        text(draw, (x + 28, y - 36), f"{value:.1f}%", fill=color, f="big")
        text(draw, (x - 14, right_box[1] + right_box[3] + 18), label, fill="ink", f="small")

    text(draw, (right_box[0] + 98, right_box[1] + 38), "Seen W-F1 stays 55.44% in both rows", fill="green", f="bold")
    text(draw, (right_box[0] + 98, right_box[1] + 72), "Only confidence reporting changes", fill="muted", f="small")

    out = PIC_DIR / "figure3_clean_reliability.png"
    img.save(out)
    return out


def load_jsonl(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            key = f"{row['dialogue_id']}::{row['utterance_id']}"
            rows[key] = row
    return rows


def confidence(row: dict) -> float:
    for key in ("confidence_cal", "confidence", "conf"):
        if key in row:
            return float(row[key])
    probs = row.get("probs") or row.get("prob")
    if probs:
        return float(max(probs))
    raise KeyError(f"No confidence field in row keys: {sorted(row)}")


def paired_deltas(run_dir: Path) -> Tuple[List[float], List[float]]:
    clean = load_jsonl(run_dir / "test_clean.jsonl")
    pert = load_jsonl(run_dir / "test_seen_conflict.jsonl")
    all_deltas: List[float] = []
    unchanged: List[float] = []
    for key, prow in pert.items():
        crow = clean.get(key)
        if crow is None:
            continue
        delta = confidence(prow) - confidence(crow)
        all_deltas.append(delta)
        if int(prow["pred"]) == int(crow["pred"]):
            unchanged.append(delta)
    return all_deltas, unchanged


def positive_rate(values: Sequence[float]) -> float:
    return sum(1 for value in values if value > 0) / float(len(values))


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def histogram(values: Sequence[float], bins: Sequence[float]) -> List[int]:
    counts = [0] * (len(bins) - 1)
    for value in values:
        for i in range(len(bins) - 1):
            if bins[i] <= value < bins[i + 1]:
                counts[i] += 1
                break
        else:
            if value == bins[-1]:
                counts[-1] += 1
    return counts


def draw_figure4() -> Path:
    strict_all, strict_same = paired_deltas(STRICT_RUN)
    damp_all, damp_same = paired_deltas(DAMP_RUN)

    img = Image.new("RGB", (1800, 740), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    text(draw, (70, 34), "Figure 4. Paired confidence shifts reveal conflict-induced overconfidence", f="title")

    left_box = (125, 145, 700, 420)
    bins = [round(-0.35 + i * 0.025, 4) for i in range(29)]
    strict_hist = histogram(strict_all, bins)
    damp_hist = histogram(damp_all, bins)
    ymax = max(strict_hist + damp_hist)
    draw_axes(
        draw,
        left_box,
        "A. All seen-intervention pairs",
        "Delta confidence: perturbed - clean",
        "Count",
        xticks=[-0.3, -0.15, 0.0, 0.15, 0.3],
        yticks=[0, ymax * 0.25, ymax * 0.5, ymax * 0.75, ymax],
        xlim=(-0.35, 0.35),
        ylim=(0, ymax),
        xfmt="{:.2f}",
        yfmt="{:.0f}",
    )

    bin_width_px = left_box[2] / (len(bins) - 1)
    for i, (c1, c2) in enumerate(zip(strict_hist, damp_hist)):
        x = sx(bins[i], -0.35, 0.35, left_box[0], left_box[2])
        y1 = sy(c1, 0, ymax, left_box[1], left_box[3])
        y2 = sy(c2, 0, ymax, left_box[1], left_box[3])
        draw.rectangle((x, y1, x + bin_width_px * 0.45, left_box[1] + left_box[3]), fill=COLORS["green"])
        draw.rectangle((x + bin_width_px * 0.50, y2, x + bin_width_px * 0.95, left_box[1] + left_box[3]), fill=COLORS["purple"])

    zero_x = sx(0, -0.35, 0.35, left_box[0], left_box[2])
    line(draw, [(zero_x, left_box[1]), (zero_x, left_box[1] + left_box[3])], "ink", width=3)
    text(draw, (left_box[0] + 450, left_box[1] + 24), f"Strict: {positive_rate(strict_all)*100:.2f}% > 0", fill="green", f="small")
    text(draw, (left_box[0] + 450, left_box[1] + 52), f"CIR-damp: {positive_rate(damp_all)*100:.2f}% > 0", fill="purple", f="small")

    right_box = (1035, 145, 610, 420)
    draw_axes(
        draw,
        right_box,
        "B. Prediction unchanged subset",
        "Delta confidence for unchanged predictions",
        "CDF",
        xticks=[-0.3, -0.15, 0.0, 0.15, 0.3],
        yticks=[0, 0.25, 0.5, 0.75, 1.0],
        xlim=(-0.35, 0.35),
        ylim=(0, 1),
        xfmt="{:.2f}",
        yfmt="{:.2f}",
    )

    for values, color in ((strict_same, "green"), (damp_same, "purple")):
        ordered = sorted(values)
        pts = []
        for i, value in enumerate(ordered):
            # Clip the CDF to the displayed x-range so the curve does not run
            # outside Panel B when a few shifts exceed the plotted limits.
            if value < -0.35 or value > 0.35:
                continue
            pts.append(
                (
                    sx(value, -0.35, 0.35, right_box[0], right_box[2]),
                    sy((i + 1) / len(ordered), 0, 1, right_box[1], right_box[3]),
                )
            )
        pts = clip_polyline_to_box(pts, right_box)
        for start in range(0, len(pts) - 1, 24):
            line(draw, pts[start : start + 25], color, width=4)

    zero_x = sx(0, -0.35, 0.35, right_box[0], right_box[2])
    line(draw, [(zero_x, right_box[1]), (zero_x, right_box[1] + right_box[3])], "ink", width=3)
    text(draw, (right_box[0] + 230, right_box[1] + 286), f"Strict unchanged: {positive_rate(strict_same)*100:.2f}% > 0", fill="green", f="small")
    text(draw, (right_box[0] + 230, right_box[1] + 318), f"CIR-damp unchanged: {positive_rate(damp_same)*100:.2f}% > 0", fill="purple", f="small")

    stats = {
        "strict_all": {"n": len(strict_all), "positive_rate": positive_rate(strict_all), "median": median(strict_all)},
        "damp_all": {"n": len(damp_all), "positive_rate": positive_rate(damp_all), "median": median(damp_all)},
        "strict_unchanged_prediction": {
            "n": len(strict_same),
            "positive_rate": positive_rate(strict_same),
            "median": median(strict_same),
        },
        "damp_unchanged_prediction": {
            "n": len(damp_same),
            "positive_rate": positive_rate(damp_same),
            "median": median(damp_same),
        },
    }
    (PIC_DIR / "figure4_confidence_shift_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    out = PIC_DIR / "figure4_confidence_shift.png"
    img.save(out)
    print(json.dumps(stats, indent=2))
    return out


def crop_split_figures() -> List[Path]:
    """Crop the two-panel canvases into four standalone paper figures."""
    crops = [
        (
            PIC_DIR / "figure3_clean_reliability.png",
            PIC_DIR / "figure3a_clean_wf1_ece.png",
            (60, 138, 960, 765),
        ),
        (
            PIC_DIR / "figure3_clean_reliability.png",
            PIC_DIR / "figure3b_seen_cir_tradeoff.png",
            (965, 138, 1705, 765),
        ),
        (
            PIC_DIR / "figure4_confidence_shift.png",
            PIC_DIR / "figure4a_confidence_shift_hist.png",
            (60, 118, 905, 705),
        ),
        (
            PIC_DIR / "figure4_confidence_shift.png",
            PIC_DIR / "figure4b_unchanged_confidence_cdf.png",
            (965, 118, 1710, 705),
        ),
    ]
    outputs: List[Path] = []
    for source, target, box in crops:
        with Image.open(source) as img:
            img.crop(box).save(target)
        outputs.append(target)
    return outputs


def main() -> None:
    PIC_DIR.mkdir(parents=True, exist_ok=True)
    fig3 = draw_figure3()
    fig4 = draw_figure4()
    split_figures = crop_split_figures()
    print(f"Wrote {fig3}")
    print(f"Wrote {fig4}")
    for path in split_figures:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
