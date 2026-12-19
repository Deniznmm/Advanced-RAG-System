"""Renders docs/assets/scholarrag-overview.mp4 — an animated overview of the project.

Every frame is drawn with cairo and piped straight into ffmpeg (one MP4 per scene),
then the scenes are joined losslessly. Benchmark numbers are read from the result files.

    pip install cairocffi && python docs/video/make_video.py [--scene N] [--still N:T]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cairocffi as cairo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets"
TMP = Path(os.environ.get("VIDEO_TMP", "/tmp/scholarrag_video"))
W, H, FPS = 1920, 1080, 30

# palette (matches the README banner)
BG0, BG1, BG2 = (0.043, 0.063, 0.125), (0.071, 0.102, 0.227), (0.106, 0.078, 0.275)
INK, INK2, INK3 = (0.93, 0.94, 1.0), (0.70, 0.74, 0.86), (0.50, 0.55, 0.70)
BLUE, VIOLET, PINK = (0.20, 0.55, 0.93), (0.60, 0.53, 0.94), (0.93, 0.50, 0.67)
GREEN, AMBER, CYAN = (0.0, 0.72, 0.58), (0.95, 0.65, 0.0), (0.49, 0.77, 1.0)
SANS, MONO = "Inter", "DejaVu Sans Mono"

NEURAL = json.loads((ROOT / "benchmarks/results_neural/results.json").read_text())
OFFLINE = json.loads((ROOT / "benchmarks/results/results.json").read_text())


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def out_back(x):
    x = clamp(x)
    c1, c3 = 1.4, 2.4
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def prog(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def rgba(c, a=1.0):
    return (*c, a)


def font(ctx, size, weight="regular", mono=False):
    fam = MONO if mono else {"regular": SANS, "medium": "Inter Medium", "semibold": "Inter SemiBold",
                             "bold": "Inter", "black": "Inter ExtraBold"}[weight]
    w = cairo.FONT_WEIGHT_BOLD if weight in ("bold",) else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(fam, cairo.FONT_SLANT_NORMAL, w)
    ctx.set_font_size(size)


def text(ctx, s, x, y, size=28, color=INK, alpha=1.0, weight="regular", align="left", mono=False):
    font(ctx, size, weight, mono)
    ext = ctx.text_extents(s)
    dx = {"left": 0, "center": -ext[4] / 2, "right": -ext[4]}[align]
    ctx.set_source_rgba(*color, alpha)
    ctx.move_to(x + dx, y)
    ctx.show_text(s)
    return ext[4]


def text_width(ctx, s, size, weight="regular", mono=False):
    font(ctx, size, weight, mono)
    return ctx.text_extents(s)[4]


def wrap(ctx, s, width, size, weight="regular"):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        cand = f"{cur} {w_}".strip()
        if text_width(ctx, cand, size, weight) <= width:
            cur = cand
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def card(ctx, x, y, w, h, alpha=1.0, border=None, r=22, fill=0.06, lw=2):
    rrect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(1, 1, 1, fill * alpha)
    ctx.fill_preserve()
    ctx.set_line_width(lw)
    ctx.set_source_rgba(*(border or (1, 1, 1)), (0.85 if border else 0.16) * alpha)
    ctx.stroke()


def gradient_text(ctx, s, x, y, size, alpha=1.0, align="center", weight="black"):
    font(ctx, size, weight)
    ext = ctx.text_extents(s)
    x0 = x - ext[4] / 2 if align == "center" else x
    g = cairo.LinearGradient(x0, 0, x0 + ext[4], 0)
    g.add_color_stop_rgba(0, *CYAN, alpha)
    g.add_color_stop_rgba(0.5, 0.73, 0.65, 1.0, alpha)
    g.add_color_stop_rgba(1, 1.0, 0.62, 0.82, alpha)
    ctx.move_to(x0, y)
    ctx.text_path(s)
    ctx.set_source(g)
    ctx.fill()


def arrow(ctx, x1, y1, x2, y2, color=INK3, alpha=1.0, lw=3, head=14, frac=1.0):
    x2, y2 = x1 + (x2 - x1) * frac, y1 + (y2 - y1) * frac
    ctx.set_source_rgba(*color, alpha)
    ctx.set_line_width(lw)
    ctx.move_to(x1, y1)
    ctx.line_to(x2, y2)
    ctx.stroke()
    if frac > 0.05:
        ang = math.atan2(y2 - y1, x2 - x1)
        ctx.move_to(x2, y2)
        ctx.line_to(x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45))
        ctx.line_to(x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45))
        ctx.close_path()
        ctx.fill()


def glow_dot(ctx, x, y, color, r=9, alpha=1.0):
    g = cairo.RadialGradient(x, y, 0, x, y, r * 4)
    g.add_color_stop_rgba(0, *color, 0.55 * alpha)
    g.add_color_stop_rgba(1, *color, 0)
    ctx.set_source(g)
    ctx.arc(x, y, r * 4, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(*color, alpha)
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.fill()


def header(ctx, t, num, kicker, title):
    a = prog(t, 0.1, 0.7)
    dy = (1 - a) * 20
    text(ctx, f"{num:02d}", 120, 130 + dy, 26, BLUE, a, "bold")
    text(ctx, kicker.upper(), 170, 130 + dy, 22, INK3, a, "semibold")
    text(ctx, title, 120, 200 + dy, 58, INK, a, "bold")


def caption(ctx, t, s, start, color=INK2, y=H - 90, size=30):
    a = prog(t, start, start + 0.6)
    text(ctx, s, W / 2, y + (1 - a) * 12, size, color, a, "medium", "center")


_BG = None


def background():
    global _BG
    if _BG is None:
        _BG = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        c = cairo.Context(_BG)
        g = cairo.LinearGradient(0, 0, W, H)
        g.add_color_stop_rgb(0, *BG0)
        g.add_color_stop_rgb(0.55, *BG1)
        g.add_color_stop_rgb(1, *BG2)
        c.set_source(g)
        c.paint()
        c.set_source_rgba(1, 1, 1, 0.035)
        c.set_line_width(1)
        for x in range(0, W, 48):
            c.move_to(x + 0.5, 0)
            c.line_to(x + 0.5, H)
        for y in range(0, H, 48):
            c.move_to(0, y + 0.5)
            c.line_to(W, y + 0.5)
        c.stroke()
        rg = cairo.RadialGradient(W * 0.82, H * 0.2, 0, W * 0.82, H * 0.2, W * 0.55)
        rg.add_color_stop_rgba(0, 0.42, 0.30, 0.89, 0.30)
        rg.add_color_stop_rgba(1, 0.42, 0.30, 0.89, 0)
        c.set_source(rg)
        c.paint()
    return _BG


# ---------------------------------------------------------------- scenes
def s_title(ctx, t, d):
    a = prog(t, 0.2, 1.2)
    gradient_text(ctx, "ScholarRAG", W / 2, 470 + (1 - a) * 30, 150, a)
    text(ctx, "Advanced Retrieval-Augmented Generation for Scientific Literature", W / 2, 560, 40, INK,
         prog(t, 0.9, 1.6), "medium", "center")
    chips = ["Hybrid search", "Reranking", "Adaptive retrieval", "Paper insights", "Reproducible benchmarks"]
    colors = [BLUE, GREEN, AMBER, PINK, VIOLET]
    widths = [text_width(ctx, c, 26, "semibold") + 56 for c in chips]
    x = W / 2 - (sum(widths) + 20 * (len(chips) - 1)) / 2
    for i, (c, w_, col) in enumerate(zip(chips, widths, colors)):
        ca = prog(t, 1.6 + i * 0.18, 2.2 + i * 0.18)
        y = 650 + (1 - ca) * 20
        card(ctx, x, y, w_, 60, ca, col, r=30, fill=0.05)
        text(ctx, c, x + w_ / 2, y + 39, 26, INK, ca, "semibold", "center")
        x += w_ + 20
    text(ctx, "An end-to-end research assistant that searches papers, compares methods, and knows when to retrieve.",
         W / 2, 820, 28, INK2, prog(t, 3.0, 3.8), "regular", "center")


def s_problem(ctx, t, d):
    header(ctx, t, 1, "The problem", "Why plain RAG is not enough")
    items = [
        ("Retrieves for every question", "Even \u201cWhat is 17 \u00d7 23?\u201d triggers a search: slower, costlier, noisier.", AMBER),
        ("Misses paraphrased questions", "Keyword search fails when the question uses different words than the paper.", BLUE),
        ("Hallucinates without evidence", "When the answer is not in the papers, the model invents one anyway.", PINK),
    ]
    for i, (h, body, col) in enumerate(items):
        a = prog(t, 0.8 + i * 0.7, 1.5 + i * 0.7)
        x, y, w_, h_ = 120 + i * 570, 300 + (1 - a) * 40, 530, 330
        card(ctx, x, y, w_, h_, a, col)
        ctx.set_source_rgba(*col, a)
        ctx.arc(x + 60, y + 70, 22, 0, 2 * math.pi)
        ctx.fill()
        text(ctx, "!", x + 60, y + 81, 30, BG0, a, "bold", "center")
        text(ctx, h, x + 36, y + 150, 34, INK, a, "bold")
        for j, line in enumerate(wrap(ctx, body, w_ - 72, 27)):
            text(ctx, line, x + 36, y + 205 + j * 40, 27, INK2, a)
    a = prog(t, 3.6, 4.4)
    card(ctx, 120, 700, 1680, 120, a, GREEN, fill=0.08)
    text(ctx, "ScholarRAG decides when to retrieve, finds the right passage, reranks it, and cites its sources.",
         W / 2, 772, 34, INK, a, "semibold", "center")


PIPE = [("Query", "user question", INK3), ("Adaptive Router", "retrieve / skip / abstain", AMBER),
        ("Hybrid Search", "BM25 \u2295 dense vectors", BLUE), ("Reranker", "cross-encoder", GREEN),
        ("LLM", "grounded prompt", PINK), ("Answer", "with citations [1][3]", INK3)]


def s_pipeline(ctx, t, d):
    header(ctx, t, 2, "Architecture", "One pipeline, five smart stages")
    # ingestion row
    ia = prog(t, 0.6, 1.3)
    ing = [("PDF \u2192 Markdown", VIOLET), ("arXiv API", VIOLET), ("JSONL corpus", VIOLET)]
    for i, (s, col) in enumerate(ing):
        card(ctx, 140 + i * 300, 300, 270, 80, ia, col, r=18)
        text(ctx, s, 275 + i * 300, 350, 25, INK, ia, "semibold", "center")
    arrow(ctx, 1050, 340, 1140, 340, INK3, ia, frac=prog(t, 1.0, 1.5))
    card(ctx, 1150, 300, 260, 80, ia, VIOLET, r=18)
    text(ctx, "Chunker", 1280, 337, 25, INK, ia, "semibold", "center")
    text(ctx, "5 strategies", 1280, 365, 19, INK2, ia, "regular", "center")
    arrow(ctx, 1420, 340, 1500, 340, INK3, ia, frac=prog(t, 1.3, 1.8))
    card(ctx, 1510, 290, 280, 100, ia, BLUE, r=18)
    text(ctx, "BM25 index", 1650, 330, 24, INK, ia, "semibold", "center")
    text(ctx, "+ vector index", 1650, 365, 24, INK, ia, "semibold", "center")
    text(ctx, "INDEXING", 140, 280, 20, INK3, ia, "semibold")
    text(ctx, "QUERY TIME", 140, 520, 20, INK3, prog(t, 1.8, 2.3), "semibold")
    # query-time pipeline
    bw, gap, y = 240, 48, 560
    x0 = (W - (len(PIPE) * bw + (len(PIPE) - 1) * gap)) / 2
    centers = []
    for i, (name, sub, col) in enumerate(PIPE):
        a = prog(t, 2.0 + i * 0.25, 2.6 + i * 0.25)
        x = x0 + i * (bw + gap)
        centers.append(x + bw / 2)
        card(ctx, x, y + (1 - a) * 20, bw, 120, a, col if col != INK3 else None)
        text(ctx, name, x + bw / 2, y + 55, 28, INK, a, "bold", "center")
        text(ctx, sub, x + bw / 2, y + 92, 19, INK2, a, "regular", "center")
        if i:
            arrow(ctx, x - gap + 6, y + 60, x - 6, y + 60, INK3, a, lw=2, head=10)
    # travelling dot + explanations
    notes = ["", "Is retrieval even needed? Skip it for chit-chat & math; refuse the unknowable.",
             "Keyword (BM25) and semantic (embedding) results fused with Reciprocal Rank Fusion.",
             "A cross-encoder reads query and passage together and re-orders the top 30.",
             "The LLM answers only from the top passages and must cite them.",
             "Every claim is traceable to a paper chunk."]
    tt = (t - 3.4) / 1.85
    if tt > 0:
        n = len(PIPE)
        k = min(int(tt), n - 1)
        frac = tt - k if tt < n - 1 else 1.0
        # dot moves from stage k-1 to stage k during the first 35% of each step, then rests
        if k == 0:
            x = centers[0]
        else:
            m = ease(frac / 0.35)
            x = centers[k - 1] + (centers[k] - centers[k - 1]) * m
        glow_dot(ctx, x, y + 145, CYAN, 10)
        if k >= 1:
            na = clamp((frac - 0.25) / 0.15) * (1 - clamp((frac - 0.92) / 0.08) if tt < n - 1 else 1.0)
            col = PIPE[k][2]
            card(ctx, 260, 780, 1400, 110, na, col, fill=0.07)
            text(ctx, notes[k], W / 2, 845, 30, INK, na, "medium", "center")


def s_router(ctx, t, d):
    header(ctx, t, 3, "Adaptive retrieval", "Knowing when to search \u2014 and when not to")
    rx, ry = 960, 560
    a = prog(t, 0.6, 1.2)
    # router diamond
    ctx.save()
    ctx.translate(rx, ry)
    ctx.rotate(math.pi / 4)
    rrect(ctx, -85, -85, 170, 170, 26)
    ctx.restore()
    ctx.set_source_rgba(*AMBER, 0.12 * a)
    ctx.fill_preserve()
    ctx.set_source_rgba(*AMBER, 0.9 * a)
    ctx.set_line_width(3)
    ctx.stroke()
    text(ctx, "Router", rx, ry - 4, 30, INK, a, "bold", "center")
    text(ctx, "17 signals", rx, ry + 30, 20, INK2, a, "regular", "center")
    outs = [("RETRIEVE", "ground in the papers", GREEN, 380), ("PARAMETRIC", "answer directly, no search", BLUE, 560),
            ("ABSTAIN", "refuse instead of guessing", AMBER, 740)]
    for i, (name, sub, col, oy) in enumerate(outs):
        oa = prog(t, 1.0 + i * 0.2, 1.6 + i * 0.2)
        card(ctx, 1380, oy - 60, 420, 120, oa, col)
        text(ctx, name, 1420, oy - 5, 32, col, oa, "bold")
        text(ctx, sub, 1420, oy + 35, 23, INK2, oa)
        arrow(ctx, rx + 125, ry, 1370, oy, INK3, oa * 0.5, lw=2, head=10)
    qs = [("What reflection tokens does Self-RAG use?", 0), ("What is 17 \u00d7 23?", 1),
          ("What will NVIDIA\u2019s stock price be tomorrow?", 2)]
    for i, (q, target) in enumerate(qs):
        start = 2.0 + i * 1.9
        qa_ = prog(t, start, start + 0.5)
        qy = 380 + i * 180
        card(ctx, 100, qy - 55, 620, 110, qa_, None, r=20)
        lines = wrap(ctx, "\u201c" + q + "\u201d", 560, 26, "medium")
        for j, line in enumerate(lines):
            text(ctx, line, 130, qy + 9 + j * 36 - (len(lines) - 1) * 18, 26, INK, qa_, "medium")
        # dot travelling query -> router -> outcome
        p1, p2 = prog(t, start + 0.5, start + 1.1), prog(t, start + 1.1, start + 1.7)
        if 0 < p1 and p2 < 1:
            if p1 < 1:
                x, y = 720 + (rx - 120 - 720) * p1, qy + (ry - qy) * p1
            else:
                oy = outs[target][3]
                x, y = rx + 120 + (1370 - rx - 120) * p2, ry + (oy - ry) * p2
            glow_dot(ctx, x, y, outs[target][2], 9)
        if p2 >= 1:
            ha = prog(t, start + 1.7, start + 2.0) * (1 - prog(t, start + 2.6, start + 3.0))
            oy = outs[target][3]
            rrect(ctx, 1380, oy - 60, 420, 120, 22)
            ctx.set_source_rgba(*outs[target][2], 0.18 * ha)
            ctx.fill()
    # stats
    rows = {r["name"]: r for r in NEURAL["results"]["router"]}
    lr = next(v for k, v in rows.items() if k.startswith("learned"))
    stats = [(f"{lr['accuracy']:.0%}", "routing accuracy"), (f"{lr['retrieval_calls_saved']:.0%}", "fewer retrieval calls"),
             (f"{lr['f1[retrieve]']:.2f}", "F1 on answerable questions")]
    sa = prog(t, 8.2, 8.9)
    for i, (big, small) in enumerate(stats):
        x = 300 + i * 480
        text(ctx, big, x, 940, 64, CYAN, sa, "bold", "center")
        text(ctx, small, x, 985, 24, INK2, sa, "regular", "center")
    text(ctx, "5-fold cross-validation on 147 labelled queries", W / 2, 1040, 20, INK3, sa, "regular", "center")


def s_hybrid(ctx, t, d):
    header(ctx, t, 4, "Hybrid search", "Keywords + meaning, fused by rank")
    bm = ["P3", "P1", "P7", "P2", "P5"]
    de = ["P2", "P3", "P9", "P1", "P4"]
    k = 60
    scores = {}
    for lst in (bm, de):
        for r, p in enumerate(lst, 1):
            scores[p] = scores.get(p, 0) + 1 / (k + r)
    fused = sorted(scores, key=lambda p: -scores[p])[:5]
    cols = {"P3": GREEN, "P2": GREEN, "P1": GREEN}
    def column(x, title, sub, items, col, a0, vals=None):
        a = prog(t, a0, a0 + 0.6)
        text(ctx, title, x + 190, 320, 32, col, a, "bold", "center")
        text(ctx, sub, x + 190, 356, 21, INK2, a, "regular", "center")
        for i, p in enumerate(items):
            ia = prog(t, a0 + 0.3 + i * 0.12, a0 + 0.7 + i * 0.12)
            y = 390 + i * 92
            card(ctx, x, y, 380, 76, ia, cols.get(p), r=16, lw=2 if p in cols else 1.5)
            text(ctx, f"#{i + 1}", x + 28, y + 49, 24, INK3, ia, "semibold")
            text(ctx, f"passage {p}", x + 90, y + 49, 26, INK, ia, "medium")
            if vals:
                text(ctx, f"{vals[i]:.4f}", x + 352, y + 49, 22, CYAN, ia, "medium", "right", mono=True)
    column(220, "BM25", "exact keyword matching", bm, BLUE, 0.6)
    column(770, "Dense vectors", "semantic similarity", de, VIOLET, 1.2)
    fa = prog(t, 3.0, 3.6)
    arrow(ctx, 1175, 600, 1305, 600, INK3, fa, frac=prog(t, 3.0, 3.5))
    column(1320, "RRF fusion", "robust, no score tuning", fused, GREEN, 3.2, [scores[p] for p in fused])
    ea = prog(t, 4.6, 5.3)
    card(ctx, 520, 880, 880, 90, ea, CYAN, fill=0.05)
    text(ctx, "score(p) = \u03a3  1 / (60 + rank\u1d62(p))", W / 2, 937, 34, INK, ea, "medium", "center", mono=True)
    text(ctx, "Illustrative example \u2014 passages found by both retrievers rise to the top.", W / 2, 1020, 24, INK2,
         prog(t, 5.6, 6.2), "regular", "center")


def bar_chart(ctx, t, x, y, w, rows, start, color, fmt="{:.3f}", vmin=0.0, vmax=1.0, label_w=360, hi=None,
              bar_h=44, gap=20):
    for i, (name, v) in enumerate(rows):
        a = prog(t, start + i * 0.15, start + 0.5 + i * 0.15)
        g = prog(t, start + 0.2 + i * 0.15, start + 1.2 + i * 0.15)
        yy = y + i * (bar_h + gap)
        text(ctx, name, x + label_w - 20, yy + bar_h * 0.68, 24, INK if name == hi else INK2, a,
             "semibold" if name == hi else "regular", "right")
        bw = (w - label_w - 110) * (v - vmin) / (vmax - vmin) * g
        rrect(ctx, x + label_w, yy, max(bw, 1), bar_h, 6)
        ctx.set_source_rgba(*(color if name == hi else (color[0] * 0.6 + 0.15, color[1] * 0.6 + 0.15,
                                                         color[2] * 0.6 + 0.2)), a)
        ctx.fill()
        text(ctx, fmt.format(v * g + vmin * (1 - g) if g < 1 else v), x + label_w + bw + 14, yy + bar_h * 0.68,
             24, INK, a, "semibold" if name == hi else "regular")


def s_rerank(ctx, t, d):
    header(ctx, t, 5, "Reranking", "A second, sharper look at the top 30")
    # bi-encoder vs cross-encoder sketch
    a = prog(t, 0.6, 1.2)
    card(ctx, 120, 290, 720, 300, a)
    text(ctx, "Bi-encoder (first stage)", 160, 345, 28, BLUE, a, "bold")
    for i, lab in enumerate(["query", "passage"]):
        bx = 180 + i * 330
        card(ctx, bx, 380, 250, 60, a, BLUE, r=14)
        text(ctx, lab, bx + 125, 419, 24, INK, a, "medium", "center")
        arrow(ctx, bx + 125, 445, bx + 125, 495, INK3, a, lw=2, head=9)
        text(ctx, "vector", bx + 125, 530, 22, INK2, a, "regular", "center")
    text(ctx, "fast \u00b7 encoded separately", 160, 570, 22, INK3, a)
    b = prog(t, 1.4, 2.0)
    card(ctx, 1080, 290, 720, 300, b, GREEN)
    text(ctx, "Cross-encoder (reranker)", 1120, 345, 28, GREEN, b, "bold")
    card(ctx, 1140, 380, 580, 60, b, GREEN, r=14)
    text(ctx, "[ query  \u00d7  passage ]  read together", 1430, 419, 24, INK, b, "medium", "center")
    arrow(ctx, 1430, 445, 1430, 495, INK3, b, lw=2, head=9)
    text(ctx, "relevance score", 1430, 530, 22, INK2, b, "regular", "center")
    text(ctx, "precise \u00b7 full attention between words", 1120, 570, 22, INK3, b)
    arrow(ctx, 860, 440, 1060, 440, INK3, b, frac=prog(t, 1.2, 1.8))
    text(ctx, "top 30", 960, 420, 22, INK2, b, "medium", "center")
    rows = {r["name"]: r for r in NEURAL["results"]["rerankers"] if r.get("status") == "ok"}
    order = [("none", "no reranker"), ("lexical", "lexical (offline)"), ("ce:ms-marco-minilm-l6", "MiniLM-L6"),
             ("ce:bge-reranker-v2-m3", "bge-reranker-v2-m3"),
             ("ce:gte-reranker-modernbert-base", "gte-reranker-ModernBERT")]
    data = [(lab, rows[k]["passage_mrr@10"]) for k, lab in order if k in rows]
    ca = prog(t, 3.0, 3.6)
    text(ctx, "Passage-level MRR@10 (higher is better)", 120, 680, 26, INK2, ca, "medium")
    bar_chart(ctx, t, 120, 710, 1100, data, 3.2, GREEN, vmin=0.85, vmax=1.0, hi="gte-reranker-ModernBERT",
              bar_h=38, gap=14)
    sa = prog(t, 5.6, 6.3)
    best = rows["ce:gte-reranker-modernbert-base"]
    text(ctx, f"{best['evidence@1']:.0%}", 1540, 840, 88, CYAN, sa, "bold", "center")
    text(ctx, "of questions get the answer", 1540, 890, 24, INK2, sa, "regular", "center")
    text(ctx, "passage at rank #1", 1540, 924, 24, INK2, sa, "regular", "center")
    text(ctx, "(vs. 86% without reranking, p = 0.017)", 1540, 968, 20, INK3, sa, "regular", "center")


def s_research(ctx, t, d):
    header(ctx, t, 6, "Research assistant", "From papers to structured insight")
    a = prog(t, 0.5, 1.1)
    card(ctx, 120, 300, 470, 420, a, PINK)
    text(ctx, "PAPER", 160, 350, 20, INK3, a, "semibold")
    for j, line in enumerate(["Self-RAG: Learning to", "Retrieve, Generate, and", "Critique through", "Self-Reflection"]):
        text(ctx, line, 160, 400 + j * 44, 32, INK, a, "bold")
    text(ctx, "Asai et al. \u00b7 ICLR 2024", 160, 610, 24, INK2, a)
    for j in range(3):
        rrect(ctx, 160, 640 + j * 22, 390 - j * 70, 8, 4)
        ctx.set_source_rgba(1, 1, 1, 0.10 * a)
        ctx.fill()
    fields = [("Methods", "Self-RAG \u00b7 ISREL \u00b7 ISSUP reflection tokens", BLUE),
              ("Datasets", "PopQA \u00b7 TriviaQA \u00b7 PubHealth \u00b7 ARC-Challenge", VIOLET),
              ("Metrics", "FactScore \u00b7 citation precision \u00b7 citation recall", GREEN),
              ("Limitations", "Needs a critic model and reflection-annotated training data", AMBER)]
    for i, (name, val, col) in enumerate(fields):
        fa = prog(t, 1.4 + i * 0.45, 2.0 + i * 0.45)
        y = 300 + i * 108
        arrow(ctx, 600, 510, 700, y + 45, INK3, fa * 0.6, lw=2, head=9, frac=fa)
        card(ctx, 710, y, 1090, 90, fa, col, r=18)
        text(ctx, name, 745, y + 56, 27, col, fa, "bold")
        text(ctx, val, 945, y + 56, 26, INK, fa, "medium")
    ta = prog(t, 4.4, 5.0)
    text(ctx, "\u2026then compare many papers side by side:", 120, 800, 28, INK2, ta, "medium")
    cols = ["Paper", "Methods", "Datasets", "Metrics"]
    xs = [120, 640, 1000, 1420]
    rows = [("Self-RAG (2024)", "Self-RAG, ISREL", "PopQA, PubHealth", "FactScore"),
            ("Adaptive-RAG (2024)", "complexity classifier", "NQ, TriviaQA", "EM, F1"),
            ("CRAG (2024)", "retrieval evaluator", "PopQA, Biography", "accuracy"),
            ("FLARE (2023)", "active retrieval", "StrategyQA, ASQA", "EM, ROUGE")]
    for c, x in zip(cols, xs):
        text(ctx, c.upper(), x, 850, 19, INK3, ta, "semibold")
    for i, r in enumerate(rows):
        ra = prog(t, 5.0 + i * 0.25, 5.5 + i * 0.25)
        y = 875 + i * 46
        rrect(ctx, 105, y, 1710, 40, 8)
        ctx.set_source_rgba(1, 1, 1, (0.05 if i % 2 == 0 else 0.02) * ra)
        ctx.fill()
        for j, (cell, x) in enumerate(zip(r, xs)):
            text(ctx, cell, x, y + 28, 23, INK if j == 0 else INK2, ra, "semibold" if j == 0 else "regular")


def s_benchmark(ctx, t, d):
    header(ctx, t, 7, "Benchmark", "Every component, measured")
    counts = [("8", "chunking strategies", VIOLET), ("7", "embedding models", BLUE), ("5", "vector databases", CYAN),
              ("6", "rerankers", GREEN)]
    for i, (n, lab, col) in enumerate(counts):
        a = prog(t, 0.5 + i * 0.2, 1.1 + i * 0.2)
        x = 120 + i * 430
        card(ctx, x, 280, 400, 150, a, col)
        text(ctx, n, x + 40, 380, 80, col, a, "bold")
        text(ctx, lab, x + 120, 368, 28, INK, a, "medium")
    rows = {r["name"]: r for r in NEURAL["results"]["embeddings"] if r.get("status") == "ok"}
    names = [("st:all-minilm-l6-v2", "all-MiniLM-L6-v2"), ("st:bge-small-en-v1.5", "bge-small-en-v1.5"),
             ("st:e5-large-v2", "e5-large-v2"), ("st:gte-modernbert-base", "gte-ModernBERT"),
             ("st:bge-m3", "BGE-M3"), ("st:qwen3-embedding-0.6b", "Qwen3-Embedding-0.6B")]
    data = [(lab, rows[k]["ndcg@10"]) for k, lab in names if k in rows]
    ca = prog(t, 2.0, 2.6)
    text(ctx, "Embedding models \u2014 nDCG@10 (axis from 0.85)", 120, 510, 26, INK2, ca, "medium")
    bar_chart(ctx, t, 120, 540, 1060, data, 2.2, BLUE, vmin=0.85, vmax=1.0, label_w=330,
              hi="Qwen3-Embedding-0.6B", bar_h=40, gap=16)
    vs = {r["name"]: r for r in OFFLINE["results"]["vector_stores"] if r.get("status") == "ok"}
    ma = prog(t, 4.2, 4.8)
    card(ctx, 1260, 500, 540, 400, ma)
    text(ctx, "Vector DB query latency", 1300, 555, 26, INK, ma, "bold")
    for i, k in enumerate(["faiss-flat", "faiss-hnsw", "qdrant", "chroma"]):
        if k in vs:
            ia = prog(t, 4.6 + i * 0.15, 5.0 + i * 0.15)
            text(ctx, k, 1300, 620 + i * 60, 25, INK2, ia)
            text(ctx, f"{vs[k]['query_p50_ms']:.3f} ms", 1760, 620 + i * 60, 25, CYAN, ia, "semibold", "right",
                 mono=True)
    text(ctx, "identical neighbours,", 1300, 850, 22, INK3, ma)
    text(ctx, "~170\u00d7 latency spread", 1300, 880, 22, INK3, ma)
    caption(ctx, t, "Paired permutation tests \u00b7 lexical vs. paraphrased queries \u00b7 skipped models reported, never hidden",
            6.0, INK2, 1010, 26)


TERM = [("$ ", "pip install -e \".[all]\""),
        ("$ ", "scholarrag ask \"Where should the most relevant passage go in a long prompt?\""),
        ("", "RETRIEVE \u00b7 confidence 0.90"),
        ("", "Performance follows a U-shaped curve: models are best when relevant"),
        ("", "information is at the beginning or end of the context [2]"),
        ("", "\u2605 [2] Lost in the Middle: How Language Models Use Long Contexts"),
        ("$ ", "scholarrag benchmark        # reproduces every table in ~10 s")]


def s_stack(ctx, t, d):
    header(ctx, t, 8, "Use it", "CLI \u00b7 REST API \u00b7 Web UI \u00b7 Docker")
    a = prog(t, 0.4, 1.0)
    card(ctx, 120, 280, 1680, 470, a, None, r=18, fill=0.10)
    for i, col in enumerate([(1, 0.37, 0.34), (1, 0.74, 0.18), (0.16, 0.79, 0.25)]):
        ctx.set_source_rgba(*col, a)
        ctx.arc(160 + i * 32, 315, 9, 0, 2 * math.pi)
        ctx.fill()
    chars_per_sec, tline = 55, 0.9
    for i, (prompt, body) in enumerate(TERM):
        y = 390 + i * 50
        is_cmd = prompt == "$ "
        dur = len(body) / chars_per_sec if is_cmd else 0.25
        n = int(clamp((t - tline) / dur) * len(body)) if dur else len(body)
        if t >= tline:
            col = GREEN if body.startswith("RETRIEVE") else (AMBER if body.startswith("\u2605") else INK2)
            if is_cmd:
                text(ctx, prompt, 165, y, 26, PINK, 1, mono=True)
                text(ctx, body[:n], 205, y, 26, INK, 1, mono=True)
            else:
                text(ctx, body, 165, y, 26, col, clamp((t - tline) / 0.25), "semibold" if col == GREEN else "regular",
                     mono=True)
        tline += dur + (0.35 if is_cmd else 0.15)
    chips = ["FastAPI", "Streamlit", "Docker Compose", "Qdrant", "FAISS", "Chroma", "Ollama", "OpenAI / Anthropic",
             "Sentence-Transformers", "GitHub Actions CI"]
    x, y = 120, 800
    for i, c in enumerate(chips):
        ca = prog(t, 6.5 + i * 0.1, 7.0 + i * 0.1)
        w_ = text_width(ctx, c, 24, "semibold") + 44
        if x + w_ > 1800:
            x, y = 120, y + 76
        card(ctx, x, y, w_, 56, ca, None, r=28, fill=0.07)
        text(ctx, c, x + w_ / 2, y + 36, 24, INK, ca, "semibold", "center")
        x += w_ + 16


def s_outro(ctx, t, d):
    a = prog(t, 0.2, 1.0)
    gradient_text(ctx, "ScholarRAG", W / 2, 430, 120, a)
    text(ctx, "Search papers \u00b7 compare methods \u00b7 retrieve only when it helps \u00b7 cite everything", W / 2, 510,
         32, INK2, prog(t, 0.6, 1.3), "regular", "center")
    b = prog(t, 1.2, 1.9)
    w_ = text_width(ctx, "github.com/Deniznmm/Advanced-RAG-System", 40, "semibold") + 80
    card(ctx, W / 2 - w_ / 2, 590, w_, 90, b, BLUE, r=45, fill=0.08)
    text(ctx, "github.com/Deniznmm/Advanced-RAG-System", W / 2, 648, 40, INK, b, "semibold", "center")
    c = prog(t, 2.0, 2.7)
    text(ctx, "Deniz NoorMohammadzadehMaleki", W / 2, 790, 34, INK, c, "bold", "center")
    text(ctx, "LLM / AI Engineer \u00b7 MIT License", W / 2, 835, 26, INK3, c, "regular", "center")


SCENES = [(s_title, 6.0), (s_problem, 8.0), (s_pipeline, 14.0), (s_router, 11.0), (s_hybrid, 9.0),
          (s_rerank, 9.5), (s_research, 9.0), (s_benchmark, 9.0), (s_stack, 10.0), (s_outro, 5.5)]
FADE = 0.45


def draw_frame(fn, t, d):
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_surface(background())
    ctx.paint()
    ctx.push_group()
    fn(ctx, t, d)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(clamp(min(t / FADE, (d - t) / FADE)))
    return surf


def render_scene(i):
    fn, d = SCENES[i]
    TMP.mkdir(parents=True, exist_ok=True)
    tmp, final = TMP / f"scene{i:02d}.tmp.mp4", TMP / f"scene{i:02d}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt",
           "yuv420p", "-r", str(FPS), str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(int(round(d * FPS))):
        surf = draw_frame(fn, f / FPS, d)
        p.stdin.write(bytes(surf.get_data()))
    p.stdin.close()
    if p.wait() != 0:
        sys.exit(f"ffmpeg failed on scene {i}")
    tmp.rename(final)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, action="append")
    ap.add_argument("--still", action="append", help="scene:time -> PNG")
    ap.add_argument("--concat", action="store_true")
    args = ap.parse_args()
    if args.still:
        for s in args.still:
            i, tt = s.split(":")
            fn, d = SCENES[int(i)]
            draw_frame(fn, float(tt), d).write_to_png(str(TMP / f"still_{i}_{tt}.png"))
        return
    if args.concat:
        lst = TMP / "list.txt"
        lst.write_text("".join(f"file '{TMP / f'scene{i:02d}.mp4'}'\n" for i in range(len(SCENES))))
        OUT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c", "copy", "-movflags", "+faststart", str(TMP / "video_only.mp4")], check=True)
        return
    for i in args.scene or range(len(SCENES)):
        render_scene(i)


if __name__ == "__main__":
    main()


def soundtrack(path, seconds, sr=44100):
    """Soft ambient pad (Am - F - C - G), synthesised so the video carries no third-party audio."""
    import wave

    import numpy as np

    t = np.arange(int(seconds * sr)) / sr
    chords = [[57, 60, 64, 69], [53, 57, 60, 65], [48, 55, 60, 64], [55, 59, 62, 67]]
    seg = 5.0
    out = np.zeros_like(t)
    for k in range(int(seconds / seg) + 1):
        notes = chords[k % 4]
        s0 = k * seg
        env = np.clip((t - s0 + 1.5) / 2.0, 0, 1) * np.clip((s0 + seg + 1.5 - t) / 2.0, 0, 1)
        env = np.sin(env * np.pi / 2) ** 2
        mask = env > 0
        for j, n in enumerate(notes):
            f = 440 * 2 ** ((n - 69) / 12)
            ph = 2 * np.pi * f * t[mask]
            vib = 1 + 0.002 * np.sin(2 * np.pi * 0.3 * t[mask] + j)
            out[mask] += env[mask] * (np.sin(ph * vib) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)) / (j + 2)
        bass = 440 * 2 ** ((notes[0] - 12 - 69) / 12)
        out[mask] += 0.5 * env[mask] * np.sin(2 * np.pi * bass * t[mask])
    fade = np.clip(t / 2.5, 0, 1) * np.clip((seconds - t) / 3.0, 0, 1)
    out = out * fade
    out = 0.22 * out / np.abs(out).max()
    stereo = np.stack([out, np.roll(out, int(0.012 * sr))], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
