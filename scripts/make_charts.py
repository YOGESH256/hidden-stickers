"""Draw the charts in docs/JOURNEY.md, as SVG pictures, from the numbers measured in December 2026.

    python scripts/make_charts.py

No plotting library is needed: each chart is written out as plain SVG. Every number here was
printed by a script in this repository; the comment above each chart names it.

One colour means one finder in every chart:
    blue    our own finder          light blue   an attempt to improve our own finder
    orange  D-FINE nano             aqua         Florence-2, the big teacher
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
INK, SOFT, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
OURS, TRIED, DFINE, TEACHER, PLAIN = "#257de0", "#84b9f3", "#f47230", "#00b894", "#b4b4b4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'
WIDE = 820


def text(x, y, words, size=12, colour=INK, anchor="start", weight="normal") -> str:
    words = str(words).replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{colour}" text-anchor="{anchor}" font-weight="{weight}" {FONT}>{words}</text>'


def bar(x, y, length, thick, colour) -> str:
    """A bar that starts square on the baseline and ends rounded."""
    r = min(4, length / 2)
    if length <= 0.5:
        return ""
    return f'<path d="M{x:.1f},{y:.1f} h{length - r:.1f} a{r},{r} 0 0 1 {r},{r} v{thick - 2 * r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{length - r:.1f} z" fill="{colour}"/>'


def chart(name, title, subtitle, rows, series=None, unit="%", most=100.0, ticks=(0, 25, 50, 75, 100), note="", mark=None, label_wide=None) -> None:
    """Horizontal bars. rows: [(name, [values], [colours])]; one value a row, or one per series.

    series: [(name, colour)] for the key. mark: (value, words) draws a dashed line across the plot.
    """
    many = max(len(values) for _, values, _ in rows)
    thick, gap = (18, 0) if many == 1 else (13, 2)
    pitch = many * thick + (many - 1) * gap + 14
    left = label_wide or min(330, 14 + max(len(name) for name, _, _ in rows) * 6.6)
    right, top = 64, 62 + (24 if series else 0)
    plot = WIDE - left - right
    tall = top + len(rows) * pitch + 34 + (18 * (note.count("\n") + 1) if note else 0)
    scale = plot / most
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDE}" height="{tall}" viewBox="0 0 {WIDE} {tall}" role="img" aria-label="{title}">',
             f'<rect width="{WIDE}" height="{tall}" fill="{SURFACE}"/>', text(14, 26, title, 15, weight="600"), text(14, 45, subtitle, 12, SOFT)]
    if series:
        x = 14
        for label, colour in series:
            parts += [f'<rect x="{x}" y="{58}" width="11" height="11" rx="2" fill="{colour}"/>', text(x + 16, 68, label, 12, SOFT)]
            x += 16 + len(label) * 6.5 + 22
    bottom = top + len(rows) * pitch
    for tick in ticks:
        gx = left + tick * scale
        parts += [f'<line x1="{gx:.1f}" y1="{top - 4}" x2="{gx:.1f}" y2="{bottom}" stroke="{AXIS if tick == 0 else GRID}" stroke-width="1"/>',
                  text(gx, bottom + 16, f"{tick:g}{unit}", 11, SOFT, "middle")]
    for n, (label, values, colours) in enumerate(rows):
        y = top + n * pitch + 5
        parts.append(text(left - 10, y + (many * thick + (many - 1) * gap) / 2 + 4, label, 12, INK, "end"))
        for k, (value, colour) in enumerate(zip(values, colours)):
            if value is None:
                continue
            by = y + k * (thick + gap)
            parts += [bar(left, by, value * scale, thick, colour), text(left + value * scale + 6, by + thick / 2 + 4, f"{value:g}{unit}", 12 if many == 1 else 11, INK)]
    if mark:
        mx = left + mark[0] * scale
        parts += [f'<line x1="{mx:.1f}" y1="{top - 4}" x2="{mx:.1f}" y2="{bottom}" stroke="{SOFT}" stroke-width="1.5" stroke-dasharray="6 4"/>', text(mx + 5, top - 8, mark[1], 11, SOFT)]
    for k, line in enumerate(note.split("\n") if note else []):
        parts.append(text(14, bottom + 40 + 16 * k, line, 11, SOFT))
    parts.append("</svg>")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text("\n".join(p for p in parts if p) + "\n")


def main() -> None:
    # finder/exam_own.py, scripts/diagnostics/fit_or_not.py, reference_finder.py and the teacher's saved boxes: "its 5 surest boxes a photo".
    chart("1_finders_compared", "How many things each finder finds in photos it has never seen",
          "500 exam photos, 1,838 sticker-size things. A thing counts as found when one of the finder's 5 surest boxes fits it.",
          [("Our own finder (in the app until Dec 2026)", [52], [OURS]), ("  taught on 3 times more photos (29,000)", [54], [TRIED]), ("  shown a larger picture, 320 px (short trial)", [48], [TRIED]),
           ("  eyes borrowed from EfficientNet-B0 (ImageNet)", [53], [TRIED]), ("D-FINE nano, ready-made, half the size of ours", [74], [DFINE]), ("Florence-2, the big teacher (60 times larger)", [83], [TEACHER])],
          series=[("our own finder", OURS), ("attempts to improve it", TRIED), ("D-FINE nano", DFINE), ("Florence-2", TEACHER)],
          note="Florence-2 gives no sureness, so its row counts all its boxes (5.1 a photo). Florence-2's eyes copied into our finder: 45% at the pass mark (next chart).")

    # The same exam at each finder's own pass mark of 0.3 (finder/exam_own.py; README for the earliest rounds).
    chart("2_every_attempt", "Every version of the finder, at the pass mark the app used",
          "Same 500 exam photos. A thing counts as found when a box the finder is at least 0.3 sure of fits it. In the order they were made.",
          [("Round 1: 4,065 photos", [43], [TRIED]), ("Round 2: 9,065 photos", [47], [TRIED]), ("Round 3: faces added (the app's finder)", [45], [OURS]), ("Colab run 1: 29,000 photos, 30 passes", [46], [TRIED]),
           ("Colab run 2: Florence-2's way of seeing copied", [45], [TRIED]), ("A larger picture, 320 px (4-pass trial)", [34], [TRIED]), ("Eyes borrowed from EfficientNet-B0", [43], [TRIED]),
           ("D-FINE nano, as downloaded", [88], [DFINE])],
          series=[("the app's finder", OURS), ("other versions of our finder", TRIED), ("D-FINE nano", DFINE)],
          note="Seven versions of our own finder land between 34% and 47%. More photos, a teacher's eyes, a bigger picture and borrowed eyes all left it there.")

    # finder/probe.py on Colab (colab/eyes_check.ipynb): frozen eyes, one small answer layer trained on top of each.
    chart("3_whose_eyes", "Whose eyes know where things are?",
          "Each model's eyes are frozen and the same small answer layer is trained on top. Found with the 5 surest boxes, 500 exam photos.",
          [("Our finder's deepest layer (14 x 14 squares)", [37], [OURS]), ("Our finder, one layer up (28 x 28 squares)", [49], [OURS]), ("DINOv2 small (14 x 14)", [40], [PLAIN]), ("Florence-2 (14 x 14)", [55], [TEACHER])],
          series=[("our own finder", OURS), ("DINOv2 small", PLAIN), ("Florence-2", TEACHER)], mark=(47, "DINOv2 had to reach 47% to be worth copying"),
          note="Florence-2's eyes hold much more of the 'where'. Yet copying them into our finder (Colab run 2) found nothing more: the eyes were not what held it back.")

    # scripts/diagnostics/fit_or_not.py and finder/exam_own.py --seen.
    chart("4_learned_or_not", "Has the finder learned its own lessons?",
          "Found with the 5 surest boxes: on 500 photos the finder was trained on, and on the 500 exam photos it never saw.",
          [("Our finder (about 100 passes over its photos)", [61, 52], ["#1b64be", "#84b9f3"]), ("Colab run 1 (3 times more photos, 30 passes)", [59, 54], ["#1b64be", "#84b9f3"]),
           ("Borrowed eyes (10 passes)", [52, 52], ["#1b64be", "#84b9f3"]), ("D-FINE nano, on the exam, for scale", [None, 74], ["#1b64be", DFINE])],
          series=[("photos it was trained on", "#1b64be"), ("exam photos, never seen", "#84b9f3"), ("D-FINE nano", DFINE)],
          note="Even on photos it studied a hundred times our finder finds 6 in 10. Yet it can learn 200 photos by heart (63% to 98% in 30 passes):\nthe model can learn; the way it was taught, and how little, held it back.")

    # scripts/diagnostics/where_weak.py and chain_dfine.py: the chain up to the cut-out, 999 real things in the exam photos.
    two = [("our own finder", OURS), ("D-FINE nano", DFINE)]
    chart("5_chain", "What happens to 100 real things in a photo",
          "The whole chain up to the cut-out, on 999 sticker-size things in the 500 exam photos. Same cutter for both finders.",
          [("Become a good sticker", [61, 84], [OURS, DFINE]), ("Never get a box", [24, 7], [OURS, DFINE]), ("Get a box, but a bad cut-out", [16, 11], [OURS, DFINE]), ("Stickers that match no real thing (junk)", [44, 23], [OURS, DFINE])],
          series=two, note="A good sticker: its outline overlaps the thing's true outline by half or more. Junk is a share of the stickers made, not of the things.")

    # scripts/diagnostics/app_chain.py: after judging, removing repeats and picking the gold row.
    chart("6_whole_app", "The whole app, as the browser runs it",
          "After the judge, with repeats removed. 999 things in the 500 exam photos. D-FINE nano with the settings the app now uses.",
          [("Things with a good sticker on the sheet", [63.1, 79.4], [OURS, DFINE]), ("Junk among the stickers on the sheet", [50.7, 23.3], [OURS, DFINE]),
           ("Things with a good sticker in the gold row", [37.5, 47.0], [OURS, DFINE]), ("Junk in the gold row", [30.1, 14.8], [OURS, DFINE])],
          series=two, note="'Our own finder' here includes the size-filter fix, which the app before December did not have (about 3 points lower without it).\nThe old app's junk is overstated: its 'other thing' stickers have no true outline to be marked against.")

    # scripts/diagnostics/trace_cut.py.
    chart("7_lost_where", "Boxed, but no good sticker: where 161 things were lost",
          "Our own finder and cutter, 999 things in the exam photos. 731 got a box, 570 of those a good sticker, 161 did not.",
          [("The cutter failed on the finder's rough box (fine on an exact one)", [66], [OURS]), ("A right box was thrown away for being a few pixels 'too small'", [53], [OURS]),
           ("The cutter failed even on an exact box", [40], [OURS]), ("The tidy-up spoiled a good cut-out", [2], [OURS])],
          unit="", most=80, ticks=(0, 20, 40, 60, 80), note="The second row was a flaw in our own code: the size limit was meant for the thing, but was applied to the finder's box. Now fixed.")

    # scripts/diagnostics/box_errors.py.
    chart("8_boxes", "How well the boxes fit",
          "Each side of a finder's box against the true side, as a share of the thing's size. Things boxed in the 500 exam photos.",
          [("Typical error of a side", [5.3, 1.1], [OURS, DFINE]), ("Spread of the errors", [12.4, 6.9], [OURS, DFINE]), ("Boxes cutting more than a tenth into the thing", [54, 11], [OURS, DFINE]),
           ("Part of the thing outside the cutter's view", [5.2, 0.6], [OURS, DFINE])],
          series=two, most=60, ticks=(0, 15, 30, 45, 60), note="Tighter boxes are why the same cutter makes more good cut-outs behind D-FINE nano.")

    # scripts/diagnostics/dfine_browser/app_time.py: headless Chrome on an M1 laptop, WASM, 4 threads.
    chart("9_speed", "Time per photo in the browser",
          "Middle of 20 test photos, headless Chrome on an M1 laptop, ONNX Runtime Web with 4 threads. The download stays about 56 MB.",
          [("Finding", [592, 112], [OURS, DFINE]), ("The whole run: find, cut, judge, finish, save", [1211, 597], [OURS, DFINE])],
          series=[("our own finder, five looks at 224 px", OURS), ("D-FINE nano, one look at 640 px, and YuNet", DFINE)], unit=" ms", most=1400, ticks=(0, 350, 700, 1050, 1400))

    # scripts/diagnostics/app_chain.py, the rows with "judge x sureness".
    chart("10_pass_mark", "How sure must D-FINE nano be? The trade-off",
          "The whole app on the 999 exam things, by D-FINE nano's pass mark. The app uses 0.4.",
          [("Pass mark 0.3", [85.2, 31.1], [DFINE, PLAIN]), ("Pass mark 0.4", [82.4, 24.5], [DFINE, PLAIN]), ("Pass mark 0.5", [79.1, 19.7], [DFINE, PLAIN])],
          series=[("things with a good sticker", DFINE), ("junk among the stickers", PLAIN)],
          note="Without the rule that drops a box inside a surer box of the same kind. With that rule, at 0.4: 79.4% good, 23.3% junk (it fixed doubled people, at a cost).")

    # scripts/diagnostics/dfine_new_kind.py: 50 photos taught by heart, 129 faces, 460 COCO boxes.
    chart("11_new_kind", "Can D-FINE nano learn a new kind? A first check",
          "An 81st kind, 'face', taught on 50 photos by heart, with more or less of the model free to change. 25 short passes each.",
          [("Before any teaching", [0, 74], ["#c9541a", "#f8b99a"]), ("Only the new 'face' row free", [0, 74], ["#c9541a", "#f8b99a"]), ("The eyes frozen", [56, 92], ["#c9541a", "#f8b99a"]),
           ("Everything free, the eyes in small steps", [73, 96], ["#c9541a", "#f8b99a"]), ("Everything free", [91, 98], ["#c9541a", "#f8b99a"])],
          series=[("faces boxed (of 129)", "#c9541a"), ("COCO's own boxes found, the 80 kinds (of 460)", "#f8b99a")],
          note="It learns faces and keeps the 80 kinds, when both are taught together. This proves the tools work; it says nothing yet about new photos.")
    print("written:", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
