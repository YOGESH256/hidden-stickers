# Diagnostics

One-off checks written while working out why our own finder stays at about half of
the things in the exam photos. Run from the repository's root:

    PYTHONPATH=. python scripts/diagnostics/<name>.py

| Script | Question |
|---|---|
| `leak_check.py` | Are the 500 exam photos in any list a model learned from? |
| `oracle_format.py` | If the finder's answer were perfect, would reading it off give back every box? |
| `memorise.py` | Can the finder learn 200 photos by heart? |
| `fit_or_not.py` | How does each finder do on photos it was trained on, against photos it never saw? |
| `box_by_size.py` | Per size of thing: is it pointed at, and is its box good? |
| `exam_bigger.py` | The live finder shown larger pictures, with no new training |
| `reference_finder.py` | The ready-made D-FINE nano on our exam (downloads it, about 15 MB) |
| `where_weak.py` | The whole chain: of the real things, how many become a good sticker? |
| `chain_dfine.py` | The same with D-FINE nano as the finder |
| `trace_cut.py` | For a thing that was boxed but gave no good sticker: at which step was it lost? |
| `side_by_side.py` | 20 random exam photos with our finder's boxes next to D-FINE nano's |
| `export_dfine.py` | D-FINE nano written as ONNX files (32-bit and 16-bit) in `runs/dfine_test/`, checked against PyTorch |
| `dfine_browser/check.py` | D-FINE nano in headless Chrome with ONNX Runtime Web: time per photo next to the app's own finder, and the same answers as PyTorch? |
| `box_errors.py` | How far each side of a finder's box is from the true side (`ours` or `dfine`) |

`where_weak.py`, `chain_dfine.py` and `trace_cut.py` read the true outlines through
`judge/measure.py`, which builds `data/cache/measured_truth_exam.json` on first use.
