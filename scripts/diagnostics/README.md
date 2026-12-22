# Diagnostics

One-off checks written in December 2026 while working out why our own finder stayed at
about half of the things in the exam photos, and while testing the ready-made finder that
replaced it. `docs/JOURNEY.md` tells the story; `docs/results/` holds what these printed.
Run from the repository's root:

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
| `app_chain.py` | The whole app as the browser runs it (find, cut, judge, remove repeats, gold row), for the old finder and for D-FINE nano with several settings |
| `faces.py`, `dfine_browser/faces_time.py` | YuNet against our old finder's face boxes: how many faces, how fast |
| `dfine_browser/recall.py` | The 500 exam photos through D-FINE nano in a real browser, the photo shrunk four ways |
| `dfine_browser/app_time.py` | The app timed step by step in a real browser |
| `compare_page.py` | A page for marking, photo by photo, which of two versions of the app makes the better stickers |
| `dfine_new_kind.py` | Can D-FINE nano be taught a new kind? 50 photos by heart, with more or less of it free to change. Needs `scipy` |
| `dfine_lessons.py` | Lesson files for the official D-FINE training code: COCO's boxes plus YuNet's faces |
| `dfine_official_widen.py`, `dfine_official_config.py` | Room for one more kind in the official weights, and the settings file for the official training code |
| `dfine_official_export.py`, `dfine_official_mark.py` | A finder trained with the official code as a browser file, and its marks for the 80 kinds and for faces apart |
| `faces_finetuned.py` | A D-FINE nano taught faces against the stock one (the 80 kinds) and against YuNet and Florence-2 (faces) |
| `same_budget.py`, `what_was_lost.py` | Is the taught finder truly worse or only less sure, and which things exactly it lost |
| `second_person.py` | Does bringing back a person who sits behind another help or hurt: the app with and without that rule on the exam |
| `why_lost.py` | The fate of each lost thing (box still there but less sure, box off, or nothing), the loss by size and by how common the kind is in the lessons, and how sureness moved |
| `dfine_official_mix.py`, `dfine_lessons_why.py`, `dfine_lessons_split.py` | Averages and blends of saved weights, and lesson files for a control run and for a larger held-back set |
| `dfine_lora_trial.py` | LoRA against full fine-tuning for teaching a new kind, 50 photos by heart, marked on photos not learned from |

Some of these were written against files that have since moved: the files in `runs/dfine_test/`
(made by `export_dfine.py`) and our old finder as a browser file. They are kept as the record of
how each number was obtained.
