# The finder: what we tried, what failed, and what the app does now

Hidden Stickers turns one photo into several WhatsApp stickers, in the
visitor's browser. This page is the record of five days in December 2026
(16 to 21 December) in which the part that finds things in the photo was
tested, failed to improve six times, and was replaced.

It is written for someone who was not there. Every number on this page was
printed by a script in this repository; section 13 says which.

## In one minute

| | Before (until 21 Dec 2026) | Now |
|---|---|---|
| Finder | Our own, trained from scratch | D-FINE nano, ready-made, then taught faces by us (section 12) |
| Cut-out model | Our own | Our own, unchanged |
| Judge | Our own | Our own, unchanged |
| Real things that become a good sticker | 61 in 100 | 84 in 100 with the makers' D-FINE nano (the chain check of section 6) |
| Stickers that match no real thing | 44 in 100 | 23 in 100 |
| Time per photo in the browser (M1 laptop) | 1.2 s | 0.6 s |
| Download on the first photo | 55 MB | 56 MB |

What happened, in four sentences:

1. Our own finder found about half of the things in photos it had not seen.
2. Six ideas for improving it (more photos, a teacher's way of seeing, another
   teacher, fairer marking, a bigger picture, borrowed eyes) each changed
   almost nothing.
3. Three plain checks showed why: the finder could learn, but the way we
   taught it, and how little, held it back. A ready-made finder of half its
   size, taught by specialists, found far more on our own exam.
4. So the app now finds with that ready-made finder, and we are learning to
   teach it new kinds of thing ourselves.
5. The first kind we taught it is faces. Since the evening of 21 December the
   app runs that one taught finder for things and faces. It costs about 1.5
   everyday things in 100; section 12 says what was gained and lost.

![How many things each finder finds](img/1_finders_compared.svg)

## 1. What the app does now

```mermaid
flowchart LR
    P[Photo] --> F1["D-FINE nano, taught faces by us<br/>finds things and faces<br/>one look, 640 px"]
    F1 -- things --> C["Our cut-out model<br/>keeps the thing in each box"]
    F1 -- faces --> H["Head stickers<br/>trimmed from the person's cut-out"]
    C --> H
    C --> J["Our judge<br/>scores every sticker"]
    H --> J
    J --> G["Gold row<br/>the best few, shown first"]
    J --> M["Show more<br/>the rest"]
```

| File the browser loads | Job | Size | Made by |
|---|---|---|---|
| `dfine.onnx` | Boxes the things in the photo (80 kinds) and the faces | 15.5 MB | D-FINE nano (Apache 2.0), trained further by us to add faces |
| `cutter.onnx` | Keeps only the thing in each box | 15.7 MB | Us, from scratch |
| `judge.onnx` | Scores each finished sticker | 9.4 MB | Us, from scratch |
| `ort/` | Runs the models in the browser | 14.9 MB | ONNX Runtime Web, MIT |

Nothing is uploaded. The photo is read, cut and saved on the visitor's device.

## 2. Where we started: everything our own

Until 21 December all three models were ours, trained on one M1 laptop. They
were one family: the cut-out model came first, and the finder and the judge
each started from its trained numbers.

```mermaid
flowchart TD
    U["U-Net: a published design (2015)<br/>no borrowed numbers"] --> C["Cut-out model<br/>trained from scratch"]
    C --> F["Finder<br/>a copy of the cut-out model<br/>with a CenterNet-style answer part"]
    C --> J["Judge<br/>the cut-out model's way down<br/>with a small scoring layer"]
    T["Florence-2, a big ready-made model<br/>used only as a teacher, never shipped"] -. "face boxes" .-> F
    T -. "sticker scores" .-> J
```

The finder was taught the CenterNet way ("Objects as Points", 2019): lay a
56 x 56 grid over the photo, and for every square answer "is a thing centred
here?", "how wide and tall is it?" and "what kind is it?".

## 3. The problem

Of 100 real, sticker-size things in photos the models had never seen:

- 61 became a good sticker,
- 24 never got a box at all,
- 16 got a box but a bad cut-out.

The largest loss was the finder. And a rough box also hurts the cut-out
model behind it, so a better finder would help twice.

**How things are measured here.** 500 photos from COCO (a public set of
everyday photos in which people have drawn a box and an outline round every
thing) were set aside as an exam at the start and never used for teaching.

| Word | Meaning |
|---|---|
| Sticker-size thing | Covers at least 1% of the photo and 6% of each side. 1,838 of them in the exam |
| Found | A box of the finder overlaps the thing's true box by half or more |
| Boxes right | Of the boxes the finder drew, the share that fit a real thing |
| Pass mark | How sure the finder must be of a box for it to count |
| 5 surest boxes | The fair way to compare two finders: each finder's sureness runs differently, so a fixed pass mark flatters a bold finder and punishes a careful one |
| Good sticker | The cut-out's outline overlaps the thing's true outline by half or more |
| Junk | A sticker that matches no real thing |

## 4. Six attempts to improve our own finder

![Every version of the finder](img/2_every_attempt.svg)

| # | Idea | What was done | Cost | Result | Verdict |
|---|---|---|---|---|---|
| 1 | More photos | 29,000 photos instead of 9,065, 30 passes, on a rented card (Colab) | about 1 unit | Found 45% to 46%; 5 surest boxes 52% to 54% | A small real gain, judged "no improvement" at the time (see section 5) |
| 2 | A teacher's way of seeing | Our finder's deepest layer was made to describe each photo the way Florence-2's does, while learning boxes | about 5 units | Found 45% to 45% | No gain. It learned to copy and found nothing more |
| 3 | Another teacher | DINOv2 small's eyes tested before paying for the copying | under 1 unit | +3 points in the test below; 10 were needed | Dropped before any teaching |
| 4 | Fairer marking of box sizes | Mark a wrong size by how badly the box fits, not by pixels | none | Analysis: a perfect fix would give 45% to 51% at best, and not for small things | Dropped before any code |
| 5 | A bigger picture | The finder shown the photo at 320 pixels instead of 224 | free (laptop) | Found 34%; 5 surest boxes 48% | Worse, in a short trial only |
| 6 | Borrowed eyes | The finder's eyes replaced by EfficientNet-B0, already trained on 1.3 million photos | under 1 unit | 5 surest boxes 53% | Same as our own eyes |

**Attempt 3, the test of whose eyes know where things are.** Each model's
eyes were frozen, and the same small answer layer was trained on top of each.

![Whose eyes know where things are](img/3_whose_eyes.svg)

This test gave a puzzle: Florence-2's eyes clearly hold more, yet copying
them (attempt 2) had gained nothing. The eyes were not the limit.

**Attempt 4, in numbers.** Small things were lost at being noticed, not at
being boxed:

| Size of thing | Pointed at | Good box | If every size were perfect |
|---|---|---|---|
| Small (under 5% of the photo) | 30% | 28% | 31% |
| Medium | 58% | 54% | 59% |
| Large (over 20%) | 78% | 64% | 77% |

**What did help: zooming in.** The same finder, with no new teaching, shown
four zoomed-in pieces of the photo found 42% of small things instead of 30%.
The app already did this ("generous finding"), which is why it found 64% and
not 45%, at the price of much more junk.

### Diagnoses that were wrong

This record would be dishonest without them. Each was stated with confidence
and then disproved by a measurement.

| What was claimed | What the measurement said |
|---|---|
| "Weak eyes are the root problem" | Copying a strong teacher's eyes gained nothing |
| "Models taught with words are poor at 'where'; DINOv2 is strong" | In our test it was the reverse: Florence-2 55%, DINOv2 small 40% |
| "The marking of box sizes is unfair to small things" | Small things, once pointed at, are boxed well (28 of 30) |
| "A bigger picture will help small things" | Small things: 35% before, 35% after |
| "Eyes that never learned to see are the root problem" | Borrowed, well-trained eyes: 53% against 52% |

## 5. Three plain checks that found the cause

After the failures, guessing stopped and three basic checks were run.

| Check | Question | Result |
|---|---|---|
| A perfect answer, read back into boxes | Does the form of the answer cap the finder? | 100% of boxes come back. No |
| Learn 200 photos by heart | Can the model learn this job at all? | 63% to 98% in 30 passes. Yes |
| Score it on the photos it was taught on | Has it learned its own lessons? | Only 6 in 10 |

![Has the finder learned its own lessons](img/4_learned_or_not.svg)

The model could learn; it had not been taught enough, or well enough. Our
largest run showed a finder 0.9 million photo views; published small finders
are shown 16 to 35 million, with a recipe refined over years.

Two mistakes in how results had been read were also found:

- **The scoreboard misled.** Finders were compared at a fixed pass mark. By
  the 5 surest boxes, attempt 1 was a real gain (+2 points, +4 on small
  things) that had been discarded, and attempt 5 was 4 points worse, not 11.
- **There was no reference point.** Nobody had measured what a well-made
  small finder scores on our own exam. So nobody knew whether 45% was poor
  or near the limit for a model of that size.

## 6. The reference: a ready-made small finder on our exam

D-FINE nano has 3.8 million numbers, half of our finder's 7.9 million. Its
makers trained it on all 118,000 of COCO's training photos.

| Finder | Numbers | Found, 5 surest boxes | Small things |
|---|---|---|---|
| Ours | 7.9 million | 52% | 35% |
| Ours with borrowed eyes | 4.9 million | 53% | 38% |
| **D-FINE nano** | **3.8 million** | **74%** | **59%** |
| Florence-2, the teacher | 230 million | 83% | 74% |

At its own pass mark it finds 88% of the things in one look, with 59% of its
boxes right. Our finder, in the app's generous mode with five looks, found
64% with 26% right. Size had never been the problem.

**How D-FINE nano differs.** Our finder answers once per grid square, each
square on its own. D-FINE nano sends out 300 searchers. Each looks around the
photo, they compare notes so that two do not claim the same thing, and each
improves its box over several rounds.

**Its boxes fit better too**, which is why the same cut-out model does better
behind it:

![How well the boxes fit](img/8_boxes.svg)

**The whole chain**, same cut-out model, only the finder swapped:

![What happens to 100 real things](img/5_chain.svg)

People went from 76% to 90% good stickers, pets and animals from 72% to 89%.

**Is the exam clean?** `scripts/diagnostics/leak_check.py` prints the answer:
none of the 500 exam photos is in any list our finder or cut-out model
learned from, by file name or by the bytes of the files. One leak was found
and is stated here: our judge learned from stickers made out of 405 of the
exam photos. That does not touch any finder number or the good-sticker rate,
neither of which uses the judge, but the judge's own score (0.82) should not
be treated as measured on fresh photos until it is checked apart.

## 7. Making sure it works in a browser

| Question | Answer |
|---|---|
| Can it be written as a file a browser runs? | Yes: 15.5 MB with 32-bit numbers |
| Same answers as the original? | 32-bit: identical on 20 photos. 16-bit (8.2 MB): boxes agree, but how sure it says it is shifts by up to 0.06, so the 32-bit file is used |
| Does the browser's way of shrinking a photo hurt it? | No: 88.3% found in the browser against 88.2% in Python, for four ways of shrinking |
| How fast? | About 100 ms a look, against about 600 ms for our finder's five looks |

![Time per photo in the browser](img/9_speed.svg)

## 8. Settings, and what the eye said

Three changes were tested on the whole app, as the browser runs it: find,
cut, judge, remove repeats, pick the gold row.

| Change | Good stickers | Junk | Kept? |
|---|---|---|---|
| Pass mark 0.3 to 0.4 | 84.4% to 81.8% | 31% to 25% | Yes |
| Of two repeats, keep the one with the higher judge score times finder's sureness | +0.5 to +0.8 points | unchanged | Yes: a free gain. Good stickers wrongly thrown away fell from 13 to 5 |
| Drop a box lying mostly inside a surer box of the same kind | 3 points lower | 1 to 2 points lower | Yes, by the owner's eye: it removed doubled and half people on real photos. A stricter version is still to be tested |

![The pass-mark trade-off](img/10_pass_mark.svg)

![The whole app](img/6_whole_app.svg)

**The owner's judgement.** A page showed the live app and the test copy side
by side on the owner's own photos, as A and B with the sides mixed and
hidden. The owner judged the test copy better. That, more than the exam, is
why it was adopted: an earlier candidate that scored well on the exam had
been turned down because it lost the cat in one of those photos.

## 9. Faces

D-FINE nano knows COCO's 80 kinds, and "face" is not one of them. A head
sticker needs a face box, so two stopgaps were compared on 100 exam photos
with people. The "true" faces are the ones Florence-2 drew: 45 of them, 20
big enough for a head sticker.

| | All faces | Big faces | File | Time in the browser |
|---|---|---|---|---|
| YuNet, a small ready-made face finder | 42 of 45 | 19 of 20 | 0.23 MB | 13 ms |
| Our old finder, one look, face boxes only | 25 of 45 | 18 of 20 | 15.4 MB | 100 ms |

YuNet was used in the app from the morning to the evening of 21 December.
Its licence is MIT (Copyright 2020 Shiqi Yu), read from its own folder in
OpenCV's model zoo. Since then D-FINE nano finds the faces itself, having
learned them from YuNet's boxes (section 12): 42 of the same 45 faces, 19 of
the 20 big ones, the same as YuNet.

## 10. Flaws found on the way

![Where 161 things were lost](img/7_lost_where.svg)

| Flaw | Where | State |
|---|---|---|
| A size limit meant for the thing was applied to the finder's box, so a thing just over the limit was thrown away when its box came out a few pixels short. About 5 things in 100 | `pipeline/run.py`, `site/app.js` | Fixed: a box may fall 15% short (`BOX_SLACK`) |
| The judge prefers some messy stickers to clean ones. On one of the owner's photos it gives a clean whole cat 0.45 and the cat with a piece of table 0.76 | `judge/` | Open. The judge has not been retrained |
| Finders were compared at a fixed pass mark | `finder/exam_own.py` | Fixed: it now also reports the 5 surest boxes |
| The judge learned from stickers made out of exam photos | `judge/distil.py` | Open, stated in section 6 |
| A check compared the two programs' 300 guesses place by place, though they come in a different order, and reported a difference of 0.97 that did not exist | `scripts/diagnostics/export_dfine.py` | Fixed the same hour, before any decision was made on it |

## 11. What is live, and its known weak spots

The app at https://hidden-stickers.pages.dev runs the chain in section 1 with
these settings (`site/app.js`): the finder's pass mark 0.4 for things and 0.3
for faces, repeats chosen by judge score times sureness, boxes inside a surer
box of the same kind dropped, of two boxes on one face the surer kept.

| Weak spot | Detail |
|---|---|
| No "other things" | The old finder also boxed things outside COCO's 80 kinds (a hat, a toy), learned from Florence-2. D-FINE nano cannot |
| The inside-box rule | Fixes doubled people; costs about 3 good stickers in 100 on the exam. It also dropped real people sitting behind someone. Since 22 December such a person is brought back when their face would otherwise be on no person's sticker (`docs/results/23_second_person.txt`: 6 of 500 exam photos change, 19 things with a good sticker become 20). Someone behind another whose face the finder does not see is still dropped |
| The judge | See section 10 |
| The taught finder finds fewer everyday things | 82.2% against 83.7% for the makers' model at the app's pass mark, and 77.8% against 79.4% good stickers through the whole chain. The cause is not proven (TEACHING_FACES.md, section 9) |
| Phones | Timed on an M1 laptop only |
| The exam is not the owner's taste | It rewards matching COCO's outlines. It does not ask whether a sticker is worth sending |

## 12. What we are doing next: teaching D-FINE nano a new kind

**The full record of this work, with code, every result and every mistake, is in [TEACHING_FACES.md](TEACHING_FACES.md).**

**Outcome (21 December 2026, evening): the taught finder is in the app.**

| | D-FINE nano + YuNet | D-FINE nano taught faces, alone |
|---|---|---|
| Faces found, of 45 marked by Florence-2 | 42 | 42 |
| Things found at the app's pass mark | 83.7% | 82.2% |
| Real things that become a good sticker | 79.4% | 77.8% |
| Stickers that match no real thing | 23.3% | 23.8% |
| Head stickers a photo, in the gold row | 0.14 | 0.14 |
| Files the browser loads for finding | 2 | 1 |

On the owner's four photos the one finder made the same or better stickers:
both faces of the couple (YuNet gave one), both faces on the bike photo, and
on the cat photo a cat where the old pair gave a chair
(`results/19_one_finder_own_photos.txt`). The owner chose to ship it knowing
the cost of about 1.5 everyday things in 100.

What follows is the plan as it stood before the first run.

The aim is not to remove a 0.23 MB face finder. It is to learn to teach
D-FINE nano a kind of thing it does not know. "Face" is the practice case,
because there is a free teacher (YuNet), a clear target, and nothing lost if
it fails. "Other things" would follow, and after that anything we can get
example boxes for.

**A first check, on the laptop.** An 81st kind was added and the finder was
taught 50 photos by heart, with COCO's own boxes and YuNet's faces together.

![Can D-FINE nano learn a new kind](img/11_new_kind.svg)

It learns faces and keeps the 80 kinds, when both are taught together and
the whole model may change. Learning 50 photos by heart proves the tools
work; it says nothing yet about new photos.

**One trap, found by reading the official code.** Its "start from these
weights" option, given a finder with another number of kinds, loads only the
layers whose shape still matches. The layers that name the kinds change
shape, so they would start again from nothing and all 80 names would have to
be learned again. `scripts/diagnostics/dfine_official_widen.py` widens the
weights first, keeping the 80 trained rows.

**The plan, with a gate before every cost:**

```mermaid
flowchart TD
    A["Lesson files built<br/>9,065 photos: 72,628 COCO boxes and 4,792 faces"] --> B["Widen the official weights, 80 to 81 kinds"]
    B --> G1{"Safety check on Colab<br/>does the widened finder score<br/>what the original scores?"}
    G1 -- no --> X1["Stop. Nothing is trained"]
    G1 -- yes --> S["Speed test: 50 real training steps<br/>gives the true time and cost"]
    S --> D{"Owner decides<br/>with the cost in hand"}
    D -- no --> X2["Keep YuNet"]
    D -- yes --> T["Fine-tune with the makers' own code"]
    T --> G2{"The 80 kinds within 1 point<br/>of the original on the exam?"}
    G2 -- no --> X3["The run fails, whatever the faces look like"]
    G2 -- yes --> R["Report faces against YuNet<br/>(YuNet drew the truth)<br/>then the whole app without YuNet"]
    R --> O{"Owner's eye on own photos"}
```

The notebook for the safety check and the speed test is
`colab/dfine_faces_gate.ipynb`. It stops before any paid training.

## 13. Where each number comes from

Run from the repository's root, with `PYTHONPATH=.`. The raw printouts of the
runs behind this page are in [`docs/results/`](results/).

| Number | Script | Printout |
|---|---|---|
| Found, boxes right, 5 surest boxes, on taught photos | `python -m finder.exam_own --seen --real` | `2a_live_finder.txt` |
| No exam photo in a training list | `scripts/diagnostics/leak_check.py` | `1_leak_check.txt` |
| A perfect answer read back | `scripts/diagnostics/oracle_format.py` | |
| 200 photos by heart | `scripts/diagnostics/memorise.py` | |
| Taught photos against exam photos | `scripts/diagnostics/fit_or_not.py` | |
| Pointed at, good box, by size | `scripts/diagnostics/box_by_size.py` | |
| Whose eyes | `python -m finder.probe ...` (`colab/eyes_check.ipynb`) | |
| D-FINE nano on our exam | `scripts/diagnostics/reference_finder.py 640 320` | `2b_dfine_nano.txt` |
| The chain up to the cut-out | `scripts/diagnostics/where_weak.py`, `chain_dfine.py` | `6_chain_fixed_filter.txt`, `6b_chain_pass_marks.txt` |
| Where boxed things were lost | `scripts/diagnostics/trace_cut.py` | |
| Box side errors | `scripts/diagnostics/box_errors.py ours`, `dfine` | `4_box_errors_ours.txt`, `4_box_errors_dfine.txt` |
| Written as a browser file, and checked | `scripts/diagnostics/export_dfine.py` | `1_export.txt` |
| Browser against PyTorch, browser time | `scripts/diagnostics/dfine_browser/check.py` | `2_3_browser.txt` |
| 500 photos in a real browser | `scripts/diagnostics/dfine_browser/recall.py` | `5_browser_recall.txt` |
| Faces | `scripts/diagnostics/faces.py`, `dfine_browser/faces_time.py` | `7_faces.txt`, `7b_faces_browser_time.txt` |
| The whole app, and the three changes | `scripts/diagnostics/app_chain.py` | `9_app_chain.txt` |
| App timing | `scripts/diagnostics/dfine_browser/app_time.py` | `8_app_time.txt`, `14_site_time.txt` |
| A new kind, 50 photos | `scripts/diagnostics/dfine_new_kind.py` | `12_new_kind.txt`, `12b_new_kind.txt` |
| The lesson files | `scripts/diagnostics/dfine_lessons.py` | `13_lessons.txt` |
| The charts on this page | `python scripts/make_charts.py` | |

## 14. Models, photos and licences

| Thing | Used how | Licence or terms |
|---|---|---|
| D-FINE nano (`dfine_n_coco.pth`, the makers' release) | In the app, trained further by us on 9,065 COCO photos to add faces, written as an ONNX file. The change is stated in `site/licences.txt`, as its licence asks | Apache 2.0 |
| YuNet (`face_detection_yunet_2023mar.onnx`) | Drew the face boxes of the lessons. In the app only on 21 December, no longer shipped | MIT |
| ONNX Runtime Web | Runs the models in the browser | MIT |
| Florence-2 | Teacher only: face boxes and sticker scores. Never shipped | As published by its makers |
| EfficientNet-B0, DINOv2 small | Tests only. Never shipped | As published by their makers |
| COCO | Photos and boxes for teaching and for the exam | Outlines and boxes CC BY 4.0; the photos are from Flickr under mixed licences |
| Oxford-IIIT Pet, DUTS, P3M-10k | Early teaching of the cut-out model | Their own terms; not checked for use beyond study |

The licence texts for what the app ships are in `site/licences.txt`. D-FINE
nano's eyes were first trained by their makers on ImageNet, and YuNet on
WIDER FACE; the terms of those photo sets have not been checked here.

No photo is included in this repository's documents. The side-by-side
pictures and the owner's own photos stay on the owner's computer.
