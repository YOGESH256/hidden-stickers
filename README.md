# Hidden Stickers

Learning project: one photo in, several chat stickers out. The plan is in
`docs/Hidden Stickers project brief.pdf`. Built and trained on a Mac M1.

Live, in the browser, nothing uploaded: https://hidden-stickers.pages.dev

**New here? Read [`docs/JOURNEY.md`](docs/JOURNEY.md) first.** It tells, with
charts, what was tried on the finder, what failed, what the app does now and
what is being worked on.

## Where the project stands (21 December 2026)

The app in the browser (`site/`):

| Step | What does it | Made by |
|---|---|---|
| Find the things and the faces in the photo | D-FINE nano, one look at 640 pixels (`finder/ready.py`) | ready-made (Apache 2.0), then taught faces by us |
| Cut each thing out | box-aware U-Net (`cutout/train_boxed.py`) | trained here, from scratch |
| Judge: score each sticker, best first | small judge (`judge/distil.py`) | trained here, from scratch |
| White edge, 512 x 512, WebP under 100 KB | `sticker/make.py`, `site/app.js` | plain code |

Until 21 December the finder was our own too (`finder/own.py`). It found
about half of the things in photos it had not seen, six attempts to teach it
better changed little, and a ready-made finder of half its size found far
more on our own exam:

| On 500 photos no model here was taught on | Our own finder | D-FINE nano |
|---|---|---|
| Things found, with the 5 surest boxes a photo | 52% | 74% |
| Real things that become a good sticker (whole chain) | 61% | 84% |
| Stickers that match no real thing | 44% | 23% |
| Time per photo in the browser, M1 laptop | 1.2 s | 0.6 s |

![How many things each finder finds](docs/img/1_finders_compared.svg)

**One finder for things and faces (21 December 2026, evening).** D-FINE nano
knows 80 kinds of thing and no faces, so faces first came from a second
ready-made finder, YuNet. We then taught D-FINE nano an 81st kind, "face",
ourselves, with its makers' training code and YuNet's boxes as the lessons.
The app now runs that one finder and YuNet is gone from it.
[`docs/TEACHING_FACES.md`](docs/TEACHING_FACES.md) is the full record, with
the code, every result and every mistake.

| On the 500 exam photos | D-FINE nano + YuNet | D-FINE nano taught faces, alone |
|---|---|---|
| Faces found, of the 45 an independent model marked | 42 | 42 |
| Things found at the app's pass mark (the 80 kinds) | 83.7% | 82.2% |
| Real things that become a good sticker (whole chain) | 79.4% | 77.8% |
| Stickers that match no real thing | 23.3% | 23.8% |

The trade is stated plainly: one model now does both jobs, and it finds about
1.5 in 100 fewer everyday things than before. Why it loses those is not yet
proven; `colab/dfine_faces_why.ipynb` is the test built to find out.

A small trial on the Mac compared the way we trained (every weight free)
with LoRA (trained weights frozen, small add-ons trained). On photos not
learned from, LoRA on every layer learned faces equally well and forgot less
of the 80 kinds (`docs/TEACHING_FACES.md`, section 9). It was a harsh,
small test, so it earned LoRA a real run, not a verdict.

The real LoRA run (22 December, same 9,065 photos, 10 passes) did not keep
that edge. On the 500 exam photos it found 82.3% of the 80 kinds against
83.7% for the stock finder, the same loss as full fine-tuning (82.2%), with
faces equally good. It failed the mark set beforehand (no more than half a
point lost). It does rule two things out as the cause: the 80 old rows of
the naming layers were frozen and the norm layers were locked, and the loss
happened anyway (`docs/results/21_lora_run.txt`).

Being worked on: the cause of the loss, and a better judge.

## The state before: everything our own (19 December 2026)

The chain as it ran with Florence-2 on the Mac (`pipeline/run.py`, and the page in `web/`):

| Step | What does it | Made by |
|---|---|---|
| Find the things in the photo | Florence-2 | ready-made |
| Cut each thing out | box-aware U-Net (`cutout/train_boxed.py`) | trained here |
| Judge: keep or drop each sticker | scorer on Florence-2's frozen encoder (`judge/`) | trained here, from 690 hand-labelled stickers |
| Caption (off by default) | SmolVLM-256M | ready-made |
| White edge, 512 x 512, WebP under 100 KB | `sticker/make.py` | plain code |

Measured so far, always on photos the model never trained on:

| Model | Result |
|---|---|
| Cut-out, box-aware | 0.796 IoU on 1,487 boxed things in 500 COCO photos. Same test: our earlier model with no box 0.579, SAM (ViT-B) 0.777. Measured at 128 pixels against COCO's rough outlines, which hides SAM's sharper edges. |
| Judge | agrees with the labels 87% of the time on hidden stickers; always answering "good" would get 70% |
| Our own finder, round 1 (4,065 photos) | finds 43% of sticker-size things, 62% of its boxes are right |
| Our own finder, round 2 (9,065 photos) | finds 47%, 64% of its boxes right. Florence-2 finds 82% on the same kind of photos. |
| Our own finder, round 3 (adds faces from Florence-2's boxes) | finds 45%, 62% of its boxes right; about 1 face in 4 on held-back photos, 4 of 6 faces in a clear group selfie. Live on the site. |
| Judge on our own encoder (browser version) | agrees with the labels 80% of the time |
| Our own finder, round 4 (5,000 more photos boxed by Florence-2) | finds 46 to 47%, 60 to 62% right: no better than round 3, so not used |
| Generous finding (pass mark 0.2, whole photo plus four zoomed-in pieces) | finds 64% instead of 45%, but only 26% of its boxes are right instead of 58%: it needs a judge behind it |
| Cut-out model taught with wobbly boxes (`cutout/train_boxed.py --wobble`) | with boxes like our finder's, 80% good cut-outs instead of 62%; whole chain: 60% of real things become a good sticker instead of 55% |
| Our own finder, Colab run 1 (29,000 photos) | finds 46%, 68% of its boxes right |
| Judges on 272 hand-labelled stickers from generous finding, photos none of them learned from. "Order" is the chance a good sticker is scored above a bad one. | site judge 0.70, Mac judge 0.86, small judge (`judge/distil.py`) 0.82 |

### What is being worked on

The goal is a version in which every model is our own and which is light
enough to run in a phone's browser (Florence-2 is a 340 MB download; our
models are about 16 MB each).

1. **Our own finder** (`finder/own.py`, `finder/train_own.py`). The same U-Net,
   taught to mark the centre, size and kind of every thing on a 56 x 56 grid
   (the CenterNet method, "Objects as Points", 2019). Round 1 learned from
   4,065 COCO photos and memorised them. Round 2 added 5,000 photos chosen for
   having two or more things in them, which helped most on crowded photos.
2. **Browser version, released** (`site/`, Milestone 8). Finder, cut-out model
   and judge run in the visitor's browser. Tested in Chrome on the M1; not yet
   tested on phones, in Safari, or for sending a sticker through WhatsApp.
3. **A small judge of our own** (in the browser version on this branch)
   (`judge/distil.py`). The Mac judge scored 3,500 stickers and a small
   network learned to give the same scores from the sticker picture alone,
   so Florence-2 is not needed when it runs. The old site judge was trained
   on stickers made from Florence-2's boxes and lets through bad ones made
   from our finder's looser boxes.
4. **Distillation, round 3 done** (`finder/teach.py`, `--teacher`). Florence-2
   boxed the first 4,278 training photos; 538 faces and 2,176 other things
   became extra lessons. The finder paints two more "centre" pictures, for
   faces and for other things, and is only marked on them where Florence-2
   has looked. Faces were learned a little (few examples); "other things"
   was not, and is switched off on the site.
5. **Round 4, done and not used.** Florence-2 boxed the 5,000 newer photos
   (1,343 face lessons in all). The finder got no better on held-back photos.
6. **Generous finding** (`--generous`). The finder speaks up when less sure
   and also looks at four zoomed-in pieces of the photo. It finds more real
   things and far more junk. In `pipeline/run.py` it is off by default; the
   browser version uses it, with the small judge picking a gold row
   (Milestone 8).

### Known limits

- Our finder is clearly weaker than Florence-2, most of all in crowded photos
  (misses people, one box around two of them). More data is the cure.
- Where one person is in front of another, a sticker can carry the wrong hand
  or a clipped head.
- Captions from the small caption model are plain, so they are off by default.
- iPhone browsers cannot save WebP from a web page; this matters for the
  browser version.
- Not yet tested: sending a sticker through WhatsApp.

The milestones below are in the order they were built.

## Milestone 1: the cut-out model

A small U-Net (`cutout/model.py`) that learns to separate a pet from its
background, trained from zero on the Oxford-IIIT Pet dataset.

Set up once:

```sh
uv sync                                   # Python environment with PyTorch
mkdir -p data/downloads && cd data/downloads
curl -fLO https://thor.robots.ox.ac.uk/pets/images.tar.gz        # about 792 MB
curl -fLO https://thor.robots.ox.ac.uk/pets/annotations.tar.gz   # about 19 MB
cd ../..
```

Then:

```sh
uv run python -m cutout.data --size 128                  # unpack and shrink the photos, once per size
uv run python -m cutout.train --size 128 --epochs 5      # teach the model
uv run python -m cutout.evaluate                         # score it on the test photos, make a picture sheet
uv run python -m cutout.predict my_dog.jpg               # cut out a photo of your own
```

Results land in `runs/pets_<size>/`: `best.pt` (the model), `log.csv` (score
per pass) and `test_sheet.png` (photo, right answer, model's answer, cut-out).

## Milestone 2: stickers

`sticker/make.py` runs the cut-out model, tidies the result, adds a white
outline and saves a 512 x 512 WebP under 100 KB (WhatsApp's format):

```sh
uv run python -m sticker.make my_dog.jpg                       # -> my_dog_sticker.webp
uv run python -m sticker.make a.jpg b.jpg --out-dir stickers/
```

## Milestone 3: one photo, several stickers

`finder/find.py` asks Florence-2 (a ready-made model, not trained here) to box
the things in a photo. `pipeline/run.py` joins everything: find, drop tiny and
repeated boxes, cut out, judge, caption, finish.

Cutting out inside the chain is done by our own box-aware U-Net (Milestone 3b),
which is shown each box and keeps only the thing it was drawn for. SAM
(`shape/trace.py`, ready-made, Apache-2.0) does the same job with sharper
edges and is available with `--sam`, or in the web page's "Cut out with" menu.

```sh
uv run python -m finder.find party.jpg        # just show what Florence-2 finds
uv run python -m pipeline.run party.jpg       # -> party_stickers/*.webp and sheet.png
uv run python -m pipeline.run party.jpg --captions --keep-all
uv run python -m pipeline.run party.jpg --sam          # cut out with ready-made SAM instead
```

The cut-out model used here is the mixed one (pets, objects and people):

```sh
uv run python -m cutout.mix pets duts p3m     # shrink the three datasets, once
uv run python -m cutout.train_mix --sources pets duts p3m --size 128 --epochs 10 --out runs/mix_128
uv run python -m cutout.exam_mix --model runs/mix_128/best.pt
```

## Milestone 3b: a box-aware cut-out model

The mixed model cannot be told which thing to cut, so two people in one crop
both stay. `cutout/boxed.py` builds examples from COCO (every thing has its
own outline and box) and `cutout/train_boxed.py` teaches the same U-Net to cut
only the thing inside a box, given as a 4th input layer.

```sh
mkdir -p data/downloads/coco && cd data/downloads/coco
curl -fLO http://images.cocodataset.org/zips/val2017.zip                        # 816 MB, 5,000 photos
curl -fLO http://images.cocodataset.org/annotations/annotations_trainval2017.zip  # 253 MB, outlines
cd ../../..
uv run python -m cutout.boxed                                           # build the examples, once
uv run python -m cutout.train_boxed --start-from runs/mix_128/best.pt   # about 6 minutes a pass
uv run python -m cutout.exam_boxed                                      # ours vs ours-with-box vs SAM
```

**Wobbly boxes.** That model only ever saw exact boxes. In real use the box
comes from our finder, whose sides are off by about an eighth of the thing's
size, and the model followed a wrong box faithfully: a box that missed a
cat's head gave a headless cat. So every training thing is now also shown
three times with its box moved the way the finder moves it, while the right
answer stays the whole thing (Segment Anything is trained the same way).

```sh
uv run python -m cutout.boxed --wobble                                  # the wobbly-box examples, once
uv run python -m cutout.train_boxed --wobble --start-from runs/boxed_128/best.pt --out runs/boxed_128_wobble --epochs 5 --lr 3e-4
uv run python -m cutout.exam_wobble runs/boxed_128/best.pt runs/boxed_128_wobble/best.pt
```

| On 1,487 held-back things | exact box | finder-like box |
|---|---|---|
| Before: good cut-outs (overlap 0.5 or more) | 93% | 62% |
| After | 91% | 80% |

In the whole chain on 500 held-back photos, the share of real sticker-size
things that end up as a good sticker went from 55% to 60% (people: 67% to 75%).

COCO's outlines are CC BY 4.0; its photos come from Flickr under mixed
licences (https://cocodataset.org).

## Milestone 4: the judge

A tiny scorer (769 numbers) on top of Florence-2's frozen picture encoder,
trained from stickers a person marked good or bad.

```sh
uv run python -m judge.collect      # make a few hundred candidate stickers to label
uv run python -m judge.label        # open http://localhost:8001, press G (good) or B (bad)
uv run python -m judge.train        # a few seconds; saves runs/judge/judge.pt
```

Once `runs/judge/judge.pt` exists the pipeline uses it: stickers scoring under
0.5 are dropped.

A small judge that needs no Florence-2, taught by the one above:

```sh
uv run python -m judge.collect --coco 60 --generous   # stickers from generous finding, to label
uv run python -m judge.distil collect --stickers 3500 # the Mac judge scores stickers nobody labelled
uv run python -m judge.distil train                   # about an hour; saves runs/judge/judge_small.pt
```

## Milestone 5: captions

`caption/write.py` asks SmolVLM-256M (ready-made) for a short caption, which
is written across the bottom of the sticker. Captions are off by default
because the small model's captions are plain; turn them on with `--captions`
or the tick box on the web page. The emoji tag is always picked, by a lookup
on the name Florence-2 gave the thing.

## Milestone 6: the web page

```sh
uv run python -m web.app            # open http://localhost:8000, drop a photo in
```

Runs only on this computer; photos are not sent anywhere. The page itself is
`web/page.html`: the photo with the finder's boxes on the left, the stickers
on the right, each numbered to match its box.

## Milestone 7: our own finder (in the app until 21 December 2026)

The app no longer uses this finder (Milestone 9), and the code stays: the
record of what it could and could not learn is in `docs/JOURNEY.md`, and its
face lessons are being reused.

```sh
uv run python -m finder.train_own --prepare                            # shrink the COCO photos, once
uv run python -m finder.train_own --start-from runs/mix_128/best.pt    # round 1: 60 passes, about 3 minutes each
uv run python -m finder.exam_own --florence 150                        # ours next to Florence-2

uv run python -m finder.train_own --fetch 5000                         # round 2: 5,000 more photos, 0.8 GB
uv run python -m finder.train_own --carry-on runs/finder_224/best.pt --out runs/finder_224_more --epochs 30 --lr 5e-4

uv run python -m finder.teach train                                    # Florence-2's boxes as lessons (distillation)
uv run python -m finder.train_own --carry-on runs/finder_224_more/best.pt --teacher --out runs/finder_224_faces --epochs 20 --lr 3e-4   # round 3
uv run python -m finder.own party.jpg                                  # draw what our finder sees
uv run python -m pipeline.run party.jpg --own-finder                   # the whole chain with our finder
uv run python -m pipeline.run party.jpg --own-finder --generous        # many more boxes, sorted by the judge
```

`--fetch` needs `annotations/instances_train2017.json` from the outlines zip
unpacked into `data/coco/`.

**On a rented graphics card.** `colab/finder_train.ipynb` runs the same
training on Google Colab, where one pass over 29,000 photos takes 3 minutes
(the M1: about 18). It needs a zip of this code, the lists in `data/coco/` and
the finder to carry on from; `--half` does the sums in 16 bits and `--resume`
carries on after a disconnect. `colab/speed_test.ipynb` times a machine first.
The first run there (20,000 more photos, 30 passes) found 46% of things with
68% of its boxes right, against 45% and 62% for round 3: the same number of
right boxes per photo, a quarter fewer wrong ones.

## Milestone 8: the browser version (`site/`)

Everything runs in the visitor's browser: no server, and photos never leave
the device. One finder, D-FINE nano taught faces by us (Milestone 9), and our
own cut-out model and judge. `site/app.js` is the same chain as `pipeline/run.py --ready-finder`,
written in JavaScript; the models are run by ONNX Runtime Web.

```sh
uv sync --extra web
uv run python -m judge.distil train      # the small judge (Milestone 4), if not trained yet
uv run python scripts/export_web.py      # writes site/models/: dfine.onnx, cutter.onnx, judge.onnx, kinds.json

# the browser runtime (MIT licence), three files into site/ort/
npm pack onnxruntime-web@1.31.1 && tar -xzf onnxruntime-web-1.31.1.tgz
mkdir -p site/ort && cp package/dist/ort.wasm.min.js package/dist/ort-wasm-simd-threaded.mjs package/dist/ort-wasm-simd-threaded.wasm site/ort/

uv run python scripts/serve_site.py      # try it at http://localhost:8010
npx wrangler pages deploy site --project-name hidden-stickers   # Cloudflare Pages
```

A visitor's first photo downloads about 56 MB once: D-FINE nano 15.5 (in 32
bits: in 16 its answers shift a little), cut-out model 15.7 and
judge 9.4 (both in 16 bits, checked to give the same answers as 32) and the
runtime 14.9. Measured in headless Chrome on the M1: about half a second per
photo once the models are loaded.

**Head stickers.** Our cut-out model is good at whole people and poor at a
face on its own, which it was never taught; and a small face box used to be
thrown out as too small to cut. So a face is not cut out afresh: the cut-out
of the person it belongs to is trimmed to the head, and the face box only says
where that is (`head` in `pipeline/run.py` and `site/app.js`).

**The gold row.** The small judge scores every sticker; the best three
scoring 0.5 or more, and any others scoring 0.7 or more, are shown as the
gold row. Everything else waits, best first, behind a "show more" button, so
nothing is thrown away. (Measured with our own finder's generous finding, on
53 hand-labelled photos: 79 stickers shown, 75% of them good, against 35% of
all stickers; every photo with a good sticker had one in the judge's top
three.) Of two stickers showing the same thing, the one with the higher
judge score times finder's sureness stays.

`site/_headers` lets the browser use several processor cores. Safari cannot
write WebP from a page, so there the stickers are saved as PNG.

## Milestone 9: the finder in the app (`finder/ready.py`)

The app's finder is D-FINE nano (3.8 million parameters), which its makers
taught COCO's 80 kinds of thing and we taught an 81st, faces. The file is not
in this repository; the live site serves it:

```sh
mkdir -p data/downloads/dfine_faces
curl -L -o data/downloads/dfine_faces/dfine_faces.onnx https://hidden-stickers.pages.dev/models/dfine.onnx   # once, 15.5 MB
uv run python -m finder.ready party.jpg                    # draw what the finder sees
uv run python -m pipeline.run party.jpg --ready-finder     # the whole chain on the Mac with it
uv run python scripts/export_web.py finder                 # put it in place for the browser: site/models/dfine.onnx
```

It boxes things and faces in one look at the photo squeezed to 640 x 640.
These settings sit at the top of `finder/ready.py` and `site/app.js` and must
stay in step: the pass marks (0.4 for things, 0.3 for faces), and the rule
that drops a box lying mostly inside a surer box of the same kind, unless it
is another person sitting behind.

Without the taught file, `finder/ready.py` falls back to the makers' D-FINE
nano for things and YuNet for faces, as the app did until 21 December 2026.
YuNet is then needed once (0.23 MB); the command is at the top of that file.

How it was chosen and checked (exam, browser, faces, settings, the owner's own
photos) is in `docs/JOURNEY.md`; the scripts are in `scripts/diagnostics/`
and what they printed is in `docs/results/`.

**Teaching it a new kind.** `scripts/diagnostics/dfine_lessons.py` builds the
lesson files, `dfine_official_widen.py` gives the official weights room for
one more kind without losing the 80 trained ones, and the notebooks in
`colab/` do the training with the makers' own code. The full record, with
what it cost and what is still unexplained, is in `docs/TEACHING_FACES.md`.

## What the app ships that is not ours

| | From | Licence |
|---|---|---|
| D-FINE nano, trained further by us | https://github.com/Peterande/D-FINE | Apache 2.0 |
| ONNX Runtime Web | https://github.com/microsoft/onnxruntime | MIT |

Their licence texts go out with the app in `site/licences.txt`.

## Licence of this repository

The code and documents here are under the MIT licence (`LICENSE`). That does
not cover other people's models and photos, which keep their own terms: see
`site/licences.txt` and section 14 of `docs/JOURNEY.md`.
