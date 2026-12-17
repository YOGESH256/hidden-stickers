# Hidden Stickers

Learning project: one photo in, several chat stickers out. The plan is in
`docs/Hidden Stickers project brief.pdf`.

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

COCO's outlines are CC BY 4.0; its photos come from Flickr under mixed
licences (https://cocodataset.org).

## Milestone 4: the judge

A tiny scorer on top of Florence-2's frozen picture encoder, trained from
stickers a person marked good or bad.

```sh
uv run python -m judge.collect      # make a few hundred candidate stickers to label
uv run python -m judge.label        # open http://localhost:8001, press G (good) or B (bad)
uv run python -m judge.train        # a few seconds; saves runs/judge/judge.pt
```

Once `runs/judge/judge.pt` exists the pipeline uses it: stickers scoring under
0.5 are dropped.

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

Runs only on this computer; photos are not sent anywhere.

`scripts/bench_unet.py` times training steps on this machine without any data.

The pet dataset is licensed CC BY-SA 4.0 (https://www.robots.ox.ac.uk/~vgg/data/pets/).
