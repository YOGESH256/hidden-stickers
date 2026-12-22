# Teaching D-FINE nano a new kind: faces

Written 21 December 2026. Status: **the taught finder is in the live app** (section 12). The cause of the loss on the 80 kinds is narrowed down but not proven (section 9), and the tests for it are built.

This is the full record of one piece of work: what was tried, in what order, why, the code that did it with comments, every result, and every mistake. It continues from section 12 of [JOURNEY.md](JOURNEY.md).

## In one minute

- The app finds things with a ready-made finder, **D-FINE nano** (15 MB). It knows 80 kinds of thing. It does not know faces.
- Faces come from a second small file, **YuNet** (0.23 MB).
- The question: can we teach D-FINE nano an 81st kind, "face", so that one file does both jobs? Faces are the trial. The real prize is knowing how to teach it **any** new kind.
- **Answer so far: yes, it learns faces, as well as YuNet finds them. But it gets 1 to 3 points worse at the 80 kinds it already knew.** That loss is not solved yet.
- **Since the evening of 21 December the live app runs the taught finder alone**, without YuNet. The owner chose this knowing the cost: about 1.5 everyday things in 100. On the owner's own four photos it made the same or better stickers (section 12).

| Question | Answer | Where |
|---|---|---|
| Can our tools train this model at all? | Yes | Section 2 |
| Does adding room for an 81st kind damage the 80? | No, identical marks | Section 5 |
| Does it learn faces? | Yes: 42 of 45 faces, the same as YuNet | Section 7 |
| Does it keep the 80 kinds? | Not fully: 83.7% found falls to 82.2% | Section 7 |
| Does the whole app get better without YuNet? | No: 79.4% good stickers falls to 77.8% | Section 7 |
| Is it in the app? | Yes, since 21 December, by the owner's choice | Section 12 |
| Does LoRA keep the 80 kinds? | No: it loses 1.4 points, the same as full fine-tuning | Section 9 |
| Why does it lose the 80 kinds? | **Not proven.** Ruled out so far: face boxes crowding out, missing plain passes, old naming rows drifting, norm measurements drifting, full fine-tuning against LoRA. Not yet tested: the control run without faces | Sections 8, 9 |

## 1. Words used here

| Word | Meaning |
|---|---|
| Finder | The model that draws a box around each thing in a photo |
| Kind | What a thing is: person, dog, cup. D-FINE nano knows 80 (the COCO list) |
| Pass | One trip through all the training photos. Engineers say "epoch" |
| Step size | How far the model's numbers move after each small batch of photos. Engineers say "learning rate" |
| Pass mark | How sure the finder must be before a box counts. The app uses 0.4 |
| Found | A true thing counts as found when a box overlaps it by half or more |
| Held-back photos | Photos never trained on, used to choose between passes |
| Exam photos | 500 photos never trained on and never used to choose. The final word |
| Forgetting | Getting worse at old lessons while learning a new one |
| Plain photos | Training photos shown as they are. Otherwise they are zoomed out, cropped and recoloured on purpose, to make learning harder |
| Unit | What Colab charges. A T4 graphics card costs about 1.2 to 1.6 units an hour |

## 2. The plan, and where we are in it

```mermaid
flowchart TD
    A["0. Free check on the Mac:<br/>can it learn 50 photos by heart?"] --> B["1. Lessons:<br/>COCO boxes + YuNet's faces"]
    B --> C["2. Make room for kind 81<br/>without losing the 80"]
    C --> D["3-4. Gate on Colab:<br/>does the makers' code run, how fast, what cost?"]
    D --> E["5. Training run 1<br/>stopped at pass 10 of 20"]
    E --> F["Checks on the Mac:<br/>80 kinds, faces, whole app"]
    F --> G{"80 kinds held?"}
    G -- "no, 1.5 points lost" --> H["Why? Test: finish on plain photos<br/>(done: did not help)"]
    H --> J["Found: one setting differs from<br/>the makers' fine-tune recipes"]
    J --> I["Next: blend test, then decide:<br/>one more recipe, or keep YuNet"]
```

Each step had to pass before the next one cost anything.

## 3. Step 0: a free check on the Mac

**Question.** Before paying for anything: can this model be trained by us at all, and which parts of it must be allowed to change?

**Method.** Take 50 photos. Teach the finder those 50 by heart, with COCO's boxes for the 80 kinds plus YuNet's face boxes. Learning by heart proves nothing about new photos. It only proves the machinery works.

Script: `scripts/diagnostics/dfine_new_kind.py`. 25 passes, 5 photos at a time, on the Mac's processor.

**Result** (129 faces and 460 COCO boxes on the 50 photos):

| What was allowed to change | Faces boxed | 80 kinds found |
|---|---|---|
| Before teaching | 0 of 129 | 342 of 460 |
| Only the layers that name the kind | 0 of 129 | (not useful) |
| Those plus the searching part | 72 of 129 | 425 of 460 |
| Everything, the eyes in steps a tenth the size | 94 of 129 | 441 of 460 |
| **Everything** | **118 of 129** | **451 of 460** |

**Reading.** Naming layers alone are not enough: the finder has to learn to *look* at faces, not only to name them. Letting every number change works best. So the real run changes every number.

Raw output: [results/12b_new_kind.txt](results/12b_new_kind.txt).

## 4. Step 1: the lessons

**The danger.** If we train only on faces, the model sees thousands of photos where people, dogs and cups carry no label. It learns "those are nothing" and forgets them. So every lesson photo carries **both** COCO's own boxes for the 80 kinds and the face boxes.

**Who drew the faces.** YuNet, at its pass mark 0.7. This matters for honesty later: a finder taught by YuNet can at best agree with YuNet.

Script: `scripts/diagnostics/dfine_lessons.py`. It writes files in the format the makers' code reads.

| File | Photos | COCO boxes | Faces | Used for |
|---|---|---|---|---|
| `instances_train.json` | 9,065 | 72,628 | 4,792 | Teaching |
| `instances_held.json` | 213 | 1,725 | 136 | Choosing between passes |
| `instances_val.json` | 500 | 3,562 | 234 | The exam |
| `instances_val80.json` | 500 | 3,562 | 0 | The exam, 80 kinds only |
| `instances_valface.json` | 500 | 0 | 234 | The exam, faces only |

Faces narrower than 20 pixels are left out. No sticker is made from a face that small.

No photo is in two sets. The check for that is in the script and in `scripts/diagnostics/leak_check.py`.

## 5. Step 2: room for an 81st kind

**The problem.** The model has layers with exactly 80 rows, one row per kind. For 81 kinds those layers need 81 rows. The makers' code, given weights of the wrong shape, quietly throws those layers away and starts them from nothing. The finder would then have to relearn the names of all 80 kinds.

**The fix.** Widen the layers ourselves first: copy the 80 trained rows, add one new row. Then every layer matches and nothing is thrown away.

Script: `scripts/diagnostics/dfine_official_widen.py`. The heart of it, with comments added for this document:

```python
OLD = 80

# The new row must start out saying "almost surely not a face" (1 in 100).
# If it started at 50/50, the finder would call everything a face on day one
# and the first training steps would be spent undoing that.
# This number is the same one the makers' code uses for a fresh row.
START = -math.log((1 - 0.01) / 0.01)   # about -4.6


def widen(state: dict) -> tuple[dict, list[str]]:
    out, changed = {}, []
    for key, value in state.items():

        # Layers that give one score per kind. There are four of them:
        #   enc_score_head        used when choosing where in the photo to look
        #   dec_score_head.0,1,2  used in each of the three rounds of the search
        scores = key.startswith(("decoder.enc_score_head.", "decoder.dec_score_head."))

        if scores and value.shape[0] == OLD:
            new = torch.zeros((OLD + 1, *value.shape[1:]), dtype=value.dtype)
            new[:OLD] = value                                   # the 80 trained rows, untouched
            new[OLD] = START if key.endswith("bias") else 0.0   # the new row: "not this kind"
            out[key] = new
            changed.append(f"{key} {tuple(value.shape)} -> {tuple(new.shape)}")

        # A training aid: one row per kind, and a LAST row meaning "nothing".
        # So here the new kind goes in the middle and "nothing" stays last.
        elif key == "decoder.denoising_class_embed.weight" and value.shape[0] == OLD + 1:
            new = torch.zeros((OLD + 2, value.shape[1]), dtype=value.dtype)
            new[:OLD] = value[:OLD]              # the 80 kinds
            new[OLD] = value[:OLD].mean(0)       # the new kind: start as an average kind
            new[OLD + 1] = value[OLD]            # "nothing", moved to the new last place
            out[key] = new
            changed.append(f"{key} {tuple(value.shape)} -> {tuple(new.shape)}")

        else:
            out[key] = value                     # every other layer: not touched
    return out, changed
```

The script refuses to write anything unless exactly 9 layers were widened, and it has a self-test (`--self-test`).

**Proof it is harmless** (on Colab, section 6): the widened model scores exactly what the original scores.

## 6. Steps 3 and 4: the gate on Colab

**Purpose.** Spend 8 minutes, not 3 hours, to learn whether the makers' own training code runs with our files, and what the real run will cost.

Notebook: `colab/dfine_faces_gate.ipynb`.

**First attempt failed** with:

```
AttributeError: 'COCO' object has no attribute 'getAnns'
```

Cause: the makers wrote their code for version 1.6 of a marking library. Colab installed 1.8, which behaves differently. Fix: install version 1.6.8, and change one line of the makers' code so the true boxes are always read by that library. The safety check was also moved to before the long photo download, so a failure costs seconds.

**Second attempt** (8 minutes):

| Check | Result |
|---|---|
| Original D-FINE nano on our exam photos | 0.462 |
| After widening to 81 kinds | 0.462, identical |
| Same, with faces counted as things it should find | 0.456 (it finds none yet, as expected) |
| Loading the widened weights for training | `missed: [], unmatched: []`, so nothing was thrown away |
| Speed | 1.74 seconds a step, 7.5 GB of graphics memory |
| Estimate for 20 passes | about 3.1 hours, 3.7 to 4.9 units |

These marks are COCO's standard measure (0 to 1, strict). They are not our "found" percentage.

## 7. Step 5: training run 1, and its marks

### The settings

Notebook: `colab/dfine_faces_train.ipynb`. The settings file is written by `scripts/diagnostics/dfine_official_config.py`, which starts from the makers' own nano settings and changes only what differs for us:

```python
settings["num_classes"] = args.kinds               # 81

# Our files number the kinds 0..80 already. Without this line the makers' code
# renumbers them as if they were COCO's raw ids, and every name would be wrong.
settings["remap_mscoco_category"] = False

settings["epochs"] = args.passes                   # 20. The makers use 220 for a model starting from nothing

# Step sizes. The makers' steps are meant for 128 photos at a time. We can fit 32,
# so the steps shrink in the same proportion: 0.0008 becomes 0.0002.
settings["optimizer"]["lr"] = args.lr              # 0.0002 for the searching part
for group in settings["optimizer"]["params"]:
    if "lr" in group:                              # the two groups that belong to the eyes
        group["lr"] = args.eyes_lr                 # 0.0001: the eyes move at half speed, as the makers set it

settings["train_dataloader"] = {
    "total_batch_size": args.batch,                # 32 photos at a time
    "num_workers": 2,                              # a Colab machine has two processor cores
    "dataset": {
        "img_folder": args.train_photos,
        "ann_file": args.train_notes,
        # From this pass on, photos are shown plain: no zooming out, cropping or recolouring.
        "transforms": {"policy": {"epoch": plain}},        # pass 18 of 20
    },
    "collate_fn": {"stop_epoch": plain, "ema_restart_decay": 0.9999, "base_size_repeat": None},
}
```

The training itself is one command, the makers' own:

```
python train.py -c SETTINGS.yml --use-amp --seed=0 -t dfine_n_coco_81.pth
```

`-t` means "start from these weights and tune them".

### What happened, pass by pass

The mark is on the 213 held-back photos, over all 81 kinds together.

| Pass | Mark | Loss |
|---|---|---|
| 1 | 0.481 | 20.6 |
| 2 | 0.480 | 20.4 |
| 3 | 0.480 | 19.9 |
| 4 | 0.479 | 19.8 |
| 5 | 0.474 | 19.8 |
| 6 | 0.476 | 19.7 |
| 7 | 0.483 | 19.7 |
| 8 | 0.469 | 19.6 |
| 9 | 0.474 | 19.7 |
| 10 | 0.475 | 19.6 |

About 8.6 minutes a pass.

**A flaw in my notebook, found here.** This mark cannot show whether faces are being learned. Faces are 1 kind in 81, so even perfect faces move it by about 0.006, the same size as its wobble from pass to pass. For the same reason the "best pass" the makers' code keeps can be an early, lucky one.

**The repair.** An extra cell, `colab/dfine_faces_pick_cell.py`, which marks every saved pass twice, the 80 kinds and faces apart.

**The run was stopped at pass 10 of 20, on my advice,** to look at those separate marks. About 1 hour 50 minutes, about 2.5 units.

### The 80 kinds and faces apart (COCO's standard marks)

On the 213 held-back photos:

| Pass | The 80 kinds | Faces | Faces at half overlap |
|---|---|---|---|
| Before teaching | 0.488 | 0.000 | 0.000 |
| 5 | 0.473 | 0.505 | 0.825 |
| 7 (picked) | 0.483 | 0.517 | 0.809 |
| 10 | 0.474 | 0.538 | 0.848 |

The picked pass on the 500 exam photos:

| | Before | After |
|---|---|---|
| The 80 kinds | 0.462 | 0.445 |
| Faces | 0 | 0.540 |
| Faces at half overlap | 0 | 0.867 |

**A second flaw, found here.** Pass 7 looked nearly unharmed on the 213 photos (0.483 against 0.488) but lost as much as the others on the exam. 213 photos is too few to choose a pass by. It was luck.

### The three agreed checks, on the Mac

The adviser set these rules before the run. All were run from the exported browser file (`dfine_faces_pick.onnx`, 15.5 MB, which matches the trained model to 0.00001), so what was marked is what the app would run.

**Check 1: the 80 kinds against the stock finder.** Rule: no more than 1 point fewer found, at pass mark 0.3. Script: `scripts/diagnostics/faces_finetuned.py`.

| Pass mark | Stock | Taught faces | Change |
|---|---|---|---|
| 0.3 (the rule) | 88.2% | 87.5% | −0.7, **passed** |
| 0.4 (what the app uses) | 83.7% | 82.2% | **−1.5** |

The rule passes as written. But the app runs at 0.4, and there the loss is larger. Both are reported, because the second is what a visitor would feel.

**Check 2: faces.**

| Against whose faces | YuNet | Taught finder |
|---|---|---|
| YuNet's own boxes on the exam (agreement, not accuracy) | (it drew them) | 206 of 234 at pass mark 0.3 |
| Florence-2's boxes on 100 photos with people (independent) | 42 of 45 | **42 of 45** |
| Of the faces 48 pixels or wider | 19 of 20 | **19 of 20** |

By an independent teacher's faces, the student equals its teacher.

**Check 3: the whole app without YuNet.** Script: `scripts/diagnostics/app_chain.py TAUGHT.onnx`. 500 exam photos, 999 sticker-size things.

| | App now (D-FINE + YuNet) | Taught finder alone |
|---|---|---|
| Things with a good sticker | 79.4% | 77.8% |
| Junk stickers | 23.3% | 23.8% |
| Good sticker in the top row | 47.0% | 46.5% |
| Head stickers per photo, top row | 0.14 | 0.14 |

**Verdict on run 1.** Heads come out the same. Things lose 1.6 points. That gives up 1.6 good stickers in 100 to remove a 0.23 MB file, which is not worth shipping.

## 8. Is the loss real, or is the finder only less sure?

**The worry.** A pass mark is a cut on sureness. If teaching made the finder slightly less sure of everything, the same pass mark lets fewer boxes through. It would then "find" less while being just as able.

**The check.** Compare the two finders at the **same number of boxes a photo**, not at the same pass mark. Script: `scripts/diagnostics/same_budget.py`.

| Stock pass mark | Boxes a photo | Stock found | Taught found, at as many boxes | Change |
|---|---|---|---|---|
| 0.5 | 3.8 | 78.9% | 77.6% | −1.4 |
| 0.4 | 5.0 | 83.7% | 82.6% | −1.1 |
| 0.3 | 7.4 | 88.2% | 88.0% | −0.2 |

**Reading.** About 1 point remains at equal box counts. **The loss is real.**

### What exactly was lost, thing by thing

Script: `scripts/diagnostics/what_was_lost.py`. The stock finder against run 1's pass 7, on the 713 photos no run has learned from (500 exam and 213 held-back), 2,722 true things. Both finders are compared at the same number of boxes a photo.

| Things | Count | Stock found | Taught found | Change | Only stock finds | Only taught finds |
|---|---|---|---|---|---|---|
| All | 2,722 | 85.8% | 84.1% | −1.7 | 90 | 43 |
| In photos with a face | 1,040 | 83.6% | 81.3% | −2.2 | 36 | 13 |
| In photos with people, no face found | 779 | 87.8% | 86.6% | −1.2 | 23 | 14 |
| **In photos with no person and no face** | 903 | 86.6% | 84.9% | **−1.7** | 31 | 16 |
| People | 855 | 93.9% | 92.7% | −1.2 | 19 | 9 |
| Animals | 264 | 90.9% | 92.4% | +1.5 | 2 | 6 |
| Other things | 1,603 | 80.6% | 78.0% | −2.6 | 69 | 28 |

For the 2,650 things both finders can box:

| | Stock | Taught |
|---|---|---|
| How sure, on average (of the best-fitting box; see the second correction below) | 0.502 | 0.500 |
| Right name | 83.3% | 83.2% |
| How well the box fits (overlap with the true box) | 0.884 | 0.878 |

**Reading.**

- **The loss is just as large in photos with no person and no face.** So face boxes are not pushing other things out. Whatever went wrong affects every kind of photo.
- **Where both finders see a thing, they agree** on the name and nearly on the box. On sureness see the second correction below.
- **The loss is at the margin.** 133 things are found by one finder and not the other, mostly the harder "other things". The taught finder lost 90 of these and gained 43. It behaves like the stock finder shaken slightly, with twice as many losses as gains.
- **A correction.** An earlier version of this section said the taught finder was "0.08 less sure of the same box". That figure came from boxes picked because the stock finder was sure of them, which makes any other finder look less sure. Measured fairly, on true things, sureness is unchanged.
- **A second correction (22 December).** "Sureness is unchanged" was also wrong. The table above reads the sureness of the box that *fits* each thing best. A finder often has several boxes on one thing, and the best-fitting one is not always the surest. Reading the **surest** fitting box, which is the one the pass mark acts on, the taught finder is a little less sure (next part).

### What happened to each lost thing

Script: `scripts/diagnostics/why_lost.py`. Printout: `docs/results/22_why_lost.txt`. Same photos, same finders, same number of boxes a photo.

**The 90 things only the stock finder boxes.** What the taught finder has on them:

| In the taught finder | Things |
|---|---|
| A fitting box is there, with sureness within 0.1 of the pass mark | 57 |
| A fitting box is there, with sureness further below | 30 |
| A box is near but fits badly | 3 |
| No box near at all | 0 |

The other way round, all 43 things only the taught finder boxes have a fitting box in the stock finder too, 38 of them within 0.1 of the pass mark.

**How the sureness moved**, for the 2,650 things both box, by their surest fitting box:

| Average sureness of the two | Things | Taught minus stock | Share that moved down |
|---|---|---|---|
| 0.05 to 0.30 | 186 | −0.014 | 53% |
| 0.30 to 0.40 | 147 | −0.053 | 76% |
| 0.40 to 0.50 | 187 | −0.031 | 61% |
| 0.50 to 0.70 | 391 | −0.031 | 65% |
| 0.70 to 1.00 | 1,739 | −0.013 | 71% |
| All | 2,650 | −0.019 | 69% |

**By size of the thing:** small (under 5% of the photo) −2.3 points, medium −1.8, large −0.5.

**By how common the kind is in the lessons:** person −1.2; the 8 next commonest kinds −1.0; 49 kinds with 400 to 1,000 boxes −2.3; 12 kinds with 200 to 400 boxes −2.8; the 10 rarest kinds 0.0 (only 53 things, too few to read). No clear pattern.

**What the boxes are spent on**, a photo: first box on a thing 3.14 (stock) and 3.09 (taught); a second box on a thing 0.43 and 0.43; on something else 1.60 and 1.61.

**Reading.**

- **The taught finder is not blind to the lost things.** 87 of the 90 still have a box that fits. It is less sure of them, mostly by under 0.1, and they slip under the pass mark.
- **It is a little less sure of true things in general**: 0.02 on average, 0.03 to 0.05 for things near the pass mark, and 7 in 10 things moved down. Its boxes on other things did not drop by as much, so the order of its boxes got slightly worse. That is also what COCO's standard mark measures, and it fell from 0.462 to 0.445.
- **It is not doubled boxes**, and (from the table above) not faces crowding things out, and not worse-fitting boxes.
- **Small and medium things carry the loss.**
- This says **what** changed, not **why**. The why still needs the control run.

This does not yet say whether learning faces caused it or the way of training did. Faces could still cost the model capacity everywhere. Only a control run without faces separates the two (section 9).

## 9. Why does it lose the 80 kinds? Three explanations

### Explanation 1: the steps were too large

**The idea.** The loss appeared within 5 passes and faces arrived within 5 passes. So maybe the steps are too large for a model this well trained, and a gentler run would keep the 80 kinds.

**What I did.** Built a notebook with steps ten times smaller, 8 passes.

**Why I dropped it before it was run.** Two problems found while checking it against the makers' code:

1. With steps that small, the new "face" row might not move far enough in 8 passes to learn faces at all. The row starts at "1 in 100" and has a long way to travel.
2. It kept the photos zoomed and cropped throughout, which leads to explanation 2.

It was never run, so it cost nothing. **Explanation 1 is untested.**

### Explanation 2: run 1 was judged before its finishing passes

**The idea.** Until pass 18, every training photo was zoomed out with black borders, cropped and recoloured. The makers always end a training with passes on plain photos:

| Makers' own recipe | Passes | Plain from pass |
|---|---|---|
| Large model, tuned from a bigger dataset | 36 | 30 |
| Medium | 56 | 48 |
| Nano | 64 | 56 |
| Nano, trained from nothing on COCO | 160 | 148 |

The stock finder we compare against had its plain passes. Ours was stopped at pass 10 and judged there, with none. A finder that has only practised on distorted photos could do slightly worse on normal ones. That would also explain why the loss appeared at once and then stayed flat.

**My part in this.** I advised stopping at pass 10 and said more passes would not help. Passes 19 and 20 of that run were the plain ones. That advice was too hasty.

**The test.** Notebook: `colab/dfine_faces_finish.ipynb`. It takes pass 10 from Drive and runs 4 more passes on plain photos. Three design choices, each fixing an earlier flaw:

| Choice | Fixes |
|---|---|
| After every pass, the 80 kinds and faces are marked apart on our own measure (`dfine_official_mark.py`) | The per-pass mark that could not show faces |
| The last pass is the one examined, decided beforehand | Choosing a pass by luck on 213 photos |
| It stops in the first minutes if pass 10 is missing or the stock finder does not score 88.2% | Paying for a run that was wrong from the start |

How "found" is counted, from `scripts/diagnostics/dfine_official_mark.py`, with comments added here:

```python
for m in (0.4, 0.3):                 # the app's pass mark, and the rule's pass mark
    for photo, t in truths.items():

        # The finder's boxes for the 80 kinds: sure enough, not a face, and sticker-size
        # (at least 1% of the photo and 6% of each side, the same limits the app uses).
        mine = [b for p, k, b in guesses.get(photo, []) if k != FACE and p > m and big(b)]

        # Its face boxes, separately.
        faces = [b for p, k, b in guesses.get(photo, []) if k == FACE and p > m]

        # A true thing is FOUND when any box overlaps it by half or more.
        # The name on the box is not checked: the app cuts out whatever is in the box.
        found += sum(any(overlap(thing, b) >= 0.5 for b in mine) for thing in t["things"])

        # Faces are counted the same way, and the big ones (48 pixels or wider,
        # big enough for a head sticker) are also counted on their own.
        for f, side in t["faces"]:
            ok = any(overlap(f, b) >= 0.5 for b in faces)
            face_found += ok
            face_wide += ok and side >= WIDE_FACE
```

**Result** (32 minutes on Colab). On the 213 held-back photos, 884 things:

| | Found at 0.4 | Found at 0.3 | Big faces found |
|---|---|---|---|
| Stock, before teaching | 84.7% | 90.4% | 0% |
| Pass 10 (distorted photos until here) | 80.9% | 87.6% | 86% |
| Pass 11 (first plain pass) | 81.0% | 86.2% | 86% |
| Pass 12 | 81.3% | 85.2% | 86% |
| Pass 13 | 80.9% | 85.3% | 89% |
| Pass 14 | 81.3% | 85.9% | 89% |

On the 500 exam photos, 1,838 things:

| | Found at 0.4 | Found at 0.3 | Big faces found | Face boxes on a face |
|---|---|---|---|---|
| Stock, before teaching | 83.7% | 88.2% | 0% | |
| Pass 7 (section 7) | 82.2% | 87.5% | 89% | 69% |
| Pass 10 | 83.6% | 87.5% | 92% | 64% |
| **Pass 14 (the one decided beforehand)** | **82.1%** | **86.7%** | 92% | 74% |

COCO's standard marks on the exam, which do not depend on a pass mark:

| | The 80 kinds | Faces | Faces at half overlap |
|---|---|---|---|
| Stock | 0.462 | 0 | 0 |
| Pass 7 | 0.445 | 0.540 | 0.867 |
| Pass 14 | 0.442 | 0.599 | 0.902 |

**Reading.**

- **Explanation 2 is wrong.** Four plain passes did not bring the 80 kinds back. Pass 14 is 1.6 points below stock at the app's setting, the same as pass 7.
- **The plain passes helped faces**, not the 80 kinds: 0.540 to 0.599, and fewer face boxes off a face.
- **Pass 10 looks nearly equal to stock on the exam (83.6% against 83.7%) but is 3.8 points below it on the held-back photos.** It cannot be claimed as good. Three passes have now been looked at on the exam, and picking the best of them would be using the exam to choose, which is exactly the luck this document warns about.
- **The "found" figure bounces by about 1.5 points from pass to pass.** The standard mark does not: it says a steady loss of 1.5 to 2 points at every pass. So the loss is real and steady, and how sure the finder is of itself shifts from pass to pass. That bouncing is itself a clue for explanation 3.

### Explanation 3: the smoothed copy let go of the stock finder at once

**Found by reading the makers' fine-tune recipes after a web search, on 21 December. Not yet tested.**

**What the smoothed copy is.** While training, the code keeps a second copy of the model: a running average of the weights over recent steps. This copy, not the raw model, is what gets saved, marked and exported. Engineers call it the EMA.

**What the makers do when fine-tuning.** Every fine-tune recipe they publish (`configs/dfine/objects365/*_obj2coco.yml`, `configs/dfine/custom/objects365/*_obj2custom.yml`) sets two things to zero. Our run was built from the recipe for training from nothing, which leaves them on:

| Setting | Makers, when fine-tuning | Our run |
|---|---|---|
| Smoothing warm-up (`ema: warmups`) | 0 | 1000 |
| Step-size warm-up (`lr_warmup_scheduler: warmup_duration`) | 0 | 500 |

**Why it matters.** With a warm-up, the smoothed copy begins by simply copying the raw model. From nothing that is right, because the start is worthless. When fine-tuning, the start is the trained stock finder, the very thing we want to keep.

The share of the stock finder's weights still in the smoothed copy, from the formula in `src/optim/ema.py`:

| After | Makers' fine-tune setting | Our run |
|---|---|---|
| 5 passes | 87% | 0% |
| 10 passes | 75% | 0% |

```python
# src/optim/ema.py, the makers' code. Comments added here.
# d is how much of the OLD smoothed copy is kept at each step.
#   warmups = 0     -> d = 0.9999 from the first step: the copy changes very slowly
#   warmups = 1000  -> d starts near 0 and climbs: in the first steps the copy is
#                      simply overwritten by the raw model
self.decay_fn = lambda x: decay * (1 - math.exp(-x / warmups))
...
d = self.decay_fn(self.updates)
v *= d                              # keep this share of the smoothed copy
v += (1 - d) * msd[k].detach()      # and mix in this share of the raw model
```

**What fits.** The loss appeared at once and stayed flat. And with our setting the copy is averaged over only a few dozen steps, so it follows the raw model's jitter, which would explain marks bouncing from pass to pass.

**What does not prove it.** Nothing yet. Two explanations before this one also fitted the facts. Faces would also arrive more slowly in a copy that is 75% stock.

A smaller miss of the same kind: the makers' note on changing batch size says the smoothing strength should be adjusted along with the step size. We scaled the step size for 32 photos at a time and left the smoothing as it was.

**The cheap test, not yet run.** Blend the weights of the stock finder and the saved pass 10 at a few ratios (for example 70% stock, 30% taught) and mark each blend. This needs no training, about 15 minutes on Colab. It is a known method (WiSE-FT, 2022) for keeping old ability after fine-tuning, and it is roughly what the makers' smoothing setting would have done for us.

### The test that separates the causes (built, not yet run)

Notebook: `colab/dfine_faces_why.ipynb`. About 80 minutes, about 1.8 units. Two tests, each with its outcome and meaning written down beforehand:

**Test 1, no training.** Saved passes in different forms, marked on the 713 unseen photos. Weights are combined by `scripts/diagnostics/dfine_official_mix.py`.

| Form | If it scores like stock | If it scores like pass 14 |
|---|---|---|
| Pass 14 raw, against pass 14 as saved | | The "smoothed copy" was not smoothing anything in our run |
| The average of passes 11 to 14 | The loss is the missing long average (explanation 3). We also have a finder to try, at no training cost | The taught weights have truly moved somewhere worse |
| Blends of stock and pass 14 | A point between the two keeps the 80 kinds; then check whether it also has faces | No easy path back |

Two of the forms are also marked with their norm layers measured afresh, and pass 14 raw is marked both ways. That last pair is a check on the tool itself: it should give the same marks.

**Test 2, the control run.** The first run's training exactly (same 9,065 photos, same settings, same 5 passes), with the face boxes taken out of the lessons. Nothing new to learn.

| The control at pass 5, against run 1 at pass 5 | Meaning |
|---|---|
| Loses the same points | Faces are innocent. Continuing to train a finished finder this way is what costs the points |
| Keeps its points | Learning the new kind is what costs them |
| Loses about half | Both contribute |

### What the research says about the problem as a whole

- Adding a kind to a trained detector is called **class-incremental object detection**. It is a known hard problem, and some loss on the old kinds is the documented, expected outcome.
- The main known cause is old things appearing in the new lessons without labels, so the model learns they are "nothing". We avoided that by keeping COCO's boxes for all 80 kinds on every lesson photo.
- The standard further remedy is **distillation**: the old model's answers are used as a teacher while the new one trains. We do not do this.
- We never ran a **control**: the same training without faces. It would show whether faces cause the loss or the recipe does by itself.

### Has anyone else done this and hit the same problem?

Searched on 21 December 2026: the web, and the public issue trackers of D-FINE and of RT-DETR (the model D-FINE is built on).

| Who | What they did | What happened |
|---|---|---|
| TensorFlow forum user | Fine-tuned a COCO detector on 2 new kinds only | It forgot all the original kinds |
| Ultralytics discussion 6849 | Fine-tuned YOLOv8 on 300 photos of one kind | It predicted none of the other kinds. Maintainers: mix COCO photos in, use a low step size, 1,000 to 1,500 photos per kept kind. One maintainer: freezing layers would not help |
| Ultralytics forum 988 | Wanted to add 2 kinds to YOLOv8n and keep the 80 | Only answer: a method that leaves the old weights alone and adds a second head, "but it will make the model slower" |
| A YOLOv8 study (arXiv 2505.01016) | Fine-tuned on 6 fruit kinds, then measured COCO | Under 0.1 points lost, but only because the original head was kept separate and untouched: two heads, not one |
| D-FINE issue 146 | Fine-tuned D-FINE | "On the first epoch the quality drops a lot." No answer from the makers |
| D-FINE issue 169 | Fine-tuned D-FINE, unstable | A maker: prefer the Objects365 weights as a start, avoid the Objects365+COCO ones |
| D-FINE issue 108 | Fine-tuned D-FINE, poor marks | No cause found. A contributor points to their own training code instead |

What this adds up to:

- **The general problem is common and has a name.** Everyone who adds a kind to a trained detector meets forgetting. The standard cure is the one we already use: keep the old kinds' boxes in the lessons.
- **Nobody reports our exact case** (D-FINE, keep 80 kinds, add 1). Searches of both trackers for "forget", "new class" and "incremental" return nothing.
- **Nobody shows numbers for a single-head model that kept every old kind at no cost.** The one "no loss" result kept the old model untouched and added a separate head. That is what the app already does with YuNet.
- **Two open bug reports touch code our run used.** Issue 331: in the makers' second stage, changing `ema.decay` has no effect, because the formula captured the old value when it was built. Issue 361: with `--use-amp`, two parts of the loss are computed in half precision and one reads about 5 times too large. The makers' own README command uses `--use-amp`, so the stock finder was trained the same way. Neither is shown to cause our loss.

Sources for this table: [TensorFlow forum](https://discuss.tensorflow.org/t/how-to-keep-original-classes-when-finetuning-a-model/13777), [Ultralytics discussion 6849](https://github.com/orgs/ultralytics/discussions/6849), [Ultralytics forum 988](https://community.ultralytics.com/t/add-new-classes-to-yolov8n-or-yolo11n-pretrained-model-without-losing-coco-classes/988), [Fine-Tuning Without Forgetting](https://arxiv.org/abs/2505.01016), D-FINE issues [108](https://github.com/Peterande/D-FINE/issues/108), [146](https://github.com/Peterande/D-FINE/issues/146), [169](https://github.com/Peterande/D-FINE/issues/169), [331](https://github.com/Peterande/D-FINE/issues/331), [361](https://github.com/Peterande/D-FINE/issues/361).

Sources: [D-FINE repository](https://github.com/Peterande/D-FINE), [CL-DETR](https://arxiv.org/pdf/2304.03110v1.pdf), [Index-Aligned Query Distillation](https://arxiv.org/html/2508.11339v1), [MD-DETR](https://arxiv.org/html/2403.14797v2), [WiSE-FT](https://arxiv.org/abs/2109.01903v2).

### LoRA against full fine-tuning: a small trial on the Mac

**Why.** Every run so far used full fine-tuning: all 3.77 million weights free to change. The owner asked whether LoRA should have been used. LoRA freezes every trained weight and trains a small add-on next to each layer (two thin layers whose product is added to the layer's answer). In the layers that name the kinds, only the new "face" row learns, so the 80 old rows cannot change at all.

**The trial.** Script: `scripts/diagnostics/dfine_lora_trial.py`. The same harsh little test as step 0 (50 photos learned by heart, 25 passes), with one addition that step 0 lacked: after teaching, each finder is marked on **150 exam photos it did not learn from**. That is what shows forgetting.

```python
class LoraLinear(torch.nn.Module):
    """A frozen layer and a small trained add-on."""

    def __init__(self, base: torch.nn.Linear):
        super().__init__()
        self.base = base                                              # the trained layer: frozen, never changes
        self.down = torch.nn.Linear(base.in_features, RANK, bias=False)   # squeeze to 16 numbers
        self.up = torch.nn.Linear(RANK, base.out_features, bias=False)    # and back out
        torch.nn.init.zeros_(self.up.weight)                          # starts at zero: at first the finder answers exactly as before

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * SCALE           # old answer + small learned correction
```

Before the run it was checked that a finder with the add-ons in place answers exactly as the stock finder does (difference 0.0).

**Result** (raw: `results/20_lora_trial.txt`):

| Way | Weights trained | The 80 kinds found on unseen photos (before: 83.9%) | Faces found on unseen photos (of 56) | Big faces (of 21) | Face boxes drawn, and share on a face |
|---|---|---|---|---|---|
| Full fine-tuning | 3.77 million | 66.7% (−17.2) | 46 | 15 | 374, 61% |
| **LoRA on every layer** | 0.68 million | **71.0% (−12.9)** | 46 | 17 | 133, 62% |
| LoRA on the searching part only | 0.29 million | 80.1% (−3.8) | 23 | 6 | 290, 17% |

**Reading.**

- **LoRA on every layer did better than full fine-tuning here on both counts.** It learned faces just as well (46 of 56, and 17 big ones against 15), forgot less of the 80 kinds (12.9 points against 17.2), and drew far fewer stray face boxes (133 against 374).
- **LoRA on the searching part only** kept the 80 kinds best but hardly learned faces. This is the "learns less, forgets less" pattern the research describes.
- **The owner's instinct had merit.** When asked, the answer given was that LoRA was probably not the right first choice. This trial says it deserves a real run.

**What this trial cannot say.**

- The losses here (13 to 17 points) are huge because 50 photos were learned by heart. A real run on 9,065 photos lost 1.5 points. Whether LoRA's edge survives at that scale is not known.
- 150 photos, one run of each way. The gap between LoRA and full fine-tuning is 24 things out of 558.
- LoRA was given larger steps (0.001) than full fine-tuning (0.0002), as is usual for it. That is a difference in recipe, not only in method.

**The real run (22 December, 94 minutes on Colab).** The makers' training code has no LoRA, so it was added: `scripts/diagnostics/dfine_official_lora.py`, switched on in one place of their code by `colab/dfine_faces_lora.ipynb`.

| | First run (full) | LoRA run |
|---|---|---|
| Weights that change | all 3.8 million | none of the trained ones; add-ons of rank 16 next to every layer |
| The layers that name the kinds | all 81 rows free | only the new row has a trained part; the 80 old rows cannot change |
| Norm layers' running measurements | follow the lesson photos | locked at the stock finder's |
| Lesson photos | 9,065 | the same |
| Passes | 10, then 4 plain | 8, then 2 plain |
| Step size | 0.0002 | 0.001 |

Decided beforehand: the last pass is examined, and it passes if on the exam it finds the 80 kinds within half a point of stock at the app's pass mark and at least 85% of the big faces.

Before training, the notebook proves on the real finder that fresh add-ons change no answer, that a copy agrees, that the norm layers stay locked, and that folding the add-ons into ordinary weights gives the same answers. The same proofs pass on a small made-up model on the Mac (`--self-test`). On Colab all of them passed on the real finder: 128 layers got an add-on, 5 naming layers got a new-row part, 79 norm layers were locked, 0.59 million numbers trained against 3.78 million frozen.

**Result: it failed the mark set beforehand.** Printout: `docs/results/21_lora_run.txt`.

On the 500 exam photos, last pass:

| | Stock | LoRA, pass 10 | First run, pass 7 (in the app) | First run, pass 14 |
|---|---|---|---|---|
| 80 kinds found at 0.4 | 83.7% | 82.3% (−1.4) | 82.2% (−1.5) | 82.1% (−1.6) |
| 80 kinds found at 0.3 | 88.2% | 87.2% (−1.0) | 87.5% (−0.7) | 86.7% (−1.5) |
| COCO's standard mark, 80 kinds | 0.462 | 0.448 | 0.445 | 0.442 |
| Big faces found | 0 | 93% | not measured this way | 92% |
| Face boxes on a real face | | 73% | | 74% |
| COCO's standard mark, faces | | 0.590 | 0.540 | 0.599 |

- The mark allowed half a point of loss on the 80 kinds. The loss was 1.4 points. The face half of the mark passed.
- LoRA and full fine-tuning end in the same place. Two very different ways of training lose the same 1.4 to 1.6 points.
- On the 213 held-back photos the 80 kinds fell pass after pass for 8 passes (83.6% down to 81.0%; stock 84.7%), then rose on the two plain passes (82.5%, 82.9%). In the first run the plain passes did not help the 80 kinds.

**What this rules out.** In this run the 80 old rows of the naming layers could not change, and the norm layers' measurements were locked at the stock finder's. The loss happened anyway. So neither "the old rows drifted" nor "the norm measurements drifted" is the cause, and "every weight was free" is not the cause either.

**What it does not tell us.** Whether the points go because a new kind is being learned, or because the finder is being trained further on these 9,065 photos at all. Only the control run (the same training without faces, above) separates those two.

## 10. Mistakes, in one place

| Mistake | How it was found | What changed |
|---|---|---|
| Gate notebook crashed on the marking library version | First gate run | Version pinned, one line of the makers' code changed |
| The per-pass mark could not show faces | Reading the first progress paste | Extra cell, then a marking script for our own measures |
| The "best pass" was chosen on 213 photos | Pass 7 looked fine there and was not on the exam | The pass to examine is now decided beforehand |
| The agreed rule was at pass mark 0.3, the app runs at 0.4 | Mac check 1 | Both are reported |
| I advised stopping at pass 10 and said more passes would not help | Reading the makers' recipes afterwards | The plain-finish test |
| I named "steps too large" as the cause without a test | Checking the gentler notebook before handing it over | That notebook was dropped unrun |
| I named "no plain passes" as the likely cause | Four plain passes did not bring the 80 kinds back | Recorded as wrong |
| The run was built from the makers' from-nothing recipe, not their fine-tune recipe, so the smoothed copy dropped the stock weights at once | Web search, then reading every fine-tune recipe they publish | Explanation 3, to be tested |
| No control run without faces | Reading the research on this problem | Built into the diagnosis notebook |
| I said the taught finder was "less sure" and that marks "bounce" between passes | The thing-by-thing check (section 8): sureness is unchanged, and the bounce was two different photo sets disagreeing | Corrected in section 8 |
| The method options (full fine-tuning, LoRA, distillation, a separate model) were never laid out before the first paid run, and when asked I said LoRA was probably not the right first choice | The owner asked; the Mac trial then gave LoRA an edge | Trial recorded in section 9; a real LoRA run is on the list |
| After the Mac trial I expected LoRA to forget less on the real run | The real run: it lost 1.4 points, the same as full fine-tuning | Recorded in section 9. A 50-photo trial did not predict the real run |
| I "corrected" the less-sure claim to "sureness is unchanged", reading the sureness of the best-fitting box instead of the surest fitting one | Building the next check, a band of things showed impossible numbers | Section 8, second correction: the finder is about 0.02 less sure of true things |
| A script still pointed at `site/models/dfine.onnx` as the stock finder after that file became the taught one | Reading the script before reusing it | It now reads the copy kept in `runs/site_before_faces/` |
| Three causes named from what "fits", none isolated | The user pointed it out | A notebook with a control run and outcomes written down beforehand |

## 11. What is established, and what is not

**Established:**

- Our tools and the makers' code can teach D-FINE nano a new kind.
- Widening from 80 to 81 kinds costs nothing by itself.
- Faces reach YuNet's level in under 10 passes on 9,065 photos.
- The taught finder exports to a 15.5 MB browser file that matches the trained model.
- With this recipe the 80 kinds lose about 1.5 points found, or 2 points on COCO's standard mark, at every pass looked at. The loss is real, not only lower sureness.
- Passes on plain photos at the end improve faces. They did not restore the 80 kinds in the first run.
- LoRA on every layer, with the old naming rows frozen and the norm layers locked, loses the same 1.4 points. Changing from full fine-tuning to LoRA does not change the loss.

**Not established:**

- Why the 80 kinds are lost.
- Whether any recipe keeps them fully.

**Ideas not yet tried** (none promised to work):

| Idea | Cost |
|---|---|
| Blend the stock weights with the taught ones (section 9, explanation 3) | about 15 minutes on Colab, no training |
| Rerun with the makers' fine-tune settings for smoothing and warm-up | about 1.5 hours on Colab |
| A control run without faces | about 1.5 hours on Colab |
| Rehearse on more COCO photos (29,000 instead of 9,065) | about 3 times the cost per pass |
| Distillation from the stock finder | new code, then a run |
| Keep YuNet | nothing. It works today |

## 12. In the app

On the evening of 21 December 2026 the owner decided to put the taught finder in the app, knowing the cost measured in section 7. The file is run 1's pass 7 (`dfine_faces_pick.onnx`), the one that went through every check in section 7.

**What changed in the app** (`site/app.js`, `finder/ready.py`):

| | Before | After |
|---|---|---|
| Files loaded for finding | `dfine.onnx` (80 kinds) and `yunet.onnx` | `dfine.onnx` (81 kinds, the last one "face") |
| Pass mark for things | 0.4 | 0.4 |
| Pass mark for faces | 0.7 (YuNet's scale) | 0.3 (the taught finder's scale) |
| Two boxes on one face | YuNet's own rule | The surer one stays when they overlap by 0.3 or more |

**Why 0.3 for faces.** On the exam it gives the same number of head stickers in the gold row as YuNet did (0.14 a photo), and on the owner's photos it finds both faces of the couple and both on the bike photo, where 0.4 finds one each.

**The owner's four photos, in a real browser** (`results/19_one_finder_own_photos.txt`):

| Photo | Before: gold row | After: gold row |
|---|---|---|
| Bike | 2 faces, 2 people | 2 faces, 2 people, the motorcycle |
| Cat | a chair | the cat |
| Couple | 2 people, 1 face | 2 people, 1 face, and the second face behind "show more" |
| Group | 5 faces, 4 people | 5 faces, 4 people |

Four photos prove nothing about the average, and the exam says the average is slightly worse for everyday things. They do show that nothing the owner cares about broke.

**What a visitor gains:** nothing they can see. One file less to load (0.23 MB), one model less to start.

**What the project gains:** the app now runs a model we trained, and the method for adding a kind is proven end to end, from lessons to browser.

**Licence.** D-FINE nano is under Apache 2.0, which asks that changed files say so. `site/licences.txt` now states that the model was trained further by us and how. YuNet (MIT) is no longer shipped and is credited there as the maker of the lessons' face boxes.

## 13. Cost so far

| Session | Time | Units (about) |
|---|---|---|
| Gate, two runs | 15 minutes | 0.4 |
| Training run 1, passes 1 to 10, with the extra cell | 1 hour 50 minutes | 2.5 |
| Plain finish, 4 passes | 32 minutes | 0.7 |
| LoRA run, 10 passes | 94 minutes | 2.1 |
| Everything on the Mac | | 0 |

## 14. Files

| File | What it is |
|---|---|
| `scripts/diagnostics/dfine_new_kind.py` | Step 0, the free Mac check |
| `scripts/diagnostics/dfine_lessons.py` | Builds the lesson files |
| `scripts/diagnostics/dfine_lessons_split.py` | A larger held-back set (1,000 photos) for a later run |
| `scripts/diagnostics/dfine_official_widen.py` | Room for an 81st kind |
| `scripts/diagnostics/dfine_official_config.py` | Writes the settings file for the makers' code |
| `scripts/diagnostics/dfine_official_mark.py` | Marks the 80 kinds and faces apart, our own measure |
| `scripts/diagnostics/dfine_official_export.py` | Writes the browser file and checks it against the model |
| `scripts/diagnostics/faces_finetuned.py` | Mac checks 1 and 2 |
| `scripts/diagnostics/app_chain.py` | Mac check 3, the whole app |
| `scripts/diagnostics/same_budget.py` | Is the loss real or only lower sureness |
| `scripts/diagnostics/what_was_lost.py` | The loss thing by thing, split by photos with and without faces |
| `scripts/diagnostics/dfine_official_mix.py` | Averages and blends of saved weights, no training |
| `scripts/diagnostics/dfine_lora_trial.py` | LoRA against full fine-tuning, marked on photos not learned from |
| `scripts/diagnostics/dfine_official_lora.py` | LoRA for the makers' training code: add-ons, folding them back, self-test |
| `scripts/diagnostics/dfine_lessons_why.py` | Lesson files for the control run and the 713 unseen photos |
| `colab/dfine_faces_gate.ipynb` | The 8-minute gate |
| `colab/dfine_faces_train.ipynb` | Training run 1 |
| `colab/dfine_faces_pick_cell.py` | The extra cell: every saved pass, two marks |
| `colab/dfine_faces_finish.ipynb` | The plain finish |
| `colab/dfine_faces_why.ipynb` | The diagnosis: no-training tests and the control run |
| `colab/dfine_faces_lora.ipynb` | The real LoRA run |
| `runs/dfine_faces_run1/` (not in git) | The taught finder and the raw Mac printouts |
| Google Drive `hidden-stickers/dfine_faces_run1/` | Every saved pass of run 1 |
| Google Drive `hidden-stickers/dfine_faces_run1_finish/` | Passes 11 to 14 and `dfine_faces_finish.onnx` |

The makers' code: https://github.com/Peterande/D-FINE (Apache 2.0). YuNet: OpenCV model zoo (MIT).
