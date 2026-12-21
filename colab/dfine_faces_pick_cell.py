# Paste this into a NEW cell at the bottom of dfine_faces_train.ipynb and run it, either AFTER the result block has
# printed or after interrupting the training (it then marks the passes saved so far). Before disconnecting.
# About 12 minutes. It needs nothing downloaded: everything it uses is already on the machine.
#
# Why: the training code keeps as "best" the pass with the highest mark over all 81 kinds together. Faces are one
# kind in 81, so that mark hardly moves when faces are learned, and the "best" can be an early pass that knows few
# faces. This marks every saved pass on the 213 held-back photos for the 80 kinds and for faces SEPARATELY, picks the
# pass that is best at faces without having lost the 80 kinds, and only then marks that pass on the exam photos.
held = json.loads((OURS / "instances_held.json").read_text())
(OURS / "instances_held80.json").write_text(json.dumps({"images": held["images"], "annotations": [a for a in held["annotations"] if a["category_id"] != 80], "categories": held["categories"][:80]}))
(OURS / "instances_heldface.json").write_text(json.dumps({"images": held["images"], "annotations": [a for a in held["annotations"] if a["category_id"] == 80], "categories": held["categories"][80:]}))

def on_held(tag, weights):
    both = {}
    for what, notes in (("kinds80", "instances_held80.json"), ("faces", "instances_heldface.json")):
        both[what] = marks(run(f"python train.py -c {settings(f'held_{tag}_{what}', 81, 'held', OURS / notes)} --test-only -r {weights}", cwd=REPO, quiet=True))
    return both

saved = [("before", WIDER)] + [(p.stem, p) for p in sorted(OUT.glob("checkpoint*.pth"))] + [(n.replace(".pth", ""), OUT / n) for n in ("last.pth", "best_stg1.pth", "best_stg2.pth") if (OUT / n).exists()]
TABLE = {}
for tag, path in saved:
    TABLE[tag] = on_held(tag, path)
    print(f"{tag:<16} the 80 kinds {TABLE[tag]['kinds80']['AP']}   faces {TABLE[tag]['faces']['AP']} (at half overlap {TABLE[tag]['faces']['AP50']})", flush=True)

floor = TABLE["before"]["kinds80"]["AP"] - 0.005  # a pass may be this much worse at the 80 kinds on these 213 photos and still be chosen
allowed = [tag for tag in TABLE if tag != "before" and TABLE[tag]["kinds80"]["AP"] is not None and TABLE[tag]["kinds80"]["AP"] >= floor and TABLE[tag]["faces"]["AP"] is not None]
PICK = max(allowed, key=lambda tag: TABLE[tag]["faces"]["AP"]) if allowed else None
print("=" * 70)
print("EVERY SAVED PASS ON THE 213 HELD-BACK PHOTOS (the exam photos were not used to choose):")
for tag in TABLE:
    print(f"  {tag:<16} the 80 kinds {TABLE[tag]['kinds80']}")
    print(f"  {'':<16} faces alone  {TABLE[tag]['faces']}")
if PICK is None:
    print("NO PASS kept the 80 kinds within 0.005 of where they started. Nothing is picked.")
else:
    chosen = dict(saved)[PICK]
    print(f"PICKED: {PICK} (best at faces among the passes that kept the 80 kinds)")
    print("THE PICK ON THE 500 EXAM PHOTOS:")
    print("  the 80 kinds, before any teaching:", BEFORE)
    print("  the 80 kinds, the pick:           ", exam("pick_80", chosen, 81, "instances_val80.json"))
    print("  faces alone (YuNet drew the truth):", exam("pick_face", chosen, 81, "instances_valface.json"))
    try:  # the browser file: if this last step fails, everything above still stands
        run("pip install -q onnx onnxruntime", quiet=True)
        one_photo = COCO / (OURS / "photos_val.txt").read_text().split()[0]
        print("\n".join(run(f"python {OURS}/dfine_official_export.py {REPO} {SETTINGS} {chosen} {OUT / 'dfine_faces_pick.onnx'} {one_photo}", quiet=True)[-3:]))
    except (SystemExit, Exception) as problem:
        print("NOTE: the browser file was not written:", str(problem)[:300])
print("=" * 70)
