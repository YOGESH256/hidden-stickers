"""Write a settings file for the official D-FINE training code: the nano finder on our own lesson files.

    python dfine_official_config.py REPO NAME --kinds 81 --train-photos DIR --train-notes FILE \\
        --val-photos DIR --val-notes FILE --passes 30 --batch 32 --lr 0.0002 --eyes-lr 0.0001 --out DIR

REPO is a copy of https://github.com/Peterande/D-FINE. The file is written next to the official
nano settings it starts from (configs/dfine/custom/dfine_hgnetv2_n_custom.yml) as NAME.yml, and its
path is printed. Only what differs for us is changed:

  kinds          how many kinds the finder answers with (80, or 81 with "face"); our files number
                 them 0, 1, 2, ..., so the official code is told not to renumber them
  photos, notes  where the photos and their boxes are
  passes         the official file trains a fresh nano for 220 passes; continuing a trained one needs far fewer
  batch, lr      the official steps are for 128 photos at a time; with fewer photos at a time the
                 steps shrink in proportion (the official "linear scaling law")
  workers        2: a rented Colab machine has two processor cores
"""
import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("name")
    parser.add_argument("--kinds", type=int, required=True)
    parser.add_argument("--train-photos", required=True)
    parser.add_argument("--train-notes", required=True)
    parser.add_argument("--val-photos", required=True)
    parser.add_argument("--val-notes", required=True)
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0002, help="step size for the searching part")
    parser.add_argument("--eyes-lr", type=float, default=0.0001, help="step size for the eyes (the backbone)")
    parser.add_argument("--plain-from", type=int, default=None, help="the pass from which photos are no longer zoomed, cropped or recoloured (default: the last tenth)")
    parser.add_argument("--no-second-stage", action="store_true", help="from --plain-from on the photos are plain, but the official second stage is not entered: it stops saving every pass and reloads the best one, which we do not want when marking each pass ourselves")
    parser.add_argument("--print-every", type=int, default=10, help="steps between progress lines")
    parser.add_argument("--save-every", type=int, default=1, help="passes between numbered copies of the weights (the newest and the best are saved every pass anyway)")
    parser.add_argument("--out", required=True, help="where the training code saves its files")
    args = parser.parse_args()

    folder = args.repo / "configs" / "dfine" / "custom"
    settings = yaml.safe_load((folder / "dfine_hgnetv2_n_custom.yml").read_text())
    plain = args.plain_from if args.plain_from is not None else max(1, args.passes - max(1, args.passes // 10))
    settings["output_dir"] = args.out
    settings["num_classes"] = args.kinds
    settings["remap_mscoco_category"] = False
    settings["epochs"] = args.passes
    settings["print_freq"] = args.print_every
    settings["checkpoint_freq"] = args.save_every
    settings["optimizer"]["lr"] = args.lr
    for group in settings["optimizer"]["params"]:
        if "lr" in group:  # the two groups for the eyes
            group["lr"] = args.eyes_lr
    settings["train_dataloader"] = {
        "total_batch_size": args.batch, "num_workers": 2,
        "dataset": {"img_folder": args.train_photos, "ann_file": args.train_notes, "transforms": {"policy": {"epoch": plain}}},
        "collate_fn": {"stop_epoch": 100000000 if args.no_second_stage else plain, "ema_restart_decay": 0.9999, "base_size_repeat": None},
    }
    settings["val_dataloader"] = {"total_batch_size": 32, "num_workers": 2, "dataset": {"img_folder": args.val_photos, "ann_file": args.val_notes}}
    path = folder / f"{args.name}.yml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    print(path)


if __name__ == "__main__":
    main()
