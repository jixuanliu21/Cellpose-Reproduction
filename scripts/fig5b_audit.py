"""Run the paper's fixed cyto3 generalist evaluation on the public PNG archive."""
import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import minimum_filter, maximum_filter

from evaluate import verify_checkpoint


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(args):
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(args.weights)
    from cellpose import io, metrics, models

    assert importlib.metadata.version("cellpose") == "3.1.1.1"
    paths = sorted(args.data.glob("*_img.png"))
    assert [p.name for p in paths] == [f"{i:03}_img.png" for i in range(68)]
    assert sha(args.data.parent / "test.zip") == "1f11225ab5a3264276048f4bb68a391ea033ccc448eb02f27b3b64718182c924"
    paths = paths[:args.limit]
    images, gold = [], []
    for path in paths:
        maskpath = path.with_name(path.name.replace("_img", "_masks"))
        image, mask = io.imread(str(path)), io.imread(str(maskpath))
        assert image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint16
        with Image.open(path) as old_image:
            assert np.array_equal(image >> 8, np.asarray(old_image.convert("RGB"))), path
        assert np.array_equal(mask, np.asarray(Image.open(maskpath)))
        assert mask.shape == image.shape[:2] and np.array_equal(np.unique(mask), np.arange(mask.max()+1))
        images.append(image)
        gold.append(mask)

    expected = {"cyto3": "2dc3087a8abd7da46d1ab0ddd5824639933cc3ff63b382af3fa1939a392db93c",
                "size_cyto3.npy": "87f91feb48019b4dfb0400e7bbb89aca5873368686815aa7b4431c0faee97fc5"}
    for name, digest in expected.items():
        assert sha(args.weights / name) == digest, name
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Native MPS is unavailable")
    model = models.Cellpose(gpu=args.device == "mps", model_type="cyto3", device=device)
    checkpoint = verify_checkpoint(args.weights / "cyto3", model.cp.net)
    assert str(model.cp.device) == args.device
    assert np.isclose(model.cp.diam_mean, 30)
    assert all(np.isfinite(np.asarray(v)).all() for v in model.sz.params.values())
    assert inspect.signature(model.cp.eval).parameters["cellprob_threshold"].default == 0.0
    channels = [2, 1] if args.public_png_channels else [1, 2]
    red_zero_count = sum(not np.any(image[..., 0]) for image in images)
    if args.public_png_channels:
        from cellpose import transforms
        for image in images:
            mapped = transforms.convert_image(image, channels=channels, nchan=2)
            if not np.array_equal(mapped[..., 0], image[..., 1]) or np.ptp(mapped[..., 0]) == 0:
                raise ValueError("PNG primary plane is not the nonconstant green channel")
        if args.limit == 68 and red_zero_count != 52:
            raise ValueError(f"Unexpected red-zero cohort size: {red_zero_count}")
    params = dict(diameter=0, channels=channels, normalize=True, invert=False,
                  batch_size=8, tile_overlap=0.5, flow_threshold=0.4,
                  cellprob_threshold=0.0, augment=True, bsize=224, niter=None)
    args.output.mkdir(parents=True, exist_ok=False)
    for out in ("predictions", "overlays"):
        (args.output / out).mkdir()
    config = dict(cellpose="3.1.1.1", release_commit="fb22843e70d03f7884c301b7b72bedd7d9c3d2d9",
                  torch=torch.__version__, device=args.device, params=params,
                  network_diameter_mean=float(model.cp.diam_mean), checkpoints=expected,
                  strict_loading=checkpoint["strict_load"], image_loader="cellpose.io.imread native uint16 RGB",
                  legacy_8bit_control=args.legacy_8bit_control,
                  red_channel_zero_images=red_zero_count,
                  verified_green_primary=args.public_png_channels,
                  mask_loader="cellpose.io.imread uint16 instance IDs", n=len(paths),
                  mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                  dependencies={name: importlib.metadata.version(name) for name in
                                ("numpy", "scipy", "numba", "opencv-python-headless", "pillow")},
                  size_estimator=model.pretrained_size, input_archive_sha256=sha(args.data.parent / "test.zip"))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config), flush=True)
    start = time.perf_counter()
    with torch.inference_mode():
        inputs = [(image >> 8).astype(np.uint8) for image in images] if args.legacy_8bit_control else images
        pred, _, _, diameters = model.eval(inputs, **params)
    ap, tp, fp, fn = metrics.average_precision(gold, pred, threshold=np.arange(0.5, 1.05, 0.05))
    rows = []
    for i, (path, image, truth, prediction, diameter) in enumerate(zip(paths, images, gold, pred, diameters)):
        assert truth.shape == prediction.shape
        ids_gt = np.unique(truth)
        ids_pred = np.unique(prediction)
        n_true, n_pred = int((ids_gt > 0).sum()), int((ids_pred > 0).sum())
        t, f, n = int(tp[i, 0]), int(fp[i, 0]), int(fn[i, 0])
        assert t + f == n_pred and t + n == n_true and np.isclose(ap[i, 0], t / (t + f + n))
        stem = path.name.removesuffix("_img.png")
        Image.fromarray(prediction.astype(np.uint16)).save(args.output / "predictions" / f"{stem}.png")
        overlay = (image >> 8).astype(np.uint8)
        for mask, color in ((truth, (224, 102, 255)), (prediction, (255, 222, 0))):
            edge = (mask > 0) & (minimum_filter(mask, size=3) != maximum_filter(mask, size=3))
            overlay[edge] = color
        Image.fromarray(overlay).save(args.output / "overlays" / f"{stem}.png")
        rows.append(dict(image=path.name, ap50=float(ap[i, 0]), tp50=t, fp50=f, fn50=n,
                         predicted_instances=n_pred, ground_truth_instances=n_true,
                         estimated_diameter=float(diameter), inference_rescale=30 / float(diameter)))
    with (args.output / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scores = [row["ap50"] * 100 for row in rows]
    sd = statistics.stdev(scores)
    summary = dict(n=len(rows), mean_ap50_percent=statistics.mean(scores), sd_pp=sd,
                   sem_pp=sd / len(rows)**.5, pooled_ap50_percent=100 * sum(r["tp50"] for r in rows) /
                   sum(r["tp50"] + r["fp50"] + r["fn50"] for r in rows),
                   seconds=time.perf_counter()-start)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--limit", type=int, choices=(5, 68), required=True)
    parser.add_argument("--legacy-8bit-control", action="store_true")
    parser.add_argument("--public-png-channels", action="store_true")
    args = parser.parse_args()
    if args.legacy_8bit_control and args.limit != 5:
        parser.error("Legacy read control is restricted to the five verification images")
    main(args)
