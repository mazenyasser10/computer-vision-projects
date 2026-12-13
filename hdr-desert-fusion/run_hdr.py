#!/usr/bin/env python3
"""Run the full HDR pipeline on a bracket folder or a synthetic desert scene.

Examples
  python run_hdr.py --synthetic --out outputs/synthetic
  python run_hdr.py --synthetic --motion --deghost --out outputs/ghost
  python run_hdr.py --input data/pyramids_bracket --crf debevec --deghost --out outputs/pyramids
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hdr_fusion import align, crf, deghost, fusion, io, merge, metrics, synth, tonemap


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 10 + 11 * len(text)), 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def contact_sheet(rows: list[list[tuple[str, np.ndarray]]], width: int = 360) -> np.ndarray:
    lines = []
    ncols = max(len(r) for r in rows)
    for r in rows:
        tiles = []
        for name, im in r:
            h = int(im.shape[0] * width / im.shape[1])
            tiles.append(_label(cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA), name))
        while len(tiles) < ncols:
            tiles.append(np.zeros_like(tiles[0]))
        lines.append(np.hstack(tiles))
    return np.vstack(lines)


def plot_response(g: np.ndarray, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for c, col in zip(range(3), ("tab:blue", "tab:green", "tab:red")):
        ax.plot(g[:, c], np.arange(256), color=col, label="BGR"[c])
    ax.plot(crf.gamma_response()[:, 0], np.arange(256), "k--", lw=1, label="sRGB")
    ax.set_xlabel("log exposure  g(Z) = ln E + ln t")
    ax.set_ylabel("pixel value Z")
    ax.set_title("Recovered camera response")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="folder with 3-5 exposures (+ exposures.csv or EXIF)")
    src.add_argument("--synthetic", action="store_true", help="render a synthetic desert bracket")
    ap.add_argument("--out", type=Path, default=Path("outputs/run"))
    ap.add_argument("--crf", choices=["gamma", "debevec"], default="debevec")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--deghost", action="store_true", help="stretch goal: reject moving content")
    ap.add_argument("--motion", action="store_true", help="synthetic only: add a walking figure")
    ap.add_argument("--shift", type=int, default=4, help="synthetic only: max handheld shift in px")
    ap.add_argument("--save-bracket", action="store_true", help="synthetic only: also write the frames")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gt = None
    if args.synthetic:
        gt = synth.desert_radiance()
        times = synth.DEFAULT_TIMES
        images, true_shifts = synth.render_bracket(gt, times, max_shift=args.shift, moving_object=args.motion)
        if args.save_bracket:
            io.save_bracket(args.out / "bracket", images, times)
        print("true shifts (dx, dy):", true_shifts)
        if args.motion:  # ground truth = scene as seen in the reference frame
            gt = synth.add_walker(gt, len(times) // 2, len(times))
    else:
        images, times, paths = io.load_bracket(args.input)
        print("loaded", [p.name for p in paths], "times", times)

    ref = len(images) // 2
    if not args.no_align:
        images, offsets = align.align_bracket(images, ref)
        print("MTB offsets (dx, dy):", offsets)

    g = crf.debevec_response(images, times) if args.crf == "debevec" else crf.gamma_response()
    np.save(args.out / "response.npy", g)
    plot_response(g, args.out / "response.png")

    weights = masks = None
    if args.deghost:
        weights, masks = deghost.ghost_weights(images, times, g, ref)
        ghost_vis = np.any(masks, axis=0).astype(np.uint8) * 255
        cv2.imwrite(str(args.out / "ghost_mask.png"), ghost_vis)

    hdr = merge.merge_radiance(images, times, g, weights)
    cv2.imwrite(str(args.out / "radiance.hdr"), hdr)

    results = {name: op(hdr) for name, op in tonemap.OPERATORS.items()}
    results["mertens"] = fusion.exposure_fusion(images, extra_weights=weights)
    for name, im in results.items():
        cv2.imwrite(str(args.out / f"tonemap_{name}.png"), im)

    shadows, highlights = metrics.shadow_highlight_masks(hdr)
    report: dict = {"times": [float(t) for t in times], "results": {}}
    for name, im in [("middle exposure", images[ref])] + list(results.items()):
        clip = metrics.clipped_fraction(im)
        report["results"][name] = {
            "clipped_black": round(clip["black"], 4),
            "clipped_white": round(clip["white"], 4),
            "shadow_detail": round(metrics.region_detail(im, shadows), 2),
            "highlight_detail": round(metrics.region_detail(im, highlights), 2),
        }
    if gt is not None:
        valid = metrics.luminance(gt) < 1000  # the sun disk is clipped in every frame
        report["log_radiance_rmse"] = round(metrics.log_radiance_rmse(hdr, gt, valid), 4)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))

    sheet = contact_sheet(
        [
            [(f"t={t:.4g}", im) for t, im in zip(times, images)],
            [(n, im) for n, im in results.items()]
            + ([("ghost mask", cv2.cvtColor(ghost_vis, cv2.COLOR_GRAY2BGR))] if args.deghost else []),
        ]
    )
    cv2.imwrite(str(args.out / "comparison.png"), sheet)
    print(json.dumps(report, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
