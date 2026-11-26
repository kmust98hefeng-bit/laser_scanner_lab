"""Analyze raw stationary exposure sweeps with a previously frozen ROI file."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def patch_values(image, rects):
    return np.concatenate([image[y0:y1, x0:x1].ravel() for x0, y0, x1, y1 in rects])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    roi = json.loads(args.roi.read_text(encoding="utf-8"))
    (args.output / "frozen_roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
    width, height = roi["image_size"]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.array(roi["board_polygon"], np.int32)], 1)
    board_mask = mask.astype(bool)
    board_area = int(mask.sum())
    all_rows, sections, hashes = [], [], []
    examples = {}
    traces = {}
    sessions = []
    for folder in args.runs:
        session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        sessions.append(session)
        records = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        if session["status"] != "capture_completed" or len(records) != session["saved_count"]:
            raise RuntimeError(f"Incomplete capture: {folder}")
        for entry in records:
            path = folder / entry["image_path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["image_sha256"]:
                raise RuntimeError(f"Image hash mismatch: {path}")
            hashes.append({"image_path": str(path.resolve()), "sha256": digest})
            image = np.array(Image.open(path))
            if image.shape != (height, width) or image.dtype != np.uint8:
                raise RuntimeError(f"Unexpected layout: {path}")
            white = patch_values(image, roi["white_patches"]).astype(float)
            black = patch_values(image, roi["black_patches"]).astype(float)
            row = {"run_id": folder.name, "step": entry["step"], "repeat": entry["repeat"],
                   "role": entry["role"], "exposure_us": entry["exposure_readback_us"],
                   "image_path": str(path.resolve()),
                   "board_full_scale_pixels": int(((image == 255) & board_mask).sum()),
                   "white_median_dn": float(np.median(white)), "white_mean_dn": float(white.mean()),
                   "black_median_dn": float(np.median(black)), "black_mean_dn": float(black.mean()),
                   "white_black_mean_difference_dn": float(white.mean() - black.mean())}
            all_rows.append(row)
            if entry["role"] != "measurement":
                continue
            exposure = entry["exposure_readback_us"]
            examples.setdefault(exposure, image)
            for name, section in roi["laser_sections"].items():
                a, b = np.array(section["guide"], float)
                for x in section["x_positions"]:
                    y = int(round(a[1] + (x-a[0]) * (b[1]-a[1]) / (b[0]-a[0])))
                    hy, hx = roi["section_half_height_y"], roi["section_half_width_x"]
                    crop = image[y-hy:y+hy+1, x-hx:x+hx+1].astype(float)
                    profile = crop.mean(axis=1)
                    peak = float(np.median(crop.max(axis=0)))
                    background = float(np.median(np.concatenate([crop[:12].ravel(), crop[-12:].ravel()])))
                    peak_index = int(profile.argmax())
                    half = background + (float(profile.max()) - background) / 2
                    left = right = peak_index
                    while left > 0 and profile[left-1] >= half:
                        left -= 1
                    while right + 1 < len(profile) and profile[right+1] >= half:
                        right += 1
                    sections.append({"run_id": folder.name, "step": entry["step"],
                        "repeat": entry["repeat"], "exposure_us": exposure,
                        "section": name, "x": x, "guide_y": y,
                        "peak_column_median_dn": peak, "raw_max_dn": int(crop.max()),
                        "background_dn": background, "peak_excess_dn": peak-background,
                        "full_scale_pixels": int((crop == 255).sum()),
                        "vertical_fwhm_proxy_px": right-left+1,
                        "width_censored": bool(crop.max() == 255 or left == 0 or right == len(profile)-1)})
                    traces.setdefault((name, x), {}).setdefault(exposure, []).append(peak)
    measurements = [r for r in all_rows if r["role"] == "measurement"]
    grouped = []
    for exposure in sorted({r["exposure_us"] for r in measurements}):
        rows = [r for r in measurements if r["exposure_us"] == exposure]
        sec = [s for s in sections if s["exposure_us"] == exposure]
        grouped.append({"exposure_us": exposure, "frame_count": len(rows),
            "board_full_scale_mean": float(np.mean([r["board_full_scale_pixels"] for r in rows])),
            "board_full_scale_min": min(r["board_full_scale_pixels"] for r in rows),
            "board_full_scale_max": max(r["board_full_scale_pixels"] for r in rows),
            "white_median_dn": float(np.median([r["white_median_dn"] for r in rows])),
            "black_median_dn": float(np.median([r["black_median_dn"] for r in rows])),
            "white_black_difference_mean_dn": float(np.mean([r["white_black_mean_difference_dn"] for r in rows])),
            "sampled_peak_min_dn": min(s["peak_column_median_dn"] for s in sec),
            "sampled_peak_max_dn": max(s["peak_column_median_dn"] for s in sec)})
    # ROI white response is checked empirically on unclipped, non-floor data.
    fit_rows = [g for g in grouped if g["white_median_dn"] >= 3 and g["white_median_dn"] < 230]
    tx = np.array([g["exposure_us"] for g in fit_rows])
    wy = np.array([g["white_median_dn"] for g in fit_rows])
    coeff = np.polyfit(tx, wy, 1)
    residual = wy - np.polyval(coeff, tx)
    r2 = 1-float(np.sum(residual**2)/np.sum((wy-wy.mean())**2))
    drift = []
    for session in sessions:
        rows = [r for r in measurements if r["run_id"] == session["run_id"]]
        steps = sorted({r["step"] for r in rows})
        first, last = [[r for r in rows if r["step"] == step] for step in [steps[0], steps[-1]]]
        if first[0]["exposure_us"] != last[0]["exposure_us"]:
            continue
        before = float(np.mean([r["white_mean_dn"] for r in first]))
        after = float(np.mean([r["white_mean_dn"] for r in last]))
        drift.append({"run_id": session["run_id"], "white_mean_start_dn": before,
                      "white_mean_end_dn": after, "relative_change_percent": (after/before-1)*100})
    summary = {"source_runs": [str(p.resolve()) for p in args.runs],
               "verified_png_count": len(hashes), "measurement_count": len(measurements),
               "board_roi_area_pixels": board_area, "grouped": grouped,
               "white_response_fit": {"slope_dn_per_us": float(coeff[0]), "intercept_dn": float(coeff[1]),
                                       "r_squared": r2, "exposures_us_used": tx.tolist()},
               "start_end_drift": drift,
               "limits": ["No measured optical power; no ND installed",
                   "Frozen diagnostic ROIs; no accepted stripe-center or corner accuracy threshold",
                   "Shutter changes ambient and laser; laser-side ND changes only laser",
                   "A few clipped pixels cannot quantify their true above-range intensity",
                   "Short sweep does not establish long-term laser thermal stability"]}
    write_csv(args.output / "frame_metrics.csv", all_rows)
    write_csv(args.output / "section_metrics.csv", sections)
    write_csv(args.output / "exposure_summary.csv", grouped)
    (args.output / "verified_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 9))
    polygon = np.array(roi["board_polygon"])
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    for ax, exposure in zip(axes.flat, [8000, 2000, 250, 62.5, 31.25, 15]):
        actual_exposure = min(examples, key=lambda t: abs(t-exposure))
        if abs(actual_exposure - exposure) > max(.5, exposure*.01):
            raise RuntimeError(f"Missing comparison exposure {exposure}")
        im = examples[actual_exposure]
        ax.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{actual_exposure:g} us | raw Mono8, fixed 0-255")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output / "exposure_comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (name, x), values in traces.items():
        t = sorted(values)
        axes[0].plot(t, [np.mean(values[k]) for k in t], marker=".", label=f"{name[0]} x={x}")
    axes[0].set(xscale="log", xlabel="Exposure (us)", ylabel="Median column peak (DN)", ylim=(-5, 265), title="12 fixed laser cross-sections")
    axes[0].axhline(255, color="red", linestyle="--", linewidth=.8)
    axes[0].grid(alpha=.2)
    axes[1].plot([g["exposure_us"] for g in grouped], [g["white_median_dn"] for g in grouped], "o-", label="White patches")
    axes[1].plot([g["exposure_us"] for g in grouped], [g["black_median_dn"] for g in grouped], "o-", label="Black patches")
    axes[1].set(xlabel="Exposure (us)", ylabel="Median intensity (DN)", title=f"Uncontaminated board patches; white fit R2={r2:.5f}")
    axes[1].legend()
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "response_curves.png", dpi=150)
    plt.close(fig)
    scout = cv2.imread(str(Path(roi["scout_image"])))
    cv2.polylines(scout, [polygon.astype(np.int32)], True, (0, 255, 255), 3)
    for label, rects, color in [("W", roi["white_patches"], (0, 255, 0)), ("B", roi["black_patches"], (0, 0, 255))]:
        for i, (rx0, ry0, rx1, ry1) in enumerate(rects):
            cv2.rectangle(scout, (rx0, ry0), (rx1, ry1), color, 2)
            cv2.putText(scout, f"{label}{i}", (rx0, ry0-5), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    for name, section in roi["laser_sections"].items():
        a, b = np.array(section["guide"], float)
        for x in section["x_positions"]:
            y = int(round(a[1] + (x-a[0])*(b[1]-a[1])/(b[0]-a[0])))
            cv2.rectangle(scout, (x-2, y-45), (x+2, y+45), (255, 0, 255), 2)
    cv2.imwrite(str(args.output / "roi_overlay.png"), scout)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
