"""Native 4D-OBC baseline and shared improved Kalman segmentation."""
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
import _py4dgeo
from pathlib import Path

import numpy as np
import pandas as pd
from filterpy.kalman import KalmanFilter
from scipy.spatial import cKDTree
from py4dgeo.segmentation import RegionGrowingAlgorithm, RegionGrowingSeed
from py4dgeo.util import Py4DGeoError

def _timedeltas_to_days(timedeltas):
    times_days = np.asarray([td.total_seconds() / (60.0 * 60.0 * 24.0) for td in timedeltas], dtype=float)
    if times_days.size == 0:
        raise Py4DGeoError('SpatiotemporalAnalysis contains no timedeltas.')
    dt_series = np.diff(times_days, prepend=times_days[0])
    if dt_series.size > 1:
        dt_series[0] = dt_series[1]
    else:
        dt_series[0] = 1.0
    if np.any(dt_series <= 0):
        raise Py4DGeoError('Kalman filtering requires positive temporal step lengths.')
    return dt_series


# DATA / CONFIGURATION FINGERPRINTING

def _kalman_smooth_series(observations, observation_sigma, dt_series, process_sigma):
    observations = np.asarray(observations, dtype=float)
    observation_sigma = np.asarray(observation_sigma, dtype=float)
    dt_series = np.asarray(dt_series, dtype=float)
    n_epochs = observations.size
    if observation_sigma.shape != observations.shape:
        raise ValueError('observation_sigma must have the same shape as observations.')
    if dt_series.shape != observations.shape:
        raise ValueError('dt_series must have the same length as observations.')
    valid = np.isfinite(observations)
    if np.sum(valid) < 2:
        empty = np.full(n_epochs, np.nan, dtype=float)
        return (empty.copy(), empty.copy(), empty.copy(), empty.copy())
    first_valid = int(np.where(valid)[0][0])
    filtered_states = np.full((n_epochs, 2), np.nan, dtype=float)
    filtered_covariances = np.full((n_epochs, 2, 2), np.nan, dtype=float)
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = np.asarray([observations[first_valid], 0.0], dtype=float)
    kf.P = np.eye(2, dtype=float)
    kf.H = np.asarray([[1.0, 0.0]], dtype=float)
    for epoch_index in range(n_epochs):
        dt = float(dt_series[epoch_index])
        kf.F = np.asarray([[1.0, dt], [0.0, 1.0]], dtype=float)
        q = float(process_sigma) ** 2
        kf.Q = np.asarray([[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]], dtype=float) * q
        kf.predict()
        if np.isfinite(observations[epoch_index]):
            sigma = max(float(observation_sigma[epoch_index]), np.finfo(float).eps)
            kf.R = np.asarray([[sigma ** 2]], dtype=float)
            kf.update(np.asarray([observations[epoch_index]], dtype=float))
        filtered_states[epoch_index] = kf.x
        filtered_covariances[epoch_index] = kf.P
    smoothed_states = filtered_states.copy()
    smoothed_covariances = filtered_covariances.copy()
    for epoch_index in range(n_epochs - 2, -1, -1):
        dt = float(dt_series[epoch_index + 1])
        transition = np.asarray([[1.0, dt], [0.0, 1.0]], dtype=float)
        q = float(process_sigma) ** 2
        process_covariance = np.asarray([[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]], dtype=float) * q
        predicted_covariance = transition @ filtered_covariances[epoch_index] @ transition.T + process_covariance
        try:
            smoother_gain = filtered_covariances[epoch_index] @ transition.T @ np.linalg.inv(predicted_covariance)
        except np.linalg.LinAlgError:
            continue
        smoothed_states[epoch_index] = filtered_states[epoch_index] + smoother_gain @ (smoothed_states[epoch_index + 1] - transition @ filtered_states[epoch_index])
        smoothed_covariances[epoch_index] = filtered_covariances[epoch_index] + smoother_gain @ (smoothed_covariances[epoch_index + 1] - predicted_covariance) @ smoother_gain.T
    change = smoothed_states[:, 0]
    rate = smoothed_states[:, 1]
    sigma_change = np.sqrt(np.clip(smoothed_covariances[:, 0, 0], 0, None))
    sigma_rate = np.sqrt(np.clip(smoothed_covariances[:, 1, 1], 0, None))
    return (change, rate, sigma_change, sigma_rate)


# TEMPORAL SEED HELPERS

def _extract_true_intervals(boolean_series):
    boolean_series = np.asarray(boolean_series, dtype=bool)
    active = np.where(boolean_series)[0]
    if active.size == 0:
        return []
    intervals = []
    start = int(active[0])
    previous = int(active[0])
    for epoch in active[1:]:
        epoch = int(epoch)
        if epoch == previous + 1:
            previous = epoch
        else:
            intervals.append((start, previous))
            start = epoch
            previous = epoch
    intervals.append((start, previous))
    return intervals


def _find_formation_start(change, change_sigma, raw_start_epoch, direction, earliest_allowed_epoch, baseline_tolerance, baseline_sigma_factor, max_extension_epochs, min_extension_slope):
    raw_start_epoch = int(raw_start_epoch)
    earliest_allowed_epoch = int(earliest_allowed_epoch)
    if raw_start_epoch <= 0:
        return raw_start_epoch
    search_start = max(earliest_allowed_epoch, raw_start_epoch - int(max_extension_epochs))
    candidate_epochs = np.arange(search_start, raw_start_epoch + 1, dtype=int)
    signal = change[candidate_epochs]
    sigma = change_sigma[candidate_epochs]
    baseline_threshold = np.maximum(float(baseline_tolerance), float(baseline_sigma_factor) * sigma)
    if direction == 'positive':
        same_sign = signal >= -float(baseline_tolerance)
    elif direction == 'negative':
        same_sign = signal <= float(baseline_tolerance)
    else:
        return raw_start_epoch
    near_baseline = np.abs(signal) <= baseline_threshold
    candidates = candidate_epochs[same_sign & near_baseline]
    if candidates.size:
        extended_start = int(candidates[-1])
    else:
        finite = np.isfinite(signal)
        if not np.any(finite):
            return raw_start_epoch
        finite_epochs = candidate_epochs[finite]
        finite_signal = signal[finite]
        extended_start = int(finite_epochs[np.argmin(np.abs(finite_signal))])
    if extended_start < raw_start_epoch - 1:
        slopes = np.diff(change[extended_start:raw_start_epoch + 1])
        slopes = slopes[np.isfinite(slopes)]
        if slopes.size == 0:
            return raw_start_epoch
        if direction == 'positive':
            consistent_fraction = np.mean(slopes >= -float(min_extension_slope))
        else:
            consistent_fraction = np.mean(slopes <= float(min_extension_slope))
        if consistent_fraction < 0.5:
            return raw_start_epoch
    return int(max(earliest_allowed_epoch, min(extended_start, raw_start_epoch)))


# KALMAN-BASED REGION GROWING

def compute_kalman_rts_states(
    analysis,
    output_dir,
    prefix="full106_kalman_rts_v1",
    process_sigma=0.01,
    min_sigma_obs=0.005,
    chunk_size=256,
    resume=True,
    verbose=True,
):
    """Compute/cache the original module's Kalman+RTS states for every corepoint.

    Inputs: analysis.distances or analysis.distances_for_compute, M3C2
    uncertainties['lodetection'], and analysis.timedeltas. Outputs are four
    (corepoint, epoch) float32 NPY arrays. Progress resumes at completed
    chunk boundaries. A new prefix is required for different inputs/settings.

    LoDetection / 1.96 follows the source module's approximation and must be
    checked against the actual definition of LoDetection in the dataset.
    """
    import os
    from numpy.lib.format import open_memmap

    if hasattr(analysis, "distances_for_compute"):
        distances = np.asarray(analysis.distances_for_compute)
    else:
        distances = np.asarray(analysis.distances)
    if distances.ndim != 2 or distances.shape[1] < 2:
        raise ValueError("Expected (corepoints, epochs) M3C2 distances")

    uncertainties = analysis.uncertainties
    if uncertainties is None or uncertainties.dtype.names is None or "lodetection" not in uncertainties.dtype.names:
        raise ValueError("analysis.uncertainties['lodetection'] is required")
    lod = np.asarray(uncertainties["lodetection"], dtype=float)
    try:
        obs_sigma = np.broadcast_to(np.maximum(lod / 1.96, min_sigma_obs), distances.shape)
    except ValueError as exc:
        raise ValueError(f"LoDetection shape {lod.shape} cannot broadcast to {distances.shape}") from exc

    dt = _timedeltas_to_days(analysis.timedeltas)
    if len(dt) != distances.shape[1]:
        raise ValueError("Number of timedeltas does not match epoch count")
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError("Invalid temporal spacing")
    if process_sigma < 0 or min_sigma_obs <= 0 or chunk_size < 1:
        raise ValueError("Invalid Kalman parameters")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = ("change", "rate", "sigma_change", "sigma_rate")
    paths = {name: out / f"{prefix}_{name}.npy" for name in names}
    state_path = out / f"{prefix}_progress.json"
    meta_path = out / f"{prefix}_metadata.json"
    config = {
        "version": "original-m3c2-kalman-rts-v1-checkpointed",
        "shape": list(distances.shape),
        "process_sigma": float(process_sigma),
        "min_sigma_obs": float(min_sigma_obs),
        "chunk_size": int(chunk_size),
        "dt_days": dt.tolist(),
        "source": "analysis.distances_for_compute" if hasattr(analysis, "distances_for_compute") else "analysis.distances",
    }
    # A full data fingerprint is deliberately not computed on each restart.
    # Keep a unique prefix for each dataset and parameter combination.
    exists = state_path.exists()
    if exists and not resume:
        raise FileExistsError(f"Existing progress at {state_path}; choose new prefix")
    if exists:
        with state_path.open("r", encoding="utf-8") as f:
            progress = json.load(f)
        if progress.get("config") != config:
            raise ValueError("Existing checkpoint configuration differs; choose a new prefix")
        next_index = int(progress["next_index"])
        if not all(p.exists() for p in paths.values()):
            raise FileNotFoundError("Incomplete Kalman outputs: cannot safely resume")
        arrays = {name: np.load(path, mmap_mode="r+") for name, path in paths.items()}
        if any(arr.shape != distances.shape for arr in arrays.values()):
            raise ValueError("Saved Kalman array shapes do not match input")
    else:
        if any(p.exists() for p in [*paths.values(), meta_path]):
            raise FileExistsError("Output files already exist; choose a new prefix")
        arrays = {name: open_memmap(path, mode="w+", dtype="float32", shape=distances.shape) for name, path in paths.items()}
        next_index = 0
        _atomic_json_write(state_path, {"config": config, "next_index": 0})

    n_corepoints = distances.shape[0]
    for start in range(next_index, n_corepoints, chunk_size):
        end = min(start + chunk_size, n_corepoints)
        for cp in range(start, end):
            change, rate, sigma_change, sigma_rate = _kalman_smooth_series(
                observations=distances[cp],
                observation_sigma=obs_sigma[cp],
                dt_series=dt,
                process_sigma=process_sigma,
            )
            arrays["change"][cp] = change
            arrays["rate"][cp] = rate
            arrays["sigma_change"][cp] = sigma_change
            arrays["sigma_rate"][cp] = sigma_rate
        for arr in arrays.values():
            arr.flush()
        _atomic_json_write(state_path, {"config": config, "next_index": end})
        if verbose:
            print(f"Kalman+RTS: {end:,}/{n_corepoints:,} corepoints ({100*end/n_corepoints:.1f}%)", flush=True)

    _atomic_json_write(meta_path, {"config": config, "complete": True, "paths": {k: str(v) for k, v in paths.items()}})
    return {**paths, "progress": state_path, "metadata": meta_path}


def _atomic_json_write(path, payload):
    import os
    temp = Path(str(path) + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

# Magnitude and rate seed detection

def detect_kalman_seeds(
    output_dir,
    kalman_prefix="full106_kalman_rts_v1",
    seed_prefix="full106_kalman_seeds_v1",
    z_threshold=1.96,
    min_seed_duration=10,
    min_seed_magnitude=0.05,
    seed_direction="both",
    extend_magnitude_to_formation_start=True,
    formation_baseline_tolerance=0.02,
    formation_baseline_sigma_factor=1.0,
    max_formation_extension_epochs=45,
    min_extension_slope=0.001,
    chunk_size=2048,
    resume=True,
    verbose=True,
):
    """Detect KF-Mag and KF-Rate seeds from previously saved RTS arrays.

    Follows the original _detect_seed_records() decision rules. No Kalman
    recomputation, no spatial-support/NMS filtering, and no region growing.
    A seed interval is inclusive and uses zero-based epoch indices.
    Rate units follow Stage 2: metres/day when actual timedeltas are available.
    """
    import csv
    import os

    out = Path(output_dir)
    modes = ("magnitude", "rate")
    if seed_direction not in ("both", "positive", "negative"):
        raise ValueError("seed_direction must be both, positive or negative")
    if z_threshold <= 0 or min_seed_duration < 1 or min_seed_magnitude < 0 or chunk_size < 1:
        raise ValueError("Invalid seed-detection parameters")

    paths = {k: out / f"{kalman_prefix}_{k}.npy" for k in
             ("change", "rate", "sigma_change", "sigma_rate")}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing Stage 2 result: {path}")
    metadata_path = out / f"{kalman_prefix}_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing Stage 2 metadata: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as f:
        kalman_metadata = json.load(f)
    if not kalman_metadata.get("complete", False):
        raise ValueError("Stage 2 metadata does not confirm completion")

    arrays = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    shape = arrays["change"].shape
    if len(shape) != 2 or any(a.shape != shape for a in arrays.values()):
        raise ValueError("Stage 2 Kalman array shapes are inconsistent")
    n_cp, n_epochs = shape
    selected = np.ones(n_cp, dtype=bool)
    selection_path = out / "seed_candidates.npy"
    if selection_path.exists():
        selected[:] = False
        selected[np.load(selection_path, allow_pickle=False)] = True
    import hashlib

    config = dict(
        selection_hash=hashlib.sha256(selected.tobytes()).hexdigest(),
        version="kf-seeds-v1", kalman_prefix=kalman_prefix,
        kalman_config=kalman_metadata.get("config"),
        shape=list(shape), z_threshold=float(z_threshold),
        min_seed_duration=int(min_seed_duration),
        min_seed_magnitude=float(min_seed_magnitude),
        seed_direction=seed_direction,
        extend_magnitude_to_formation_start=bool(extend_magnitude_to_formation_start),
        formation_baseline_tolerance=float(formation_baseline_tolerance),
        formation_baseline_sigma_factor=float(formation_baseline_sigma_factor),
        max_formation_extension_epochs=int(max_formation_extension_epochs),
        min_extension_slope=float(min_extension_slope),
        chunk_size=int(chunk_size),
    )
    columns = ["corepoint_index_python", "start_epoch", "end_epoch",
               "duration_epochs", "raw_significant_start_epoch",
               "raw_significant_end_epoch", "direction", "event_magnitude",
               "net_change", "abs_net_change"]
    progress_path = out / f"{seed_prefix}_progress.json"
    csv_paths = {mode: out / f"{seed_prefix}_{mode}_unsorted.csv" for mode in modes}
    final_paths = {mode: out / f"{seed_prefix}_{mode}.csv" for mode in modes}
    summary_path = out / f"{seed_prefix}_summary.json"

    if progress_path.exists():
        if not resume:
            raise FileExistsError(f"Progress exists: {progress_path}")
        with progress_path.open(encoding="utf-8") as f:
            state = json.load(f)
        if state.get("config") != config:
            raise ValueError("Seed configuration changed: use a different seed_prefix")
        next_cp = int(state["next_cp"])
        # Checkpoint CSV byte sizes so rows written after an interrupted
        # checkpoint are removed before resuming.
        for mode in modes:
            if not csv_paths[mode].exists():
                raise FileNotFoundError(csv_paths[mode])
            with csv_paths[mode].open("rb+") as f:
                f.truncate(int(state["sizes"][mode]))
    else:
        if any(p.exists() for p in [*csv_paths.values(), *final_paths.values(), summary_path]):
            raise FileExistsError("Seed outputs already exist: use another seed_prefix")
        for mode in modes:
            with csv_paths[mode].open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(columns)
        next_cp = 0
        state = {"config": config, "next_cp": 0,
                 "sizes": {mode: csv_paths[mode].stat().st_size for mode in modes}}
        _atomic_json_write(progress_path, state)

    if next_cp < 0 or next_cp > n_cp:
        raise ValueError("Invalid checkpoint position")
    for start in range(next_cp, n_cp, chunk_size):
        end = min(start + chunk_size, n_cp)
        records = {mode: [] for mode in modes}
        for cp in range(start, end):
            if not selected[cp]:
                continue
            change = arrays["change"][cp]
            if not np.isfinite(change).any():
                continue
            sigma_change = arrays["sigma_change"][cp]
            for mode in modes:
                signal = change if mode == "magnitude" else arrays["rate"][cp]
                sigma = sigma_change if mode == "magnitude" else arrays["sigma_rate"][cp]
                significance = z_threshold * sigma
                directions = []
                if seed_direction in ("positive", "both"):
                    directions.append(("positive", signal > significance))
                if seed_direction in ("negative", "both"):
                    directions.append(("negative", signal < -significance))
                for direction, active in directions:
                    intervals = _extract_true_intervals(active)
                    for interval_id, (raw_start, raw_end) in enumerate(intervals):
                        earliest = 0 if interval_id == 0 else intervals[interval_id - 1][1] + 1
                        start_epoch = int(raw_start)
                        if mode == "magnitude" and extend_magnitude_to_formation_start:
                            start_epoch = _find_formation_start(
                                change=change, change_sigma=sigma_change,
                                raw_start_epoch=raw_start, direction=direction,
                                earliest_allowed_epoch=earliest,
                                baseline_tolerance=formation_baseline_tolerance,
                                baseline_sigma_factor=formation_baseline_sigma_factor,
                                max_extension_epochs=max_formation_extension_epochs,
                                min_extension_slope=min_extension_slope)
                        duration = int(raw_end - start_epoch + 1)
                        if duration < min_seed_duration:
                            continue
                        segment = change[start_epoch:raw_end + 1]
                        if not np.isfinite(segment).any():
                            continue
                        magnitude = (float(np.nanmax(segment)) if direction == "positive"
                                     else float(abs(np.nanmin(segment))))
                        if not np.isfinite(magnitude) or magnitude < min_seed_magnitude:
                            continue
                        net_change = float(change[raw_end] - change[start_epoch])
                        records[mode].append((cp, start_epoch, raw_end, duration,
                                              raw_start, raw_end, direction, magnitude,
                                              net_change, abs(net_change)))
        for mode in modes:
            with csv_paths[mode].open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(records[mode])
                f.flush()
                os.fsync(f.fileno())
        state = {"config": config, "next_cp": end,
                 "sizes": {mode: csv_paths[mode].stat().st_size for mode in modes}}
        _atomic_json_write(progress_path, state)
        if verbose:
            print(f"KF seed detection: {end:,}/{n_cp:,} corepoints ({100*end/n_cp:.1f}%)", flush=True)

    counts = {}
    for mode in modes:
        table = pd.read_csv(csv_paths[mode])
        if not table.empty:
            table = table.sort_values(["event_magnitude", "duration_epochs"],
                                      ascending=[False, False], kind="stable").reset_index(drop=True)
        table.insert(0, "seed_rank", np.arange(1, len(table) + 1, dtype=int))
        table.to_csv(final_paths[mode], index=False)
        counts[mode] = len(table)
    summary = {"config": config, "n_corepoints": n_cp, "n_epochs": n_epochs,
               "counts": counts, "files": {k: str(v) for k, v in final_paths.items()},
               "complete": True,
               "note": "Raw KF seed candidates; no spatial support, NMS or segmentation applied"}
    _atomic_json_write(summary_path, summary)
    if verbose:
        print("Kalman seed detection complete — KF-Mag:", counts["magnitude"],
              "KF-Rate:", counts["rate"])
    return {**final_paths, "summary": summary_path, "counts": counts}


# Seed non-maximum suppression

def _suppress_overlapping_seeds(
    table,
    xyz,
    radius=3.0,
    min_support_count=3,
    min_support_fraction=0.30,
    verbose=True
):
    """
    Indexed implementation of the original _apply_nms rules.

    Rank by absolute net change, support fraction and duration.
    Count neighbouring seed records of the same direction with
    overlapping temporal intervals.
    Retained seeds suppress lower-ranked matching neighbours.

    This is seed-level NMS, not object-level IoU NMS.
    """
    from collections import defaultdict

    table = table.copy()

    if "support_start_epoch" not in table:
        table["support_start_epoch"] = table["start_epoch"]

    if "support_end_epoch" not in table:
        table["support_end_epoch"] = table["end_epoch"]

    table["support_duration_epochs"] = (
        table["support_end_epoch"]
        - table["support_start_epoch"] + 1
    )

    if "support_fraction" not in table:
        table["support_fraction"] = 0.0

    table = table.sort_values(
        [
            "abs_net_change",
            "support_fraction",
            "support_duration_epochs"
        ],
        ascending=[False, False, False],
        kind="stable"
    ).reset_index(drop=True)

    coords = np.asarray(xyz)[:, :2]
    tree = cKDTree(coords)

    cp = table["corepoint_index_python"].to_numpy(
        dtype=np.int64
    )
    starts = table["support_start_epoch"].to_numpy(
        dtype=np.int64
    )
    ends = table["support_end_epoch"].to_numpy(
        dtype=np.int64
    )
    dirs = table["direction"].astype(str).to_numpy()

    by_cp = defaultdict(list)

    for i, p in enumerate(cp):
        by_cp[int(p)].append(i)

    suppressed = np.zeros(len(table), dtype=bool)

    retained = []
    support_counts = []
    support_fracs = []

    for i in range(len(table)):

        if suppressed[i]:
            continue

        neighbors = tree.query_ball_point(
            coords[cp[i]],
            r=radius
        )

        neighbors = [
            int(p) for p in neighbors
            if int(p) != int(cp[i])
        ]

        matches = []

        for p in neighbors:
            for j in by_cp.get(p, ()):

                if (
                    dirs[j] == dirs[i]
                    and min(ends[i], ends[j])
                    >= max(starts[i], starts[j])
                ):
                    matches.append(j)

        count = len(matches)
        fraction = count / max(len(neighbors), 1)

        if (
            count < min_support_count
            or fraction < min_support_fraction
        ):
            continue

        retained.append(i)
        support_counts.append(count)
        support_fracs.append(fraction)

        for j in matches:
            if j > i:
                suppressed[j] = True

        if verbose and len(retained) % 1000 == 0:
            print(
                f"NMS retained {len(retained):,}; "
                f"examined {i+1:,}/{len(table):,}",
                flush=True
            )

    result = table.iloc[retained].copy()

    result["nms_support_count"] = support_counts
    result["nms_support_fraction"] = support_fracs

    result = result.sort_values(
        [
            "abs_net_change",
            "nms_support_fraction",
            "support_duration_epochs"
        ],
        ascending=[False, False, False],
        kind="stable"
    ).reset_index(drop=True)

    result["nms_rank"] = np.arange(
        1, len(result) + 1
    )

    return result


def apply_seed_nonmaximum_suppression(
    analysis,
    output_dir,
    kalman_prefix="full106_kalman_rts_q05_v1",
    seed_prefix="stage4f_q05_seeds_v1",
    nms_radius=3.0,
    nms_min_support_count=3,
    nms_min_support_fraction=0.30,
    max_seeds_per_mode=None,
    verbose=True, process_sigma=0.5, seed_options=None
):
    """
    Generate KF-Mag, KF-Rate, KF-Mag-NMS and KF-Rate-NMS
    seed tables from the saved full-domain Kalman arrays.

    max_seeds_per_mode is for diagnostic pilots only.
    Spatial support validation is disabled to isolate NMS.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta_path = out / f"{kalman_prefix}_metadata.json"

    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)

    if (
        not meta.get("complete")
        or abs(
            float(meta["config"]["process_sigma"]) - process_sigma
        ) > 1e-12
    ):
        raise ValueError(
            f"Completed sigma={process_sigma} Kalman arrays required"
        )

    shape = tuple(meta["config"]["shape"])
    xyz = np.asarray(analysis.corepoints.cloud)

    if len(xyz) != shape[0]:
        raise ValueError(
            "Corepoint count differs from Kalman metadata"
        )

    seed_files = detect_kalman_seeds(
        output_dir=out,
        kalman_prefix=kalman_prefix,
        seed_prefix=seed_prefix,
        resume=True,
        verbose=verbose, **(seed_options or {})
    )

    results = {}

    for mode, short in [
        ("magnitude", "kfmag"),
        ("rate", "kfrate")
    ]:

        source = Path(seed_files[mode])
        table = pd.read_csv(source)

        if max_seeds_per_mode is not None:
            table = table.head(
                int(max_seeds_per_mode)
            ).copy()

        nms_path = (
            out / f"{seed_prefix}_{short}_nms.csv"
        )

        config_path = (
            out / f"{seed_prefix}_{short}_nms_config.json"
        )

        config = dict(
            kalman_prefix=kalman_prefix,
            mode=mode,
            source=str(source),
            source_rows=int(len(table)),
            radius=float(nms_radius),
            min_support_count=int(nms_min_support_count),
            min_support_fraction=float(
                nms_min_support_fraction
            ),
            max_seeds_per_mode=max_seeds_per_mode,
            spatial_support_validation=False
        )

        if nms_path.exists():

            if not config_path.exists():
                raise ValueError(
                    f"Missing configuration for {nms_path}"
                )

            with config_path.open(
                encoding="utf-8"
            ) as f:
                old = json.load(f)

            if old != config:
                raise ValueError(
                    "Existing NMS settings differ; "
                    "change seed_prefix"
                )

            nms = pd.read_csv(nms_path)

        else:

            if verbose:
                print(
                    f"Running {short.upper()}-NMS "
                    f"on {len(table):,} seeds",
                    flush=True
                )

            nms = _suppress_overlapping_seeds(
                table,
                xyz,
                radius=nms_radius,
                min_support_count=nms_min_support_count,
                min_support_fraction=nms_min_support_fraction,
                verbose=verbose
            )

            nms.to_csv(nms_path, index=False)
            _atomic_json_write(
                config_path, config
            )

        results[short] = dict(
            raw_count=len(table),
            nms_count=len(nms),
            raw_file=str(source),
            nms_file=str(nms_path)
        )

        print(
            f"{short.upper()}: "
            f"{len(table):,} raw -> "
            f"{len(nms):,} NMS seeds",
            flush=True
        )

    return results


METHODS = ('original','kfmag','kfrate','kfmag_nms','kfrate_nms')
REFERENCES = ('A4_D','A4_E','A5_D','A5_E','A6_D','A6_E')

def project_paths(project, run_id):
    root = Path(project).resolve()
    if not (root / 'src' / 'py4dgeo').is_dir():
        raise FileNotFoundError(f'Expected editable py4dgeo at {root / "src" / "py4dgeo"}')
    if not run_id or not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('RUN_ID must contain only letters, numbers, _ or -')
    run = root / 'results' / 'thesis_runs' / run_id
    return root,run

def add_import_paths(root):
    for directory in (root / 'src' / 'py4dgeo',root / 'jupyter'):
        if str(directory) not in sys.path:
            sys.path.insert(0,str(directory))

def prepare_raw_analysis(project, run_id, pointcloud_dir=None, smoothing_window=3,
                         smoothing_method="median", normal_radii=(1.0,),
                         cyl_radius=1.0, max_distance=10.0, registration_error=0.025):
    import py4dgeo, json, hashlib, numpy as np
    from datetime import datetime
    from scipy.ndimage import median_filter

    root, run = project_paths(project, run_id)
    folder = Path(pointcloud_dir) if pointcloud_dir else root/"schneeferner"/"pointclouds"
    paths = sorted(folder.glob("*.laz"))
    if len(paths) < 2: raise ValueError("At least 2 LAZ epochs required")
    times = [datetime.strptime("_".join(p.stem.split("_")[1:]), "%y%m%d_%H%M%S") for p in paths]
    if len(set(times)) != len(times) or times != sorted(times):
        raise ValueError("Invalid epoch timestamps")
    if smoothing_method != "median" or smoothing_window < 1 or smoothing_window % 2 == 0:
        raise ValueError("Median smoothing requires a positive odd window")

    params = dict(
        input_files=[(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
        smoothing_window=smoothing_window, smoothing_method=smoothing_method,
        normal_radii=list(normal_radii), cyl_radius=cyl_radius,
        max_distance=max_distance, registration_error=registration_error
    )
    fingerprint = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    run.mkdir(parents=True, exist_ok=True)
    archive, config = run/"analysis.zip", run/"input_config.json"

    if archive.exists():
        if not config.exists() or json.loads(config.read_text()).get("fingerprint") != fingerprint:
            raise RuntimeError("Cache parameters differ. Use a new RUN_ID.")
        print("Matching cache found — loading.")
        return py4dgeo.SpatiotemporalAnalysis(str(archive))
    if config.exists(): raise RuntimeError("Incomplete run configuration exists.")

    print("No matching cache — processing raw data.")
    analysis = py4dgeo.SpatiotemporalAnalysis(str(archive), force=True)
    reference = py4dgeo.read_from_las(str(paths[0]))
    reference.timestamp = times[0]
    analysis.reference_epoch = reference
    analysis.corepoints = reference.cloud
    analysis.m3c2 = py4dgeo.M3C2(
        normal_radii=tuple(normal_radii), cyl_radius=cyl_radius,
        max_distance=max_distance, registration_error=registration_error
    )
    for path, timestamp in zip(paths[1:], times[1:]):
        epoch = py4dgeo.read_from_las(str(path))
        epoch.timestamp = timestamp
        analysis.add_epochs(epoch)

    analysis.smoothed_distances = median_filter(
        np.asarray(analysis.distances, dtype=float),
        size=(1, smoothing_window), mode="nearest"
    )
    config.write_text(json.dumps({**params, "fingerprint": fingerprint}, indent=2))
    print("Analysis saved:", archive)
    return analysis
def load_analysis(project,run_id):
    import py4dgeo
    _,run=project_paths(project,run_id)
    path=run/'analysis.zip'
    if not path.is_file():raise FileNotFoundError(f'Run notebook 01 raw-data preparation first: {path}')
    return py4dgeo.SpatiotemporalAnalysis(str(path))

def compute_kalman_states_for_run(analysis, project, run_id, chunk_size=256, resume=True, *, process_sigma=0.5, min_sigma_obs=0.005):
    import json, hashlib
    root, run = project_paths(project, run_id)
    add_import_paths(root)

    params = dict(process_sigma=process_sigma, min_sigma_obs=min_sigma_obs,
                  chunk_size=chunk_size, prefix="kalman_q05")
    config = run / "kalman_config.json"
    signature = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()

    if config.exists():
        saved = json.loads(config.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise RuntimeError("Kalman parameters changed. Use a new RUN_ID.")
    else:
        config.write_text(json.dumps(
            {"signature": signature, "parameters": params}, indent=2
        ), encoding="utf-8")

    return compute_kalman_rts_states(
        analysis, run, prefix="kalman_q05",
        process_sigma=process_sigma, min_sigma_obs=min_sigma_obs,
        chunk_size=chunk_size, resume=resume, verbose=True
    )



class KalmanRegionGrowingAlgorithm(RegionGrowingAlgorithm):
    """Kalman seed-driven, direction-constrained segmentation.

    The class extends py4dgeo's algorithm with its own run() orchestration.
    Kalman/RTS states, seed detection and NMS are shared upstream functions.
    The verified single-transition grower and direction-aware coverage checks
    are used once for all four variants. Native baseline uses a separate,
    unmodified RegionGrowingAlgorithm instance.
    """

    def __init__(self, detection_mode="magnitude", use_nms=False):
        super().__init__()
        if detection_mode not in ("magnitude", "rate"):
            raise ValueError("Unknown Kalman detection mode")
        self.detection_mode = detection_mode
        self.use_nms = bool(use_nms)

    @property
    def method(self):
        return ("kfmag" if self.detection_mode == "magnitude" else "kfrate") + ("_nms" if self.use_nms else "")

    def run(
        self, analysis, output_dir,
        seed_prefix="kf_seeds",
        kalman_prefix="kalman_q05",
        run_id=None, radius=0.6, min_abs_change=0.02,
        max_visits=50000, max_candidates=None,
        max_growth_calls=None, checkpoint_every=100,
        resume=True, verbose=True, process_sigma=0.5,
        thresholds=(0.3,0.4,0.5,0.6,0.7,0.8,0.9), min_points=20, cv_limit=0.8,
    ):
        """Resumable, seed-level signed-DTW extraction for one KF variant.

        method: kfmag, kfrate, kfmag_nms, kfrate_nms
        Identical grower, ranking, raw-event localization and coverage policy
        for all four variants. KF NMS is performed upstream on seed records.
        No Kalman filtering or NMS is recomputed here.

        A successful grown object's (sign, event_epoch, member corepoints)
        prevents redundant growth from another seed at that same event epoch.
        This *post-growth* coverage check is NOT the pre-growth KF-NMS method.
        """
        import os
        import time
        import hashlib
        from types import SimpleNamespace
        from scipy.spatial import cKDTree
        method = self.method
        self._analysis = analysis

        variants = {
            "kfmag": ("magnitude", False),
            "kfrate": ("rate", False),
            "kfmag_nms": ("magnitude", True),
            "kfrate_nms": ("rate", True),
        }
        if method not in variants:
            raise ValueError(f"method must be one of {tuple(variants)}")
        if checkpoint_every < 1 or radius <= 0 or min_abs_change < 0 or max_visits < 1:
            raise ValueError("Invalid growth or checkpoint parameters")
        for name, val in (("max_candidates", max_candidates),
                          ("max_growth_calls", max_growth_calls)):
            if val is not None and int(val) < 1:
                raise ValueError(f"{name} must be positive or None")

        out = Path(output_dir)
        mode, use_nms = variants[method]
        seed_name = (f"{seed_prefix}_{method}.csv" if use_nms
                     else f"{seed_prefix}_{mode}.csv")
        seed_path = out / seed_name
        if not seed_path.exists():
            raise FileNotFoundError(
                f"Missing {seed_path}. Check the generated seed-table filenames; "
                "use a separate seed_prefix for each seed-detection run."
            )
        meta_path = out / f"{kalman_prefix}_metadata.json"
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not meta.get("complete") or abs(float(meta["config"]["process_sigma"]) - process_sigma) > 1e-12:
            raise ValueError(f"Completed sigma={process_sigma} Kalman metadata required")

        raw = np.asarray(analysis.distances_for_compute)
        xyz = np.asarray(analysis.corepoints.cloud)
        if raw.ndim != 2 or xyz.shape[0] != raw.shape[0] or xyz.shape[1] < 2:
            raise ValueError("Invalid analysis distances/corepoint dimensions")
        if tuple(meta["config"]["shape"]) != raw.shape:
            raise ValueError("Kalman metadata shape differs from analysis")

        # Fingerprint seed file to prevent silently resuming with altered seeds.
        digest = hashlib.sha256()
        with seed_path.open("rb") as fh:
            for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                digest.update(block)
        seed_hash = digest.hexdigest()

        seeds = pd.read_csv(seed_path)
        needed = {"corepoint_index_python", "start_epoch", "end_epoch",
                  "direction", "abs_net_change"}
        if not needed.issubset(seeds.columns):
            raise ValueError(f"Missing seed columns: {needed - set(seeds.columns)}")
        if use_nms:
            # Preserve Stage 4F-A NMS priority.
            rank_cols = ["abs_net_change", "nms_support_fraction", "support_duration_epochs"]
        else:
            # Use the same priority as NMS to avoid a ranking confound.
            # Without spatial support filtering, support_fraction=0 for all.
            if "support_duration_epochs" not in seeds:
                seeds["support_duration_epochs"] = (
                    seeds["end_epoch"] - seeds["start_epoch"] + 1
                )
            seeds["nms_support_fraction"] = 0.0
            rank_cols = ["abs_net_change", "nms_support_fraction", "support_duration_epochs"]
        if not seeds.empty and not set(rank_cols).issubset(seeds.columns):
            raise ValueError(f"Missing ranking columns: {set(rank_cols)-set(seeds.columns)}")
        if not seeds.empty:
            seeds = seeds.sort_values(rank_cols, ascending=[False, False, False],
                                      kind="stable").reset_index(drop=True)

        run_id = run_id or f"objects/{method}"
        dest = out / run_id
        dest.mkdir(parents=True, exist_ok=True)
        checkpoint_path = dest / "checkpoint.npz"
        object_path = dest / "objects.csv"
        attempts_path = dest / "attempts.csv"
        config_path = dest / "config.json"
        config = dict(version="signed-transition-growth-v1", method=method,
                      kalman_prefix=kalman_prefix, seed_path=str(seed_path),
                      seed_sha256=seed_hash, seed_count=len(seeds),
                      shape=list(raw.shape), radius=float(radius),
                      min_abs_change=float(min_abs_change), max_visits=int(max_visits),
                      growth_window="strongest_same_sign_raw_transition_two_epochs",
                      ranking=rank_cols,
                      coverage="accepted_object_member_same_sign_same_event_epoch",
                      grower="grow_direction_constrained_object",
                      thresholds=list(thresholds), min_points=min_points, cv_limit=cv_limit)
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as fh:
                if json.load(fh) != config:
                    raise ValueError("Run configuration changed: choose a new run_id")
        elif checkpoint_path.exists() or object_path.exists() or attempts_path.exists():
            raise ValueError("Partial results without config; choose a new run_id")
        else:
            _atomic_json_write(config_path, config)

        if checkpoint_path.exists():
            if not resume:
                raise FileExistsError(checkpoint_path)
            with np.load(checkpoint_path, allow_pickle=False) as saved:
                state = json.loads(saved["state"].tobytes().decode("utf-8"))
                flat = saved["members"].copy()
                offsets = saved["offsets"].copy()
            if state["config"] != config:
                raise ValueError("Checkpoint configuration mismatch")
            rows = state["objects"]
            attempts = state["attempts"]
            cursor = int(state["cursor"])
            calls = int(state["calls"])
            memberships = [flat[offsets[i]:offsets[i+1]].copy()
                           for i in range(len(offsets)-1)]
        else:
            rows, attempts, memberships, cursor, calls = [], [], [], 0, 0
        if len(rows) != len(memberships):
            raise ValueError("Corrupt checkpoint: membership count mismatch")

        covered = {1: {}, -1: {}}
        for obj, ids in zip(rows, memberships):
            sign = int(obj["event_sign"])
            epoch = int(obj["event_epoch"])
            for cp in ids:
                covered[sign].setdefault(int(cp), set()).add(epoch)

        limit = len(seeds) if max_candidates is None else min(len(seeds), int(max_candidates))
        growth_limit = float("inf") if max_growth_calls is None else int(max_growth_calls)
        if cursor > limit or calls > growth_limit:
            raise ValueError("New budget is smaller than checkpoint progress")
        tree = cKDTree(xyz[:, :2])
        t0 = time.perf_counter()

        def save():
            sizes = np.asarray([len(m) for m in memberships], dtype=np.int64)
            offsets = np.r_[0, np.cumsum(sizes)]
            flat = (np.concatenate(memberships).astype(np.int64)
                    if memberships else np.empty(0, dtype=np.int64))
            state = dict(config=config, cursor=cursor, calls=calls,
                         seed_count=len(seeds), unlocalized=0,
                         objects=rows, attempts=attempts,
                         complete=(cursor == len(seeds)))
            tmp = Path(str(checkpoint_path) + ".tmp")
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, members=flat, offsets=offsets,
                    state=np.frombuffer(json.dumps(state, allow_nan=False).encode("utf-8"),
                                        dtype=np.uint8))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, checkpoint_path)
            pd.DataFrame(rows).to_csv(object_path, index=False)
            pd.DataFrame(attempts).to_csv(attempts_path, index=False)

        while cursor < limit and calls < growth_limit:
            row = seeds.iloc[cursor]
            rank = cursor + 1
            cursor += 1
            cp = int(row["corepoint_index_python"])
            a, b = int(row["start_epoch"]), int(row["end_epoch"])
            direction = str(row["direction"])
            if direction not in ("positive", "negative") or not (0 <= cp < raw.shape[0] and 0 <= a < b < raw.shape[1]):
                attempts.append(dict(rank=rank, status="invalid_seed"))
                continue
            sign = 1 if direction == "positive" else -1
            steps = np.diff(raw[cp, a:b+1])
            eligible = np.isfinite(steps) & (sign * steps > min_abs_change)
            if not eligible.any():
                attempts.append(dict(rank=rank, status="no_same_sign_raw_step"))
                continue
            epoch = a + int(np.argmax(np.where(eligible, sign * steps, -np.inf)))
            if epoch in covered[sign].get(cp, set()):
                attempts.append(dict(rank=rank, status="covered_same_sign_event",
                                     event_epoch=epoch))
                continue
            seed = SimpleNamespace(index=cp, start_epoch=epoch, end_epoch=epoch+1)
            calls += 1
            tick = time.perf_counter()
            obj = grow_direction_constrained_object(raw, xyz, seed, tree=tree, radius=radius,
                              min_abs_change=min_abs_change, max_visits=max_visits,
                              thresholds=thresholds, min_points=min_points, cv_limit=cv_limit)
            if obj is None:
                status = "no_accepted_object"
            elif int(obj.event_sign) != sign:
                status = "direction_mismatch"
            else:
                status = "accepted"
                ids = np.unique(np.asarray(obj.indices, dtype=np.int64))
                rows.append(dict(object_id=len(rows)+1, method=method,
                    seed_rank=rank, seed_corepoint=cp,
                    original_start_epoch=a, original_end_epoch=b,
                    event_epoch=epoch, event_sign=sign,
                    growth_start_epoch=epoch, growth_end_epoch=epoch+1,
                    n_corepoints=int(len(ids)),
                    dtw_threshold=float(obj.threshold), cv_dtw=float(obj.cv_dtw),
                    kalman_seed_abs_net_change=float(row["abs_net_change"])))
                memberships.append(ids)
                for p in ids:
                    covered[sign].setdefault(int(p), set()).add(epoch)
            attempts.append(dict(rank=rank, seed_corepoint=cp,
                                 event_epoch=epoch, event_sign=sign,
                                 status=status,
                                 elapsed_s=round(time.perf_counter()-tick, 4)))
            if calls % checkpoint_every == 0:
                save()
                if verbose:
                    print(f"{method}: scanned {cursor:,}/{limit:,}; "
                          f"growth calls {calls:,}; objects {len(rows):,}; "
                          f"elapsed {time.perf_counter()-t0:.1f}s", flush=True)
        save()
        if verbose:
            print(f"{method} COMPLETE/PAUSED: scanned {cursor:,}/{len(seeds):,}, "
                  f"growth calls {calls:,}, objects {len(rows):,}, "
                  f"elapsed {time.perf_counter()-t0:.1f}s", flush=True)
        return dict(method=method, objects=pd.DataFrame(rows),
                    attempts=pd.DataFrame(attempts), memberships=memberships,
                    cursor=cursor, seed_count=len(seeds), growth_calls=calls,
                    complete=(cursor == len(seeds)), output_dir=str(dest))


# Shared direction-constrained region growing

@dataclass
class DirectionConstrainedObject:
    indices: np.ndarray
    start_epoch: int
    end_epoch: int
    seed_index: int
    event_epoch: int
    event_sign: int
    threshold: float
    mean_dtw: float
    cv_dtw: float
    n_growth_visits: int
    reached_visit_limit: bool

def _strongest_seed_transition(signals, seed):
    i, a, b = int(seed.index), int(seed.start_epoch), int(seed.end_epoch)
    steps = np.diff(signals[i, a:b+1])
    if not np.isfinite(steps).any():
        return None
    t = a + int(np.nanargmax(np.abs(steps)))
    jump = float(signals[i, t+1] - signals[i, t])
    return (t, int(np.sign(jump))) if jump != 0 else None

def grow_direction_constrained_object(signals, xy, seed, tree=None, radius=0.6,
                thresholds=(0.3,0.4,0.5,0.6,0.7,0.8,0.9),
                min_points=20, min_abs_change=0.0,
                max_visits=50000, cv_limit=0.8):
    """Grow sign-coherent connected regions, choose adaptive threshold.

    The sign test uses the strongest adjacent-epoch change at the seed; DTW
    uses the seed's complete [start_epoch, end_epoch] interval. The DTW metric
    is py4dgeo's compiled normalized_dtw_distance. The growth topology and
    adaptive selection are experimental, NOT identical to reference 4D-OBC.
    max_visits bounds work, NOT final object size; capped candidates are rejected.
    """
    signals = np.asarray(signals)
    xy = np.asarray(xy)[:, :2]
    if tree is None: tree = cKDTree(xy)
    event = _strongest_seed_transition(signals, seed)
    if event is None: return None
    epoch, sign = event
    a, b, i = int(seed.start_epoch), int(seed.end_epoch), int(seed.index)
    if not (0 <= a < b < signals.shape[1]): return None
    delta = signals[:, epoch+1] - signals[:, epoch]
    valid = np.isfinite(delta) & (sign * delta > min_abs_change)
    if not valid[i]: return None
    reference = np.asarray(signals[i, a:b+1], dtype=np.float64)
    if not np.isfinite(reference).all(): return None
    metric = _py4dgeo.normalized_dtw_distance
    distance_cache = {i: 0.0}
    neighbor_cache = {}
    def neighbors(j):
        if j not in neighbor_cache:
            neighbor_cache[j] = tree.query_ball_point(xy[j], r=radius)
        return neighbor_cache[j]
    def distance(j):
        if j not in distance_cache:
            other = np.asarray(signals[j, a:b+1], dtype=np.float64)
            if not np.isfinite(other).all():
                distance_cache[j] = np.inf
            else:
                arg = _py4dgeo.TimeseriesDistanceFunctionData(reference, other)
                distance_cache[j] = float(metric(arg))
        return distance_cache[j]
    candidates = []
    # Nested threshold solutions are grown separately to preserve connectivity.
    for threshold in sorted(set(float(t) for t in thresholds)):
        visited = {i}; members = {i}; frontier = deque([i]); visits = 0
        capped = False
        while frontier:
            cur = frontier.popleft()
            for j in neighbors(cur):
                j = int(j)
                if j in visited: continue
                visited.add(j)
                visits += 1
                if visits >= max_visits:
                    capped = True; break
                if valid[j] and distance(j) <= threshold:
                    members.add(j)
                    frontier.append(j)
            if capped: break
        if capped: continue  # never treat truncated region as valid
        if len(members) < min_points: continue
        ids = np.fromiter(members, dtype=np.int64)
        ds = np.array([distance(j) for j in ids], dtype=float)
        avg = float(ds.mean())
        cv = float(ds.std() / max(abs(avg), 1e-10))
        if cv > cv_limit: continue
        candidates.append((threshold, ids, avg, cv, visits))
    if not candidates: return None
    # Reference-inspired plateau selection: prefer the largest solution BEFORE
    # a sharp size increase (>2x). This is a documented experimental heuristic.
    chosen = candidates[0]
    for nxt in candidates[1:]:
        if len(nxt[1]) > 2 * len(chosen[1]): break
        chosen = nxt
    t, ids, avg, cv, visits = chosen
    return DirectionConstrainedObject(np.sort(ids), a, b, i, epoch, sign, t, avg, cv, visits, False)

def initialize_native_run(project, run_id, source_run_id):
    """Copy the prepared analysis and completed Kalman arrays, never old seeds/objects."""
    from py4dgeo.segmentation import SpatiotemporalAnalysis
    _, run = project_paths(project, run_id)
    _, source = project_paths(project, source_run_id)
    if run == source:
        raise ValueError("Use a new run ID")
    archive = source / "analysis.zip"
    names = ("change", "rate", "sigma_change", "sigma_rate")
    meta_path = source / "kalman_q05_metadata.json"
    meta = json.loads(meta_path.read_text())
    if not meta.get("complete"):
        raise ValueError("Source Kalman computation is incomplete")
    files = [archive, meta_path] + [source / f"kalman_q05_{n}.npy" for n in names]
    identity = dict(source=str(source), files={p.name: p.stat().st_size for p in files},
                    kalman_config=meta["config"])
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "native_input.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Source inputs changed; choose a new run ID")
        if not all((run / p.name).is_file() for p in files):
            raise FileNotFoundError("Incomplete native analysis copy")
        return SpatiotemporalAnalysis(str(run / "analysis.zip"))
    if any((run / p.name).exists() for p in files):
        raise FileExistsError("Partial input copy exists; choose a new run ID")
    for p in files:
        shutil.copyfile(p, run / p.name)
    analysis = SpatiotemporalAnalysis(str(run / "analysis.zip"))
    analysis.invalidate_results(seeds=True, objects=True, smoothed_distances=False)
    shape = tuple(meta["config"]["shape"])
    if analysis.distances_for_compute.shape != shape:
        raise ValueError("Analysis and Kalman array shapes differ")
    for name in names:
        if np.load(run / f"kalman_q05_{name}.npy", mmap_mode="r").shape != shape:
            raise ValueError(f"Invalid Kalman array: {name}")
    meta["paths"] = {n: str(run / f"kalman_q05_{n}.npy") for n in names}
    _atomic_json_write(run / meta_path.name, meta)
    _atomic_json_write(manifest, identity)
    return analysis


def checkpoint_paths(run):
    return {m: Path(run) / "objects" / m / "checkpoint.npz" for m in METHODS}


def dominant_event(signal, start, end):
    """Common evaluation label: strongest finite adjacent change in the object interval."""
    steps = np.diff(signal[start:end + 1])
    valid = np.isfinite(steps) & (steps != 0)
    if not valid.any():
        return -1, 0
    i = int(np.argmax(np.where(valid, np.abs(steps), -np.inf)))
    return start + i, int(np.sign(steps[i]))


def save_native_catalogue(path, objects, signal, config, seed_count):
    """Export native objects without modifying memberships or growth intervals."""
    rows, members = [], []
    for i, obj in enumerate(objects):
        ids = np.unique(np.asarray(obj.indices, dtype=np.int64))
        a, b = int(obj.start_epoch), int(obj.end_epoch)
        seed_index = int(obj.seed.index)
        if not (0 <= a < b < signal.shape[1] and 0 <= seed_index < signal.shape[0]):
            raise ValueError(f"Invalid native object interval or seed: {i + 1}")
        t, sign = dominant_event(signal[seed_index], a, b)
        rows.append(dict(object_id=i+1, seed_corepoint=seed_index,
                         start_epoch=a, end_epoch=b, growth_start_epoch=a, growth_end_epoch=b,
                         original_start_epoch=int(obj.seed.start_epoch), original_end_epoch=int(obj.seed.end_epoch),
                         event_epoch=t, event_sign=sign, n_corepoints=len(ids),
                         threshold=float(obj.threshold)))
        members.append(ids)
    offsets = np.r_[0, np.cumsum([len(x) for x in members], dtype=np.int64)]
    flat = np.concatenate(members) if members else np.empty(0, dtype=np.int64)
    state = dict(config=config, seed_count=int(seed_count), objects=rows, complete=True,
                 unlocalized=sum(r["event_sign"] == 0 for r in rows))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, offsets=offsets, members=flat,
                            state=np.frombuffer(json.dumps(state, allow_nan=False).encode(), dtype=np.uint8))
    os.replace(tmp, path)
    pd.DataFrame(rows).to_csv(path.parent / "objects.csv", index=False)
    return state


def read_object_checkpoint(path):
    with np.load(path, allow_pickle=False) as z:
        state = json.loads(z["state"].tobytes().decode())
        offsets, members = z["offsets"], z["members"]
        rows = state["objects"]
        if not state["complete"] or len(offsets) != len(rows)+1 or offsets[0] != 0 or offsets[-1] != len(members):
            raise ValueError(f"Invalid or incomplete object checkpoint: {path}")
        objects = [dict(row=i, indices=members[offsets[i]:offsets[i+1]].copy(),
                        event_epoch=r["event_epoch"], event_sign=r["event_sign"])
                   for i, r in enumerate(rows)]
    return objects, rows, state


def load_object_checkpoints(run):
    objects, metadata = {}, {}
    for method, path in checkpoint_paths(run).items():
        objects[method], metadata[method], _ = read_object_checkpoint(path)
    return objects, metadata


def extract_native_baseline(run, *, growth_parameters, baseline_parameters, baseline_smoothing_window, restart_incomplete=False):
    """Run a single method on its own archive using native py4dgeo run()."""
    from py4dgeo.segmentation import SpatiotemporalAnalysis, temporal_averaging
    if baseline_smoothing_window < 2:
        raise ValueError("Native smoothing window must be at least 2")
    run = Path(run)
    method = "original"
    selected = np.load(run / "seed_candidates.npy", allow_pickle=False)
    config = dict(method=method, growth_parameters=growth_parameters,
                  baseline_parameters=baseline_parameters, growth_signal="native_temporal_averaging",
                  baseline_smoothing_window=int(baseline_smoothing_window),
                  selection_hash=hashlib.sha256(selected.tobytes()).hexdigest(), seed_hash=None)
    # JSON normalization ensures tuple/list equivalence on reload.
    config = json.loads(json.dumps(config))
    path = checkpoint_paths(run)[method]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _, _, state = read_object_checkpoint(path)
        if state["config"] != config:
            raise ValueError(f"{method}: settings changed; use a new run ID")
        print(f"{method}: reusing {len(state['objects']):,} native objects")
        return state
    archives = sorted(path.parent.glob("analysis_*.zip"))
    if archives and not restart_incomplete:
        raise FileExistsError(f"Interrupted {method} archive. Set RESTART_INCOMPLETE_BASELINE=True to start a fresh attempt without deleting the old archive.")
    archive = path.parent / f"analysis_{len(archives)+1:03d}.zip"
    shutil.copyfile(run / "analysis.zip", archive)
    analysis = SpatiotemporalAnalysis(str(archive))
    analysis.invalidate_results(seeds=True, objects=True, smoothed_distances=True)
    analysis.smoothed_distances = temporal_averaging(
        analysis.distances, smoothing_window=baseline_smoothing_window)
    signal = np.asarray(analysis.distances_for_compute).copy()
    algorithm = RegionGrowingAlgorithm(seed_candidates=selected.tolist(),
                                       **growth_parameters, **baseline_parameters)
    objects = algorithm.run(analysis)
    seed_count = len(analysis.seeds)
    state = save_native_catalogue(path, objects, signal, config, seed_count)
    print(f"{method}: {seed_count:,} seeds, {len(objects):,} native objects; {state['unlocalized']} without a valid dominant transition")
    return state


def _get_aggregation_interval(meta, half_window, max_epoch):
    keys = (('growth_start_epoch', 'growth_end_epoch'), ('start_epoch', 'end_epoch'), ('event_start_epoch', 'event_end_epoch'))
    for a, b in keys:
        if a in meta and b in meta and (meta[a] is not None) and (meta[b] is not None):
            start, end = (int(meta[a]), int(meta[b]))
            if end > start and start >= 0:
                return (start, end, 'checkpoint')
    if half_window is None:
        return None
    if 'event_epoch' not in meta:
        return None
    center = int(meta['event_epoch'])
    start = max(0, center - half_window)
    end = center + half_window if max_epoch is None else min(max_epoch - 1, center + half_window)
    return (start, end, 'proxy') if end > start else None

def _prepare_objects_for_aggregation(objects, half_window, max_epoch):
    prepared = []
    missing = []
    for o in objects:
        meta = o['meta']
        interval = _get_aggregation_interval(meta, half_window, max_epoch)
        if interval is None:
            missing.append(o['id'])
            continue
        sign = meta.get('event_sign')
        if sign is None:
            raise ValueError(f"Missing event_sign for object {o['id']}; do not infer it.")
        sign = int(np.sign(int(sign)))
        if sign == 0:
            continue  # no localized signed event; native object remains in raw catalogue
        if len(o['indices']) == 0:
            continue
        start, end, source = interval
        prepared.append(dict(id=o['id'], indices=o['indices'], start=start, end=end, sign=sign, source=source))
    return (prepared, missing)

class _DisjointObjectGroups:

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = (self.find(a), self.find(b))
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = (b, a)
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1

def merge_overlapping_objects(objects, time_threshold=0.7, spatial_threshold=0.1):
    """Match PR rule: max(directional time overlaps), max(directional spatial
    overlaps), same sign; then connected components and union of memberships.
    Uses an inverted spatial index to avoid examining disjoint object pairs.
    """
    n = len(objects)
    uf = _DisjointObjectGroups(n)
    posting = defaultdict(list)
    for i, o in enumerate(objects):
        for point in o['indices']:
            posting[int(point)].append(i)
    common = defaultdict(int)
    for owners in posting.values():
        if len(owners) < 2:
            continue
        for aidx, a in enumerate(owners[:-1]):
            for b in owners[aidx + 1:]:
                common[a, b] += 1
    links = []
    for (i, j), shared in common.items():
        a, b = (objects[i], objects[j])
        if a['sign'] != b['sign']:
            continue
        intersection = max(0, min(a['end'], b['end']) - max(a['start'], b['start']))
        if intersection == 0:
            continue
        t = max(intersection / (a['end'] - a['start']), intersection / (b['end'] - b['start']))
        s = max(shared / len(a['indices']), shared / len(b['indices']))
        if t > time_threshold and s > spatial_threshold:
            uf.union(i, j)
            links.append(dict(object_id_a=a['id'], object_id_b=b['id'], temporal_overlap=t, spatial_overlap=s, common_corepoints=shared))
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    merged = []
    offsets = [0]
    flat = []
    membership = []
    for gid, group in enumerate(sorted(groups.values(), key=lambda g: min((objects[i]['id'] for i in g))), 1):
        group_objects = [objects[i] for i in group]
        union = np.unique(np.concatenate([o['indices'] for o in group_objects]))
        flat.extend(union.tolist())
        offsets.append(len(flat))
        merged.append(dict(merged_id=gid, source_object_ids=[o['id'] for o in group_objects], n_source_objects=len(group), n_corepoints=len(union), start_epoch=min((o['start'] for o in group_objects)), end_epoch=max((o['end'] for o in group_objects)), event_sign=group_objects[0]['sign']))
        for o in group_objects:
            membership.append(dict(source_object_id=o['id'], merged_id=gid))
    return (merged, links, membership, np.asarray(offsets, dtype=np.int64), np.asarray(flat, dtype=np.int64))

def _write_aggregation_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def aggregate_spatiotemporal_objects(run, methods=('original','kfmag','kfrate','kfmag_nms','kfrate_nms'),
                  time_threshold=0.7, spatial_threshold=0.1, output=None,
                  proxy_half_window=None, n_epochs=106):
    """Aggregate existing raw checkpoints, without modifying them.

    Strictly uses recorded temporal intervals unless an explicitly requested
    experimental proxy window is provided. Returns per-method summaries.
    """
    import csv as _csv
    from collections import Counter as _Counter
    run = Path(run).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(run)
    if not 0 <= time_threshold <= 1 or not 0 <= spatial_threshold <= 1:
        raise ValueError('Thresholds must be between 0 and 1')
    if proxy_half_window is not None and proxy_half_window < 1:
        raise ValueError('proxy_half_window must be >= 1')
    out = Path(output).expanduser().resolve() if output is not None else run/'ulm_spatiotemporal_aggregation'
    out.mkdir(parents=True,exist_ok=True)
    summaries={}
    for method in methods:
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        checkpoint=checkpoint_paths(run)[method]
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        objects, rows, _ = read_object_checkpoint(checkpoint)
        original = [dict(id=i+1, indices=o["indices"], meta=r) for i,(o,r) in enumerate(zip(objects, rows))]
        prepared,missing=_prepare_objects_for_aggregation(original,proxy_half_window,n_epochs)
        dest=out/method
        dest.mkdir(parents=True,exist_ok=True)
        audit=dict(method=method,checkpoint=str(checkpoint),n_objects=len(original),
                   n_with_intervals=len(prepared),n_missing_intervals=len(missing),
                   n_unlocalized=sum(r["event_sign"] == 0 for r in rows),
                   missing_object_ids_preview=missing[:30],
                   interval_mode='proxy_allowed' if proxy_half_window is not None else 'checkpoint_only',
                   proxy_half_window=proxy_half_window,time_threshold=time_threshold,
                   spatial_threshold=spatial_threshold)
        (dest/'input_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        if missing:
            raise ValueError(f'{method}: {len(missing)} objects lack valid intervals; see {dest / "input_audit.json"}')
        merged,links,membership,offsets,indices=merge_overlapping_objects(prepared,time_threshold,spatial_threshold)
        _write_aggregation_csv(dest/'merged_catalogue.csv',[
            {**m,'source_object_ids':';'.join(map(str,m['source_object_ids']))}
            for m in merged],['merged_id','source_object_ids','n_source_objects',
                              'n_corepoints','start_epoch','end_epoch','event_sign'])
        _write_aggregation_csv(dest/'overlap_links.csv',links,
                      ['object_id_a','object_id_b','temporal_overlap','spatial_overlap','common_corepoints'])
        _write_aggregation_csv(dest/'source_to_merged.csv',membership,['source_object_id','merged_id'])
        np.savez_compressed(dest/'merged_memberships.npz',offsets=offsets,indices=indices)
        summary={**audit,'n_merged_objects':len(merged),'n_merging_links':len(links),
                 'n_groups_with_multiple_objects':sum(m['n_source_objects']>1 for m in merged),
                 'n_source_objects_in_multisource_groups':sum(m['n_source_objects']
                     for m in merged if m['n_source_objects']>1),
                 'interval_sources':dict(checkpoint=sum(o['source']=='checkpoint' for o in prepared),
                                         proxy=sum(o['source']=='proxy' for o in prepared))}
        (dest/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        summaries[method]=summary
        print(f'[Spatiotemporal aggregation] {method}: {len(prepared)} -> {len(merged)} objects; {len(links)} links')
    return summaries
