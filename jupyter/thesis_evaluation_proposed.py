"""Reference validation, IoU metrics and cross-method object correspondence.

Evaluation is separate from the py4dgeo method implementation. This version
uses recorded event transitions for evaluation without changing object matching.
Seed-support and historical interval definitions remain available.
"""
import ast
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m3c2_kalman_proposed import REFERENCES, project_paths, load_object_checkpoints


def load_reference_masks(mask_npz,tolerance=0.35,references=REFERENCES):
    masks={}; suffix=f'__tol_{str(tolerance).replace(".","p")}'
    with np.load(mask_npz,allow_pickle=False) as data:
        for reference in references:
            key=reference.lower()+suffix
            if key not in data.files:raise KeyError(f'{mask_npz}: missing {key}')
            masks[reference]=np.unique(np.asarray(data[key],dtype=np.int64))
            if not len(masks[reference]):raise ValueError(f'Empty reference mask: {reference}')
    return masks

def load_alignment_csv(path):
    import ast as _ast
    df=pd.read_csv(path)
    for col in ('reference','candidate_transition_indices'):
        if col not in df:raise ValueError(f'Missing alignment column {col}')
    def parse(value):
        if isinstance(value,(list,tuple,np.ndarray)):return [int(x) for x in value]
        if isinstance(value,(int,np.integer)):return [int(value)]
        if pd.isna(value):return []
        value=str(value).strip()
        try: return [int(x) for x in _ast.literal_eval(value)]
        except (ValueError,SyntaxError,TypeError):
            return [int(x) for x in re.findall(r'-?\d+',value)]
    df['candidate_transition_indices']=df['candidate_transition_indices'].map(parse)
    return df

METHODS = ['original', 'kfmag', 'kfrate', 'kfmag_nms', 'kfrate_nms']


def event_transition_interval(event_epoch):
    """Return the half-open transition interval [t, t+1) for a saved event."""
    t = int(event_epoch)
    if t < 0:
        raise ValueError(f"Invalid event epoch: {t}")
    return t, t + 1


def seed_support_interval(method, metadata):
    """Original seed bounds, expressed as transitions [start, end).

    Native baseline uses its detected seed interval; Kalman uses its original seed interval before transition localization.
    This measures seed support, not independently measured object lifetime.
    """
    keys = (("start_epoch", "end_epoch") if method == "original"
            else ("original_start_epoch", "original_end_epoch"))
    try:
        start, end = (int(metadata[key]) for key in keys)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid seed bounds for {method}: {keys}") from exc
    if not 0 <= start < end:
        raise ValueError(f"Invalid seed bounds for {method}: [{start}, {end})")
    event = metadata.get("event_epoch")
    if event is not None and int(event) >= 0 and not start <= int(event) < end:
        raise ValueError(f"Event {event} outside {method} seed interval [{start}, {end})")
    return start, end


def load_aggregated_reference_catalogues(run, interval_definition="historical"):
    # Merged IDs refer to one-based row IDs in the original raw checkpoints.
    source_metadata = None
    if interval_definition in ("seed_support", "event_transition"):
        _, source_metadata = load_object_checkpoints(run)
    catalogues, metadata = ({}, {})
    for method in METHODS:
        directory = run / 'ulm_spatiotemporal_aggregation' / method
        csv_path = directory / 'merged_catalogue.csv'
        npz_path = directory / 'merged_memberships.npz'
        df = pd.read_csv(csv_path).sort_values('merged_id').reset_index(drop=True)
        with np.load(npz_path, allow_pickle=False) as z:
            offsets = np.asarray(z['offsets'], dtype=np.int64)
            indices = np.asarray(z['indices'], dtype=np.int64)
        if len(offsets) != len(df) + 1 or offsets[0] != 0 or offsets[-1] != len(indices):
            raise ValueError(f'Invalid membership offsets for {method}')
        if np.any(np.diff(offsets) < 0):
            raise ValueError(f'Non-monotonic offsets for {method}')
        objects, metas = ([], [])
        for row, rec in df.iterrows():
            mid = int(rec.merged_id)
            if mid != row + 1:
                raise ValueError(f'Expected sequential merged_id for {method}, row {row}; got {mid}')
            start, end, sign = (int(rec.start_epoch), int(rec.end_epoch), int(rec.event_sign))
            if end <= start or sign not in (-1, 1):
                raise ValueError(f'Invalid interval or sign for {method}, merged_id={mid}')
            member = np.unique(indices[offsets[row]:offsets[row + 1]])
            if len(member) != int(rec.n_corepoints):
                raise ValueError(f'Membership count mismatch for {method}, merged_id={mid}')
            objects.append(dict(object_row=row, object_id=mid, indices=member, event_epoch=start, event_sign=sign, size=len(member)))
            meta = dict(start_epoch=start, end_epoch=end, growth_start_epoch=start,
                        growth_end_epoch=end, event_sign=sign, merged_id=mid)
            if source_metadata is not None:
                source_ids = [int(value) for value in str(rec.source_object_ids).split(";")]
                if (not source_ids or len(source_ids) != int(rec.n_source_objects)
                        or len(set(source_ids)) != len(source_ids)
                        or any(not 1 <= i <= len(source_metadata[method]) for i in source_ids)):
                    raise ValueError(f"Invalid source IDs for {method}, merged object {mid}")
                if interval_definition == "seed_support":
                    intervals = [seed_support_interval(method, source_metadata[method][i - 1])
                                 for i in source_ids]
                    meta["seed_support_start_epoch"] = min(a for a, _ in intervals)
                    meta["seed_support_end_epoch"] = max(b for _, b in intervals)
                else:
                    # Only the temporal support changes. Keep the merged footprint,
                    # historical growth bounds and historical candidate eligibility.
                    events = {int(source_metadata[method][i - 1]["event_epoch"])
                              for i in source_ids}
                    if any(not start <= t < end for t in events):
                        raise ValueError(f"Source event outside merged interval: {method}, {mid}")
                    objects[-1]["event_transitions"] = sorted(events)
            metas.append(meta)
        catalogues[method], metadata[method] = (objects, metas)
        print(f'{method}: {len(objects)} merged objects')
    return (catalogues, metadata)


def identify_reference_candidates(reference_masks, refined_catalogues, metadata_by_method, alignment_df, OUT_DIR, aggregated=False, *, interval_definition="historical"):

    # ============================================================
    # STAGE 4H.12A — SIX-REFERENCE OBJECT AND TEMPORAL INSPECTION
    # ============================================================
    #
    # References:
    #   A4_D, A4_E, A5_D, A5_E, A6_D, A6_E
    #
    # Methods:
    #   Native 4D-OBC
    #   KF magnitude
    #   KF rate
    #   KF magnitude + NMS
    #   KF rate + NMS
    #
    # PURPOSE:
    #   Identify eligible retained objects
    #   Inspect their spatial overlap and temporal intervals
    #   Verify reference event epochs
    #
    # NO segmentation rerun
    # NO duplicate-suppression rerun
    # NO checkpoint modifications
    # ============================================================

    import numpy as np
    import pandas as pd
    from pathlib import Path
    from IPython.display import display

    # ------------------------------------------------------------
    # 1. CONFIGURATION
    # ------------------------------------------------------------


    OUT_DIR.mkdir(parents=True, exist_ok=True)

    METHOD_ORDER = [
        "original",
        "kfmag",
        "kfrate",
        "kfmag_nms",
        "kfrate_nms"
    ]

    REFERENCE_ORDER = [
        "A4_D",
        "A4_E",
        "A5_D",
        "A5_E",
        "A6_D",
        "A6_E"
    ]

    REFERENCE_SIGNS = {
        "A4_D": 1,
        "A4_E": -1,
        "A5_D": 1,
        "A5_E": -1,
        "A6_D": 1,
        "A6_E": -1
    }

    # Include any retained object that has at least
    # one corepoint inside the reference mask.
    #
    # This is an inclusive diagnostic selection rule.
    # It is NOT a final object-matching decision.
    MIN_REFERENCE_OVERLAP = 1

    # ------------------------------------------------------------
    # 2. VERIFY REQUIRED VARIABLES
    # ------------------------------------------------------------

    required = [
        "reference_masks",
        "refined_catalogues",
        "metadata_by_method",
        "alignment_df"
    ]


    # ------------------------------------------------------------
    # 3. EXTRACT REFERENCE EVENT EPOCHS
    # ------------------------------------------------------------

    if not isinstance(alignment_df, pd.DataFrame):
        raise TypeError(
            "alignment_df must be a pandas DataFrame."
        )

    required_alignment_columns = [
        "reference",
        "candidate_transition_indices"
    ]

    missing = [
        col for col in required_alignment_columns
        if col not in alignment_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing alignment columns: {missing}"
        )

    def normalize_epoch_list(value):
        """
        Convert candidate transition indices into
        a sorted list of integer epochs.
        """

        if isinstance(value, (list, tuple, np.ndarray)):
            values = value

        elif isinstance(value, (int, np.integer)):
            values = [value]

        else:
            raise TypeError(
                "Unexpected transition-index format: "
                f"{type(value)}. "
                "Inspect alignment_df before continuing."
            )

        return sorted(set(
            int(v) for v in values
        ))


    reference_epochs = {}

    for reference in REFERENCE_ORDER:

        matches = alignment_df.loc[
            alignment_df["reference"] == reference
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one alignment row for "
                f"{reference}; found {len(matches)}."
            )

        epochs = normalize_epoch_list(
            matches.iloc[0][
                "candidate_transition_indices"
            ]
        )

        if not epochs:
            raise ValueError(
                f"No reference epochs for {reference}"
            )

        reference_epochs[reference] = epochs

    print("=" * 75)
    print("REFERENCE EVENT EPOCHS")
    print("=" * 75)

    for reference in REFERENCE_ORDER:
        print(
            f"{reference}: "
            f"{reference_epochs[reference]}"
        )

    # ------------------------------------------------------------
    # 4. BUILD OBJECT LOOKUPS
    # ------------------------------------------------------------

    candidate_object_lookup = {}

    for method in METHOD_ORDER:

        objects = refined_catalogues[method]

        candidate_object_lookup[method] = {}

        for obj in objects:

            row = int(obj["object_row"])

            if row in candidate_object_lookup[method]:
                raise ValueError(
                    f"Duplicate object row {row} "
                    f"for method {method}"
                )

            candidate_object_lookup[method][row] = obj

    # ------------------------------------------------------------
    # 5. IDENTIFY ELIGIBLE OBJECTS
    # ------------------------------------------------------------

    records = []
    summary_records = []

    for reference in REFERENCE_ORDER:

        ref_idx = np.unique(
            np.asarray(
                reference_masks[reference],
                dtype=np.int64
            )
        )

        sign = REFERENCE_SIGNS[reference]
        epochs = set(reference_epochs[reference])

        for method in METHOD_ORDER:

            candidates = []

            for obj in refined_catalogues[method]:

                event_epoch = int(obj["event_epoch"])
                event_sign = int(obj["event_sign"])

                # Require correct change direction.
                if event_sign != sign:
                    continue

                # Require matching reference transition.
                if (not any(
                    int(metadata_by_method[method][int(obj["object_row"])][
                        "start_epoch" if method == "original" else "growth_start_epoch"
                    ]) <= int(e) < int(metadata_by_method[method][int(obj["object_row"])][
                        "end_epoch" if method == "original" else "growth_end_epoch"
                    ]) for e in epochs
                ) if aggregated else event_epoch not in epochs):
                    continue

                idx = np.unique(
                    np.asarray(
                        obj["indices"],
                        dtype=np.int64
                    )
                )

                intersection = np.intersect1d(
                    idx,
                    ref_idx,
                    assume_unique=True
                ).size

                if intersection < MIN_REFERENCE_OVERLAP:
                    continue

                union_size = (
                    len(idx)
                    + len(ref_idx)
                    - intersection
                )

                spatial_iou = (
                    intersection / union_size
                    if union_size else 0.0
                )

                recall = (
                    intersection / len(ref_idx)
                    if len(ref_idx) else 0.0
                )

                row = int(obj["object_row"])

                metadata = metadata_by_method[method]

                if row < 0 or row >= len(metadata):
                    raise IndexError(
                        f"Metadata row {row} invalid "
                        f"for {method}"
                    )

                meta = metadata[row]

                if method == "original":

                    start_epoch = meta.get(
                        "start_epoch"
                    )

                    end_epoch = meta.get(
                        "end_epoch"
                    )

                else:

                    start_epoch = meta.get(
                        "growth_start_epoch"
                    )

                    end_epoch = meta.get(
                        "growth_end_epoch"
                    )

                # Preserve historical candidate eligibility and spatial memberships.
                # Only the interval passed to the IoU calculation is changed.
                if interval_definition == "event_transition":
                    if not aggregated:
                        start_epoch, end_epoch = event_transition_interval(event_epoch)
                    # For merged objects keep historical bounds for diagnostics;
                    # actual temporal support comes from event_transitions.
                elif interval_definition == "seed_support":
                    if aggregated:
                        start_epoch = meta["seed_support_start_epoch"]
                        end_epoch = meta["seed_support_end_epoch"]
                    else:
                        start_epoch, end_epoch = seed_support_interval(method, meta)
                elif interval_definition != "historical":
                    raise ValueError(f"Unknown interval definition: {interval_definition}")

                if start_epoch is None or end_epoch is None:
                    raise ValueError(
                        f"Missing interval for "
                        f"{method}, object row {row}"
                    )

                start_epoch = int(start_epoch)
                end_epoch = int(end_epoch)

                if end_epoch <= start_epoch:
                    raise ValueError(
                        f"Invalid interval for "
                        f"{method}, object row {row}: "
                        f"[{start_epoch}, {end_epoch})"
                    )

                record = {
                    "method": method,
                    "reference": reference,
                    "object_row": row,
                    "object_id": row + 1,
                    "event_epoch": event_epoch,
                    "event_sign": event_sign,
                    "start_epoch": start_epoch,
                    "end_epoch": end_epoch,
                    "corepoints": len(idx),
                    "reference_overlap": intersection,
                    "spatial_iou": spatial_iou,
                    "reference_recall": recall
                }

                if aggregated and interval_definition == "event_transition":
                    record["event_transitions"] = ",".join(map(str, obj["event_transitions"]))
                records.append(record)
                candidates.append(record)

            # --------------------------------------------
            # Summarize the candidate set
            # --------------------------------------------

            if candidates:

                candidate_rows = [
                    item["object_row"]
                    for item in candidates
                ]

                candidate_objects = [
                    candidate_object_lookup[method][row]
                    for row in candidate_rows
                ]

                union_idx = np.unique(
                    np.concatenate([
                        np.asarray(
                            obj["indices"],
                            dtype=np.int64
                        )
                        for obj in candidate_objects
                    ])
                )

                union_intersection = np.intersect1d(
                    union_idx,
                    ref_idx,
                    assume_unique=True
                ).size

                union_size = (
                    len(union_idx)
                    + len(ref_idx)
                    - union_intersection
                )

                union_iou = (
                    union_intersection / union_size
                    if union_size else 0.0
                )

                union_recall = (
                    union_intersection / len(ref_idx)
                    if len(ref_idx) else 0.0
                )

                best_single = max(
                    item["spatial_iou"]
                    for item in candidates
                )

            else:

                union_idx = np.array([], dtype=np.int64)
                union_iou = 0.0
                union_recall = 0.0
                best_single = 0.0

            summary_records.append({
                "method": method,
                "reference": reference,
                "reference_epochs": ",".join(
                    map(str, sorted(epochs))
                ),
                "eligible_objects": len(candidates),
                "reference_corepoints": len(ref_idx),
                "union_corepoints": len(union_idx),
                "best_single_spatial_iou": best_single,
                "candidate_union_spatial_iou": union_iou,
                "candidate_union_recall": union_recall
            })

    # ------------------------------------------------------------
    # 6. CREATE DATAFRAMES
    # ------------------------------------------------------------

    candidate_objects = pd.DataFrame(
        records,
        columns=[
            "method",
            "reference",
            "object_row",
            "object_id",
            "event_epoch",
            "event_sign",
            "start_epoch",
            "end_epoch",
            "corepoints",
            "reference_overlap",
            "spatial_iou",
            "reference_recall"
        ] + (["event_transitions"] if aggregated and interval_definition == "event_transition" else [])
    )

    candidate_summary = pd.DataFrame(
        summary_records
    )

    # Sort in intended order
    method_rank = {
        method: i
        for i, method in enumerate(METHOD_ORDER)
    }

    reference_rank = {
        reference: i
        for i, reference in enumerate(REFERENCE_ORDER)
    }

    if not candidate_objects.empty:

        candidate_objects["_method_rank"] = (
            candidate_objects["method"].map(method_rank)
        )

        candidate_objects["_reference_rank"] = (
            candidate_objects["reference"].map(reference_rank)
        )

        candidate_objects = (
            candidate_objects.sort_values(
                [
                    "_reference_rank",
                    "_method_rank",
                    "spatial_iou"
                ],
                ascending=[True, True, False]
            )
            .drop(
                columns=[
                    "_method_rank",
                    "_reference_rank"
                ]
            )
            .reset_index(drop=True)
        )

    candidate_summary["_method_rank"] = (
        candidate_summary["method"].map(method_rank)
    )

    candidate_summary["_reference_rank"] = (
        candidate_summary["reference"].map(reference_rank)
    )

    candidate_summary = (
        candidate_summary.sort_values(
            ["_reference_rank", "_method_rank"]
        )
        .drop(
            columns=["_method_rank", "_reference_rank"]
        )
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------
    # 7. DISPLAY RESULTS
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("SIX-REFERENCE CANDIDATE SUMMARY")
    print("=" * 75)

    display(
        candidate_summary.round(4)
    )

    print("\n" + "=" * 75)
    print("ELIGIBLE OBJECTS AND TEMPORAL INTERVALS")
    print("=" * 75)

    display(
        candidate_objects.round(4)
    )

    # ------------------------------------------------------------
    # 8. SAVE DIAGNOSTICS
    # ------------------------------------------------------------

    summary_path = (
        OUT_DIR
        / "six_reference_candidate_summary.csv"
    )

    objects_path = (
        OUT_DIR
        / "six_reference_object_intervals.csv"
    )

    candidate_summary.to_csv(
        summary_path,
        index=False
    )

    candidate_objects.to_csv(
        objects_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("REFERENCE CANDIDATE IDENTIFICATION COMPLETE")
    print("=" * 75)

    print("\nSaved summary:")
    print(summary_path)

    print("\nSaved object catalogue:")
    print(objects_path)

    print("\nNo segmentation or suppression was rerun.")

    return candidate_objects, candidate_summary, reference_epochs, candidate_object_lookup

def compute_reference_iou_metrics(candidate_objects, candidate_summary, reference_masks, reference_epochs, candidate_object_lookup, OUT_DIR):

    # ============================================================
    # STAGE 4H.12B — SIX-REFERENCE EVENT-LEVEL VALIDATION
    # ============================================================
    #
    # References:
    #   A4_D, A4_E, A5_D, A5_E, A6_D, A6_E
    #
    # Methods:
    #   Native 4D-OBC
    #   KF magnitude
    #   KF rate
    #   KF magnitude + NMS
    #   KF rate + NMS
    #
    # Metrics:
    #   1. Best-single-object spatial IoU
    #   2. Candidate-union spatial IoU
    #   3. Temporal IoU
    #   4. Spatiotemporal IoU
    #
    # Reference temporal support:
    #   Each candidate transition k represents [k, k+1).
    #   Multiple candidate transitions are treated as a
    #   union of transition intervals, not necessarily a
    #   single continuous event.
    #
    # IMPORTANT:
    #   Results are provisional until candidate membership
    #   is reviewed.
    #
    # NO segmentation rerun
    # NO duplicate suppression rerun
    # NO checkpoint modifications
    # ============================================================

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path
    from IPython.display import display

    # ------------------------------------------------------------
    # 1. VERIFY REQUIRED INPUTS
    # ------------------------------------------------------------

    required = [
        "objects_4h12a",
        "summary_4h12a",
        "reference_masks",
        "reference_epochs",
        "object_lookup_12a"
    ]


    # ------------------------------------------------------------
    # 2. CONFIGURATION
    # ------------------------------------------------------------


    OUT_DIR.mkdir(parents=True, exist_ok=True)

    METHOD_ORDER = [
        "original",
        "kfmag",
        "kfrate",
        "kfmag_nms",
        "kfrate_nms"
    ]

    METHOD_LABELS = [
        "Native\n4D-OBC",
        "KF\nmagnitude",
        "KF\nrate",
        "KF magnitude\n+ NMS",
        "KF rate\n+ NMS"
    ]

    REFERENCE_ORDER = [
        "A4_D",
        "A4_E",
        "A5_D",
        "A5_E",
        "A6_D",
        "A6_E"
    ]

    REFERENCE_TITLES = {
        "A4_D": "A4_D — Deposition (+)",
        "A4_E": "A4_E — Erosion (−)",
        "A5_D": "A5_D — Deposition (+)",
        "A5_E": "A5_E — Erosion (−)",
        "A6_D": "A6_D — Deposition (+)",
        "A6_E": "A6_E — Erosion (−)"
    }

    METRIC_COLORS = {
        "spatial": "#0072B2",
        "temporal": "#009E73",
        "spatiotemporal": "#E69F00"
    }

    # ------------------------------------------------------------
    # 3. METRIC FUNCTIONS
    # ------------------------------------------------------------

    def iou_sets(a, b):

        a = set(a)
        b = set(b)

        union = len(a | b)

        if union == 0:
            return 0.0

        return len(a & b) / union


    def epoch_support(start, end):

        start = int(start)
        end = int(end)

        if end <= start:
            raise ValueError(
                f"Invalid interval [{start}, {end})"
            )

        return set(range(start, end))


    def object_epoch_support(obj):
        if "event_transitions" in obj:
            return set(obj["event_transitions"])
        return epoch_support(obj["start_epoch"], obj["end_epoch"])


    def event_space_time_iou(
        objects,
        reference_indices,
        reference_transitions
    ):
        """
        Construct predicted spatial support per epoch.

        Reference:
            Fixed spatial footprint during each candidate
            reference transition.

        Prediction:
            Object footprint constant across its evaluation transitions.
            For merged objects, retain the historical full-footprint
            approximation, but use only recorded constituent transitions.

        This is a space-time support approximation.
        """

        predicted_by_epoch = {}

        for obj in objects:

            indices = set(
                np.asarray(
                    obj["indices"],
                    dtype=np.int64
                ).tolist()
            )

            active_epochs = object_epoch_support(obj)

            for epoch in active_epochs:

                predicted_by_epoch.setdefault(
                    epoch,
                    set()
                ).update(indices)

        reference_set = set(
            np.asarray(
                reference_indices,
                dtype=np.int64
            ).tolist()
        )

        all_epochs = (
            set(predicted_by_epoch)
            | set(reference_transitions)
        )

        intersection_total = 0
        union_total = 0

        for epoch in all_epochs:

            predicted = predicted_by_epoch.get(
                epoch,
                set()
            )

            reference = (
                reference_set
                if epoch in reference_transitions
                else set()
            )

            intersection_total += len(
                predicted & reference
            )

            union_total += len(
                predicted | reference
            )

        return (
            intersection_total / union_total
            if union_total
            else 0.0
        )

    # ------------------------------------------------------------
    # 4. CALCULATE SIX-REFERENCE METRICS
    # ------------------------------------------------------------

    records = []
    candidate_diagnostics = []

    for reference in REFERENCE_ORDER:

        ref_idx = np.unique(
            np.asarray(
                reference_masks[reference],
                dtype=np.int64
            )
        )

        ref_set = set(ref_idx.tolist())

        ref_transitions = set(
            int(e)
            for e in reference_epochs[reference]
        )

        for method in METHOD_ORDER:

            group = candidate_objects.loc[
                (candidate_objects["method"] == method)
                &
                (candidate_objects["reference"] == reference)
            ]

            selected_objects = []

            for _, row in group.iterrows():

                object_row = int(
                    row["object_row"]
                )

                if object_row not in candidate_object_lookup[method]:
                    raise KeyError(
                        f"Object row {object_row} "
                        f"not found for {method}"
                    )

                obj = candidate_object_lookup[method][object_row]

                idx = np.unique(
                    np.asarray(
                        obj["indices"],
                        dtype=np.int64
                    )
                )

                selected_objects.append({
                    "object_row": object_row,
                    "object_id": int(row["object_id"]),
                    "indices": idx,
                    "start_epoch": int(row["start_epoch"]),
                    "end_epoch": int(row["end_epoch"]),
                    "event_epoch": int(row["event_epoch"])
                })

                if "event_transitions" in obj:
                    selected_objects[-1]["event_transitions"] = obj["event_transitions"]

                overlap = len(
                    set(idx.tolist()) & ref_set
                )

                candidate_diagnostics.append({
                    "reference": reference,
                    "method": method,
                    "object_id": int(row["object_id"]),
                    "object_row": object_row,
                    "corepoints": len(idx),
                    "reference_overlap": overlap,
                    "reference_recall": (
                        overlap / len(ref_set)
                        if ref_set else 0.0
                    ),
                    "object_precision": (
                        overlap / len(idx)
                        if len(idx) else 0.0
                    ),
                    "spatial_iou": iou_sets(
                        idx,
                        ref_idx
                    ),
                    "start_epoch": int(row["start_epoch"]),
                    "end_epoch": int(row["end_epoch"])
                })

            # --------------------------------------------
            # Spatial union
            # --------------------------------------------

            if selected_objects:

                union_idx = np.unique(
                    np.concatenate([
                        obj["indices"]
                        for obj in selected_objects
                    ])
                )

            else:

                union_idx = np.array(
                    [],
                    dtype=np.int64
                )

            union_spatial_iou = iou_sets(
                union_idx,
                ref_idx
            )

            best_single_iou = max(
                [
                    iou_sets(
                        obj["indices"],
                        ref_idx
                    )
                    for obj in selected_objects
                ],
                default=0.0
            )

            # --------------------------------------------
            # Temporal support
            # --------------------------------------------

            predicted_epochs = set()

            for obj in selected_objects:

                predicted_epochs.update(object_epoch_support(obj))

            temporal_iou = iou_sets(
                predicted_epochs,
                ref_transitions
            )

            # --------------------------------------------
            # Spatiotemporal IoU
            # --------------------------------------------

            st_iou = event_space_time_iou(
                selected_objects,
                ref_idx,
                ref_transitions
            )

            # --------------------------------------------
            # Store metrics
            # --------------------------------------------

            records.append({
                "reference": reference,
                "method": method,
                "eligible_objects": len(selected_objects),
                "reference_corepoints": len(ref_idx),
                "union_corepoints": len(union_idx),
                "best_single_spatial_iou": best_single_iou,
                "union_spatial_iou": union_spatial_iou,
                "temporal_iou": temporal_iou,
                "spatiotemporal_iou": st_iou,
                "spatial_iou_gain": (
                    union_spatial_iou
                    - best_single_iou
                ),
                "reference_transitions": ",".join(
                    map(str, sorted(ref_transitions))
                ),
                "predicted_epochs": ",".join(
                    map(str, sorted(predicted_epochs))
                )
            })

    # ------------------------------------------------------------
    # 5. RESULTS DATAFRAMES
    # ------------------------------------------------------------

    event_metrics = pd.DataFrame(records)

    candidate_diagnostics = pd.DataFrame(
        candidate_diagnostics
    )

    print("=" * 75)
    print("SIX-REFERENCE EVENT-LEVEL METRICS")
    print("=" * 75)

    display(
        event_metrics.round(4)
    )

    print("\nCANDIDATE OBJECT DIAGNOSTICS")

    display(
        candidate_diagnostics.round(4)
    )

    # ------------------------------------------------------------
    # 6. SIX-PANEL THREE-METRIC FIGURE
    # ------------------------------------------------------------

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 13),
        sharey=True
    )

    x = np.arange(
        len(METHOD_ORDER)
    )

    width = 0.25

    metrics = [
        (
            "union_spatial_iou",
            "Spatial IoU",
            METRIC_COLORS["spatial"]
        ),
        (
            "temporal_iou",
            "Temporal IoU",
            METRIC_COLORS["temporal"]
        ),
        (
            "spatiotemporal_iou",
            "Spatiotemporal IoU",
            METRIC_COLORS["spatiotemporal"]
        )
    ]

    for ax, reference in zip(
        axes.flat,
        REFERENCE_ORDER
    ):

        subset = (
            event_metrics.loc[
                event_metrics["reference"] == reference
            ]
            .set_index("method")
            .loc[METHOD_ORDER]
        )

        for j, (column, label, color) in enumerate(
            metrics
        ):

            values = subset[
                column
            ].to_numpy(dtype=float)

            offset = (
                j - 1
            ) * width

            bars = ax.bar(
                x + offset,
                values,
                width=width * 0.92,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                label=label,
                zorder=3
            )

            for bar, value in zip(
                bars,
                values
            ):

                if value <= 0:
                    continue

                ax.annotate(
                    f"{value:.2f}",
                    xy=(
                        bar.get_x()
                        + bar.get_width() / 2,
                        value
                    ),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7
                )

        ax.set_title(
            REFERENCE_TITLES[reference],
            fontsize=12,
            fontweight="bold",
            pad=12
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            METHOD_LABELS,
            fontsize=8.5
        )

        ax.set_ylim(0, 1.12)

        ax.set_yticks(
            np.arange(0, 1.01, 0.2)
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
            linewidth=0.6,
            zorder=0
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[:, 0]:

        ax.set_ylabel(
            "Intersection over Union (IoU)",
            fontsize=10
        )

    fig.suptitle(
        "Schneeferner — Six-Reference Event-Level "
        "Spatial, Temporal and Spatiotemporal IoU",
        fontsize=16,
        fontweight="bold",
        y=0.985
    )

    handles, labels = (
        axes.flat[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.025)
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        top=0.93,
        bottom=0.10,
        hspace=0.43,
        wspace=0.16
    )

    pdf_path = (
        OUT_DIR
        / "six_reference_three_metric_comparison.pdf"
    )

    png_path = (
        OUT_DIR
        / "six_reference_three_metric_comparison.png"
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()

    # ------------------------------------------------------------
    # 7. METHOD-LEVEL SUMMARY
    # ------------------------------------------------------------

    method_summary = (
        event_metrics.groupby(
            "method",
            as_index=False
        )
        .agg(
            mean_spatial_iou=(
                "union_spatial_iou",
                "mean"
            ),
            mean_temporal_iou=(
                "temporal_iou",
                "mean"
            ),
            mean_spatiotemporal_iou=(
                "spatiotemporal_iou",
                "mean"
            ),
            references_with_objects=(
                "eligible_objects",
                lambda x: int(
                    (x > 0).sum()
                )
            )
        )
    )

    method_summary["method_order"] = (
        method_summary["method"].map({
            method: i
            for i, method in enumerate(METHOD_ORDER)
        })
    )

    method_summary = (
        method_summary.sort_values(
            "method_order"
        )
        .drop(columns="method_order")
        .reset_index(drop=True)
    )

    print("\n" + "=" * 75)
    print("METHOD-LEVEL SUMMARY ACROSS SIX REFERENCES")
    print("=" * 75)

    display(
        method_summary.round(4)
    )

    # ------------------------------------------------------------
    # 8. SAVE RESULTS
    # ------------------------------------------------------------

    results_path = (
        OUT_DIR
        / "six_reference_event_level_metrics.csv"
    )

    diagnostics_path = (
        OUT_DIR
        / "six_reference_candidate_diagnostics.csv"
    )

    summary_path = (
        OUT_DIR
        / "six_reference_method_summary.csv"
    )

    event_metrics.to_csv(
        results_path,
        index=False
    )

    candidate_diagnostics.to_csv(
        diagnostics_path,
        index=False
    )

    method_summary.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("REFERENCE IOU EVALUATION COMPLETE")
    print("=" * 75)

    print("\nSaved PDF:")
    print(pdf_path)

    print("\nSaved PNG:")
    print(png_path)

    print("\nSaved metrics:")
    print(results_path)

    print("\nSaved candidate diagnostics:")
    print(diagnostics_path)

    print("\nSaved method summary:")
    print(summary_path)

    print("\nOriginal checkpoints remain unchanged.")

    return dict(event_metrics=event_metrics, method_summary=method_summary, candidate_diagnostics=candidate_diagnostics, output_dir=OUT_DIR)

def validate_six_references(project, run_id, mask_npz, alignment_csv, *, mask_tolerance=0.35, interval_definition="event_transition"):
    if interval_definition not in ("historical", "seed_support", "event_transition"):
        raise ValueError(f"Unknown interval definition: {interval_definition}")
    _, run = project_paths(project, run_id)
    objects, metadata = load_object_checkpoints(run)
    catalogues = {m: [dict(object_row=i, object_id=i+1,
        indices=np.unique(o["indices"]), event_epoch=int(o["event_epoch"]),
        event_sign=int(o["event_sign"]), size=len(o["indices"]))
        for i,o in enumerate(v)] for m,v in objects.items()}

    masks=load_reference_masks(mask_npz, tolerance=mask_tolerance)
    alignment=load_alignment_csv(alignment_csv)
    if set(alignment['reference'])!=set(REFERENCES):
        raise ValueError('Expected exactly six reference events')

    mode='without_suppression'
    folder = "validation" if interval_definition == "historical" else f"validation_{interval_definition}"
    out = run / folder / mode
    objects, summary, epochs, lookup = identify_reference_candidates(
        masks, catalogues, metadata, alignment, out/'stage4h12_candidates',
        interval_definition=interval_definition)
    result = compute_reference_iou_metrics(objects, summary, masks, epochs, lookup, out/'publication_ready')
    print('Objects:',{m:len(v) for m,v in catalogues.items()})
    return result

def validate_aggregated_references(project, run_id, masks_path, alignment_path, *, mask_tolerance=0.35, interval_definition="event_transition"):
    """Evaluate existing spatiotemporally merged objects against six reference events using embedded validated metrics.

    Pass explicit mask/alignment paths to prevent ambiguous reference selection.
    """
    project=Path(project).expanduser().resolve()
    run=project/'results'/'thesis_runs'/run_id
    if not run.is_dir():
        raise FileNotFoundError(run)
    masks=load_reference_masks(Path(masks_path), tolerance=mask_tolerance)
    alignment=load_alignment_csv(Path(alignment_path))
    if set(alignment['reference'])!=set(REFERENCES):
        raise ValueError('Reference alignment does not contain six expected events')
    if interval_definition not in ("historical", "seed_support", "event_transition"):
        raise ValueError(f"Unknown interval definition: {interval_definition}")
    catalogues,metadata=load_aggregated_reference_catalogues(run, interval_definition)
    folder = "validation" if interval_definition == "historical" else f"validation_{interval_definition}"
    out = run / folder / "ulm_aggregation"
    objects, summary, epochs, lookup = identify_reference_candidates(
        masks, catalogues, metadata, alignment, out/'stage4h12_candidates',
        aggregated=True, interval_definition=interval_definition)
    results = compute_reference_iou_metrics(objects, summary, masks, epochs, lookup, out/'publication_ready')['event_metrics']
    if len(results)!=30:
        raise RuntimeError(f'Expected 30 event-method rows, got {len(results)}')
    return results


