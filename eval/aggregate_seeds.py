"""
Mean and std over seeds of the localization metrics, beside the random-patch baseline.

Takes one result JSON per seed, all from the same evaluation stage:
paper_protocol.json (eval/patch_evaluation_sst.py), or the --output of
eval/patch_evaluation_liu_ma.py or eval/patch_evaluation_generic.py.

    python eval/aggregate_seeds.py \
        --results outputs/patch_eval_<exp>_2022/paper_protocol.json \
                  outputs/patch_eval_<exp>_2023/paper_protocol.json \
                  outputs/patch_eval_<exp>_2024/paper_protocol.json \
        --output outputs/<exp>_seeds.json

"margin" is the metric minus that seed's own random-patch mean, so it accounts for
seeds whose maps activate more patches. A configuration localizes only if its margin
is clearly larger than the spread of the margin over seeds.
"""

import argparse
import json
import os

import numpy as np


# Must agree between seeds, otherwise the numbers are not repeats of one measurement.
PROTOCOL_KEYS = ("n_frames", "n_frames_with_gt", "n_videos", "iou_mode", "anomaly_frames_only",
                 "subset_frames", "gt", "videos_file")
METRICS = ("pauc", "pap", "spatial_pauc", "spatial_pap",
           "pauc_sub", "pap_sub", "spatial_auc_sub", "spatial_ap_sub")


def flatten_tiou(node, prefix="tiou"):
    """Nested {mode: {kind: {threshold: value}}} -> {"tiou/mode/kind/threshold": value}."""
    if not isinstance(node, dict) or set(node) == {"mean", "std"}:
        return {prefix: node}
    out = {}
    for key, child in node.items():
        out.update(flatten_tiou(child, f"{prefix}/{key}"))
    return out


def seed_metrics(result):
    """
    {metric: (value, random mean or None)} for one result JSON.

    The Youden patch threshold differs per seed, so its TIoU is stored under a different
    key in every file; it is renamed to "youden" to line the seeds up.
    """
    random = result.get("random", {})
    values = {m: result[m] for m in METRICS if m in result}
    chance = {m: random[m] for m in METRICS if m in random}
    values.update(flatten_tiou(result["tiou"]))
    chance.update(flatten_tiou(random.get("tiou", {})))

    out = {m: (v, chance[m]["mean"] if m in chance else None) for m, v in values.items()}
    youden = f"{result['optimal_patch_threshold']:.6g}"
    for m in list(out):
        parent, _, key = m.rpartition("/")
        if key == youden and not parent.endswith("/topk"):
            out[f"{parent}/youden"] = out[m]
    return out


def mean_std(values):
    """Mean and sample std; std is None for a single seed."""
    return {"mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def aggregate(results):
    """Metrics present in every result, each with mean/std, random-patch mean and margin."""
    for key in PROTOCOL_KEYS:
        found = {json.dumps(r.get(key)) for r in results}
        if len(found) > 1:
            raise ValueError(f"Results use different protocols: {key} is {sorted(found)}")

    per_seed = [seed_metrics(r) for r in results]
    out = {}
    for metric in per_seed[0]:
        if not all(metric in s for s in per_seed):
            continue
        values = [s[metric][0] for s in per_seed]
        chance = [s[metric][1] for s in per_seed]
        out[metric] = dict(mean_std(values), values=values)
        if None not in chance:
            out[metric]["random_mean"] = float(np.mean(chance))
            out[metric]["margin"] = mean_std([v - c for v, c in zip(values, chance)])
    return out


def format_table(summary):
    def cell(stat):
        return f"{stat['mean']:.4f} +- " + ("n/a" if stat["std"] is None else f"{stat['std']:.4f}")

    width = max(len(m) for m in summary)
    lines = [f"{'metric':<{width}}  {'mean +- std':<18}  {'random':<8}  margin over random"]
    for metric, s in summary.items():
        chance = f"{s['random_mean']:<8.4f}  {cell(s['margin'])}" if "margin" in s else "-"
        lines.append(f"{metric:<{width}}  {cell(s):<18}  {chance}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Mean and std of localization metrics over seeds")
    p.add_argument("--results", type=str, nargs="+", required=True,
                   help="One result JSON per seed, all from the same evaluation script")
    p.add_argument("--output", type=str, default=None, help="Write the summary to this JSON")
    args = p.parse_args()

    paths = [os.path.realpath(path) for path in args.results]
    if len(set(paths)) != len(paths):
        p.error("the same result file is listed twice")
    results = []
    for path in args.results:
        with open(path) as f:
            results.append(json.load(f))

    summary = aggregate(results)
    print(f"{len(results)} seeds")
    if len(results) < 3:
        print("Warning: seed spread is as large as most effects here; use at least 3 seeds")
    print(format_table(summary))

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({"results": args.results, "n_seeds": len(results), "metrics": summary}, f, indent=2)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
