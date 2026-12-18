import json
import re
import numpy as np
from collections import defaultdict

with open("runs/stage3a_test_full_table.json") as f:
    full_data = json.load(f)
with open("runs/stage3a_test_s3a_stab.json") as f:
    stab_data = json.load(f)
with open("eval_manifests/agent_ledger_test_v1.json") as f:
    manifest = json.load(f)

ep_meta = {}
for ep in manifest["episodes"]:
    ep_meta[ep["episode_id"]] = {
        "horizon": ep["horizon"],
        "pair_id": ep["twin_id"],
        "twin": ep["twin_side"],
        "probe_types": [p["kind"] for p in ep["probes"]],
    }

per_ep = dict(full_data["per_episode"])
per_ep["s3a_stab"] = stab_data["per_episode"]["dcm"]

def compute_pair_table(agent_rows):
    by_h_pair = defaultdict(lambda: defaultdict(dict))
    for r in agent_rows:
        m = ep_meta[r["episode_id"]]
        by_h_pair[m["horizon"]][m["pair_id"]][m["twin"]] = (r, m)
    out = {}
    for h, pairs in sorted(by_h_pair.items()):
        pair_ids = sorted(pairs.keys())
        rows_h = []
        for pid in pair_ids:
            (ra, ma), (rb, mb) = pairs[pid]["A"], pairs[pid]["B"]
            pt = ma["probe_types"]
            ch_idx = [i for i, t in enumerate(pt) if t == "ACT_CHOICE"]
            arg_idx = [i for i, t in enumerate(pt) if t == "ACT_ARG"]
            # Twin DS: probe i succeeds for pair iff both A and B get it right
            twin_ch = sum(1 for i in ch_idx if ra["correct"][i] and rb["correct"][i]) / len(ch_idx)
            twin_arg = sum(1 for i in arg_idx if ra["correct"][i] and rb["correct"][i]) / len(arg_idx)
            ds = 0.5 * (twin_ch + twin_arg) * 100.0
            ch_acc = 0.5 * (sum(ra["correct"][i] for i in ch_idx) / len(ch_idx) + sum(rb["correct"][i] for i in ch_idx) / len(ch_idx)) * 100.0
            arg_em = 0.5 * (sum(ra["correct"][i] for i in arg_idx) / len(arg_idx) + sum(rb["correct"][i] for i in arg_idx) / len(arg_idx)) * 100.0
            # Verify stale / poison denominator from full_data
            # In eval_agent_ledger: stale_rate is over probes where stale applies (2 probes per ep? Let's compute both mean over 2 or 4)
            stale_cnt = sum(ra["stale_hits"]) + sum(rb["stale_hits"])
            poison_cnt = sum(ra["poison_hits"]) + sum(rb["poison_hits"])
            rows_h.append({
                "pair_id": pid,
                "ds": ds,
                "twin_ch": twin_ch * 100.0,
                "twin_arg": twin_arg * 100.0,
                "ch_acc": ch_acc,
                "arg_em": arg_em,
                "stale_cnt": stale_cnt,
                "poison_cnt": poison_cnt,
            })
        out[h] = rows_h
    return out

tables = {k: compute_pair_table(v) for k, v in per_ep.items()}

# Sanity check against saved aggregate JSON
for ag in ["dcm", "note_plus_dcm", "compact", "note", "rag_bm25", "s3a_stab"]:
    ref_src = stab_data["agents"]["dcm"] if ag == "s3a_stab" else full_data["agents"][ag]
    for h in [8, 16, 32, 64]:
        ds_m = float(np.mean([r["ds"] for r in tables[ag][h]]))
        ch_m = float(np.mean([r["ch_acc"] for r in tables[ag][h]]))
        arg_m = float(np.mean([r["arg_em"] for r in tables[ag][h]]))
        ref = ref_src[f"N{h}"]
        assert abs(ds_m - ref["ds_combined"]) < 0.05, f"DS mismatch {ag} N{h}: {ds_m} vs {ref['ds_combined']}"
        assert abs(ch_m - ref["act_choice_acc"]) < 0.05, f"CH mismatch {ag} N{h}: {ch_m} vs {ref['act_choice_acc']}"
        assert abs(arg_m - ref["act_arg_em"]) < 0.05, f"ARG mismatch {ag} N{h}: {arg_m} vs {ref['act_arg_em']}"
print("ALL SANITY CHECKS PASSED EXACTLY!")

rng = np.random.default_rng(2026)
B = 10000

def paired_boot(ag_a, ag_b, h, metric):
    a_vals = np.array([r[metric] for r in tables[ag_a][h]])
    b_vals = np.array([r[metric] for r in tables[ag_b][h]])
    diff = a_vals - b_vals
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    boot_diffs = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    # two-sided sign/bootstrap p-value approximation
    p_le0 = float(np.mean(boot_diffs <= 0.0))
    p_ge0 = float(np.mean(boot_diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "a_mean": round(float(a_vals.mean()), 2),
        "b_mean": round(float(b_vals.mean()), 2),
        "diff": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_boot_2s": round(p_two, 4),
    }

comparisons = [
    ("dcm", "s3a_stab", "ds"),
    ("dcm", "s3a_stab", "ch_acc"),
    ("dcm", "s3a_stab", "arg_em"),
    ("dcm", "compact", "ds"),
    ("dcm", "compact", "ch_acc"),
    ("dcm", "note", "ds"),
    ("dcm", "rag_bm25", "ch_acc"),
    ("dcm", "rag_bm25", "ds"),
    ("dcm", "wrong_mem_dcm", "ds"),
    ("note_plus_dcm", "note", "ds"),
    ("note_plus_dcm", "note_plus_rag", "ch_acc"),
    ("note_plus_dcm", "note_plus_rag", "ds"),
]

results = {
    "manifest_sha256": full_data["manifest_sha256"],
    "n_bootstrap": B,
    "n_pairs_per_horizon": 30,
    "twin_swap_dcm": full_data["agents"]["twin_swap_dcm"],
    "comparisons": {},
}

for a, b, m in comparisons:
    key = f"{a}_vs_{b}__{m}"
    results["comparisons"][key] = {}
    line = []
    for h in [8, 16, 32, 64]:
        res = paired_boot(a, b, h, m)
        results["comparisons"][key][f"N{h}"] = res
        line.append(f"N{h}: {res['diff']:+.1f} [{res['ci95'][0]:+.1f}, {res['ci95'][1]:+.1f}] (p={res['p_boot_2s']:.4f})")
    print(f"{key:34s} | " + " | ".join(line))

with open("runs/stage3a_locked_test_bootstrap.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved runs/stage3a_locked_test_bootstrap.json")
