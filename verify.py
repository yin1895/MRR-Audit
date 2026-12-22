"""Offline checks of the release tables and ranking interface. Requires NumPy."""
import argparse
import csv
from fractions import Fraction
from math import isclose
from pathlib import Path
from statistics import mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from repair import reciprocal
from selection_guard import compare

MODES = {"eval": "A off", "paired": "B off", "active": "B on"}
SEEDS = ("1", "2", "3")


def read(folder, key):
    with (folder / (key + ".csv")).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def matching(rows, **terms):
    return [r for r in rows if all(r[k] == v for k, v in terms.items())]


def only(rows, **terms):
    row, = matching(rows, **terms)
    return row


def same(a, b):
    if not isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11):
        raise ValueError(f"Inconsistent numbers {a} and {b}")


def illustration():
    scores = np.zeros((1, 1001))
    row = reciprocal(scores)[0]
    # A broadcast makes 1,000 contests of two candidates each.
    column = reciprocal(np.c_[np.repeat(scores[0, 0], 1000), scores[0, 1:]]).mean()
    same(row, 1 / 501)
    same(column, 2 / 3)
    print(f"All-tie example   row {row:.6f}   column {column:.6f}")


def conditional(folder):
    hist = read(folder, "sizes")
    # Expand frequencies in arbitrary order. Original query order plays no role.
    def expand(split, key):
        g = matching(hist, split=split, criterion=key)
        sizes = np.repeat([int(r["size"]) for r in g], [int(r["queries"]) for r in g])
        if sizes.size != {"val": 223469, "test": 223471}[split]:
            raise ValueError("Unexpected group frequency")
        return sizes

    def bounds(key, hv=0, ht=0):
        return compare(expand("val", key), expand("test", key),
                       (".43043", ".43045"), ".49203",
                       validation_exceptions=hv, test_exceptions=ht,
                       column_error=".00001", aligned_error=".00001")

    for key in ("prior_empty", "second_rounded"):
        z = bounds(key)
        entry = only(read(folder, "choice_ceilings"), criterion=key)
        same(z.guaranteed_loss, entry["cost_lower"])
        same(z.validation.clean, entry["val_clean"])
        same(z.test.clean, entry["test_clean"])
        assert z.validation.first_unresolved == int(entry["val_first_loss"])
        assert z.test.first_unresolved == int(entry["test_first_loss"])
        if key == "prior_empty":
            assert z.guaranteed_loss >= Fraction(18644, 100000)
            print(f"Conditional test loss with exact ties >= {int(z.guaranteed_loss*1e5)/1e5:.5f}")

    records = read(folder, "choice_robustness")
    for mode, name in MODES.items():
        limits = []
        for seed in SEEDS:
            r = only(records, mode=mode, seed=seed)
            z = bounds("second_rounded", int(r["val_h"]), int(r["test_h"]))
            assert str(z.forced) == r["forced"]
            same(z.validation.upper, r["val_cap"])
            same(z.test.upper, r["test_cap"])
            if z.guaranteed_loss is None:
                assert not r["cost_lower"]
            else:
                same(z.guaranteed_loss, r["cost_lower"])
                limits.append(z.guaranteed_loss)
        label = "inconclusive" if len(limits) != 3 else f">= {int(min(limits)*10000)/10000:.4f}"
        print(f"Observed exception counts, {name:5s}: {label}")


def selection(folder):
    # Aggregate one score per seed before choosing a family.
    a_val, a_test, b_off, b_on = [read(folder, x + "_summary")
                                   for x in ("selection", "refit", "paired", "dropout")]
    decisions = read(folder, "choice_modes")
    def get(mode, seed, split, weight):
        if mode == "eval":
            return only(a_val if split == "val" else a_test,
                        panel="all", seed=seed, weight=weight)
        data = b_off if mode == "paired" else b_on
        return only(data, split=split, panel="all", seed=seed, weight=weight)
    def value(mode, seeds, split, method, weight="query"):
        return mean(float(get(mode, seed, split, weight)[method]) for seed in seeds)

    val = value("eval", SEEDS, "val", "edge")
    test = value("eval", SEEDS, "test", "edge")
    assert .43043 <= val <= .43045 and test >= .49203
    print(f"EdgeBank          validation {val:.6f}    test {test:.6f}")
    print("Fit          Example     Column        Row       Test       Cost")
    for mode, name in MODES.items():
        common = "eval" if mode == "eval" else "paired"
        for k in (*SEEDS, "mean"):
            seeds = SEEDS if k == "mean" else (k,)
            ex = value(mode, seeds, "val", "released", "batch")
            col = value(mode, seeds, "val", "slice")
            row = value(mode, seeds, "val", "aligned")
            clean_val = value(common, seeds, "val", "aligned")
            score = value(common, seeds, "test", "aligned")
            assert ex > val and col > val > row and val > clean_val
            cost = test - score
            for method, weight, observed in (("released","batch",ex),
                                              ("slice","query",col),
                                              ("aligned","query",row)):
                rec = only(decisions, seed=k, mode=mode, baseline="edge",
                           pipeline=method, weight=weight)
                same(observed, rec["sthn_val"])
                same(score, rec["aligned_eval_test"])
                same(val, rec["reference_val"])
                same(test, rec["reference_test"])
                same(cost if observed > val else 0, rec["cost"])
                assert rec["choice"] == ("sthn" if observed > val else "edge")
                assert rec["repaired_choice"] == "edge"
            if k == "mean":
                print(f"{name:8s} {ex:11.5f}{col:11.5f}{row:11.5f}{score:11.5f}{cost:11.5f}")
    for seed in SEEDS:
        a = get("eval", seed, "val", "query")
        assert float(a["recency_slice"]) > float(a["slice"])
        assert float(a["recency"]) > float(a["aligned"])


def controls(folder):
    fixed = read(folder, "fixed")
    for task in ("software", "github"):
        for seed in ("123", "124", "125"):
            a, b = [only(fixed, task=task, seed=seed, layout=k) for k in ("column","rows")]
            assert float(a["sthn"]) > float(a["recency"])
            assert float(b["sthn"]) < float(b["recency"])
    weight = read(folder, "weight_pairs")
    changed = [r for r in weight if float(r["abs_gap_error"]) > 0]
    assert len(weight) == 150 and len(changed) == 144
    assert sum(r["certified"] == "True" for r in changed) == 138
    assert all(float(r["observed_gap"])*float(r["correct_gap"]) > 0 for r in weight)
    pairs = read(folder, "depth_pairs")
    assert len(pairs) == 72
    assert sum(float(p["before"])*float(p["after"]) < 0 for p in pairs) == 17
    assert sum(p["all_orders"] == "True" for p in pairs) == 16
    for dataset in ("citation_pairs", "citation_subset_pairs"):
        graph = read(folder, dataset)
        assert len(graph) == 21
        assert all(float(r["before"])*float(r["after"]) > 0 for r in graph)
    print("Fixed-score reversals 6/6. Weighting 0/144. Retrieval 17/72. GraphBolt 0/21.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O to keep evidence checks enabled.")
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--results", type=Path, default=HERE / "results")
    folder = cmd.parse_args().results
    illustration()
    selection(folder)
    conditional(folder)
    controls(folder)
    print("Release checks passed for the recorded comparisons.")
