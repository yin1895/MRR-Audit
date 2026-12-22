# Working with MRR Audit

## API examples

Run these examples from `src/` in an isolated working copy. They use NumPy and the Python standard library. Keep assertions enabled. The validation decision example also reads the published histogram from `../results/`.

### Comparing predictions

For your own comparison, align each candidate occurrence before saving the score columns. The file does not identify which candidates were intended. Each query must have a single intended relevant document. If that document is missing from the nonempty list, set its offset to `-1` to keep the query in the denominator with zero contribution for both models. In this example the target of the second list is the second row of that list.

```python
import numpy as np
from rank_report import audit

scores = np.array([[-1., .7], [-2., .8], [-3., .2], [.2, .1], [.9, .9]])
indptr = np.array([0, 3, 5])
target = np.array([0, 1])
print(audit(scores, indptr, target, k=10))
np.savez("predictions.npz", scores=scores, indptr=indptr, target=target)
```

Run `python rank_report.py predictions.npz --cutoff 10`. Use zero for untruncated MRR. The tool assumes equal query weights. It considers ordinary ordering and the policy that removes a nonpositive target's contribution. It returns two pairs of intervals. The independent policy permits separate priorities in ties. The shared policy uses the same document priority in both systems within each query. With repeated IDs across lists, the intervals may enclose unattainable endpoints under a single global ID ordering. A forced reversal remains valid. The no-target-ties subset is a diagnostic. The unfiltered score here keeps every candidate occurrence.

The no-target-ties diagnostic includes only queries whose target is present. An absent target never contributes to the masked or tied counts. The optional `--omissions` flag reports the fewest whole queries that can be removed to lose the strict sign under the allowed tie orders. A value of zero means there is no guaranteed strict sign to start with. Null means that no nonempty subset loses that sign. Lists and scores stay fixed. This applies the [pairwise reversal budget](https://doi.org/10.3390/a19080676) to query margins under the worst admissible tie rules. The algorithm sorts each query's contribution to the signed lower bound in descending order, removes contributions until their residual sum is nonpositive and leaves at least one query. Any smaller set removes at most the corresponding prefix sum. The interpretation is exact with per-query freedoms and conservative under additional global ordering constraints.

`rank_report.probe(callback)` exercises six calls with three documents each. The callback takes a binary32 score vector, document strings, the index of the one target and the cutoff, then returns one reciprocal rank. [Replay adapters](ir_probe.py) illustrate the interface. A sign, order or ID dependence can be intentional. Check the metric contract before diagnosing a fault.

### Testing a component that returns an aggregate

A callback receives a fresh binary32 matrix with the positive in column zero and returns **one scalar**. It may pack or adapt the array before evaluation. Keep its intended row ownership externally specified. Put the injection before the operation being tested. Control over all occurrence scores is essential. A remote leaderboard which only accepts model submissions need not provide this access.

```python
from fractions import Fraction as Q
from audit_mrr import smoke, randomized, certify, split, role_check
from repair import reciprocal

def check_me(x):
    # Replace this line with the implementation being tested.
    return float(reciprocal(x).mean())

B, m = 4, 7
eps = Q(1, 10**12)                 # assumed absolute error for this demonstration
assert all(p.passed for p in smoke(check_me, B, m, eps))
assert randomized(check_me, B, m, eps, rounds=20).passed
report = certify(check_me, B, m, eps)
print(report.status, float(report.reported_bound))
print(report.compare(Q(1, 100)))  # asks whether a +0.01 gap settles the winner
```

* `smoke` covers a win, loss, tie and two opposite row and column orders. Start here. A pass covers only the supplied cases. If actual logits and identifiers are available and only that run matters, recount with `repair.reciprocal`.
* `randomized` uses a common fixed tie rule (optimistic, average rank or pessimistic), a uniform target and at most B equally weighted groups of fixed ordered comparison multisets. The per-round miss bound is 1/2 for each fixed incorrect program under the numerical assumptions. Fresh independent random choices must follow fixation of the program. A published seed provides replay, with no adversarial guarantee against a program tailored to that seed. The test requires B times eps below 1/18.
* `certify` allows arbitrary fixed positive normalized group weights and group counts, with average ranks. It upper-bounds the error on every score assignment within the contract. For a separate sufficient exact-structure check, supply `uniform_limit=H` only when code inspection confirms a mean of at most H equally weighted groups. The default relative bound in that mode assumes the arithmetic described in the paper. Supply a justified `relative_error` for a different arithmetic model. The absolute bound `eps` is still required. A two-model gap at or below the sum of the two output bounds is unresolved. Use `report.compare(gap, other_report)` for different verified components.
* `split` checks aggregation after ranking. Pass intended masses, average all-lose losses for each class, and a function that makes only class i lose. Use rational inputs summing to exactly one for masses. The within-class conditional weights must already be known. The upper gap bound includes two final observation errors.
* `role_check` compares a scorer with a target/negative swap, followed by undoing the swap. `roles.identical` computes the exact average, best and worst ranks under reassignment within verified identical-input groups. `stage.infer` uses the group-size histogram, a scalar mean and an error budget to bound the affected count. A zero lower bound is compatible with many affected queries.
* `repair.inputs` and `repair.unpack` adapt a source block plus destination blocks. `repair.ragged` groups by candidate count and restores the original query order. Grouping is valid for stateless scoring or the same frozen state. `repair.Mean` accumulates a sum and count. The resulting mean weights each query equally.

The absolute error budgets and the relative arithmetic model are separate assumptions. Observing small errors on probes cannot establish a universal numerical guarantee. A passing reducer check alone says nothing about incorrect candidate IDs, censoring, timestamps, feature availability or the scorer. Stateful, score-dependent and randomly changing evaluation paths require other analyses.

### Conditional bounds on a test loss

Use a group size above one only when the target and the indicated opponents must have equal scores. The calculation needs a size per query, including the target, and upper bounds on how many queries can violate the equalities. The ordering of group sizes is immaterial. This example reconstructs the group-size vectors for the sampler with rounded timestamps from [frequency counts](../results/sizes.csv).

```python
from pathlib import Path
import csv
import numpy as np
from audit_mrr import validation_choice

with Path("../results/sizes.csv").open(newline="") as f:
    hist = list(csv.DictReader(f))

def sizes(split):
    rows = [r for r in hist if r["split"] == split and r["criterion"] == "second_rounded"]
    return np.repeat([int(r["size"]) for r in rows], [int(r["queries"]) for r in rows])

val, test = sizes("val"), sizes("test")

def decide(h):
    return validation_choice(val, test, (".43043", ".43045"), ".49203",
                             validation_exceptions=h, test_exceptions=0,
                             column_error=".00001", aligned_error=".00001")

assert decide(84288).forced
assert float(decide(84288).guaranteed_loss) > .42832
assert not decide(84289).forced
assert decide(84289).guaranteed_loss is None
```

The validation comparison uses the independently evaluated memory predictor. The loss is a lower bound on its aligned test advantage under the stated assumptions and the same list of queries. A lack of separation leaves a decision open. The observed scores of the actual fitted models are a different calculation. See the [replay guide](followup/README.md) for the distinction.

### Testing with a relative error allowance

Use `relative_test` when an external argument bounds the relative error and the component computes at most `B` equally weighted ranks. The next callback implements average ranks with a specified balanced binary tree, in a regime where integer counts and half ranks are exact.

```python
from audit_mrr import relative_test, tree_gamma
from followup.relative import reference

result = relative_test(reference, 600, 1000, tree_gamma(600), window=(430, 500))
assert result.passed and result.calls == 44
```

The guarantee is for a fixed component chosen before drawing the probes. The theoretical probability concerns fresh draws. Repeating a published seed checks a regression case. Use an error budget that covers the actual reduction, including its number of groups, summation path, reciprocal and division. `tree_gamma` is specific to a balanced tree. The larger-window design above is generally unjustified for an arbitrary mean operation. The stock-mean experiment instead assumes a pinned reduction routine and uses three blocks, a window of 143 to 175, and a relative bound of `Fraction(32, 2**24 - 32)`.

`budget_test` also handles equal-weight programs with a larger number of ranks. Pass an independent upper bound `M` on the number of comparisons including repetitions. Empty groups mean that `M` by itself supplies no limit on the length of the mean vector. See the [implementation](followup/groups.py) for the separate initial and tightened error assumptions and the reasons for an unresolved result. The old `randomized` entry point still uses absolute error. All three methods assume a fixed comparison pattern and common tie rule. Score-dependent filtering, dynamic candidate selection and stateful changes require separate checks.

## Base experiments

Work in a new scratch directory with separate caches, environments and outputs. The commands below use a POSIX shell. Set `GPU_PY` to an absolute path to the CUDA interpreter prepared below. The temporal input files alone require roughly 10 GB when unpacked. Provision additional storage for fitted models, arrays, environments, citation data and document collections. Full runs can take many hours. Review [input sources and terms](../DATA.md) before downloading or executing external components.

```sh
# From the repository root
REPO="$PWD"
SCR=$(mktemp -d)
cp -R "$REPO/src" "$SCR/run"
cd "$SCR/run"
printf 'Working directory: %s\n' "$SCR"
```

The base experiments used a CPython 3.12.13 CPU environment and a separate CPython 3.11.15 CUDA 12.4 environment. Install each in the appropriate environment. The standalone checks in the [quick start](../README.md) have fewer dependencies.

```sh
# CPU environment
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ir.txt
```

```sh
# Separate GPU environment
python -m pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-gpu.txt
```

Return to the CPU environment. The first three modes are optional because `full` includes them. Each requires a new output directory. Avoid running several jobs against the same cache.

| Mode | Scope |
|---|---|
| `math` | NumPy checks of constructions, small circuits, quantitative bounds, API and role assignments. No network. |
| `audit` | Pinned GitHub sources and PyPI wheels, extracted rank routines, deterministic and randomized tests, stress tests of synthetic replacements. |
| `traces` | Two real temporal event and candidate lists, actual test statements, simple predictors, both EdgeBank versions, structural controls, FB15k-237 inputs and weight smoke tests. |
| `full` | Both remaining THGL tasks, controlled fits, assembly and native replays, frozen head interventions, DistMult, sampler multiplicities, decisions and offline consistency checks. |

```sh
python reproduce.py math --out "$SCR/math"
python reproduce.py audit --cache "$SCR/pins" --out "$SCR/audit"
python reproduce.py traces --cache "$SCR/pins" --out "$SCR/traces"
```

### Temporal and knowledge graph runs

Start with a fresh cache. The commands fit six STHN models from initialization. The launcher uses the CPU environment to orchestrate the run and calls the other Python interpreter for GPU steps. The weight export converts the new states to numeric arrays and writes a digest file beside the scripts for later controls. The final command runs the pinned source statements with synthetic scores.

```sh
GPU_PY=/absolute/path/to/cuda-environment/bin/python
python reproduce.py full --cache "$SCR/base-cache" --out "$SCR/base" --gpu-python "$GPU_PY"
python check_results.py "$SCR/base"
"$GPU_PY" weights_io.py "$SCR/base-cache" export
cp "$SCR"/base/*.csv "$SCR"/base/*.npz .
python triage.py "$SCR/base-cache" --benchmark triage.csv
```

Do not use `--recorded-sthn` in a fresh clone. That option requires an export from a prior run of your own. The controlled STHN fits use all training events, a strict history rule and one fixed negative per event. For an independent two-epoch refit use the CUDA environment and `refit.py` with the same cache, task, seed and an empty output directory. Task names are `software` and `github`. Seeds are 123, 124 and 125. A change in fitted weights calls for recomputing model decisions on the new weights.

### C++ sampler check

The ordinary `full` command computes two versions of the structural diagnostic. `support.csv` uses only destinations that never appear as a source. `support_sampler.csv` also counts nodes with one outgoing record. It relies on the recent-neighbor loop in the pinned [sampler](https://github.com/shenyangHuang/TGB/blob/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/modules/sampler_core.cpp#L258-L302). Under the one-history, zero-window setting, the lower pointer stays at the beginning of the adjacency list. The loop stops before that position. For a singleton row the pointers coincide and the loop has zero iterations for every cutoff.

To check the latter premise experimentally, run the following optional step from the full results directory after `full`. Use the CPU environment, the full trace cache, GNU C++ and OpenMP. On Windows append `--wsl Debian` with the name of an installed distribution that has Python 3 and g++. The recorded run used GCC 14.2.0 and 32 threads as in the wrapper. The code compares the older sampler bytes with the digest in `sources.sha256`. It stages a test driver outside the project, compiles the C++ classes without the Python bindings, checks every returned edge ID on both real adjacency matrices and saves `sampler_check.csv`. It uses a time after all events to isolate the endpoint rule. Raw binaries and build files are temporary. This diagnostic never uses future data as a predictive feature.

```sh
(cd "$SCR/base" && python "$SCR/run/sampler_check.py" "$SCR/base-cache")
```

### Retrieval runs

From `$SCR/run` in the CPU environment, rebuild the Stack Overflow scores before the BEIR comparison. The external sensitivity scripts read them from the script directory. Use fresh output locations and copy the generated summaries and arrays beside the scripts after each stage.

```sh
cd "$SCR/run"
python reproduce_ir.py --cache "$SCR/ir-cache" --out "$SCR/ir"
python check_ir.py "$SCR/ir"
cp "$SCR"/ir/*.csv "$SCR"/ir/*.npz .
python reproduce_external.py --cache "$SCR/ir-cache" --out "$SCR/beir"
python check_external.py "$SCR/beir"
cp "$SCR"/beir/*.csv "$SCR"/beir/*.npz .
python rank_report.py --task scifact --omissions
```

The default path rebuilds scores from text, tokenizers and ONNX files. The scripts load each verified TorchMetrics wheel in a separate process. `--saved-scores` requires externally generated arrays in the script directory. `--lexical-only` in `reproduce_ir.py` skips the neural models and does not supply all inputs for later comparisons. The example with `--task` expects reconstructed arrays. For a new file use `python rank_report.py predictions.npz` as shown above.

### Additional experiments and export

Continue in `$SCR/run/followup` using the [replay guide](followup/README.md). After completing those runs, return to the repository root to generate a new set of 27 CSV files. Store a fresh run separately from the original summaries.

```sh
cd "$REPO"
python src/export_results.py "$SCR/run" "$SCR/aggregates"
python verify.py --results "$SCR/aggregates"
python src/followup/paper_rows.py --folder "$SCR/aggregates"
```

The exporter requires the complete set of base and additional outputs. The verifier and some original checks assert observations specific to the recorded runs. If a decision or an assertion changes, retain the new result, inspect the corresponding code path and report the difference. Timing, tied scores, multithreaded training and model states can vary on other systems.
