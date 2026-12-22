# Additional experiments

The [published tables](../../results/) summarize model choices, memory controls, timing checks, retrieval tests and citation predictions. [Run the offline verifier](../../README.md) to check the main decisions with NumPy. The remaining steps reconstruct experiments from upstream material. Output file names below refer to your scratch working copy.

## How to read the columns

* `released` uses the example's width, placement and final column. Use `weight=batch` to include its unweighted mean of batches. In the deterministic tables this label describes the layout and reduction only.
* `slice` applies the same final column to the scores on aligned inputs. `aligned` evaluates the target against its own row of opponents. These two reductions share the logits. Compare them at the same weighting. Changing input placement can alter scores before the comparison.
* `eval` refers to the first three fits (A) evaluated without dropout. `paired` refers to the three repeated fits (B) evaluated without dropout. `active` uses the same B parameters with the module modes and CPU random stream at return. Validation precedes test. Separate layouts may consume different numbers of random draws. The `draw` panel is a sensitivity study on a fixed subset with the default seed's B parameters.
* `sthn_apparent_test` is the score returned on a particular path. `aligned_eval_test` is the common deterministic outcome. The cost is the latter protocol's test score for the family selected by deterministic aligned validation minus its score for the family chosen by the specified alternative. A cost can be zero or negative. Tied choices are unresolved. `choice_modes.csv` uses the primary EdgeBank and two memory controls. `selection_outcomes.csv` separately includes recency with both scorers using the same reduction.
* `val_h` and `test_h` count queries with at least one observed split among the relevant empty histories. They support a worst-case calculation for those fixed runs. The assumed exception-free calculation and the empirical cost have different premises. A uniform role permutation bounds an expectation. It does not bound an individual dropout draw.

## Executing the original components again

Start in the scratch copy created by the [base experiments](../README.md#base-experiments). Run the base temporal and retrieval reconstructions first. The parent directory in the scratch copy must contain the generated CSV and NPZ files, including the six STHN arrays and their locally generated `weights.sha256`. These are generated inputs for the additional runs. To verify the published aggregates directly, use [the quick start](../../README.md) instead.

Execute the following steps on a Linux CPU server in a fresh Python 3.12 environment with development headers, g++ and OpenMP. Model evaluation requires substantial memory and can take many hours. The shell below runs jobs sequentially. Leave the working copy writable and keep enough space for archives, compiled extensions, checkpoints and model downloads. Never reuse partial results across changes in inputs, source, model state or environment.

```sh
cd "$SCR/run/followup"
set -eu
export PYTHONPATH="$(cd .. && pwd)"
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
S="$SCR/extra"
C="$S/cache"
mkdir -p "$C" "$S"/shards "$S"/ref "$S"/val "$S"/drops "$S"/pref
# In a new Python 3.12 environment with development headers and g++/OpenMP
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../requirements-ir.txt -r requirements-extra.txt
python ../sources.py "$C"
python ../packages.py "$C"
python ../edge_sources.py "$C"
python ../linked.py "$C/linked" "$S/linked.csv"
python ../fetch_trace.py "$C" software
python ../trace.py "$C" software
python selection_data.py --cache "$C"
```

Use the same `$SCR` and `S` variables throughout the run. The sampler compiles from pinned code in the external cache. Keep these objects separate from other builds. The [input register](../../DATA.md) links to providers and describes how to obtain the data.

### Arithmetic and public callbacks

```sh
python relative_bench.py --cache "$C"
python relative_mutations.py --cache "$C"
python test_relative.py
python test_groups.py --write
python groups_public.py --cache "$C"
python check_followup.py --only theory
```

The timer rotates method order. Its recorded numbers will vary with the host. The two relative budgets have different assumptions about summation. Passing a test at a tolerance used for timing does not by itself justify that tolerance.

### Temporal data, sampler and weights

Run the test and validation inputs through the June sampler, matching the separate one-root and streamed versions on the designated batches. The optional direct calls for test batches 0, 1 and 16 include batch 16 twice. The second copy of batch 16 checks repeatability and is excluded from the average.

```sh
python selection_baseline.py --cache "$C"
python selection_bounds.py --cache "$C"
python mode_witness.py --cache "$C"
python native_state.py --cache "$C"
python selection_eval.py --cache "$C" --shards "$S/val" --stage state
python selection_eval.py --cache "$C" --shards "$S/val" --stage check
python history_check.py --cache "$C"
python history_check.py --write
python prefix_check.py --cache "$C"
python native_path.py --cache "$C" --indices 16 0 --out "$S/one"
python native_path.py --cache "$C" --indices 16 1 --out "$S/two"
for stage in check strict score; do
  python full_native.py --cache "$C" --shards "$S/shards" --stage "$stage"
done
python native_summary.py --collect "$S/shards" --earlier \
  "$S/one/sampled_00.csv" "$S/one/sampled_16.csv" \
  "$S/two/sampled_01.csv" "$S/two/sampled_16.csv"
```

Generate the primary and repeated fits in the following block. The repeated fits record the generator state. `native_fit.py` writes both a curve and 32 parameter arrays per seed. Matching initialization does not guarantee that multithreaded training repeats exactly. Compare the selected hashes before reusing a deterministic result.

```sh
mkdir -p "$S/fitB"
for seed in 1 2 3; do
  python native_fit.py --cache "$C" --seed "$seed"
  python native_fit.py --cache "$C" --seed "$seed" --out "$S/fitB"
  for ext in csv npz; do
    cp "$S/fitB/refit_${seed}.$ext" "return_${seed}.$ext"
  done
  cp "$S/fitB/dropout_start_${seed}.npz" .
done
```

For inference, preserve the public batch indices. The full deterministic scoring programs support disjoint `--stripe i --stripes k` jobs for all indices from 0 to k minus one. Run the collector only once after every stripe ends. Do not interleave or restart the random stream at the split boundary.

```sh
python selection_eval.py --cache "$C" --shards "$S/val" --stage function
python selection_eval.py --cache "$C" --shards "$S/val" --stage score
python selection_summary.py --collect "$S/val" --decisions-only
python refit_eval.py --cache "$C" --shards "$S/ref" --function
python refit_eval.py --cache "$C" --shards "$S/ref"
python refit_summary.py --collect "$S/ref"
python selection_summary.py --collect "$S/val"
python prefix_probe.py --cache "$C" --shards "$S/pref"
python prefix_effects.py --collect "$S/pref"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python memory_control.py --cache "$C" --workers 1
python memory_summary.py
```

Read `prefix_effects.csv` as a single-query intervention on all affected test sources. The two arms remove strictly later records at just the source or at every slot. Columns starting with `stable_` describe an extra subset checked after inspecting intermediate input statistics. The destination histories are unchanged, a scaler existed, the fitted scale and offset were unchanged, and the source-only transform stayed within its original range. `stable_untied` counts changes of rank with no tie at the target in either arm. These are diagnostics of the sampler and scoring path. They do not remeasure a full test stream in the original batch layout.

Use matching B weights for deterministic and returned modes. The snippet derives the set of necessary extra deterministic passes from the weights. Only seed 1 needed them in the reported runs. A different repeat can produce a different set.

```sh
needs=$(python -c 'from paired_summary import fit_pairs, HERE; print(" ".join(str(r["seed"]) for r in fit_pairs(HERE) if not r["reuse"]))' | tail -n 1)
for layout in released aligned; do
  for seed in $needs; do
    python dropout_run.py --cache "$C" --shards "$S/drops" --layout "$layout" --seed "$seed" --matched-eval
  done
  for seed in 1 2 3; do
    python dropout_run.py --cache "$C" --shards "$S/drops" --layout "$layout" --seed "$seed"
  done
  for draw in 20261222 20261223 20261224 20261225; do
    python dropout_run.py --cache "$C" --shards "$S/drops" --layout "$layout" --seed 1 --draw "$draw"
  done
done
python paired_summary.py --collect "$S/drops"
python dropout_summary.py --collect "$S/drops"
python choice_report.py --write
python check_followup.py --only temporal
```

### BEIR, with independent checks of retrieval and metric behavior

Use the same main environment as above. The generated pools contain document positions in sorted ID order, relevance positions and BM25 scores. Raw text stays in scratch space. Depth is the number retrieved, and the metric cutoff remains ten. The retrieval checks use an extra interpreter with the independent provider. Set `IR` to its absolute path.

```sh
python -m venv "$S/metrics"
IR="$S/metrics/bin/python"
"$IR" -m pip install numpy==2.5.5 scipy==1.18.1 ir_measures==0.4.3 pytrec_eval-terrier==0.5.11
python depth.py --cache "$C" --stage pool
python depth_index.py --cache "$C"
for model in mini tiny dual; do
  python depth.py --cache "$C" --stage "$model"
done
for method in 1.7.3 1.7.4; do
  python depth_versions.py --cache "$C" --method "$method"
done
"$IR" depth_versions.py --method ir
python depth_report.py --write .
python depth_report.py --check
# Reapply the shallow study's evaluator to its original scores in this runtime
mkdir -p "$S/shallow"
p0=$(cd .. && pwd)
for method in 1.7.3 1.7.4; do
  (cd "$S/shallow" && python "$p0/external_report.py" "$C" "$p0" "$method")
done
python depth_repeat.py --collect "$S/shallow"
python depth_repeat.py --check
```

We added this last check after comparing the two ArguAna runs. The generated `depth_repeat.csv` file uses the shallow scores and class contributions from the parent folder as its first record. It keeps those predictions fixed in the second record and changes the runtime. The third record is the first ten candidates from the deeper inference run, scored in the second runtime. All three use identical resampling indices. `*_changed` refers to differences between the first and second records. `*_prefix_diffs` compares the second and third. These counts can differ on a new platform. The original per-query contribution arrays remain the reference for the shallow study.

Inference uses the pinned CPU ONNX models in [the common scorer](../ir_neural.py). It resumes using chunks keyed by the model, pool and software versions. Keep separate caches across changes to source, model bytes or host. The class from each TorchMetrics wheel is executed in its own process. A third implementation checks reciprocal rank on signed scores and strictly positive ordinal values. Query order within each task is fixed. Bootstrap sampling is paired across scorers, versions and depths. The Quora extension is exploratory. Comparisons across depths and tasks can share queries and fitted models.

### GraphBolt and the independent OGB evaluator

Run `citation_inputs.py` in the main environment. It verifies the Stanford archive, upstream scripts and time split before writing plain arrays to `$C/ogb`. Keep the pinned 1.3.6 evaluator from `../packages.py`. A separate CPython 3.12 Linux x86-64 environment runs the DGL code. The native extension must match the CPU PyTorch build. Below is the installation used for the DGL package. It extracts regular package files from the verified official CPU archive into a new environment only. The other packages are listed in [requirements-graphbolt.txt](requirements-graphbolt.txt).

```sh
python citation_inputs.py --cache "$C"
cp "$C/ogb/ready.json" citation_inputs.txt
python citation_subset.py --extract "$C"
python -m venv "$S/graphbolt"
G="$S/graphbolt/bin/python"
"$G" -m pip install torch==2.4.0+cpu --index-url https://download.pytorch.org/whl/cpu --no-deps
"$G" -m pip install -r requirements-graphbolt.txt
F=dgl-2.4.0.th24.cpu-py312_0.tar.bz2
curl -fsSL --retry 3 -o "$S/$F" "https://conda.anaconda.org/dglteam/label/th24_cpu/linux-64/$F"
echo "c7593b783d7167769e6678b31a5aa9c1b5954a71079e4a6f5269b627a302aa2e  $S/$F" | sha256sum -c -
"$G" - "$S/$F" <<'PY'
from pathlib import Path
import sys, tarfile
assert sys.prefix != sys.base_prefix
with tarfile.open(sys.argv[1]) as f:
    for member in f:
        if member.name.startswith('lib/python3.12/site-packages/dgl/') and member.isfile():
            f.extract(member, Path(sys.prefix), filter='data')
PY
export DGLBACKEND=pytorch TORCH_COMPILE_DISABLE=1 PYTHONHASHSEED=0
"$G" citation_run.py --cache "$C" --stage fixture
```

Train once per seed and retain both checkpoints from each run. Public example code runs in eager mode using the original encoder, training step, minibatch sampler, inference and prediction routines.

```sh
for seed in 123 124 125; do
  "$G" citation_run.py --cache "$C" --stage train --seed "$seed"
  for steps in 512 4096; do
    for name in fit loss; do
      base="${name}_${seed}_${steps}.npz"
      cp "$C/ogb/$base" "citation_$base"
    done
  done
done
for tag in cosine s123_512 s124_512 s125_512 s123_4096 s124_4096 s125_4096; do
  "$G" citation_run.py --cache "$C" --stage score --tag "$tag"
  for v in 1.7.3 1.7.4; do
    "$G" citation_versions.py --cache "$C" --version "$v" --tags "$tag"
  done
done
python citation_report.py --write .
python citation_subset.py --write .
python check_followup.py --only retrieval
```

The working copy keeps the ranks, counts, response arrays and digests needed to check each metric, with the graph and large logits in external scratch. Each pair of releases must see exactly the same logits within a replay. A second check removes test positives adjacent in the symmetrized training graph when computing the mean. It leaves training unchanged. It cannot establish equivalence to training on a directed graph or to the example's original environment.

## Reproducibility limits

Precision, thread count, dropout, graph layout and resampling all matter here. Compare each new run against the [reported aggregates](../../results/) after running the checks for each stage. Preserve failures and changed signs when comparing machines. Several consistency checks deliberately assert properties observed on the reported runs, including exact digest matches, the set of tested batches and fixed integer rank counts. A failure on new data is a reason to inspect that particular assertion. Repeated seeds, new run lengths and timing results are not additional independent datasets. No experiment in this directory recovers a historical leaderboard execution.

Return to [the export step](../README.md#additional-experiments-and-export) to convert your scratch run to the public table format.
