# MRR Audit

Code and aggregate results for *Can We Trust an MRR Gap? Auditing One-vs-Many Rankings*.

When one target ties with 1,000 opponents, its average rank is 501. A change in array shape can turn that one contest into 1,000 two-item contests. Their mean reciprocal rank (MRR) is **2/3** instead of **1/501**. The question for model selection is whether correcting the comparison changes the winner.

## Check the reported decisions

Use a fresh Python 3.11 environment. These commands run from the repository root with NumPy and the Python standard library. Keep assertions enabled. Once NumPy is installed, the checks run offline on a CPU.

```sh
python -m pip install numpy==2.4.6
python verify.py
python src/followup/paper_rows.py --folder results
```

`verify.py` constructs the tie example, recomputes the validation choices from the per-seed summaries, and derives conditional bounds from group-size histograms. The last command prints 42 rows across seven tables. It accepts `--paper /path/to/latex` to check those rows against the manuscript sources if available.

On the Software split of the [Temporal Graph Benchmark](https://tgb.complexdatalab.com/docs/thg/), the following comparison fixes the validation scores and changes the grouping of opponents. Each entry averages three fits. Both selected families are evaluated on the same correctly grouped test protocol, with dropout disabled.

| Validation comparison | STHN validation | EdgeBank validation | Selected | Test MRR of selection |
| --- | ---: | ---: | --- | ---: |
| Broadcast column | 0.78777 | 0.43044 | STHN | 0.03133 |
| Aligned rows | 0.02562 | 0.43044 | EdgeBank | 0.49203 |

The observed selection cost is **0.46070 MRR**. This retrospective result concerns the specified implementations and candidate lists. The independent lower bound of **0.18644** assumes that destinations with empty strictly prior histories receive equal scores under the stated model. Separate scoring calls can break those ties. With the measured exception counts from the dropout-active runs, the bound leaves the choice unresolved.

## Test a new evaluator

```sh
python src/audit_mrr.py
python src/test_api.py
python src/test_selection.py
python src/reproduce.py math --out /tmp/mrr-math-new
```

Use an empty output directory for each run. See the [API guide](src/README.md) for score arrays, missing targets, ties and callbacks. The structural tests assume one relevant item per query, fixed comparison groups and specified error bounds. The checks cannot recover lost candidate identities or determine the intended metric policy.

## Reconstruct the experiments

The offline checks start from [aggregate tables](results/). To regenerate the scores, first review [input sources and terms](DATA.md), then follow the [base experiments](src/README.md#base-experiments) and [additional experiments](src/followup/README.md). Full reconstruction downloads upstream inputs, trains models, and uses separate CPU and CUDA environments. Model fits, query-level outputs and text stay in the working directory you choose. Hardware, precision, threading and stochastic model state can affect results.

| Question | Code | Recorded evidence |
| --- | --- | --- |
| Did grouping change the validation choice? | [Selection and test cost](src/followup/choice_report.py) | [Choices](results/choice_modes.csv), [fixed-score controls](results/fixed.csv) |
| What can be proved from forced ties? | [Selection bounds](src/selection_guard.py) | [Sizes](results/sizes.csv), [exceptions](results/choice_robustness.csv) |
| What happens after a change in score policy? | [Retrieval](src/followup/depth_report.py), [citation prediction](src/followup/citation_report.py) | [Retrieval pairs](results/depth_pairs.csv), [graph pairs](results/citation_pairs.csv) |
| Can a weighting change reverse a comparison? | [Weight bounds](src/weight_cert.py) | [Model pairs](results/weight_pairs.csv) |
| How much work do the probes require? | [Source probes](src/triage.py), [relative bounds](src/followup/relative_bench.py) | [Timing blocks](results/triage.csv), [relative test costs](results/relative_cost.csv) |

Across the tested retrieval settings, 17 of 72 gaps changed sign and 16 reversals survive all allowed tie orders. None of 21 GraphBolt model pairs reversed. These comparisons share data and models. Their counts describe this audit and cannot estimate fault rates on a leaderboard.

## License

The original software in this repository is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) and [DATA.md](DATA.md) for attribution, transformations and the scope of the release. The software license does not grant rights to upstream data, third-party code, model weights or the manuscript.
