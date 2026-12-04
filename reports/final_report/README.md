# Final report

`final_report.pdf` is the final report in the NeurIPS 2025 style (`neurips_2025.sty`,
`preprint` option). The body, abstract through Conclusion, fills pages 1 to 6,
the course limit. The Contributions and AI Usage Statement sections and the
references start on page 7; appendices start on page 9 and hold method and
setup details, secondary results, and the added experiments.
The full PDF has 26 pages. The paper is authored by Nick Rui, Sandra Yang, and Aidan Whitedeer,
as listed in `../project_update/main.tex`. **The Contributions and AI Usage Statement sections are intentionally
blank; the authors must supply that text.**

## Build

From this directory:

```sh
latexmk -C -jobname=final_report main.tex
latexmk -pdf -jobname=final_report -interaction=nonstopmode -halt-on-error main.tex
pdfinfo final_report.pdf | grep Pages
```

Dependencies: `neurips_2025.sty` (included), `texlive-latex-extra`,
`texlive-fonts-recommended`, `texlive-bibtex-extra`, `texlive-science`, `biber`,
and `poppler-utils` for PDF checks. The build uses biblatex's `ieee` style and
biber, not BibTeX. Tested with TeX Live 2022/dev/Debian, latexmk 4.76, biber 2.17.
The PDF is intentionally tracked; auxiliary build files are not deliverables.

`figures/method.tex` is the editable TikZ method loop in Figure 1. It contains
no empirical results. Figure 2 pairs `figures/severity.tex` with `figures/dose.tex`.
Both panels compare the Extreme warm policy with Extreme cosine.
Figure 3 is `figures/momentum_block.pdf`. The appendix figures use
`figures/quadratic.tex` (`fig:quadratic`) and `figures/dose_full.tex` (`fig:dose_full`, using the same horizontal series offsets as `figures/dose.tex`). `recurrent_summary.tex` and `switch_summary.tex` hold
only a tabular; their captions are in `new_experiments.tex`, which inputs them. Exact sources and every new plotted value
are in `table_number_sources.md`. Regenerate the new plot CSVs and appendix
tables from saved records with `python3 reports/final_report/prepare_new_results.py`
from the repository root. This does not run experiments. `figures/gains.tex` is the earlier grouped bar chart
source, retained but not used in the current paper.
`figures/momentum_block.pdf` is produced by `scripts/plot_momentum.py` from the
saved SGD traces and copied from `results/figures/`. It uses a tighter
momentum range and larger labels. The plotted quantiles equal
`results/figures/momentum_summary.csv` exactly. The bands are interquartile
ranges, not CIs.

## Numerical provenance

The original comparisons synthesize saved experiment records from PRs #1–#11, all of which are
now merged into `main`; each result directory below is in the working tree. No
classifier or policy was retrained while preparing the report. PR links are
`https://github.com/nick-rui/cs238/pull/<number>`. The pinned commits record the
exact pre-merge sources; the merged result files under the listed paths are
identical to them.

The added quadratic, ordering-dose, and switch-action studies use committed
`results/noisy_quadratic/` (`7a8637a`), `results/ordering_bias_sweep/` (`3757f68`),
and `results/policy_action_analysis/` (`624ff34`). Their READMEs give protocols,
caveats, and reproduction commands. The new appendix tables cover both policy
variants, all doses and comparator gains, gradient measurements, and switch lags.
The recurrent comparison uses `results/recurrent_policy/` (`adb38ae`); the same
exporter creates its appendix summary table (`tab:recurrent`) and full appendix tables from saved CSVs.

`table_number_sources.md` lists original numerical table cells and their exact lines in
the preparatory digest `/home/ubuntu/final_report_digest.md`, with the source
branch, pinned commit, and repository path. It also records the new tables' source
fields and every new plotted value. The
digest itself is a session artifact, not required for building the paper; quoted
source lines and immutable commits are retained in the audit for portability.

| PR | Branch under `origin/devin/` | Pinned commit | Principal source directory |
|---|---|---|---|
| 1 | `1794944000-open-loop-controls` | `ccbe5378ccf135aed4149c2c02323e8d70c55d45` | `results/open_loop/regular/` |
| 2 | `1794943599-compute-matched-baseline` | `d67d0c13d2983add534288ee6e2abdbdaa55e57e` | `results/compute_matched_baseline/` |
| 3 | `1794943493-policy-ablations` | `05e17f4e40c4e3af8e3d62ce163342f80c9ac48c` | `results/ablations/` |
| 4 | `1794943419-additional-policy-seeds` | `4e24b070613967eaf1b8e47d93ac25c20c560116` | `results/additional_seeds/` |
| 5 | `1794955081-extreme-retrain` | `a5200d5167842c87a2d99ccd77b7ecb96970ca9e` | `results/extreme_retrained/` |
| 6 | `1794961752-paired-bootstrap` | `80fb3ad7d2e38bce16918720a3843a83eb16cb05` | `results/paired_bootstrap/` |
| 7 | `1794961726-ablation-start-values` | `601913154463fb61ba11760df706164b1002fc78` | `results/ablations_start_values/` |
| 8 | `1794961736-fashion-mnist` | `320475b3afb9a51eb1d91a86433964c017a90c7a` | `results/fashion_mnist/`, `results/cifar10_timing.json` |
| 9 | `1794961724-extreme-retrain-five-seeds` | `711363e662de5bb88f8c5a4b2e1e87045b92c249` | `results/extreme_retrained_five_seeds/` |
| 10 | `1794961778-warm-start-policies` | `836228f12ffdc6fd2dbcf87dda30841ab2de65e5` | `results/warm_start/` |
| 11 | `1794961735-held-out-orderings` | `eece480e9b31df210bd157f3377c948e2c1529fb` | `results/extreme_held_out/` |

Records are on `main` at the listed paths. To view the exact pinned source, for example:

```sh
git fetch origin devin/1794943419-additional-policy-seeds
git show 4e24b070613967eaf1b8e47d93ac25c20c560116:results/additional_seeds/RESULTS.md
```

## Experiment reproduction entry points

All runners are on `main`; the top-level README indexes them. Follow it and each
runner's `--help` for full options, and prefer an **isolated worktree** for reruns. Use Python 3.12 and `.venv/bin/python` with
the repository requirements. Download MNIST/Fashion-MNIST into the ignored data
directory or set `MNIST_DATA_DIR`; no dataset is embedded in the report.

- Original training/tuning/evaluation:
  `experiments/recovery_study/study.py` and
  `experiments/optimizer_families/run.py` (`train`, `tune`, `evaluate`);
  `experiments/extreme_orderings/run.py evaluate --family <family>` for frozen stress evaluation.
- Additional seeds (#4):
  `.venv/bin/python scripts/additional_seeds.py pipeline --workers 4 --seeds 340 341 342`.
- Compute matching (#2): `--grid wide --output-dir <fresh-dir>` on tuners;
  evaluators support `--fixed-only --config-path --output-dir`. The result README
  supplies the full paired old/new commands and expanded grid.
- Open loop (#1): `.venv/bin/python experiments/open_loop/run.py evaluate`, then
  `summarize`; `experiments/open_loop/check.py` verifies replay and means.
- Start-held ablations (#7, stacked on #3):
  `.venv/bin/python experiments/ablations/run.py train --held-source start`, then
  `evaluate --held-source start`; see `experiments/ablations/analyze.py` for summaries.
- Warm start (#10): `experiments/warm_start/run.py` (`train`, `evaluate`, `analyze`).
- Extreme retraining (#5/#9):
  `.venv/bin/python experiments/extreme_orderings/launch_retrain.py --workers 4`
  for original seeds; add `--five-seeds` for the extension. The extension uses
  the committed frozen cache, or `--frozen-results results/additional_seeds/extreme`
  when rebuilding those seed-matched records. #9 is stacked on #5.
- Held-out types (#11):
  `.venv/bin/python experiments/extreme_orderings/launch_held_out.py --workers 4`.
- Fashion-MNIST (#8): prefix the original runners with
  `CS238_DATASET=fashion_mnist`; outputs are isolated under `results/fashion_mnist/`.
  `scripts/time_cifar10_episode.py` is a timing harness, not an accuracy study.
- Bootstrap (#6): `.venv/bin/python scripts/paired_bootstrap.py`; reads saved
  records, resolving missing working-tree inputs from experiment refs. It covers
  the earlier saved comparisons, **not** #7/#9/#10/#11.

Some evaluation commands overwrite original CSVs or skip completed outputs;
read the relevant README before running them. Re-evaluated float32
individual rows can drift across machines/threads even when reported group
means move by no more than about 0.05 pp. The unchanged-main extreme fixed
RMSprop representative replay has a pre-existing ~0.0061 accuracy-fraction
mismatch. Do not loosen tolerances or silently replace saved evidence. Warm-start
and held-out comparisons use fresh, same-environment paired baselines.

## Verification record

The 2026-12-03 Round 3 revision addressed the final Quantitative, Qualitative,
and Meta-Grader polish items (terminology alignment, inline POMDP/REINFORCE
definitions, complete grid-edge enumeration, Table 3 seed win counts, Appendix D.4
`mixed (shuffled)` clarification, and documentation sync) and was rebuilt with
TeX Live 2022/dev/Debian (`latexmk` 4.76, `biber` 2.17). The full PDF has 26 pages:
the body (Abstract through Conclusion) ends cleanly on page 6, Contributions /
AI Usage Statement / References occupy pages 7–8, and Appendices A–D occupy pages
9–26. The build has zero undefined references or citations (`[?]` count = 0) and
zero overfull hboxes. `table_number_sources.md`, section "Round 3 revision
(2026-12-03)", records the exact committed sources for every added or refined
figure/table/prose number.

The 2026-12-03 Round 2 revision (`996f4b2`) resolved Round 2 grader items
(including horizontal offsets on `figures/dose_full.tex`, untrained-default and
post-switch cosine numbers, and noisy-quadratic seed transcription fixes) and
rebuilt `final_report.pdf` cleanly on 6 body pages.

The 2026-12-03 Round 1 revision addressed the Quantitative, Qualitative, and
Meta-Grader findings and was rebuilt with TeX Live 2022/dev/Debian (`latexmk`
4.76, `biber` 2.17). The full PDF has 25 pages: the body (Abstract through
Conclusion) ends on page 6, Contributions / AI Usage Statement / References
occupy pages 7–8, and Appendices A–D occupy pages 9–25. The build has zero
undefined references or citations (`[?]` count = 0) and zero overfull hboxes.
`table_number_sources.md`, section "Round 1 revision (2026-12-03)", records the
exact committed sources for every number added, moved into the body, or
corrected.

The earlier 2026-12-01 revision was graded against the course rubric
(<https://aa228.stanford.edu/final-project/>) and rebuilt with MiKTeX
(latexmk, biber). The body ends on page 6, and the build has no undefined
references or citations and no overfull hboxes. `table_number_sources.md`,
section "Rubric revision", lists the source of every number that revision added,
moved into the body, or corrected. Page images can be regenerated with:

```sh
pdftoppm -r 60 -png final_report.pdf /path/to/existing/output-dir/page
```

The report build does not run any experiments. On the revision machine
(Windows 11, Python 3.12, PyTorch 2.5.1+cpu, Core Ultra 9 285K) all 59 tests in
the repository's 14 test files passed when each file ran in its own process, and
the three structural validation commands passed (`study.py check`,
`optimizer_families/validate.py`, `extreme_orderings/run.py check`). Both
`scripts/check_reproduction.py` replays failed there on float differences: the
regular suite at the SGD policy for seed 338 (0.07 pp accuracy) and the extreme
suite at an SGD momentum trace value. This is the cross-machine drift described
above; tolerances and saved results were left unchanged.
`prepare_new_results.py` reproduced the committed plot CSVs and appendix tables
exactly before the revision.
