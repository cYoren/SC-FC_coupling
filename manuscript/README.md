# manuscript/ — preprint source (confirmatory results filled from `confirmatory_results*/`)

| file | role |
|---|---|
| `main.tex` | manuscript; every number is `\RESULT{key}`, every freeze-time setting `\PARAM{key}` |
| `refs.bib` | 78 entries; 73 CrossRef/DataCite-verified (scaffold) + Efron1987, BenjaminiHochberg1995, ClopperPearson1934, PhipsonSmyth2010 (CrossRef) and Holm1979 (OpenAlex W2121044470; no CrossRef DOI) |
| `results_keys.csv` | key map: macro -> source file -> column/derivation -> format -> description (generated) |
| `results_macros.tex` | **absent until the confirmatory run**; written by `scripts/figures/fill_results.py` |
| `params_TEMPLATE.tex` | copy to `params.tex` at plan freeze and fill every `\setparam` |
| `design_diagnostics.tex`, `tables/S_design_rewire_binary.tex`, `tables/S_disclosure_exploration.tex` | the ONLY exploration-derived content that main.tex inputs: design diagnostic (binary-rewiring edge change, SC density) and the §0.5 disclosure table; labelled as such |
| `deviations.csv` -> `tables/deviations.tex` | author-maintained deviations from the frozen plan |
| `figures/` | confirmatory figures only (F1/F3/F5 from make_all.py; F2/F4 copied from the benchmark track) |
| `figures_exploratory/`, `tables_exploratory/`, `EXPLORATORY_results_macros.tex` | pipeline proof on the exploration split; watermarked; **never input by main.tex** |

## Filling (mechanical)
```bash
python scripts/decide_primary.py confirmatory_results --primary <certified estimator>
python scripts/figures/fill_results.py --results confirmatory_results --qc qc_confirmatory \
    --benchmark benchmark_v1_out --cert-amended <amended certification csv> \
    --out manuscript/results_macros.tex --check-tex manuscript/main.tex --keys-csv manuscript/results_keys.csv
python scripts/figures/make_tables.py --results confirmatory_results --qc qc_confirmatory \
    --benchmark benchmark_v1_out --cert-amended <amended certification csv>
python scripts/figures/make_synthetic_g0_maps.py configs/benchmark_v1.yaml --primary <est> --reps 20 \
    --out benchmark_v1_out/synthetic_g0_maps.npz
python scripts/figures/make_all.py --results confirmatory_results --qc qc_confirmatory \
    --synthetic-g0 benchmark_v1_out/synthetic_g0_maps.npz --f2 <F2.pdf> --f4 <F4.pdf>
cp manuscript/params_TEMPLATE.tex manuscript/params.tex   # then fill
cd manuscript && tectonic main.tex
```
Safety: `fill_results.py` exits 2 on any key it cannot compute, on a key used in main.tex that is not specified,
and when the output name does not match the results label (`EXPLORATORY_` prefix iff label EXPLORATORY).
LaTeX stops with `Package scfc Error` if `results_macros.tex` (or `params.tex`) is present but lacks a key.
Conditional text (`\IFOUTCOME`) shows every variant in boxes until `results_macros.tex` defines the outcomes,
then typesets only the matching one (`%% IF-H2-SUPPORTED` / `%% IF-H2-NOT-SUPPORTED`, etc.).

Requires the cached `spatial_null_surrogates.npz` of the run in the results directory (make_all.py checks that it
reproduces group_sa.csv p-values; `regenerate_surrogates.py` rebuilds it with the run's seeds).
