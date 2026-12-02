# LLM-Aided Heuristics for the Graph Coloring Problem

Data and code for the article *LLM-Aided Heuristics for the Graph Coloring Problem*
(Z. K. AlMubaraki, I. Ahmad, A. Salman; *Computation*, MDPI).

The study asks whether general-purpose large language models (LLMs), given only a natural-language
prompt and no training data, example heuristic or seed program, can generate correct and competitive
graph coloring heuristics, both as vertex-ordering formulas for a sequential (CPU) greedy algorithm
and as complete CUDA programs for parallel (GPU) coloring. Every model output is used exactly as
written, without human correction.

## Contents

| Folder | Content |
|---|---|
| `prompts/` | The parallel CUDA prompt, the universal (sequential) prompt, and every automatically generated refinement prompt (sequential: `refine1`, `refine2`, `refine2b`; CUDA: `cuda_refine1`, `cuda_refine2`) |
| `llm_outputs/` | Every raw model answer (`run_*.json`, as returned by OpenRouter, with model identifier and time stamp; `run_*.txt`, the plain text). Stages: `trial1`, `refine1`, `refine2b` (sequential), `cuda`, `cuda_ref1`, `cuda_ref2` (GPU). `refine2` holds the first round-2 run, of which the DeepSeek, GPT-4o and LLaMA answers are reused byte-identically as `refine2b` run 1 |
| `cuda_programs/` | The CUDA program extracted from each answer by `src/extract_cuda.py` (last code block containing `main(`, unedited), and the GPU baselines (Jones–Plassmann, Luby MIS, cuSPARSE `csrcolor`) |
| `data/` | All 266 graphs as edge lists (`n m` on the first line, then one `u v` edge per line): 60 validation and 150 test synthetic graphs, and 56 DIMACS/COLOR graphs; `graphs_manifest.csv` (family, scale, size, split) and `dimacs_chi.csv` (known chromatic numbers) |
| `gpu_runs/` | Raw results of the four Google Colab (NVIDIA T4) sessions: one row per program and graph with status, number of colors, conflicting edges, uncolored vertices and kernel time; compile logs |
| `src/` | All code (see below) |
| `results/` | Outputs of `reproduce.sh` |

## Reproducing the results

Requirements: Python 3.10+ and the packages in `requirements.txt` (`pip install -r requirements.txt`).

```bash
bash reproduce.sh            # all tables and figure values of the Results section
bash reproduce.sh --timing   # additionally the Python runtime measurements (machine-dependent)
```

Every analysis is deterministic (fixed seeds), so the numbers in `results/reproduce_log.txt` are the
numbers reported in the paper, except runtimes, which depend on the machine. No LLM call and no GPU
are needed: the model answers are in `llm_outputs/` and the GPU runs in `gpu_runs/`.

## Code (`src/`)

| File | Purpose (paper section) |
|---|---|
| `engine.py` | Graph loading, the five features, the score-based greedy engine (Algorithm 1), DSATUR, RLF, Welsh–Powell, First-Fit (3.4, 3.6) |
| `reader.py`, `prepare_formulas.py` | Uniform formula reader and symbolic linearity check; format violations (3.4, Table 5) |
| `evalf.py` | Evaluates a list of linear formulas on all synthetic graphs |
| `select_heuristics.py` | Selection on validation graphs and the two refinement rounds (3.5, Tables 6 and 10) |
| `tables_sequential.py` | Tables 6, 7, 9, 10; bootstrap CIs, Friedman–Nemenyi, TOST; generalization of feedback (4.2, 4.3) |
| `controls.py`, `tables_controls.py` | 300 random controls, 7 hand-designed weightings, local-optimality probe (3.6, 4.4, Table 11) |
| `chi.py`, `table8.py` | Exact chromatic numbers (clique bound and CP-SAT) and gaps to the optimum (3.3, Table 8) |
| `dominance.py` | Saturation dominance (5.2) |
| `parallel_rounds.py` | Number of rounds of the parallel local-maximum rule (Algorithm 2; 4.5) |
| `gpu_tables.py` | GPU outcomes, quality, statistics and kernel times (Tables 5, 12, 13, 14; Figure 7) |
| `timing.py`, `timing_summary.py` | Pure-Python runtime measurements (4.2) |
| `extract_cuda.py` | Program extraction rule (3.4) |
| `generate.py` | Script used to query the models through OpenRouter (temperature 0.7, no system prompt, fresh conversation; requires an API key in `OPENROUTER_API_KEY`) |

## Models

`openai/gpt-4o`, `openai/gpt-5.1`, `anthropic/claude-sonnet-4.5`, `deepseek/deepseek-chat-v3-0324`,
`meta-llama/llama-3.1-70b-instruct` (OpenRouter identifiers), five answers per prompt and model.

## License

Code: MIT License (see `LICENSE`). Data and model outputs: CC BY 4.0. DIMACS/COLOR instances are redistributed from
https://mat.tepper.cmu.edu/COLOR/instances.html for convenience; please cite the original sources.
