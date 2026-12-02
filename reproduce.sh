#!/usr/bin/env bash
# Rebuilds every table and figure value of the Results section from the files in this repository.
# Usage: bash reproduce.sh            (all analyses, about 15-30 minutes on 2 cores)
#        bash reproduce.sh --timing   (also the Python runtime measurements, machine-dependent)
set -e
cd "$(dirname "$0")/results"
export PYTHONPATH=../src
run() { echo; echo "===== $1"; shift; python3 "$@" | tee -a reproduce_log.txt; }
: > reproduce_log.txt
run "Formula reading (Table 5, sequential)"       ../src/prepare_formulas.py
run "Classical baselines"                          ../src/baselines.py
run "All LLM formulas on all graphs"               ../src/evalf.py F_llm.pkl llm_colors.csv
run "Selection and refinement (Tables 6, 10)"      ../src/select_heuristics.py
run "Tables 6, 7, 9, 10 and generalization"        ../src/tables_sequential.py
run "Random, hand-designed controls and probe"     ../src/controls.py
run "Controls evaluation"                          ../src/evalf.py F_ctrl.pkl ctrl_colors.csv
run "Table 11 and probe results"                   ../src/tables_controls.py
run "Chromatic numbers of the test graphs"         ../src/chi.py
run "Table 8 (gaps to the chromatic number)"       ../src/table8.py
run "Saturation dominance (Section 5.2)"           ../src/dominance.py
run "Parallel rounds (Section 4.5)"                ../src/parallel_rounds.py
run "GPU results (Tables 12-14, Figure 7)"         ../src/gpu_tables.py
if [ "$1" == "--timing" ]; then
  run "Runtime measurements (Section 4.2)"         ../src/timing.py
  run "Runtime summary"                            ../src/timing_summary.py timing.csv
fi
echo; echo "All outputs are in results/ and in results/reproduce_log.txt"
