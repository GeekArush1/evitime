# tests/ — CPU smoke test of every pipeline

    python tests/run_smoke_test.py            # about 2-3 min; --mode smoke (2 patients), --skip-gui, --fresh, --work <dir>

No MIMIC data, no downloads, no GPU. It generates invented MIMIC-format notes (`make_fake_mimic.py`) and tiny random models
(`make_tiny_models.py`) in `.smoke_test/` (git-ignored), injects a scripted LLM (`mock_llm_stage.py`) after
`common/llm_runtime.py`, and runs: pipeline 1 and 2 with `--compare-models --finetune`, pipeline 4, the LLM judge with scripted
answers (`--calibrate`, `--run-dir`, `--human-ratings`), the human-evaluation kit with synthetic test ratings, and the GUI's own
tests. It then checks that all 88 software tests pass, that every expected result file exists, that the aggregate export was not
refused, and that no note sentence or patient ID appears in `results/`.

Every number it produces is meaningless (random models, scripted outputs). It checks that the code runs, not how well it works.
The GUI has its own unit tests: `cd gui && pytest`.
