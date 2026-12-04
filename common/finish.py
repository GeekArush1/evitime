"""Last stage of every pipeline: unload models and write the safe aggregate export.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: unload_llm, export_aggregate, RESULTS_DIR, RESTRICTED_DIR
Defines: EXPORT
"""

unload_llm()
EXPORT = export_aggregate()
log(f"Pipeline '{PIPELINE}' finished.")
print(f"Done. Aggregate results (no clinical text): {RESULTS_DIR}\n"
      f"Restricted outputs (clinical text, adapters, judge inputs; keep on this machine): {RESTRICTED_DIR}")
