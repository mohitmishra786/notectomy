# Superseded results

These files come from the first version of the evaluation (suites 1 to 11). The paper does not use them.

- **Suites 7 and 8 (live models) are invalid.** Regular expressions in the harness filled in the attacker's account when the
  model had left it out. A stub that always answers `issue_refund` gets the same scores. See E16 in `decision.md`.
- **Suite 5 (summaries)** scored the baseline lower because of its name tag.
- **Suites 1, 2, 4, 9 and 10** count renamed copies of a few templates as separate cases.

- **`pg_lock3_rejections.txt` and `otel_sample_traces.jsonl`** are logs of the first version. The storage attacks in the
  paper are in `results/offline_results.json`.

The scripts that wrote them are in `scripts/superseded/`. They are kept as a record and are not maintained.
