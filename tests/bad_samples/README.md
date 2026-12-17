# Bad samples

Deliberately broken inputs; each one must make a named test fail if the code accepts it.

| File or input | Must be caught by |
|---|---|
| readme_unmarked_metric.md | tests/unit/test_check_results.py::test_bad_sample_unmarked_metric_fails |
| readme_wrong_value.md | tests/unit/test_check_results.py::test_bad_sample_wrong_value_fails |
| readme_missing_row.md | tests/unit/test_check_results.py::test_bad_sample_number_missing_from_results_fails |
| readme_unbacked_numbers.md | tests/unit/test_check_results.py::test_bad_sample_unbacked_numbers_fail |
| claude_cli_truncated.json | tests/contract/test_claude_cli.py::test_bad_sample_truncated_json_is_retried_once_then_fails |
| reply_cites_unknown_chunk.json | tests/unit/test_bad_samples.py::test_bad_sample_reply_citing_a_chunk_not_retrieved_fails_and_is_refused |
| the six `no-answer-*` questions in evals/questions.yaml | tests/unit/test_bad_samples.py::test_bad_sample_unanswerable_question_is_refused |
| the split travel table (corpus/travel-expenses.md) | tests/unit/test_bad_samples.py::test_bad_sample_split_table_rows_are_retrieved_in_top_five_bm25 and tests/local_model/test_fastembed.py::test_bad_sample_split_table_rows_in_top_five_real_model |
