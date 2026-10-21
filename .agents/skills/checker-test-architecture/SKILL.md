---
name: checker-test-architecture
description: "Use when writing or changing repository tests for Dille checkers, understanding the custom Checker test harness, managing test resources, or adding generated test datasets."
---

# Checker Test Architecture

Use this skill when adding or changing tests in this repository, especially tests
for individual Dille checkers and tests that need generated datasets.

## Custom Checker Test Cases

The test harness is in
[`tests/util/checker_test_case_with_args.py`](../../../tests/util/checker_test_case_with_args.py).
`DilleCheckerTestCase` extends Pylint's `CheckerTestCase` and centralizes checker
setup so individual tests can configure the checker rather than repeat the
harness.

When adding a checker test:

1. Find the corresponding test module under
   `tests/dille/rules/test_individual_rules/`. Follow the closest existing
   checker test, such as
   [`test_sklearn_rf.py`](../../../tests/dille/rules/test_individual_rules/test_sklearn_rf.py).
2. Define a test class based on `DilleCheckerTestCase`. Configure its
   `CHECKER_CLASS`; supply `CHECKER_ARGS` and/or `CHECKER_KWARGS` when the
   checker needs constructor arguments; set `TARGET_RULES` to the rule prefixes
   under test; and set `RUN_SAFE` when the test needs a particular safe-mode
   behavior.
3. Use `walk_script(source)` to parse the source, transform the AST, and walk
   the transformed tree through the checker. It returns the original parsed AST
   as well, so locate expected diagnostic nodes in the source AST rather than
   relying on transformed-node locations.
4. Assert diagnostics with `RegexMessageTest` from
   [`tests/util/regex_message_test.py`](../../../tests/util/regex_message_test.py).
   Use its node-based constructor to associate the expectation with a source
   location. Message IDs are matched as regular expressions using a full match;
   the helpers can check presence or absence and, where appropriate, strict
   count or order. Preserve position checks unless the test specifically needs
   to opt out.
5. Cover both the expected diagnostic and nearby non-diagnostic cases when
   relevant. Keep each test focused on the rule behavior and use generated
   resources only when they are needed by the sample script.

## Test Resource Management

Test resource generation lives under
[`tests/resources/`](../../../tests/resources/). The registry and loading
helpers are in
[`resource_management.py`](../../../tests/resources/resource_management.py);
generator registration is defined in
[`data_generator_decorator.py`](../../../tests/resources/data_generators/data_generator_decorator.py).

The resource manager imports generator modules, discovers decorated functions,
and caches the registry as a singleton. On first registry initialization it
removes the existing generated-data directory. Missing dataset files are then
generated lazily. Keep this lifecycle in mind when tests depend on generated
files: do not assume a previously generated file survives initialization, and
avoid relying on unrelated state in that directory.

Use the resource helpers instead of hard-coding generated-file paths:

- `get_dataset_path(...)` resolves a registered dataset and returns its path.
- `load_data_based_script_and_path(...)` resolves dataset keys, generates
  missing files, and substitutes paths into a script template.
- `load_data_based_script(...)` returns the script source, while
  `load_data_based_script_as_ast(...)` provides its AST form.

### Adding a test dataset generator

Here, “endpoint” means an entry in the test dataset-generator registry, not an
HTTP route or a Dille guarantee API endpoint.

1. Put the generator in the appropriate module under
   `tests/resources/data_generators/`. Reuse the closest existing generator
   module and its conventions.
2. Register the function with `@is_data_generator("unique_key")`. Keys must be
   unique. The decorator supports an optional output filename; without one,
   the filename defaults to `<name>.csv`.
3. Follow the existing generator signature and behavior: accept the output
   path, honor the optional `write_to_file` argument where applicable, and
   write the dataset to that path when file output is requested.
4. In tests, refer to the registered key through the resource helpers. For
   Checker tests, use the script-loading helper when a source template needs
   the generated path substituted into it.
5. Add or update a focused test that exercises the generated data or its use.
   Do not manually invoke a generator at import time; let resource management
   handle discovery and lazy generation.

Existing examples include
[`generate_datasets.py`](../../../tests/resources/data_generators/generate_datasets.py)
and
[`generate_data_labels.py`](../../../tests/resources/data_generators/generate_data_labels.py).
For a real API/guarantee endpoint, follow the separate guarantee definitions
under `dille/guarantees/definitions/`; that is a different registration system
and is outside the test dataset-generator workflow described here.

## Validation

Run the narrowest relevant tests first. For example:

```bash
uv run pytest tests/dille/rules/test_individual_rules/test_sklearn_rf.py
uv run pytest tests/dille/data_loading/test_rapid_csv_sampler.py
```

If the change affects shared Checker setup, generator discovery, or resource
loading, run the broader relevant test selection or the full test suite with
`uv run pytest tests`.
