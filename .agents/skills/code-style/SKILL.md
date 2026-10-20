---
name: code-style
description: "Use when writing, reviewing, or refactoring Python in this repository. Follow project preferences for collection construction, explicit annotations, and named return values."
---

# Project Code Style

Use this skill for Python changes in this repository. The preferences below are
the standard for new and modified code, even where older code follows a
different convention. Do not make unrelated changes just to bring legacy code
into compliance.

## Collection construction

- Create empty collections with constructors: use `list()`, `dict()`,
  `set()`, or `tuple()` rather than the empty literals `[]`, `{}`, or `()`.
- Use `dict()` to create populated dictionaries. Use keyword arguments when
  the keys are valid identifiers; otherwise pass an iterable of key-value
  pairs.
- Populated lists, sets, and tuples may use their literal syntax.
- Comprehensions may use their natural literal syntax, such as
  `[item for item in items]`, `{key: value for key, value in pairs}`, or
  `{item for item in items}`; do not wrap these in `list()`, `dict()`, or
  `set()`.

## Return values

- For a function that computes or chooses a return value, assign that value
  to a clearly named local variable, then return the variable. This applies
  to expressions, conditional results, and calls that perform computation.
  It keeps the result easy to inspect while debugging.
- Constant values such as string, numeric, boolean, or `None` literals may be
  returned directly without first assigning them to a variable.
- Apart from constants and direct delegation, return a name or a tuple of
  names. Do not return an inline expression such as a string operation or
  conditional expression.
- Exception: a function whose only behavior is to delegate directly to
  another function, without adding logic or transforming its result, may
  return that call directly.

For example, assign the joined string before returning it:

```python
result = ".".join(reversed(parts))
return result
```

A thin wrapper that only delegates may return the call:

```python
return no_invalid_regression_scoring_metric(
    context,
    predictor_constructors=PREDICTOR_CONSTRUCTORS,
)
```

## Type annotations

- Explicitly annotate every function and method parameter and return type,
  including private helpers. Use `-> None` for functions that do not return a
  value.
- Use precise types and follow the project's supported Python version. Avoid
  adding annotations to local variables unless they improve clarity or resolve
  ambiguity.
- Make parameters keyword-only with `*` when they are very likely to be
  constant configuration options rather than computed or data-bearing values.
  This commonly applies to boolean flags and string options; it prevents
  positional calls from obscuring what the option means.

For example:

```python
def configure_model(model: Model, *, strategy: str, enabled: bool) -> None:
    ...
```

## Naming and formatting

- Use `snake_case` for functions and variables, `CapWords` for classes, and
  `UPPER_SNAKE_CASE` for module-level constants.
- Use four-space indentation and format Python with Black. The project
  configures Black with a 128-character line length.
- Use concise triple-double-quoted docstrings for functions or modules where
  they clarify purpose or behavior.
- Group imports into standard-library, third-party, and project imports,
  separated by blank lines, following nearby code where practical.
- Name pytest tests with the `test_` prefix and keep tests focused on the
  behavior they verify.

## Applying and validating the style

1. Check nearby code and the relevant tests for project context, but treat
   deviations in existing code as legacy when they conflict with this guide.
2. Apply the return-value and annotation rules consistently across every
   function changed.
3. For Python changes, run the relevant tests. Use the project's configured
   formatter check when appropriate: `uv run black --check dille tests`.
