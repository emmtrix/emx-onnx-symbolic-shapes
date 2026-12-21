# AGENTS.md - AI Agent Guidance

This file provides context and instructions for AI coding agents working in this repository.

## Purpose

This repository is the **reference implementation** for OTSL (ONNX Type and Shape Language), a declarative DSL for specifying type and shape inference rules for ONNX operators.

The normative specification is the RFC located at [`docs/rfc-otsl.md`](docs/rfc-otsl.md).
All implementation decisions must be grounded in the RFC. When the RFC is ambiguous or silent on a topic, prefer the most conservative, deterministic interpretation.

The RFC documents the behavior the reference implementation actually ships (RFC section 9 "Current Contract", section 17). A change that alters observable semantics must update the RFC in the same change.

## Key Concepts (summary from RFC)

- **OTSL** defines type and shape rules for ONNX operators using expressions over shapes, dimensions, types, and attributes.
- The language core has exactly **three statement forms**: `require <predicate>;`, `let <name> = <expr>;`, `result <output>.<field> = <expr>;`, where `<field>` is `shape`, `type`, `value` (flattened tensor values, e.g. for `Shape`) or `onnx_type` (a full ONNX type, e.g. sequences and optionals). There is no `when` statement; conditionals are `if <cond> then <a> else <b>` expressions (RFC sections 6-8).
- A spec file holds one or more rule blocks; a block may carry a condition, `rules opset < 10 { ... }` or a range `rules 7 <= opset < 13 { ... }`, that selects it by the opset the model imports for the node's domain (`otsl/conditions.py`). Blocks may not overlap; when none applies the node is skipped (RFC section 6).
- A model can embed the specs of its custom operators in `ModelProto.metadata_props` under `otsl/<domain>/<op_type>` (`otsl/embedding.py`: `embed_spec`, `remove_spec`, `embedded_specs`); an embedded spec takes the place of a bundled one, the standard ONNX domains cannot be embedded, and an invalid entry is skipped with a warning (RFC section 19).
- Rules are declarative and non-Turing-complete: no loops, recursion, or user-defined functions. Complex algorithms live in **built-in functions** with fixed names and signatures (RFC sections 9, 10, 20).
- The textual syntax is the authoring format. The authoritative in-memory representation is the Python AST in `otsl/ast.py` (RFC section 16). A serialized/JSON AST embedded in ONNX schemas is future work.
- There are two engines over the same evaluator, built-ins and specs (RFC section 21). The **sympy engine** (`otsl/sympy_engine.py`, `otsl.infer_shapes`) is the reference engine and keeps dimension expressions. The **numerical engine** (`otsl/numerical_engine.py`) is the conservative variant without dimension expressions; it also holds the evaluator and the built-ins. On concrete shapes both give the same results.
- A C++ interpreter (`cpp/`, RFC section 19 "Running Specs in onnx's C++ Inference") evaluates the same specs with the semantics of the numerical engine as the inference and data propagation functions of onnx's own C++ `InferShapes`. It covers the whole language, including the full-type built-ins (sequences, optionals, control flow).
- The sympy engine evaluates the specs with the sympy dimension algebra: names are sympy symbols, arithmetic on them builds expressions (`N + 1`, `floor(N/2)`) that are written as `dim_param` in sympy's printed form, and an ordering sympy cannot decide raises `TypeError` (RFC section 8, "Dimension Expressions in the Sympy Engine"). Never parse a `dim_param` with `sympy.sympify`/`parse_expr` (they `eval`); use `parse_dim_param`.
- Dimensions are evaluated eagerly; in the numerical algebra (numerical engine) they are Python values (RFC sections 5, 8, 12):
  - concrete `int`,
  - symbolic name `str` (a `dim_param` such as `"N"`, or a fresh `"unk__N"` produced by `?`),
  - anonymous unknown `None` (e.g. from `unknown_nonnegative()` or unresolved arithmetic).
- In the numerical engine, arithmetic with a symbolic or unknown operand only applies exact identities (`d + 0`, `d * 1`, `d * 0`, `N - N`, `floordiv(d, 1)`); everything else yields `None`. No symbolic expression terms are built.
- Each evaluation of the `?` literal yields a new `unk__N` name that is unique within the model, so comparing a value against a `?` literal is always false (a name bound once via `let u = ?;` still equals itself). Use `attribute(name, default)` to handle absent attributes.
- `require` is checked immediately; a falsy predicate raises `ConstraintViolation` (RFC sections 13, 17).
- Partial inference is conservative: missing information yields unknown dimensions or omitted output fields. At model level, a node-local evaluation failure fails only its statement: an undecidable `require` is skipped, a failing `result` is not recorded, a failing `let` fails the statements that use it, and the other results of the node are kept. A falsy `require` still leaves the whole node uninferred (RFC sections 12, 17, 18). A node without a spec for its domain and `op_type` is skipped, as in onnx (RFC section 19). There is **no** public `exact` / `symbolic` / `partial` / `unknown` / `invalid` status lattice.

## RFC Sections Quick Reference

| Topic | RFC Section |
|-------|-------------|
| Motivation | section 1 |
| Goals / Non-Goals | sections 2, 3 |
| Terminology | section 4 |
| Type system (Rank/Dim/Shape/Type/Bool) | section 5 |
| Core syntax | section 6 |
| Statements (`require` / `let` / `result`) | section 7 |
| Expressions and dimension arithmetic | section 8 |
| Built-in functions | section 9 |
| Built-in library governance | section 10 |
| Shape-carrying inputs | section 11 |
| Partial inference | section 12 |
| Immediate predicate evaluation | section 13 |
| Data-dependent operators | section 14 |
| Example specifications | section 15 |
| Reference AST | section 16 |
| Formal evaluation model | section 17 |
| Error semantics | section 18 |
| Integration with ONNX | section 19 |
| Migration from imperative inference | section 20 |
| Reference implementation goals | section 21 |
| Backward compatibility | section 22 |
| Future work | section 23 |

## Repository Structure

```
otsl/
  lexer.py             # textual DSL -> tokens
  parser.py            # tokens -> AST (recursive descent)
  ast.py               # AST node definitions (authoritative representation)
  loader.py            # loads otsl/specs, keyed by operator domain and lowercase op_type
  conditions.py        # rule block conditions (opset), overlap check, block selection
  embedding.py         # specs embedded in a model's metadata_props for its custom operators
  __init__.py          # otsl.infer_shapes: the reference (sympy) engine, imported on first use
  numerical_engine.py  # evaluator, built-in library, model-level inference; the numerical engine
  dim_algebra.py       # dimension algebras: representation, arithmetic and comparison of dims
  sympy_engine.py      # reference engine keeping symbolic dimension expressions (sympy algebra, dim_param parser)
  specs/               # one .otsl file per operator; other domains in specs/<domain>/
cpp/                   # C++ interpreter running the specs inside onnx's C++ InferShapes (cpp/README.md)
  src/parser.cpp, value.cpp, types.cpp, builtins.cpp, control_flow.cpp, interpreter.cpp   # otsl_core: parser, evaluator, built-ins (no onnx)
  src/onnx_inference.cpp                                       # otsl_onnx: OtslSchemaRegistry on onnx's contexts
  tools/otsl_infer.cpp                                         # command line tool
tests/
  test_lexer.py, test_parser.py, test_loader.py
  test_numerical_engine.py                         # incl. comparison against onnx.backend.test
  test_sympy_engine.py                             # parser, algebra, engine, comparison against onnx
  test_dim_algebra.py                              # the algebra interface and the numerical algebra
  test_symbolic_dims.py                            # symbolic / unknown dimension regressions
  test_old_opsets.py                               # older opset forms (attributes that became inputs)
  test_shape_references.py                         # all engines vs. tests/reference (all tensors)
  test_engine_status.py                            # snapshot of docs/test-engine-status.md
  test_embedded_specs.py                           # specs embedded in a model for custom operators
  test_ml_specs.py                                 # operators without an official shape test (ai.onnx.ml, ...); every onnx operator has a spec
  test_contrib_specs.py                            # ONNX Runtime contrib specs vs. data/contrib_ort_reference.json
  test_cpp_interpreter.py                          # C++ interpreter vs. numerical engine (needs OTSL_CPP_INFER)
  cpp_interpreter.py                               # runs otsl_infer on the probe models
  contrib_ort_cases.py                             # single-node models of the contrib operators
  shape_reference.py                               # probe models, reports and comparison
  update_shape_references.py                       # write reference files
  reference/<kind>/<test>.json                     # maintained shape reference per official case
  data/*_expected.json                             # frozen per-case comparison results vs. onnx
  data/shape_reference_status.json                 # frozen per-case comparison results vs. reference
  data/contrib_ort_reference.json                  # ONNX Runtime results for the contrib cases
  data/cpp_interpreter_status.json                 # frozen differences of the C++ interpreter
  generate_*.py                                    # regenerate frozen results and status page
docs/
  rfc-otsl.md               # normative RFC
  test-engine-status.md     # generated engine status page
```

## Implementation Guidelines

1. **RFC is the source of truth.** Before implementing or changing a rule, read the corresponding RFC section. Keep the RFC in sync with shipped behavior.
2. **Determinism is mandatory.** Shape inference must produce the same result for identical inputs, including the numbering of generated `unk__N` names.
3. **Non-Turing-complete.** Do not introduce loops, recursion, or general computation into OTSL evaluation. Structural iteration belongs in built-ins.
4. **Partial inference is a first-class feature.** Never fail hard when a dimension is unknown; propagate `None` or a symbolic name instead. Never apply Python operators directly to dimension values that may be `str` or `None` (`"H" * 3 == "HHH"`); use the `_dim_*` helpers (`_dim_add`, `_dim_sub`, `_dim_mul`, `_dim_floordiv`, `_dim_ceildiv`, `_dim_prod`, and `_dim_decide` for a comparison that may be undecidable), `_is_known_int` and `_is_dim_name` in `numerical_engine.py`, which delegate to the dimension algebra in effect (`otsl/dim_algebra.py`). Do not test for names with `isinstance(value, str)`, and route new dimension arithmetic through these helpers: another algebra may represent dimensions differently.
5. **Constraints vs. results.** `require` statements assert pre-conditions; `result` statements define outputs. Keep them separate.
6. **AST representation.** New language constructs must be representable as nodes in `otsl/ast.py` (RFC section 16) and must not add statement forms beyond the three in RFC section 7.
7. **Built-ins.** Prefer reusing existing built-ins. New built-ins need a fixed signature, deterministic semantics, and documented error conditions; operator-specific built-ins use descriptive names tied to the operator (RFC sections 9, 10). Register them in the engine's dispatch tables and document them in the RFC.
8. **Backward compatibility.** Changes must not invalidate existing ONNX models (RFC section 22).
9. **No operator-specific engine semantics.** Do not implement ONNX operator behavior via `if node.op_type == ...` or similar special cases in the engine, evaluator, parser, or tests. Operator semantics must live in OTSL specs or in generic, operator-agnostic language/runtime primitives. The only acceptable use of `op_type` is spec lookup, diagnostics, or other purely generic dispatch that does not encode operator-specific inference logic. Default values for optional attributes belong in the spec via `attribute(name, default)`.
   - Known legacy exceptions in `numerical_engine.py` that must not be extended or copied: the `resolve_reshape` special case in `_eval_func` (injects the Reshape `allowzero` attribute), and the unused `_handle_constant` / `_handle_split` / `_handle_resize_inputs` / `_handle_upsample_inputs` methods. Moving their logic into specs or generic primitives, or removing dead code, is welcome.

## Change Workflow (Mandatory)

Every change goes through a pull request and an agentic code review. There are no exceptions, including documentation-only and one-line changes.

1. **No direct commits to `main`.** Create a dedicated branch for each change, commit there, push it, and open a pull request against `main`.
2. **Pull requests start as drafts.** Open every pull request as a draft (`gh pr create --draft`).
3. **Agentic review is mandatory.** Every pull request gets an agentic code review of its diff (for example `/code-review <PR number>` in Claude Code). Fix all relevant findings in the same pull request: every correctness finding that cannot be refuted; nits and pre-existing issues may be left. Review results do not need to be posted to the pull request.
4. **Ready for review.** Once the review is done and all relevant findings are fixed, the agent removes the draft status (`gh pr ready <PR number>`). Non-trivial commits after that get another review before the pull request is merged.
5. **Pull request description.** Describe the final change: a summary, the affected RFC sections, and a test plan with the actual test results. It does not need to record the review, its findings, or the history of follow-up commits.
6. **Merge requirements.** The review is done, all relevant findings are fixed, the pull request is no longer a draft, and CI is green. Agents do not merge pull requests; a maintainer does.

## Testing

- Install: `pip install -r requirements.txt && pip install -e .`
- Run: `python -m pytest tests/` (`pyproject.toml` adds `-n auto`, which requires `pytest-xdist`).
- `test_numerical_engine.py` and `test_sympy_engine.py` compare the engines against `onnx.shape_inference` on every `onnx.backend.test` case and assert the frozen result in `tests/data/*_expected.json`. The numerical engine is compared twice, with the test's input data injected and on the model as-is (`compare_official_case_without_inputs`, frozen in `test_numerical_engine_without_inputs_expected.json`); the sympy engine is compared on the model as-is. A dimension name that onnx generates may be replaced by any name or known value, consistently for each onnx name (`first_output_mismatch` in `tests/official_numerical_engine_suite.py`). If a change intentionally alters these results, regenerate them and the status page:
  - `python -m tests.generate_test_numerical_engine_expected` (writes both numerical files)
  - `python -m tests.generate_test_sympy_engine_expected`
  - `python -m tests.generate_test_engine_status`
- `test_shape_references.py` compares every named tensor of every official case with the maintained reference in `tests/reference` (format and comparison rules: `tests/reference/README.md`) and asserts the frozen result in `tests/data/shape_reference_status.json`.
  - Engine result changed and the reference is still right: `python -m tests.generate_shape_reference_status`, then `python -m tests.generate_test_engine_status`.
  - The reference itself is wrong or the expected result changes: edit the reference file, or write it from an engine result with `python -m tests.update_shape_references <case pattern>` (the sympy engine by default, `--source numerical|onnx` for another) and check the diff. New official cases after an onnx upgrade: `python -m tests.update_shape_references --missing-only`.
- `test_contrib_specs.py` checks the ONNX Runtime operators (`otsl/specs/com.microsoft`, `SimplifiedLayerNormalization`, the operators onnx has dropped) against what ONNX Runtime gives for the models in `tests/contrib_ort_cases.py`: the shapes of a real run where the inputs are concrete, else its static inference. The reference `tests/data/contrib_ort_reference.json` is written by `python -m tests.generate_contrib_ort_reference`, which needs `onnxruntime` (not a test dependency); regenerate it after adding a case. Intended differences go into `DEVIATIONS` with their reason. Operators without a CPU kernel give no reference; their expected outputs go into `WITHOUT_ORT`.
- `test_cpp_interpreter.py` runs the C++ interpreter (`cpp/`, built as described in `cpp/README.md`) on every official case and expects the shape reference result of the numerical engine, except for the differences frozen in `tests/data/cpp_interpreter_status.json`. It is skipped unless `OTSL_CPP_INFER` names the `otsl_infer` binary; CI builds it. A change to the specs, the built-ins or the evaluator semantics must keep the two implementations in step: port a new or changed built-in to `cpp/src/builtins.cpp` (or `interpreter.cpp` for evaluator functions, `control_flow.cpp` for control-flow bodies) in the same pull request, and after an intended change regenerate the file with `python -m tests.generate_cpp_interpreter_status`.
- The official suite uses concrete shapes only. Add symbolic/unknown-dimension cases to `tests/test_symbolic_dims.py`, running against both engines and the C++ interpreter (when `OTSL_CPP_INFER` is set); where the sympy engine gives an expression and the numerical engine gives an unknown dimension, write the expectation with `_expr`.

## Out of Scope

The following are explicitly **not** in scope (RFC section 3):

- Full tensor computation semantics
- Evaluation of arbitrary runtime tensor values
- Replacing ONNX operator definitions or schema metadata
- Loops, recursion, or user-defined functions inside shape rules
- Immediate translation of every existing ONNX helper into primitive DSL syntax (wrapping it as a built-in is the intended migration path, RFC section 20)
