# Shape references

One file per official ONNX backend test case: `<kind>/<test name>.json`. Each
file states what shape inference **should** produce for every named tensor of
the test model: graph inputs, node outputs and graph outputs (initializers
excluded). The files are maintained by hand and are the target for both OTSL
engines; `tests/test_shape_references.py` compares the engines against them
in CI.

## What is inferred

The reference describes the *probe model* of a test case
(`tests/shape_reference.py:build_probe_model`):

- shape-relevant inputs of the first test data set (integer tensors, small
  float tensors) are injected as initializers, as in the `onnx.shape_inference`
  comparison;
- all `value_info` entries and the types of the graph outputs are removed, so
  the engine has to infer them itself instead of reading the declarations of
  the model file.

## Format

```json
{
  "format": "otsl-shape-reference",
  "version": 1,
  "case": "node::test_unique_sorted_with_axis",
  "tensors": {
    "Y": {"kind": "output", "dtype": "float", "dims": ["unique_count", 3]},
    "indices": {"kind": "output", "dtype": "int64", "dims": ["unique_count"]}
  }
}
```

- `kind`: `input`, `internal` or `output`.
- `dtype`: lower-case `TensorProto` name (`float`, `int64`, `bfloat16`, ...),
  omitted when no element type is expected.
- `sequence`: `true` for a sequence of tensors (`dtype`/`dims` then describe
  the element).
- `dims`: one entry per axis, omitted when not even the rank is known:
  - an `int`;
  - a name: a `dim_param` declared on the probe's graph inputs must match
    exactly; any other name is a generated unknown (e.g. `unk__0`). Generated
    names are compared up to a consistent renaming within the test case, so
    they express which dimensions are the *same* unknown, independent of the
    engine's numbering;
  - `null`: an anonymous unknown.

  A hand-written name for a shared unknown (such as `unique_count`) must not
  be the name of a `dim_param` on the model's graph inputs, otherwise it is
  treated as that fixed dimension.

A tensor entry with only `kind` means that nothing is expected to be inferred.

The format does not depend on OTSL: any engine that writes a report in this
format for the probe model can be compared with `compare_reports` in
`tests/shape_reference.py`.

## Comparison categories

`tests/data/shape_reference_status.json` freezes, per case and engine, `"OK"`
or the mismatching tensor names per category (`{"less_precise": ["y"]}`); a
comparison that raised is frozen as `{"error": ["<exception type>"]}`:

| Category | Meaning |
| --- | --- |
| `missing` | the reference expects information, the engine infers nothing |
| `extra` | the engine infers something where the reference expects nothing |
| `type` | tensor vs. sequence differs |
| `dtype` | element type differs |
| `rank` | rank differs, or only one side knows the rank |
| `conflict` | different concrete dimensions |
| `less_precise` | the engine has an unknown where the reference has a value or a name |
| `more_precise` | the engine knows more than the reference |
| `naming` | the same unknown in the reference is not the same unknown in the result |

## Provenance

The initial files were seeded from three sources, per tensor:

1. the shape inference export of
   [emx-onnx-cgen](https://github.com/emmtrix/emx-onnx-cgen)
   (`Compiler.shape_inference_report`, `--shape-inference-json`) on the probe
   model;
2. the OTSL numerical engine, for tensors cgen does not infer and for the
   names of unknown dimensions;
3. the actual shapes from running the test with `onnx.reference.ReferenceEvaluator`:
   a concrete dimension that disagrees with the runtime shape was not taken.
   This removed the upper bounds cgen uses for data-dependent outputs, and it
   decided every case where cgen and OTSL disagreed.

The `Unique` references were then written by hand: the unique count is one
shared unknown (`unique_count`), and `inverse_indices` has the static length
of the input along the axis.
