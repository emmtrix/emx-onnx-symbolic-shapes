# C Style for otsl-c

This note describes the style used by handwritten C code in `otsl-c`.
Generated protobuf files, vendored `protobuf-c` files, and generated OTSL rule
headers keep their own style and should not be reformatted for consistency.

## Formatting

- Use C11, as configured by `CMakeLists.txt`.
- Indent with 4 spaces. Do not use tabs in handwritten `otsl-c` code.
- Put opening braces on the same line for functions, structs, enums, and control
  flow:

```c
static int otsl_example(OtslValue *value) {
    if (value == 0) {
        return 0;
    }
    return 1;
}
```

- Keep one blank line between top-level declarations and between logical blocks.
- Wrap long function signatures and conditions by aligning continuation lines
  under the previous line's argument list.
- Prefer compact, local declarations. Declare loop indices inside `for` loops
  when possible; use a separate declaration only when the variable is shared
  across a larger block.

## Naming

- Public API names use the `otsl_` prefix and public types use `Otsl`:
  `otsl_model_create`, `OtslInferenceResult`.
- Internal helpers also use the `otsl_` prefix and are `static`.
- Enum constants are uppercase with an `OTSL_` prefix:
  `OTSL_DIMENSION_UNKNOWN`.
- Generated-rule helpers use the longer generated naming scheme from the rule
  generator; keep those names deterministic and derived from the OTSL spec.

## Data and Ownership

- Use explicit structs for small data models instead of opaque `void *` state.
- Pass `OtslAllocator *` through code that allocates or frees memory. Avoid
  hidden ownership and avoid mixing allocator-owned memory with plain
  `malloc`/`free` in library code.
- Initialize structs deliberately before use and provide matching cleanup paths
  for owned fields.
- Represent optional information explicitly, for example with `has_shape` or
  `has_elem_type`, instead of relying on sentinel values alone.

## Error Handling

- Library helpers generally return `int`, where `1` means success and `0` means
  failure or "could not infer".
- Use early returns for invalid inputs, missing allocator hooks, and allocation
  failures.
- Preserve OTSL's partial-inference semantics: missing shape information should
  normally become unknown output information, not a hard failure.
- Constraint or model errors should stay separate from result construction.

## Comments

- Use short block comments to label major sections, such as `/* String helpers */`.
- Add comments only when they explain a non-obvious invariant, generated-code
  boundary, or inference choice. Avoid comments that restate the code.

## Boundaries

- Keep ONNX operator semantics in generated OTSL rule code or generic
  operator-agnostic primitives. Do not add handwritten `op_type` special cases
  to the engine.
- Keep the public header minimal: expose the API surface and data types needed
  by callers, and leave implementation details in `otsl-c.c`.
