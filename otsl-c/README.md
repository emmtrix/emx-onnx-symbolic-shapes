# OTSL C

This directory contains the scaffold for a C shape inference engine. The C
engine is intended to be generated from `../otsl/specs/*.otsl` eventually, but
generation is intentionally not implemented yet.

For now the project provides:

- `otsl_c`: a static library for ONNX model loading and shape-inference entry
  points.
- `otsl-c-test-runner`: a test executable that reads a `.onnx` model and emits
  JSON for graph output signatures. The JSON writer is test infrastructure, not
  part of the library API.

Build:

```sh
cmake -S otsl-c -B otsl-c/build
cmake --build otsl-c/build
```

Run:

```sh
otsl-c/build/otsl-c-test-runner path/to/model.onnx
```
