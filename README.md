# emx-onnx-symbolic-shapes

Reference implementation for **OTSL - ONNX Type and Shape Language**, a declarative DSL for specifying shape inference rules for ONNX operators.

## Overview

This repository serves as the canonical reference implementation accompanying the OTSL RFC.
The goal is to provide portable, deterministic inference engines that can:

- parse OTSL shape rule definitions
- propagate symbolic shapes through ONNX computation graphs
- validate shape constraints
- support partial / symbolic shape inference

## RFC

The full specification is available in [`docs/rfc-otsl.md`](docs/rfc-otsl.md).

## Usage

```python
import onnx
import otsl

model = otsl.infer_shapes(onnx.load("model.onnx"))
```

`otsl.infer_shapes(model)` replaces `onnx.shape_inference.infer_shapes(model)` (without its keyword arguments). It runs the reference engine, the sympy engine, which keeps dimension expressions such as `N + 1` or `floor(H/2)` as `dim_param`. The numerical engine (`otsl.numerical_engine.infer_shapes`) evaluates the same specs without dimension expressions. Install with `pip install -e ".[engines]"`.

## Status

Early draft / prototype stage. See the RFC for design details and open questions.

The generated engine status page is available at [`docs/test-engine-status.md`](docs/test-engine-status.md).

## Contributing

Contributions, feedback, and prototype implementations in Python, C++, or Rust are welcome.
Please open an issue or pull request and reference the relevant RFC section.
