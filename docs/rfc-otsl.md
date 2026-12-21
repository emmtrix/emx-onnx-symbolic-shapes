# RFC: Declarative Type and Shape Rules for ONNX (OTSL)

## Status

Draft

## Authors

TBD

## Abstract

This document specifies a declarative domain-specific language (DSL) for ONNX type and shape inference called **ONNX Type and Shape Language (OTSL)**. OTSL is a normative representation of operator type and shape semantics. It is designed to be machine-readable, deterministic, and compatible with existing ONNX models, runtimes, and schema versioning rules.

The language core is intentionally small. OTSL contains only three statement forms:

- `require <predicate>`
- `let <name> = <expr>`
- `result <target> = <expr>`

Complex inference algorithms are expressed through **built-in functions**. Built-ins are normatively specified helper functions with fixed names, signatures, evaluation rules, and error conditions. This design keeps the DSL small, makes implementations easier to build, allows incremental migration from existing imperative ONNX inference code, and permits 100% of ONNX operators to be specified without introducing general computation into the language.

OTSL remains the human-readable authoring format. In this repository, the authoritative in-memory representation is the Python AST defined in `otsl.ast`.

---

## 1 Motivation

ONNX type and shape inference is currently defined primarily through imperative `TypeAndShapeInferenceFunction` implementations and helper routines such as `propagateShapeFromInputToOutput`. These implementations are useful, but they also have clear limitations:

- they are written as executable code rather than portable specifications
- they are difficult to analyze mechanically
- they are harder to validate for determinism and consistency
- they duplicate common logic across operators
- they make incremental tooling adoption more difficult

OTSL addresses these limitations by separating:

- a small declarative rule language used in operator schemas
- a normatively specified library of built-in helper functions used by those rules

This separation preserves the benefits of declarative specifications while accommodating the reality that many ONNX operators depend on non-trivial helper logic. Existing ONNX inference code can therefore be reused through built-ins instead of being translated immediately into a larger, more complex DSL.

The result is a specification system that:

- is deterministic
- supports symbolic dimension propagation
- supports partial inference
- remains compatible with current ONNX operator schemas
- permits incremental migration from imperative implementations
- allows all ONNX operators to be specified normatively

---

## 2 Goals

The proposed system must support:

1. symbolic dimension propagation
2. tensor element type propagation
3. constraints between dimensions and types
4. broadcast semantics
5. partial inference
6. attribute-driven inference behavior
7. reuse of existing ONNX helper logic through normative built-ins
8. specification coverage for 100% of ONNX operators
9. incremental migration from existing imperative inference functions

OTSL must remain:

- deterministic
- non-Turing-complete
- statically verifiable
- conservative when information is missing

---

## 3 Non-Goals

OTSL does not attempt to:

- describe full tensor computation semantics
- evaluate arbitrary runtime tensor values
- replace ONNX operator definitions or schema metadata
- introduce loops, recursion, or user-defined functions
- require immediate translation of every existing ONNX helper into primitive DSL syntax

---

## 4 Terminology

| Term | Meaning |
|------|---------|
| Rank | Number of tensor dimensions |
| Dim | Single tensor dimension term |
| Shape | Ordered list of dimensions |
| Type | Tensor element type |
| Predicate | Boolean constraint evaluated by `require` |
| Built-in | Normatively specified helper function used inside OTSL expressions |
| Shape-carrying input | Schema-designated integer tensor input whose abstract contents may be consumed by specific built-ins |

---

## 5 Type System

OTSL defines the following semantic domains.

### Rank

`rank(tensor)` is implemented as a non-negative integer derived from the known shape list of a tensor.

Example:

```
rank(A)
```

The current reference implementation does not carry a separate unknown-rank value. If a tensor shape is unavailable, expressions depending on rank usually cannot be evaluated and model-level inference degrades conservatively.

### Dim

A dimension term may be:

- a constant integer
- a direct input-derived dimension reference
- an expression over dimensions
- the unknown dimension marker `?`

Examples:

```
32
dim(A,0)
dim(A,0) + 5
?
```

OTSL uses the following dimension model.

| Kind | Notation | Meaning |
|------|----------|---------|
| known constant | `32` | exact non-negative runtime dimension |
| propagated dimension | `dim(A,0)` | symbolic dimension identified by an input or previously derived shape |
| expression | `dim(A,0) + 5` | deterministic term over dimensions |
| unknown | `?` | fresh unknown dimension term |

There is no `sym("N")` constructor. Symbolic relationships arise from repeated reuse of the same dimension term or `let` binding in a single evaluation.

The reference implementation also exposes `unknown_nonnegative()` as a built-in constructor for anonymous non-negative unknown dimensions. This is used by data-dependent operators such as `NonZero` and `Compress`, where the result is unknown but should not introduce a fresh symbolic name into the emitted ONNX shape. Where several outputs share one data-dependent extent, a spec binds a single `?` with `let` instead: `Unique` uses one name for the number of unique values in `Y`, `indices` and `counts`.

Each syntactic occurrence of `?` introduces a distinct fresh symbolic dimension variable at evaluation time.

Example:

```
[?, ?]
```

This shape introduces two independent dimension variables.

### Shape

A shape is an ordered list of dimensions.

Examples:

```
[]
[dim(A,0), dim(B,1)]
```

The relation between shape and rank is normative:

```
rank(T) = length(shape(T))
```

If `shape(T)` is known with length `k`, then `rank(T) = k`.

The current reference implementation does not synthesize an independent shape from a known rank. If no shape list is available for `T`, operations that depend on `shape(T)` or `rank(T)` usually cannot be evaluated and node-level inference degrades conservatively.

### Type

Type denotes a tensor element type.

Examples:

```
float
double
int64
type(A)
```

Type expressions may be compared and propagated.

Examples:

```
type(X)
type(X) == type(Y)
```

### Bool

Predicates are boolean-valued expressions used by `require` and conditional expressions.

Examples:

```
dim(A,0) == dim(B,0)
type(X) == type(Y)
```

### Type System Scope

OTSL directly models tensor shapes and tensor element types through `shape(...)`, `dim(...)`, `rank(...)`, and `type(...)`.

The reference implementation additionally supports full ONNX `TypeProto` values through the result field `output.onnx_type` and a small set of built-ins such as:

- `sequence_type(...)`
- `tensor_type(...)`, `wrap_sequence_type(...)`, `unwrap_sequence_type(...)`, `union_type(...)`
- `wrap_optional_type(...)`, `unwrap_optional_type(...)`
- `map_type(...)`, `map_value_type(...)`
- `if_output_types()`
- `loop_output_types([iterations])`
- `scan_output_types()`
- `sequence_map_output_types()`

The control-flow built-ins give a list of types, one per node output. A non-empty list is the result for all node outputs of a spec that declares a single output; an empty list (a node without a body), and a list in a spec with several outputs, infer nothing.

Composite ONNX types are therefore not structurally authorable in the core expression grammar, but they are part of the implemented language surface via these built-ins and result fields.

---

## 6 Core Syntax

An OTSL rule block is embedded in an operator schema. Inputs, outputs, attributes, and variadic families are supplied by the surrounding ONNX schema. The DSL itself contains only three statement forms:

```
require <predicate>
let <name> = <expr>
result <target> = <expr>
```

Example:

```
rules {
  inputs Xs[];
  outputs Y;
  attributes axis;

  result Y.shape = concat_shape(Xs, axis);
  result Y.type = type(Xs[0]);
}
```

A variadic output is declared as `outputs Ys[];` and must be the only output; it stands for every output of the node (section 7).

### Rule Block Conditions

A spec may consist of several rule blocks. A block may carry a condition between `rules` and `{`; it applies only to the nodes the condition holds for:

```
rules opset < 7 {
  ...
}

rules 7 <= opset < 13 {
  ...
}

rules opset >= 13 {
  ...
}
```

A condition compares a condition variable with an integer literal (`==`, `!=`, `<`, `<=`, `>`, `>=`, with the variable on either side) and combines such comparisons with `and` and `or`. A range is a chained comparison: `7 <= opset < 13` stands for `7 <= opset and opset < 13`; chaining is part of conditions only, not of expressions in statements. Parentheses group parts of a condition (`(7 <= opset < 10) or opset == 1`). The only condition variable is `opset`, the opset version the model imports (`opset_import`) for the domain of the node; a model that does not import that domain gets the block for the latest opset. A block without a condition applies to every node. No two blocks of a spec may apply to the same opset; the parser rejects overlapping blocks, so the block for a node is unambiguous. When no block applies, the node has no spec (section 19). Each block declares its own inputs, outputs and attributes. Conditions select a block before evaluation; they are not statements, so the three statement forms are unchanged. Further condition variables may be added later.

The core DSL does not include statement-level conditionals, shape-tensor declarations, or structural iteration constructs. These semantics are provided by expressions and built-ins.

---

## 7 Statements

### `require`

`require` declares a predicate that must hold for the operator invocation to be valid.

Examples:

```
require dim(A,1) == dim(B,0);
require type(X) == type(Y);
```

In the reference implementation, `require` is evaluated eagerly. A falsy result makes the current spec execution `invalid`. During model-level inference, a `require` whose predicate cannot be evaluated (for example because it reads the shape of an input whose shape is unknown) is skipped, since it can be neither confirmed nor refuted (section 12). A `require` should therefore only guard results that read the same values, so that those results fail as well when it cannot be decided.

### `let`

`let` binds an intermediate expression to a name.

Example:

```
let batch = broadcast(prefix(shape(A), 2), prefix(shape(B), 2));
```

`let` bindings are immutable and visible to later expressions in the same rule block.

### `result`

`result` assigns an expression to an output property.

Examples:

```
result Y.shape = [dim(A,0), dim(B,1)];
result Y.type = type(A);
```

The target must name an output field defined by the schema, such as `Y.shape` or `Y.type`. An element type is a `TensorProto.DataType` value; a string names one (`"FLOAT"`, `"int32"`), as the `to` attribute of `Cast` before opset 6 does. A string that names no data type fails the `result`.

An output with a `.shape` but without a `.type` result has the element type of the first input. `result Y.type = undefined;` leaves the type open instead; so does a `.type` result that cannot be evaluated. An open type keeps the one the model declares for the output in `value_info`, if any.

Conditional behavior is expressed inside expressions rather than through a separate statement form:

```
result Y.shape = if rank(X) == 0 then [] else shape(X);
```

There is no `when` statement.

For a variadic output (`outputs Ys[];`), `result Ys.shape` takes a list with one shape per node output, where an unknown entry leaves that output unshaped, and `result Ys.type` takes one element type for all node outputs or a list with one per output. A list with a different number of entries than the node has outputs makes spec execution `invalid` (the whole node is left uninferred); any other field is not supported for a variadic output, so such a result is not recorded. An output with an unknown shape but a known element type gets that element type. The training operators use this: `Adam`, `Adagrad` and `Momentum` take the shapes and types of the tensors they update, and `Gradient` those of the tensors named by `xs`:

```
rules {
  inputs Inputs[];
  outputs Outputs[];
  attributes xs, zs;

  let count = length(attribute("xs", []));
  require count >= 1;
  require length(Inputs) == count + length(attribute("zs", []));
  require output_count() == count;
  result Outputs.shape = subshape(Inputs, 0, count);
  result Outputs.type = subshape(type(Inputs), 0, count);
}
```

`result <output>.value` records the flattened contents of an output for later shape-carrying inputs (section 11). When its expression evaluates to unknown (for example `tensor_value(x)` of an input whose contents are not known), no value is recorded; this is not an error.

---

## 8 Expressions

OTSL expressions are first-order, side-effect-free terms. They may contain:

- literals
- input, output, attribute, and `let` references
- shape literals such as `[dim(A,0), 4]`
- arithmetic over dimensions
- comparisons and boolean combinations
- built-in function calls
- conditional expressions

Supported arithmetic over dimensions includes:

```
d1 + d2
d1 - d2
d1 * d2
floordiv(d1,d2)
```

When both operands are concrete, arithmetic uses ordinary integer semantics. When an operand is a symbolic dimension (for example `N`), the reference engine (the sympy engine) builds an exact expression term such as `N + 1` (see "Dimension Expressions in the Sympy Engine" below). With an anonymous unknown operand, and in the numerical engine also with a symbolic one, arithmetic only applies exact identities (`d + 0 = d`, `d - 0 = d`, `N - N = 0`, `d * 1 = d`, `d * 0 = 0`, `floordiv(d, 1) = d`) and otherwise yields an anonymous unknown dimension. The numerical engine never builds expression terms such as `N*3`. Built-ins that compute dimensions (for example `prod`, `tile_shape`, `concat_shape`, `resolve_reshape`, `conv_shape`, `pool_shape`) use the same arithmetic, so in the numerical engine the identities can still give an exact result (`concat_shape` of a single input keeps its name, `Conv` with `SAME` padding and stride 1 keeps the spatial name, `Reshape` of `[N, 1]` to `[-1]` gives `N`). In the numerical engine an ordering (`<`, `>`, `<=`, `>=`) with a name is only decided between a name and itself (`N >= N` holds, `N < N` does not); any other ordering with a name, also between two different names, raises a `TypeError` (sections 13 and 17). Strings that are not dimensions (attribute strings) are not ordered either.

Conditional behavior is expressed with:

```
if condition then expr1 else expr2
```

The reference implementation evaluates `if` eagerly using the runtime truthiness of the condition value. In practice this is primarily used with ONNX attributes such as `transA`, `transB`, `keepdims`, or similar `0`/`1` flags.

The DSL does not include:

- `when`
- `shape_tensors`
- `map`
- `range`
- set membership syntax such as `in { ... }`
- optional input declarations such as `B?`

Structural iteration must be expressed through built-ins. This keeps the language small and shifts complex, reusable algorithms into normatively specified helper functions.

Expressions that observe tensor shape and rank obey the following rules:

1. `rank(T)` is implemented as `len(shape(T))`.
2. `shape(T)` is available only when the reference engine has a concrete or partially known shape list for `T`.
3. If no shape is available for `T`, expression evaluation typically cannot proceed and model-level inference degrades conservatively by skipping inference for the current node.

The built-in `dim(tensor,index)` obeys the following rules:

1. Negative indices are normalized against the concrete known rank of the supplied shape.
2. If the normalized index is out of bounds, the call is `invalid`.
3. If the tensor shape is unavailable, evaluation typically fails for the current node and model-level inference degrades conservatively.

### Dimension Expression Canonicalization

The current reference implementation does not perform a separate global canonicalization or symbolic normalization pass. Expressions are evaluated eagerly to Python values, symbolic unknown names, ONNX `TypeProto` instances, or shape lists. In the sympy engine, a dimension expression is kept in the canonical form sympy gives it when it is built.

### Dimension Expressions in the Sympy Engine

The sympy engine (`otsl/sympy_engine.py`) evaluates the same specs with a dimension algebra (section 21) that keeps symbolic terms:

- A dimension name is a sympy symbol for a non-negative integer. Arithmetic on names builds an exact term: `dim(X,0) + 1` is `N + 1`, `dim(X,0) * 3` is `3*N`, `floordiv(dim(X,0), 2)` is `floor(N/2)`, and `N - N` is `0`. Arithmetic with an anonymous unknown follows the identities above.
- Built-ins that compute dimensions use the same arithmetic and produce expressions too: `prod`, `tile_shape`, `concat_shape` (the sum along the axis), `conv_shape`, `convtranspose_shape` and `pool_shape` (the output size of each spatial axis, e.g. `floor(H/2)` for a 2x2 pooling with stride 2), `resolve_reshape` (a `-1` is the input element count divided by the other target dimensions, `[N, 3, 4]` to `[0, -1]` gives `12`) and `resize_shape` with a whole scale (`2*H`). A sliding-window size is clamped at 0 only when it is a known integer; an expression assumes a valid model. With `ceil_mode`, a size whose last window may start inside the end padding is unknown unless sympy decides it. The remaining built-ins (for example `slice_shape` and `split_shapes` on a symbolic axis) still yield an anonymous unknown for symbolic inputs.
- An expression is written to ONNX as a `dim_param` in sympy's printed form (`N + 1`, `2*N`, `floor(N/2)`, `Max(M, N)`). A `dim_param` read from a model is parsed as an expression only if it is exactly the printed form of an integer-valued expression over names; any other text (`batch-size`, `N+1`, `3`) is one opaque name and keeps its spelling. The parser accepts integers, names, `+`, `-`, `*`, `/`, `**` on an expression with a name and a small integer exponent, parentheses and the functions `floor`, `ceiling`, `Max`, `Min` and `Mod`; it never evaluates code. A `dim_param` longer than 256 characters is always an opaque name.
- `==` and `!=` compare structurally after canonicalization; two dimensions are also equal when their difference expands to `0`. An equality that is not decided (`N == 3`) is false, as in the numerical engine. Lists are compared element by element.
- `<`, `>`, `<=` and `>=` with a name are decided by sympy under the assumption that every name is a non-negative integer (`N + 1 > N` and `N >= 0` hold, `N < 0` does not). An ordering that is not decided (`N > 2`) raises a `TypeError`, like a name compared with `<` in the numerical engine, so at model level the statement is skipped (sections 12, 13 and 17).

---

## 9 Built-in Functions

### Overview

The OTSL surface language is intentionally minimal. Most operator-specific behavior therefore lives in built-ins.

The current reference implementation ships a fixed built-in library in `otsl.numerical_engine`, which the sympy engine (`otsl.sympy_engine`) shares. These built-ins fall into five rough groups:

- core shape helpers such as `shape`, `dim`, `rank`, `dim_known` (whether a dimension value is a concrete integer, e.g. before comparing it), `prefix`, `suffix`, `concat`, `subshape(list, start, end[, step])`, `broadcast`, `broadcast_all` (multidirectional broadcast of a whole variadic input family, e.g. `Sum`, `Max`, `Min`, `Mean`), and `normalize_axis`. With a positive `step`, `subshape` takes every `step`-th element, e.g. the operands of `QLinearConcat`, each followed by its scale and zero point. `subshape`, `concat` and `length` also slice, join and count other lists, such as the shapes of a variadic input family or the element types `type(Xs)` gives for one. Broadcasting a known dimension other than 1 against a symbolic or unknown one yields the known dimension, since the other must be 1 or equal to it.
- shape-input helpers such as `shape_value`, `known_value`, `value_known`, `input_present`, `tensor_value`, `resolve_reshape`, `slice_shape`, `resize_shape`, `split_shapes`, and `pad_shape`
- value helpers for `result <output>.value` rules: `elementwise_values(op, values, shapes)` applies an element-wise operation (`neg`, `abs`, `not`, `and`, `or`, `xor`, `equal`, `less`, `less_or_equal`, `greater`, `greater_or_equal`, `mod`, `fmod`, `where`, `add`, `sub`, `mul`, `div`, `max`, `min`) to operand contents broadcast by their static shapes; integer `div` truncates toward zero, and `max` and `min` take any number of operands. `range_values(start, limit, delta)` enumerates a `Range`; `cast_values(value, to)` converts contents to the element type `to` (integers truncate toward zero, an element outside the integer type's range or a target type other than an integer type, `float`, `double` or `bool` gives unknown); `fill_values(shape, element)` is a tensor of `shape` filled with `element`; `gather_values(value, shape, indices, axis)`, `slice_values(value, shape, starts, ends, axes, steps)` and `concat_values(values, shapes, axis)` select and join contents along an axis like `Gather`, `Slice` and `Concat`, given the static shapes of the operands. `equal` and `where` also accept dimension names as elements, and `add`, `sub` and `mul` also dimension names and unknown elements, with the dimension arithmetic of section 8 (see section 11); `cast_values` keeps dimension names and unknown elements for integer and floating-point targets, and `gather_values`, `slice_values` and `concat_values` move them. All value helpers return unknown instead of failing when an operand is unknown, an element is not a concrete number (or an undecidable dimension name), a shape is not fully known, an index or axis is out of range, the operation fails on the elements (e.g. a division by zero), or the result has more than 64 elements
- type and attribute helpers such as `type`, `attribute`, `input_type`, `attribute_value_type`, `attribute_value_shape`, and `attribute_values` (`attribute` gives a full type for a `TYPE_PROTO` attribute); `sum(values)` and `prod(values)` add and multiply a list of dimensions; `maximum(values)` gives the largest element of a non-empty list of dimensions, compared with the dimension algebra (in the sympy engine `maximum([P, P + S])` is `P + S`); it is unknown when an element is unknown or no element is decided to be the largest. Examples: the width of `TfIdfVectorizer` from `ngram_indexes`, the cache length of `GroupQueryAttention`. `minimum(values)` is its counterpart for the smallest element
- composite-type helpers such as `sequence_type`, `sequence_elem_shape`, `sequence_elem_type`, `unwrap_optional_type`, `if_output_types`, `loop_output_types`, `scan_output_types`, and `sequence_map_output_types`. `sequence_elem_shape` fails when the element shape is unknown (not even its rank), instead of claiming a scalar. Full types (`full_type(x)`) are combined with `tensor_type(elem_type)` (a tensor type without shape), `wrap_sequence_type(t)` and `unwrap_sequence_type(t)` (to and from a sequence of `t`; wrapping fails beyond 16 nested sequence, optional and map types, since protobuf cannot read arbitrarily deep messages), `wrap_optional_type(t)` (an optional of `t`, with the same limit), and `union_type(a, b)` (a type holding values of both: dimensions both agree on are kept, any other dimension or the rank becomes unknown); they give an unknown type when an argument is unknown. For a variadic input `full_type(xs)` is the list of the types of its members, and `union_type(types)` the union of such a list, in which an unknown type only makes the shape unknown. The elements of a sequence may differ in a dimension that is not known. A generated name (`unk__N`, from `?`) in the element type therefore does not make them equal: `unwrap_sequence_type`, `sequence_elem_shape` and the body inputs of `SequenceMap` read it as unknown. An unknown `onnx_type` result is not recorded. `map_type(key_type, value_type)` is a map to scalar tensors, given by two element types, and `map_value_type(x, default)` the element type of the values of a map input. `sequence_map_output_types()` infers the `SequenceMap` body once with the element type of each sequence input and the type of each tensor input, and returns a sequence of each body output type (with the nesting limit of `wrap_sequence_type`); a dimension name the body introduces becomes unknown, since it may differ from element to element. During model-level inference these built-ins infer the control-flow bodies themselves, in the scope of the node: a body sees what is known about the values of the enclosing graphs, its own inputs and initializers shadow outer names, its inputs get the types the operator gives them, nodes without a spec are skipped, and the inferred types are written into the body. When a spec runs on its own, the declared body output types are used instead. `if_output_types()` infers both branches and returns the union of their output types: dimensions both branches agree on are kept, anything else (a dimension, the rank) becomes unknown. `loop_output_types([iterations])` infers the body with an `int64` and a `bool` scalar for the iteration number and condition and the carried input types; since a carried tensor may change its shape between iterations, every carried dimension the body changes is made unknown and the body is inferred again until the carried types are stable (after 16 rounds all carried shapes become unknown). Loop-carried outputs take that stable type (an optional or sequence carried value: the body output type merged with the carried input type), and scan outputs get *iterations* prepended to the body output shape (a body output without a known rank stays unshaped). Without *iterations*, the count is one fresh `unk__N` name shared by all scan outputs of the node, issued only when a scan output has a known rank. The `Loop` spec passes `0` when the loop cannot start (a known `M <= 0` or a false initial `cond`), the value of `M` (which may be a dimension name) for a plain for loop (`M` known and no `cond` input, so the body condition is ignored), and omits *iterations* otherwise. `scan_output_types()` gives the `Scan` outputs; the body is inferred with the state types and one slice of each scan input (the scan axis removed; Scan-8 also removes the batch axis). State outputs take the body output type merged with the initial state type, and scan outputs insert the sequence length at `scan_output_axes[k]` (default 0, negative counted from the end of the output rank) of the body output shape. The sequence length is dimension `scan_input_axes[j]` (default 0) of the scan inputs; a known integer from any scan input wins over a name, a name over an unknown. Scan-8 (recognized by one node input more than the body has inputs: the leading `sequence_lens`) scans axis 1 and prepends the batch dimension to every output

Built-ins may be implemented either as pure argument-to-value functions or as environment-aware helpers that inspect known input types, ONNX attributes, or graph substructures.

### Current Contract

For the current reference implementation:

- built-in names are fixed by the dispatch tables in the engines
- a built-in either returns a runtime value or raises an exception
- exceptions are treated as spec execution failure for the current node
- model-level inference catches a bounded set of node-local failures and degrades conservatively

This RFC documents the current shipped language surface, not a separate symbolic calculus beyond what the implementation executes today.

### Operator-specific Built-ins

Many operators are intentionally specified as thin wrappers around reusable helper built-ins. Examples currently shipped in the reference implementation include:

- `conv_shape`
- `convtranspose_shape`
- `pool_shape`
- `global_pool_shape`
- `resize_shape` (including `keep_aspect_ratio_policy`)
- `einsum_shape` (explicit and implicit output, `...` ellipsis dimensions broadcast across inputs)
- `maxunpool_shape` (default output shape when `output_shape` is absent)
- `dft_shape` (`axis` and `dft_length` from inputs since opset 20, one-sided inverse transform)
- `col2im_shape`
- `range_output_shape`

---

## 10 Built-in Library Governance

Built-ins are part of the ONNX specification.

Built-in names must be globally unique within the OTSL built-in library.

In a future ONNX integration, built-ins should be versioned together with the operator schema or opset in which they are used. The current repository ships one active implementation per built-in name.

Operator-specific built-ins must use descriptive names tied to operator semantics.

Examples include:

- `conv_output_shape`
- `matmul_output_shape`
- `slice_output_shape`

New built-ins require ONNX specification review before becoming normative.

---

## 11 Shape-carrying Inputs and Abstract Integer Sequences

Some ONNX operators accept tensor inputs whose statically available integer contents control type or shape inference. OTSL does not expose a dedicated `shape_tensors` statement. Instead, the surrounding operator schema identifies which inputs are shape-carrying for the built-ins that require them.

Examples include:

- the `shape` input of `Reshape`
- the `starts`, `ends`, `axes`, and `steps` inputs of `Slice` when statically available
- the scale or size inputs of `Resize` when statically available

Built-ins that accept a `ShapeInput` or related schema-designated input consume only the abstract integer information already available to ONNX inference. They do not evaluate arbitrary runtime tensor computation.

Available sources of such information include:

- constant initializers
- constant-folded shape carriers already available to inference
- schema-defined attribute-to-input conversions already visible to the inference engine

If the required contents are unavailable, the built-in must produce a conservative unresolved result instead of becoming implementation-defined or reading arbitrary runtime values.

`shape_value(x)` returns the contents of `x` when they are known and `[]` when the optional input `x` is absent. For a provided input whose contents are unknown it returns one unknown element per element of `x`: a static shape `[3]` yields `[None, None, None]`, so built-ins still see the length of the value (for example the output rank of `Reshape`, `Expand` or `ConstantOfShape`) and treat each element as unknown. When the static shape of `x` is not fully known, or has more than 64 elements, the call fails and the node is left uninferred. The shape built-ins accept unknown elements and degrade the affected dimensions to unknown: `reduce_shape` with unknown axes keeps the rank under `keepdims` (dimensions of size 1 stay 1, the others become unknown) and fails without it; `slice_shape` and `pad_shape` make every dimension unknown when an axis is unknown, and otherwise only the dimensions whose parameters are unknown. Two exact cases keep a dimension name, since a name stands for a non-negative size: `slice_shape` keeps an axis whose size is not a known integer when it is sliced from 0 with step 1 up to an end that is the same name or `INT64_MAX`, and `range_output_shape(0, n, 1)` with a dimension name `n` has length `n`.

Specs that must tell an absent input from a provided one with unknown contents use:

- `input_present(x)`: whether the node provides the optional input `x`
- `value_known(x)`: whether the contents of `x` are known (false for an absent input)
- `known_value(x)`: the contents of `x`; the call fails when they are unknown, so the statements that depend on it are not inferred instead of being inferred from a wrong value
- `tensor_value(x)`: the contents of `x`, or unknown when they are not known; the call never fails

Values propagate between nodes through `result <output>.value` rules: `Shape` and `Size` record the dimensions they read; element-wise logic, comparison and arithmetic operators (`Neg`, `Abs`, `Not`, `And`, `Or`, `Xor`, `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual`, `Mod`, `Where`, `Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`), `Cast`, `ConstantOfShape`, `Gather`, `Slice`, `Concat` and `Range` record their result when their operands are known, and `Identity`, `Unsqueeze`, `Squeeze`, `Reshape` and `Flatten` pass their input contents on unchanged. Shape values may hold dimension names: `Equal` decides a name only against itself (true) and against negative numbers (false, a name is a non-negative size), `Where`, `Gather`, `Slice` and `Concat` move names, `Add`, `Sub` and `Mul` apply the dimension arithmetic of section 8, and `Cast` to an integer or floating-point type keeps them; all other value operations give no value for them. Constants and initializers with at most 64 elements also provide values. For a variadic input family `Xs[]`, `tensor_value(Xs)` is the list of the contents of its members, each unknown when not known.

For example, `Squeeze` removes every dimension of size 1 only when `axes` is absent (`squeeze_shape` with empty axes), and fails when one of those dimensions is unknown, because it may or may not be 1.

In a variadic input family, an input whose shape is unknown is bound as unknown (not as a rank-0 shape), so shape built-ins over the family fail rather than treating it as a scalar. Its element type is still bound when it is known.

---

## 12 Partial Inference

The reference implementation supports incomplete knowledge for both types and shapes, but does so with eager runtime values rather than a separate symbolic constraint solver.

Possible dimension forms include:

| Kind | Example |
|------|---------|
| known constant | `32` |
| symbolic unknown | `?` |
| anonymous unknown | `unknown_nonnegative()` |
| expression (not in the numerical engine) | `N + 1` |

The implementation distinguishes two common cases:

- `?` evaluates to a fresh symbolic dimension name such as `unk__0`; names are unique across the whole model and skip any `dim_param` the model or its subgraphs already use (in the sympy engine also every name inside an expression `dim_param` such as `unk__0 + 1`), so two independent `?` dimensions are never treated as equal. Names issued while evaluating a node whose spec execution fails, or a statement that fails on its own (see below), are released again, unless they were written into an inferred control-flow body. Consequently, comparing a value against `?` is always false for `==` and always true for `!=`; specs test for absent attributes via `attribute(name, default)` instead
- operator-specific built-ins may return anonymous unknown dimensions represented without a symbolic name

Missing information is handled conservatively:

- a built-in may return a shape containing anonymous unknown dimensions
- a node may omit output inference for some fields
- when two types of the same value are merged and no shape survives (neither has one, or their ranks differ), a known element type is still kept
- during model-level inference, a statement that fails with one of the node-local errors of section 17 fails on its own: a `require` that cannot be evaluated is skipped, a `result` is not recorded (its output field stays unknown), and a `let` makes every later statement that uses its name fail. The other results of the node are still recorded, so for example `result C.type = type(A)` gives the element type of an `Add` whose second input has no known shape. Only a falsy `require` or conflicting assignments to one output field (section 17) fail the whole node; then nothing is recorded for it. When a spec runs on its own, the first failing statement fails the execution
- an output whose shape is not known but whose element type is gets that element type

The current implementation does not perform global equality propagation from `require` into earlier or later expressions.

---

## 13 Immediate Predicate Evaluation

The reference implementation does not implement a separate global constraint-solving phase.

Instead:

1. expressions are evaluated eagerly in source order
2. `require` checks the resulting predicate value immediately
3. falsy predicates raise `ConstraintViolation`
4. truthy predicates allow evaluation to continue
5. during model-level inference, a predicate that cannot be evaluated is skipped (section 12); in the sympy engine this includes an ordering of dimension expressions that sympy cannot decide (section 8)

Successful `require` statements do not rewrite previously computed values, merge symbolic dimensions, or canonicalize expressions.

Built-in predicates such as `same_type`, `same_shape`, `compatible`, and `known` are not part of the currently shipped runtime unless explicitly implemented in the built-in dispatch tables.

---

## 14 Approximation for Data-dependent Operators

Some operators produce output shapes that depend on runtime tensor contents. OTSL must model these operators conservatively.

Example: `NonZero`.

```
rules {
  inputs X;
  outputs Y;

  result Y.shape = [rank(X), unknown_nonnegative()];
  result Y.type = int64;
}
```

This rule is valid because:

- the first output dimension is exactly the rank of `X`
- the second output dimension is data-dependent and therefore unknown
- the unknown dimension is still constrained to denote a non-negative extent

---

## 15 Example Specifications

### MatMul

```
rules {
  inputs A, B;
  outputs Y;

  let a = if rank(A) == 1 then concat([1], shape(A)) else shape(A);
  let b = if rank(B) == 1 then concat(shape(B), [1]) else shape(B);

  require dim(a,-1) == dim(b,-2);

  let batch = broadcast(prefix(a,-2), prefix(b,-2));
  let rows = if rank(A) == 1 then [] else [dim(a,-2)];
  let cols = if rank(B) == 1 then [] else [dim(b,-1)];

  result Y.shape = concat(batch, concat(rows, cols));
  result Y.type = type(A);
}
```

The shipped `MatMul` spec expresses the numpy `matmul` rule directly in the DSL: batch dimensions broadcast, and a 1-D operand is promoted to a matrix whose added dimension is removed from the result again.

### Concat

```
rules {
  inputs Xs[];
  outputs Y;
  attributes axis;

  # axis is required since opset 4 and 1 by default before.
  result Y.shape = concat_shape(Xs, attribute("axis", 1));
  result Y.type = type(Xs[0]);
}
```

`concat_shape` replaces structural iteration such as `map` and `range`. It adds the sizes along `axis`. The other axes have the same size in every input, so a known size there wins over a symbolic or unknown one (`[N, 4]` and `[3, 4]` along axis 1 give `[3, 8]`), and two different known sizes are an error.

### Reshape

```
rules {
  inputs data, shape_input;
  outputs reshaped;
  attributes allowzero;

  # The target shape is an input since opset 5 and an attribute before.
  let target = if input_present(shape_input) then shape_value(shape_input) else attribute("shape");
  let az = attribute("allowzero", 0);
  result reshaped.shape = resolve_reshape(shape(data), target, az);
  result reshaped.type = type(data);
}
```

`resolve_reshape` consumes the schema-designated shape-carrying input `shape_input` through `shape_value(...)`.

### NonZero

```
rules {
  inputs X;
  outputs Y;

  result Y.shape = [rank(X), unknown_nonnegative()];
  result Y.type = int64;
}
```

This example has no loops, no structural iteration, and no dedicated shape-tensor syntax.

---

## 16 Reference AST

For this repository, the authoritative in-memory representation is the Python AST defined in `otsl.ast`.

The current AST includes:

- top-level declarations: `InputDecl` and `ShapeSpec` (whose `variadic_output` flag marks an `outputs Ys[];` declaration and whose `condition` holds the block condition of section 6 as `BinOp` / `Identifier` / `NumberLit` nodes, with chained comparisons split into `and`, or `None`); a spec with several rule blocks is a list of `ShapeSpec` (`otsl.parser.parse_rules`)
- statement nodes: `RequireStmt`, `LetStmt`, `ResultStmt`
- expression nodes: `NumberLit`, `UnknownDim`, `Identifier`, `StringLit`, `BinOp`, `FuncCall`, `ShapeLiteral`, `IndexExpr`, `IfExpr`

The textual syntax is parsed by `otsl.parser` into this AST and then evaluated directly by the numerical and the sympy engine.

A model can embed the textual specs of its custom operators (section 19). Embedding an equivalent canonical AST into ONNX schema definitions is future work rather than current reference-implementation behavior.

---

## 17 Formal Evaluation Model

Evaluation of an OTSL rule block is deterministic and proceeds as follows:

0. Select the rule block whose condition holds for the node (section 6); without one, the node is skipped (section 19).
1. Bind the schema-declared inputs, outputs, attributes, variadic families, and any schema metadata referenced by built-ins.
2. Initialize the environment with the available input shapes, element types, full ONNX types, attribute values, and any shape-carrying tensor values already available to inference.
3. Evaluate statements in source order.
4. For each `let`, evaluate the right-hand side eagerly and bind the resulting Python value to the given name.
5. For each `require`, evaluate the predicate eagerly. If the result is falsy, spec execution is `invalid`.
6. Successful `require` statements do not create a later normalization or equality-propagation phase.
7. For each `result`, evaluate the right-hand side in the current environment and assign it to the target output field. If the node does not produce the target output (an absent optional output of a multi-output rule block), the statement is skipped without evaluating its right-hand side.
8. Multiple assignments to the same output field are permitted only if the assigned runtime values are identical; otherwise spec execution is `invalid`.
9. Built-in calls are evaluated according to their normative specifications. A built-in may:
   - return an exact value
   - return a symbolic unknown name or anonymous unknown dimension
   - determine that the invocation is `invalid` under its specified error conditions
10. There is no final normalization pass after all statements have been processed.
11. In the public graph inference API, node-local execution failures such as `ConstraintViolation`, `ValueError`, `TypeError`, `IndexError`, `KeyError`, `NameError`, `ZeroDivisionError`, or `AttributeError` are caught and treated as conservative degradation rather than aborting the whole model. They fail only the statement that raised them (section 12), except a `ConstraintViolation`, which skips inference for the whole node.

This algorithm defines the observable behavior of the current reference implementation.

---

## 18 Error Semantics

The current reference implementation distinguishes two layers:

- spec execution (`_execute_spec`) may either produce output field values or raise an exception such as `ConstraintViolation` or `ValueError`
- model-level inference (`infer_shapes`) catches a bounded set of node-local evaluation exceptions per statement and degrades conservatively by leaving the affected output fields unknown; a falsy `require` or conflicting assignments leave the whole node uninferred
- a node without a spec for its domain and `op_type`, or without a rule block for the opset its model imports, is not an error: model-level inference skips it (section 19)
- overlapping rule blocks and invalid block conditions are parse errors of the spec

The public API does not currently expose a separate `exact` / `symbolic` / `partial` / `unknown` status lattice.

---

## 19 Integration with ONNX

A future ONNX integration may attach OTSL rule specifications to `OpSchema` definitions.

In this repository, OTSL rules are consumed directly by the Python reference engines and by a C++ interpreter that runs them as the inference functions of onnx's own C++ shape inference ("Running Specs in onnx's C++ Inference" below); they are not embedded into ONNX schema metadata.

In this repository, specs are loaded from `otsl/specs` and keyed by operator domain and lowercase `op_type`: specs of the default ONNX domain (`""`, also spelled `ai.onnx`) are `otsl/specs/<op_type>.otsl`, specs of another domain are `otsl/specs/<domain>/<op_type>.otsl` (for example `otsl/specs/ai.onnx.ml/treeensemble.otsl`). A node gets the spec of its own domain only, so an operator of another domain never gets the spec of an ONNX operator with the same name. During model-level inference a node without a spec for its domain and `op_type` (a custom operator, a model-local function, an operator without a spec yet), or whose spec has no rule block for the opset the model imports (section 6), is skipped, as `onnx.shape_inference` skips operators it has no schema for: its outputs keep the types the model's `value_info` declares, and nodes behind it are inferred from those. The repository also ships specs for the operators of ONNX Runtime. In `otsl/specs/com.microsoft` are 115 of the 117 contrib operators of `com.microsoft`:

- attention: `Attention`, `MultiHeadAttention`, `GroupQueryAttention`, `QAttention`, `QOrderedAttention`, `PackedAttention`, `PackedMultiHeadAttention`, `PagedAttention`, `SparseAttention`, `LinearAttention`, `LongformerAttention`, `QOrderedLongformerAttention`, `DecoderAttention`, `DecoderMaskedSelfAttention`, `DecoderMaskedMultiHeadAttention`, `RotaryEmbedding`, `GemmaRotaryEmbedding`, `EmbedLayerNormalization`, `QEmbedLayerNormalization`, `RelativePositionBias`, `GatedRelativePositionBias`, `RemovePadding`, `RestorePadding`, `MoE`, `QMoE`, `AttnLSTM`;
- generation: `BeamSearch`, `WhisperBeamSearch`, `GreedySearch`, `Sampling`, `BifurcationDetector`;
- normalization and activations: `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`, `GroupNorm`, `SkipGroupNorm`, `Gelu`, `QuickGelu`, `FastGelu`, `BiasGelu`, `BiasAdd`, `BiasSplitGelu`, `BiasSoftmax`, `BiasDropout`, `BitmaskDropout`, `BitmaskBiasDropout`, `QOrderedGelu`, `QOrderedLayerNormalization`;
- fused and channels-last operators: `FusedConv`, `FusedGemm`, `FusedMatMul`, `FusedMatMulActivation`, `TransposeMatMul`, `GemmFastGelu`, `GemmFloat8`, `NhwcConv`, `NhwcFusedConv`, `NhwcMaxPool`, `ConvTransposeWithDynamicPads`, `MaxpoolWithMask`, `CausalConvWithState`, `SparseToDenseMatMul`;
- quantization: `MatMulNBits`, `MatMulNBitsMlp`, `MatMulNBitsQkv`, `MatMulBnb4`, `MatMulFpQ4`, `QOrderedMatMul`, `GatherBlockQuantized`, `DynamicQuantizeMatMul`, `DynamicQuantizeLSTM`, `MatMulIntegerToFloat`, `MatMulInteger16`, `MulInteger`, `QuantizeLinear`, `DequantizeLinear`, `QuantizeWithOrder`, `DequantizeWithOrder`, `QuantizeBFP`, `DequantizeBFP`, `QGemm`, `QLinearConcat`, `QLinearAdd`, `QLinearMul`, `QLinearSigmoid`, `QLinearLeakyRelu`, `QLinearSoftmax`, `QLinearWhere`, `QLinearConv`, `QLinearAveragePool`, `QLinearGlobalAveragePool`, `QLinearReduceMean`, `ReduceSumInteger`;
- tensor operators: `CDist`, `ComplexMul`, `ComplexMulConj`, `CropAndResize`, `DynamicTimeWarping`, `ExpandDims`, `GatherND`, `GridSample`, `Inverse`, `IsAllFinite`, `MurmurHash3`, `NGramRepeatBlock`, `Pad`, `Range`, `Rfft`, `Irfft`, `SampleOp`, `Tokenizer`, `TorchEmbedding`, `Trilu`, `UnfoldTensor`, `Unique`, `WordConvEmbedding`.

In the default domain are `SimplifiedLayerNormalization`, the operators onnx has dropped and ONNX Runtime keeps up to opset 9 (`Affine`, `Crop`, `DynamicSlice`, `GivenTensorFill`, `GRUUnit`, `ImageScaler`, `ParametricSoftplus`, `Scale`, `ScaledTanh`; their blocks have the condition `opset < 10`) and the placeholders of its TensorRT plugins (`DisentangledAttention_TRT`, `EfficientNMS_TRT`, `MultilevelCropAndResize_TRT`, `PyramidROIAlign_TRT`).

They follow the shapes ONNX Runtime produces when it runs the operator; where ONNX Runtime's own static inference assumes more than the node tells (the `GroupQueryAttention` cache length without the value of `total_sequence_length`), the spec leaves the dimension unknown. The element types that are not tied to an input stay open: the attention scores (`output_qk` of `GroupQueryAttention`, `qk` of `MultiHeadAttention` and `DecoderMaskedMultiHeadAttention`) are not inferred at all, `ReduceSumInteger` and `GivenTensorFill` without input give the shape only. Sizes that depend on tensor values (the token count of `RemovePadding`, the number of unique values of `Unique`, the longest string of `Tokenizer`) are unknown, as are sizes that only a subgraph tells (the vocabulary of `BeamSearch` without `vocab_size`), the shape of the bit mask of `BitmaskDropout`, which ONNX Runtime does not specify, and the rows of the sparse operand of `SparseToDenseMatMul`. `BeamSearch` and the other generation loops take their lengths from `max_length`, `num_beams` and `num_return_sequences` where the values are known. `EPContext` and `Snpe` have no spec, since their shapes are in the payload of the node, nor have the operators ONNX Runtime only inserts itself (`MemcpyFromHost`, `MemcpyToHost`, the domains `com.ms.internal.nhwc` and `com.microsoft.nchwc`); such nodes are skipped.

A spec is written for the latest opset; rule block conditions (section 6) give older opsets their own block where the node itself does not tell the versions apart: the `mask` output of `Dropout` has the type of the input in opsets 7 to 9 (`rules opset < 10`) and is `bool` since opset 10. Most older forms of an operator are covered in the one block, where the node itself tells them apart: an input that later opsets added is absent, so the spec takes the value from the attribute it replaced (`Split` before opset 13 and its `split` attribute, `TopK` before opset 10 and `k`, `Reshape` before opset 5 and `shape`, `Pad` before opset 11 and `pads` or, in opset 1, `paddings`, `Upsample` before opset 9 and `scales` or, in opset 1, `height_scale` and `width_scale`, `Squeeze`, `Unsqueeze` and the reductions and their `axes`); an attribute only older opsets define selects the older semantics (`broadcast` of the binary operators before opset 7, which aligns the second input with the first at the `axis` attribute, so the result has the shape of the first input and constant values are combined along that alignment; the `axis` input of `Tile` before opset 6, whose float `tiles` value leaves the tiled size unknown); a `Resize` with neither `scales` nor `sizes` is the opset-10 form, whose second input holds the scales; `Concat` before opset 4 concatenates along axis 1 by default.

If both an OTSL rule set and an imperative `TypeAndShapeInferenceFunction` are present for the same schema version, they must be semantically equivalent. The OTSL rule is the normative portable specification. The imperative function is an allowed implementation technique and backward-compatibility mechanism.

A runtime that does not interpret OTSL may:

- execute an existing imperative inference implementation
- use generated code derived from OTSL and built-ins
- perform no inference at all

Lack of OTSL support must not change ONNX model validity. It changes only the amount of inference the runtime can perform.


### Specs Embedded in a Model

A model can carry the specs of its custom operators, so that any consumer infers them without a spec library of its own. The spec of operator `op_type` of domain `domain` is an entry of `ModelProto.metadata_props` with the key `otsl/<domain>/<op_type>` and the OTSL source (one or more rule blocks, section 6) as its value, for example the key `otsl/com.example/Stack2`. The layout follows the spec files (`otsl/specs/<domain>/<op_type>.otsl`), and the `op_type` is matched case-insensitively like theirs. Specs of the standard ONNX domains (the default domain, `ai.onnx.ml`, `ai.onnx.preview.training`, `ai.onnx.training`) cannot be embedded: the bundled specs define their operators. For any other (domain, `op_type`) an embedded spec takes the place of a bundled one for the nodes of that model, and its block conditions test the opset the model imports for that domain. Model-level inference reads the embedded specs before inferring; an invalid entry (a malformed key, an operator of a standard ONNX domain, a source that does not parse or nests too deeply, a second entry for the same operator) is skipped with a warning, and the operator is treated as if it had no embedded spec. `otsl.embed_spec` stores a spec after parsing it, `otsl.remove_spec` removes one and `otsl.embedded_specs` reads them. Since OTSL is not Turing-complete and its evaluation runs no host code, a spec read from a model cannot execute code; its use of time and memory is not bounded (a built-in may build a list as long as a value of the spec says).

### Running Specs in onnx's C++ Inference

The C++ interpreter in `cpp/` shows that the specs work inside the ONNX C++ implementation itself. It parses OTSL (the grammar, block conditions and overlap check of section 6) and evaluates the statements with the evaluation model of section 17 and the numerical algebra (sections 5 and 8: integers, names, exact identities only), with the semantics of the Python numerical engine. `OtslSchemaRegistry` wraps onnx's schema registry: for an operator with a spec it hands out a copy of the operator's `OpSchema` whose `TypeAndShapeInferenceFunction` evaluates the rule block the node's opset selects on onnx's `InferenceContext`, and whose `PartialDataPropagationFunction` evaluates the same block on onnx's `DataPropagationContext` and records its `value` results. onnx's own `InferShapes` then runs the specs instead of its C++ inference functions; a custom operator onnx has no schema for gets a schema that carries only these functions, and the specs embedded in the model (above) take the place of bundled ones. The command line tool `otsl_infer` runs a model through it.

The interpreter maps the evaluation model onto onnx's interfaces:

- An input's shape, element type and presence come from the `InferenceContext`; its contents from a constant input (`getInputData`, at most 64 elements) or from what data propagation recorded (`getSymbolicInput`).
- onnx's data propagation stores a value as a list of dimensions, so only integer and boolean (as 0 and 1) values propagate between nodes; floating-point values (for example the `Range` of the window functions computed in `float`) do not.
- A falsy `require` fails the node through `fail_shape_inference`; a statement that fails to evaluate fails on its own (section 12).
- A fresh `?` dimension is written as a name unique within the model (`unk__otsl<N>`), so two outputs share it where the spec says so; an anonymous unknown dimension is written without value or name, and onnx then gives it a name of its own.
- A full type (`full_type`, `onnx_type` results) is converted from and to a `TypeProto`; sparse tensor and opaque types are only passed through. The names onnx gives to anonymous dimensions (`unk__<N>`) are generated names like those of `?`, also in the element type of a sequence (section 9).
- A control-flow body is inferred with onnx's own graph inferencer, which runs the specs again on the nodes of the body, in the scope of the node. A pass that only widens the shapes of `Loop` (section 9) infers a copy; the final pass writes into the body, as in the Python engines. Every pass starts from the propagated values known before the node, so a value found under the shapes of one pass reaches neither the next pass nor the nodes behind the node. A body output that no node of the body produces (a body input, an initializer or a value of an enclosing graph) gets the type of that value, which onnx leaves out. An output of the main graph that no node produces stays as declared, since onnx calls no inference function for it, while the Python engines give it the type of the value. On an implementation of `InferenceContext` other than onnx's the declared output types of a body are used.
- onnx makes the types of a graph visible in its bodies but not the contents of its initializers; the interpreter records them as propagated values (integers and booleans only).
- onnx merges an inferred type into the one the model declares. Where the two contradict each other the declared one stays and the node counts as failed, while the Python engines make the contradicting dimension unknown.

On the official ONNX backend tests (`tests/test_cpp_interpreter.py`) the interpreter reaches the result of the Python numerical engine except for the floating-point values and the names onnx gives to anonymous dimensions; these differences are frozen in `tests/data/cpp_interpreter_status.json`. The tests with symbolic dimensions (`tests/test_symbolic_dims.py`) run on it as well.

---

## 20 Migration from Imperative Inference Functions

Existing `TypeAndShapeInferenceFunction` implementations may be adopted incrementally by wrapping them as built-ins.

This migration strategy is normative and intentional:

- the DSL stays small
- existing inference code remains reusable
- operators can be specified incrementally instead of requiring a complete rewrite
- behavior remains aligned with current ONNX semantics during transition

Example migration:

Old ONNX schema implementation:

```cpp
TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
  // existing convolution inference logic
});
```

Refactored OTSL rule:

```
rules {
  inputs X, W;
  outputs Y;
  attributes auto_pad, dilations, group, kernel_shape, pads, strides;

  result Y.shape =
    conv_shape(shape(X), shape(W), kernel_shape, strides, pads, dilations, group, auto_pad);
  result Y.type = type(X);
}
```

`conv_shape` may be implemented by reusing existing imperative convolution inference logic, provided the built-in is documented with a fixed signature, deterministic evaluation rules, and explicit error conditions.

This approach allows operator coverage to grow immediately while leaving room for later decomposition of a built-in into smaller shared helpers when that is beneficial.

---

## 21 Reference Implementation Goals

A reference implementation should:

- parse the OTSL textual format
- represent the reference AST used by the implementation
- evaluate the three core statement forms
- implement the shipped built-in library
- propagate symbolic shapes and types
- support conservative partial inference
- validate eager predicate checks deterministically

The Python reference implementation evaluates dimensions through a *dimension algebra* (`otsl/dim_algebra.py`): it decides which values are concrete dimensions and which are names, how `dim_param` values and fresh `?` names are represented, how dimension arithmetic (`+`, `-`, `*`, `floordiv`) and the comparison operators evaluate, what counts as true in `require`, `if`, `and` and `or`, and how a dimension is read from and written back to ONNX. Two algebras are shipped:

- the numerical algebra (integers, names as strings, exact identities only; sections 5 and 8), used by the numerical engine;
- the sympy algebra (integers and sympy expressions over non-negative integer names; section 8, "Dimension Expressions in the Sympy Engine"), used by the sympy engine.

The engines share the evaluator, the built-ins and the specs. On concrete shapes they give the same results; on symbolic shapes the sympy engine can give an expression where the numerical engine gives an anonymous unknown dimension.

The sympy engine is the reference engine: `otsl.infer_shapes` runs it, and its results define the shipped behavior on symbolic shapes. The numerical engine (`otsl.numerical_engine.infer_shapes`) is a conservative variant that builds no dimension expressions; it shows what an implementation without a symbolic algebra can infer from the same specs.

Suitable implementation languages include:

- Python
- C++
- Rust

The C++ interpreter in `cpp/` (section 19, "Running Specs in onnx's C++ Inference") implements the numerical algebra; it is checked against the numerical engine on the official ONNX backend tests.

---

## 22 Backward Compatibility

This proposal does not modify ONNX graph semantics.

Existing ONNX models remain valid.

Existing runtimes may:

- ignore OTSL rules
- interpret OTSL directly
- lower OTSL to generated code
- continue using imperative inference implementations

Incremental migration through built-ins is explicitly compatible with current ONNX deployment practice.

---

## 23 Future Work

Possible future extensions include:

- richer built-in libraries shared across operator families
- interval reasoning for dimensions
- stronger automatic validation of built-in specifications
- mechanical equivalence checking between OTSL rules and legacy inference code
- integration with graph optimization tooling

Any future extension must preserve the determinism and minimal core syntax defined by this RFC.

---

## 24 Conclusion

OTSL defines a normative, declarative, machine-readable specification for ONNX type and shape inference.

By reducing the DSL to three statement forms and moving complex semantics into normatively specified built-ins, this RFC keeps the language small, enables incremental migration from existing ONNX inference code, and makes full operator coverage practical without sacrificing determinism or compatibility.
