"""Generate C functions directly from OTSL ASTs.

Each OTSL spec becomes a generated ``otsl_<op>`` function whose parameters
mirror the spec's inputs and outputs as ``OtslString`` value names.  The
generated dispatcher is the only ONNX-node-aware glue: it maps node inputs and
outputs to those generated function parameters.

If a spec uses a language primitive that is not implemented in the C runtime
yet, generation emits a dummy function for that operator.  The dummy function is
deterministic and performs no inference.
"""

from __future__ import annotations

import argparse
import keyword
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from otsl.ast import (
    BinOp,
    FuncCall,
    Identifier,
    IfExpr,
    IndexExpr,
    LetStmt,
    NumberLit,
    RequireStmt,
    ResultStmt,
    ShapeLiteral,
    ShapeSpec,
    StringLit,
    UnknownDim,
)
from otsl.loader import load_all_specs


@dataclass(frozen=True)
class GeneratedStatement:
    code: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


@dataclass(frozen=True)
class LetBinding:
    name: str
    value_kind: str
    c_name: str
    source_input_name: str | None = None


@dataclass(frozen=True)
class GeneratedFunction:
    op_type: str
    function_name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    supported: bool
    statements: tuple[GeneratedStatement, ...] = ()
    error: str | None = None


def _is_func_call(expr: object, name: str, arg_count: int) -> bool:
    return isinstance(expr, FuncCall) and expr.name == name and len(expr.args) == arg_count


def _compile_function(op_type: str, spec: ShapeSpec) -> GeneratedFunction:
    function_name = f"otsl_{_c_ident(op_type)}"
    inputs = tuple(input_decl.name for input_decl in spec.inputs)
    outputs = tuple(spec.outputs)

    try:
        statements = tuple(_compile_statements(spec))
        if not statements:
            raise NotImplementedError("no supported statements")
        return GeneratedFunction(
            op_type=op_type,
            function_name=function_name,
            inputs=inputs,
            outputs=outputs,
            supported=True,
            statements=statements,
        )
    except NotImplementedError as exc:
        return GeneratedFunction(
            op_type=op_type,
            function_name=function_name,
            inputs=inputs,
            outputs=outputs,
            supported=False,
            error=str(exc),
        )


def _compile_statements(spec: ShapeSpec) -> list[GeneratedStatement]:
    input_names = {input_decl.name for input_decl in spec.inputs}
    attribute_names = set(spec.attributes)
    variadic_starts = {
        input_decl.name: index
        for index, input_decl in enumerate(spec.inputs)
        if input_decl.variadic
    }
    output_names = set(spec.outputs)
    statements: list[GeneratedStatement] = []
    let_bindings: dict[str, LetBinding] = {}
    let_cleanups: list[GeneratedStatement] = []

    for stmt in spec.statements:
        if isinstance(stmt, LetStmt):
            let_stmt, cleanup_stmt, binding = _compile_let_stmt(
                stmt,
                let_bindings,
                attribute_names,
            )
            statements.append(let_stmt)
            let_cleanups.append(cleanup_stmt)
            let_bindings[stmt.name] = binding
            continue
        if isinstance(stmt, RequireStmt):
            continue
        if not isinstance(stmt, ResultStmt):
            raise NotImplementedError(f"unsupported statement {type(stmt).__name__}")
        if stmt.target not in output_names:
            raise NotImplementedError(f"unknown output {stmt.target!r}")
        statements.append(
            _compile_result_stmt(
                stmt,
                input_names,
                variadic_starts,
                let_bindings,
                attribute_names,
            )
        )

    statements.extend(reversed(let_cleanups))
    return statements


def _compile_let_stmt(
    stmt: LetStmt,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[GeneratedStatement, GeneratedStatement, LetBinding]:
    binding_prefix = f"let_{_c_ident(stmt.name)}"
    compiled = _compile_shape_value_expr(
        stmt.expr,
        binding_prefix,
        0,
        let_bindings,
        attribute_names,
    )
    if compiled is not None:
        lines, var_name, input_names, _ = compiled
        source_input_name = None
        if (
            _is_func_call(stmt.expr, "shape_value", 1)
            and isinstance(stmt.expr.args[0], Identifier)
        ):
            source_input_name = stmt.expr.args[0].name
        binding = LetBinding(stmt.name, "shape", var_name, source_input_name)
        code = "\n".join(f"    {line}" for line in lines)
        cleanup = GeneratedStatement(
            f"    otsl_shape_destroy(&{var_name}, value_map->allocator);",
            input_names=(),
            output_names=(),
        )
        return (
            GeneratedStatement(code, input_names=input_names, output_names=()),
            cleanup,
            binding,
        )

    dim_compiled = _compile_dimension_expr(
        stmt.expr,
        binding_prefix,
        0,
        let_bindings,
        attribute_names,
    )
    if dim_compiled is not None:
        lines, var_name, input_names, _ = dim_compiled
        binding = LetBinding(stmt.name, "dim", var_name)
        cleanup = GeneratedStatement(
            f"    otsl_dimension_destroy_contents(&{var_name}, value_map->allocator);",
            input_names=(),
            output_names=(),
        )
        return (
            GeneratedStatement(
                "\n".join(f"    {line}" for line in lines),
                input_names=input_names,
                output_names=(),
            ),
            cleanup,
            binding,
        )

    raise NotImplementedError(f"unsupported let {stmt.name!r}")


def _compile_result_stmt(
    stmt: ResultStmt,
    input_names: set[str],
    variadic_starts: dict[str, int],
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> GeneratedStatement:
    if stmt.field == "shape":
        if _is_func_call(stmt.expr, "split_shapes", 4):
            input_shape = _compile_shape_value_expr(
                stmt.expr.args[0], "expr", 0, let_bindings, attribute_names
            )
            axis = _compile_int_arg(
                stmt.expr.args[1], "expr", input_shape[3] if input_shape else 0,
                0, let_bindings, attribute_names
            )
            sizes = _compile_shape_value_expr(
                stmt.expr.args[2], "expr", axis[3] if axis else 0,
                let_bindings, attribute_names
            )
            count = _compile_int_arg(
                stmt.expr.args[3], "expr", sizes[3] if sizes else 0,
                0, let_bindings, attribute_names
            )
            if input_shape is None or axis is None or sizes is None or count is None:
                raise NotImplementedError(f"unsupported result {stmt.target}.{stmt.field}")
            input_lines, input_var, input_names, _ = input_shape
            axis_lines, axis_value, axis_inputs, _, axis_cleanup = axis
            sizes_lines, sizes_var, sizes_inputs, _ = sizes
            count_lines, count_value, count_inputs, _, count_cleanup = count
            code_lines = ["    {"]
            code_lines.extend(f"        {line}" for line in input_lines)
            code_lines.extend(f"        {line}" for line in axis_lines)
            code_lines.extend(f"        {line}" for line in sizes_lines)
            code_lines.extend(f"        {line}" for line in count_lines)
            code_lines.extend(
                [
                    "        if (!otsl_shapes_from_split_shapes(value_map, node, "
                    f"&{input_var}, {axis_value}, &{sizes_var}, {count_value})) {{",
                ]
            )
            for line in reversed(count_cleanup):
                code_lines.append(f"            {line}")
            code_lines.append(
                f"            otsl_shape_destroy(&{sizes_var}, value_map->allocator);"
            )
            for line in reversed(axis_cleanup):
                code_lines.append(f"            {line}")
            code_lines.append(
                f"            otsl_shape_destroy(&{input_var}, value_map->allocator);"
            )
            code_lines.extend(
                [
                    "            return 0;",
                    "        }",
                ]
            )
            code_lines.extend(f"        {line}" for line in count_cleanup)
            code_lines.append(
                f"        otsl_shape_destroy(&{sizes_var}, value_map->allocator);"
            )
            code_lines.extend(f"        {line}" for line in axis_cleanup)
            code_lines.append(
                f"        otsl_shape_destroy(&{input_var}, value_map->allocator);"
            )
            code_lines.append("    }")
            return GeneratedStatement(
                "\n".join(code_lines),
                input_names=tuple(dict.fromkeys(
                    (*input_names, *axis_inputs, *sizes_inputs, *count_inputs)
                )),
                output_names=(),
            )
        if (
            _is_func_call(stmt.expr, "concat_shape", 2)
            and isinstance(stmt.expr.args[0], Identifier)
        ):
            input_start = variadic_starts.get(stmt.expr.args[0].name)
            if input_start is not None:
                axis = _compile_int_arg(
                    stmt.expr.args[1], "expr", 0, 0, let_bindings, attribute_names
                )
                if axis is None:
                    raise NotImplementedError(f"unsupported result {stmt.target}.{stmt.field}")
                axis_lines, axis_value, axis_inputs, _, axis_cleanup = axis
                code_lines = ["    {"]
                code_lines.extend(f"        {line}" for line in axis_lines)
                code_lines.extend(
                    [
                        "        if (!otsl_shape_from_concat_variadic(value_map, "
                        f"{_output_var(stmt.target)}, node, {input_start}, {axis_value})) {{",
                    ]
                )
                code_lines.extend(f"            {line}" for line in axis_cleanup)
                code_lines.extend(
                    [
                        "            return 0;",
                        "        }",
                    ]
                )
                code_lines.extend(f"        {line}" for line in axis_cleanup)
                code_lines.append("    }")
                return GeneratedStatement(
                    "\n".join(code_lines),
                    input_names=axis_inputs,
                    output_names=(stmt.target,),
                )
        shape_expr = _compile_shape_value_expr(stmt.expr, "expr", 0, let_bindings, attribute_names)
        if shape_expr is not None:
            lines, var_name, expr_inputs, _ = shape_expr
            code_lines = ["    {"]
            code_lines.extend(f"        {line}" for line in lines)
            code_lines.extend(
                [
                    "        if (!otsl_shape_from_expression(value_map, "
                    f"{_output_var(stmt.target)}, &{var_name})) {{",
                    "            return 0;",
                    "        }",
                    f"        otsl_shape_destroy(&{var_name}, value_map->allocator);",
                    "    }",
                ]
            )
            return GeneratedStatement(
                "\n".join(code_lines),
                input_names=expr_inputs,
                output_names=(stmt.target,),
            )
    if stmt.field == "type":
        compiled = _compile_type_result_code(stmt.target, stmt.expr, attribute_names)
        if compiled is not None:
            code_lines, type_input_names = compiled
            if any(input_name not in input_names for input_name in type_input_names):
                raise NotImplementedError(f"unknown type input in {stmt.target}.{stmt.field}")
            return GeneratedStatement(
                "\n".join(f"    {line}" for line in code_lines),
                input_names=type_input_names,
                output_names=(stmt.target,),
            )
    if stmt.field == "value":
        shape_expr = _compile_shape_value_expr(stmt.expr, "expr", 0, let_bindings, attribute_names)
        if shape_expr is not None:
            lines, var_name, expr_inputs, _ = shape_expr
            code_lines = ["    {"]
            code_lines.extend(f"        {line}" for line in lines)
            code_lines.extend(
                [
                    "        if (!otsl_value_from_expression(value_map, "
                    f"{_output_var(stmt.target)}, &{var_name})) {{",
                    "            return 0;",
                    "        }",
                    f"        otsl_shape_destroy(&{var_name}, value_map->allocator);",
                    "    }",
                ]
            )
            return GeneratedStatement(
                "\n".join(code_lines),
                input_names=expr_inputs,
                output_names=(stmt.target,),
            )
    raise NotImplementedError(f"unsupported result {stmt.target}.{stmt.field}")


def _input_reference_name(expr: object) -> str | None:
    if isinstance(expr, Identifier):
        return expr.name
    if (
        isinstance(expr, IndexExpr)
        and isinstance(expr.obj, Identifier)
        and isinstance(expr.index, NumberLit)
        and expr.index.value == 0
    ):
        return expr.obj.name
    return None


def _identifier_names(args: Sequence[object]) -> tuple[str, ...] | None:
    names: list[str] = []
    for arg in args:
        if not isinstance(arg, Identifier):
            return None
        names.append(arg.name)
    return tuple(names)


def _compile_type_result_code(
    target: str,
    expr: object,
    attribute_names: set[str],
) -> tuple[list[str], tuple[str, ...]] | None:
    output = _output_var(target)
    if isinstance(expr, Identifier):
        elem_type = _builtin_type_identifier(expr.name)
        if elem_type is not None:
            return (
                [
                    "if (!otsl_result_type_from_element_type(value_map, "
                    f"{output}, {elem_type})) {{",
                    "    return 0;",
                    "}",
                ],
                (),
            )
        if expr.name not in attribute_names:
            return None
        return (
            [
                "if (!otsl_result_type_from_int_attribute(value_map, "
                f"{output}, node, {_c_string(expr.name)})) {{",
                "    return 0;",
                "}",
            ],
            (),
        )
    if _is_func_call(expr, "type", 1):
        input_name = _input_reference_name(expr.args[0])
        if input_name is not None:
            return (
                [
                    "if (!otsl_result_type_from_type(value_map, "
                    f"{output}, {_input_var(input_name)})) {{",
                    "    return 0;",
                    "}",
                ],
                (input_name,),
            )
    attr_expr = _attribute_int_expr(expr)
    if attr_expr is not None:
        attr_name, default_value = attr_expr
        return (
            [
                "if (!otsl_result_type_from_element_type(value_map, "
                f"{output}, (int32_t)otsl_generated_int_attribute_or_default("
                f"node, {_c_string(attr_name)}, {default_value}))) {{",
                "    return 0;",
                "}",
            ],
            (),
        )
    if (
        _is_func_call(expr, "input_type", 2)
        and isinstance(expr.args[0], StringLit)
        and isinstance(expr.args[1], Identifier)
    ):
        default_elem_type = _builtin_type_identifier(expr.args[1].name)
        if default_elem_type is not None:
            input_name = expr.args[0].value
            return (
                [
                    "if (!otsl_result_type_from_input_type_or_element_type(value_map, "
                    f"{output}, {_input_var(input_name)}, {default_elem_type})) {{",
                    "    return 0;",
                    "}",
                ],
                (input_name,),
            )
    if (
        _is_func_call(expr, "tensor_attribute_type", 2)
        and isinstance(expr.args[0], StringLit)
        and isinstance(expr.args[1], Identifier)
    ):
        default_elem_type = _builtin_type_identifier(expr.args[1].name)
        if default_elem_type is not None:
            attr_name = expr.args[0].value
            return (
                [
                    "if (!otsl_result_type_from_tensor_attribute_or_element_type("
                    f"value_map, {output}, node, {_c_string(attr_name)}, "
                    f"{default_elem_type})) {{",
                    "    return 0;",
                    "}",
                ],
                (),
            )
    if isinstance(expr, IfExpr):
        condition = None
        if (
            isinstance(expr.condition, BinOp)
            and expr.condition.op == "!="
            and isinstance(expr.condition.right, NumberLit)
        ):
            left_expr = expr.condition.left
            left = None
            if isinstance(left_expr, Identifier) and left_expr.name in attribute_names:
                left = (
                    "otsl_generated_int_attribute_or_default("
                    f"node, {_c_string(left_expr.name)}, 0)"
                )
            else:
                attr_expr = _attribute_int_expr(left_expr)
                if attr_expr is not None:
                    attr_name, default_value = attr_expr
                    left = (
                        "otsl_generated_int_attribute_or_default("
                        f"node, {_c_string(attr_name)}, {default_value})"
                    )
                elif isinstance(left_expr, NumberLit):
                    left = str(left_expr.value)
            if left is not None:
                condition = f"{left} != {expr.condition.right.value}"
        then_branch = _compile_type_result_code(target, expr.then_expr, attribute_names)
        else_branch = _compile_type_result_code(target, expr.else_expr, attribute_names)
        if condition is None or then_branch is None or else_branch is None:
            return None
        then_lines, then_inputs = then_branch
        else_lines, else_inputs = else_branch
        lines = [f"if ({condition}) {{"]
        lines.extend(f"    {line}" for line in then_lines)
        lines.append("} else {")
        lines.extend(f"    {line}" for line in else_lines)
        lines.append("}")
        input_names = tuple(dict.fromkeys((*then_inputs, *else_inputs)))
        return lines, input_names
    return None


def _attribute_int_expr(expr: object) -> tuple[str, int] | None:
    if (
        _is_func_call(expr, "attribute", 2)
        and isinstance(expr.args[0], StringLit)
        and isinstance(expr.args[1], NumberLit)
    ):
        return expr.args[0].value, expr.args[1].value
    return None


def _attribute_identifier_name(expr: object, attribute_names: set[str]) -> str | None:
    if isinstance(expr, Identifier) and expr.name in attribute_names:
        return expr.name
    return None


def _compile_dimension_expr(
    expr: object,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    var_name = f"{prefix}_{index}"
    if isinstance(expr, NumberLit):
        return (
            [
                f"OtslDimension {var_name};",
                f"otsl_dimension_set_value(&{var_name}, {expr.value});",
            ],
            var_name,
            (),
            index + 1,
        )
    if isinstance(expr, UnknownDim) or _is_func_call(expr, "unknown_nonnegative", 0):
        return (
            [
                f"OtslDimension {var_name};",
                f"otsl_dimension_set_unknown(&{var_name});",
            ],
            var_name,
            (),
            index + 1,
        )
    if isinstance(expr, Identifier):
        binding = let_bindings.get(expr.name)
        if binding is not None:
            if binding.value_kind != "dim":
                return None
            return (
                [
                    f"OtslDimension {var_name};",
                    f"if (!otsl_dimension_copy(&{var_name}, &{binding.c_name}, "
                    "value_map->allocator)) {",
                    "    return 0;",
                    "}",
                ],
                var_name,
                (),
                index + 1,
            )
        if expr.name not in attribute_names:
            return None
        return (
            [
                f"OtslDimension {var_name};",
                "otsl_dimension_set_value("
                f"&{var_name}, otsl_generated_int_attribute_or_default("
                f"node, {_c_string(expr.name)}, 0));",
            ],
            var_name,
            (),
            index + 1,
        )
    if isinstance(expr, IndexExpr) and isinstance(expr.index, NumberLit):
        shape = _compile_shape_value_expr(
            expr.obj,
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if shape is None:
            return None
        shape_lines, shape_var, shape_inputs, next_index = shape
        lines = list(shape_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"otsl_dimension_set_unknown(&{var_name});",
                f"if ({shape_var}.has_shape) {{",
                f"    int64_t dim_index = {expr.index.value};",
                f"    if (dim_index < 0) {{",
                f"        dim_index += (int64_t){shape_var}.rank;",
                "    }",
                f"    if (dim_index >= 0 && dim_index < (int64_t){shape_var}.rank &&",
                f"        !otsl_dimension_copy(&{var_name}, "
                f"&{shape_var}.dims[dim_index], value_map->allocator)) {{",
                f"        otsl_shape_destroy(&{shape_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "}",
                f"otsl_shape_destroy(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if _is_func_call(expr, "dim", 2):
        shape = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if shape is None:
            return None
        idx = _compile_dimension_expr(
            expr.args[1],
            prefix,
            shape[3],
            let_bindings,
            attribute_names,
        )
        if idx is None:
            return None
        shape_lines, shape_var, shape_inputs, next_index = shape
        idx_lines, idx_var, idx_inputs, next_index = idx
        lines = list(shape_lines)
        lines.extend(idx_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"otsl_dimension_set_unknown(&{var_name});",
                f"if ({shape_var}.has_shape && {idx_var}.kind == OTSL_DIMENSION_VALUE) {{",
                f"    int64_t dim_index = {idx_var}.value;",
                f"    if (dim_index < 0) {{",
                f"        dim_index += (int64_t){shape_var}.rank;",
                "    }",
                f"    if (dim_index >= 0 && dim_index < (int64_t){shape_var}.rank &&",
                f"        !otsl_dimension_copy(&{var_name}, "
                f"&{shape_var}.dims[dim_index], value_map->allocator)) {{",
                f"        otsl_dimension_destroy_contents(&{idx_var}, value_map->allocator);",
                f"        otsl_shape_destroy(&{shape_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "}",
                f"otsl_dimension_destroy_contents(&{idx_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{shape_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*shape_inputs, *idx_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "rank", 1):
        shape = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if shape is None:
            return None
        shape_lines, shape_var, shape_inputs, next_index = shape
        lines = list(shape_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"if ({shape_var}.has_shape) {{",
                f"    otsl_dimension_set_value(&{var_name}, (int64_t){shape_var}.rank);",
                "} else {",
                f"    otsl_dimension_set_unknown(&{var_name});",
                "}",
                f"otsl_shape_destroy(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if _is_func_call(expr, "attribute", 2):
        if not isinstance(expr.args[0], StringLit):
            return None
        default = _compile_dimension_expr(
            expr.args[1],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if default is None:
            return None
        default_lines, default_var, default_inputs, next_index = default
        lines = list(default_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"if ({default_var}.kind == OTSL_DIMENSION_VALUE) {{",
                "    otsl_dimension_set_value("
                f"&{var_name}, otsl_generated_int_attribute_or_default("
                f"node, {_c_string(expr.args[0].value)}, {default_var}.value));",
                "} else {",
                f"    otsl_dimension_set_unknown(&{var_name});",
                "}",
                f"otsl_dimension_destroy_contents(&{default_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, default_inputs, next_index
    if _is_func_call(expr, "floordiv", 2):
        return _compile_dimension_binary(
            expr.args[0],
            expr.args[1],
            "/",
            prefix,
            index,
            let_bindings,
            attribute_names,
        )
    if _is_func_call(expr, "prod", 1):
        shape = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if shape is None:
            return None
        shape_lines, shape_var, shape_inputs, next_index = shape
        known_var = f"{var_name}_known"
        value_var = f"{var_name}_value"
        index_var = f"{var_name}_i"
        lines = list(shape_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"int {known_var} = 1;",
                f"int64_t {value_var} = 1;",
                f"if (!{shape_var}.has_shape) {{",
                f"    {known_var} = 0;",
                "} else {",
                f"    size_t {index_var};",
                f"    for ({index_var} = 0; {index_var} < {shape_var}.rank; ++{index_var}) {{",
                f"        if ({shape_var}.dims[{index_var}].kind != OTSL_DIMENSION_VALUE) {{",
                f"            {known_var} = 0;",
                "            break;",
                "        }",
                f"        {value_var} *= {shape_var}.dims[{index_var}].value;",
                "    }",
                "}",
                f"if ({known_var}) {{",
                f"    otsl_dimension_set_value(&{var_name}, {value_var});",
                "} else {",
                f"    otsl_dimension_set_unknown(&{var_name});",
                "}",
                f"otsl_shape_destroy(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if _is_func_call(expr, "normalize_axis", 2):
        axis = _compile_dimension_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if axis is None:
            return None
        axis_lines, axis_var, axis_inputs, next_index = axis
        rank = _compile_dimension_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if rank is None:
            return None
        rank_lines, rank_var, rank_inputs, next_index = rank
        lines = list(axis_lines)
        lines.extend(rank_lines)
        lines.extend(
            [
                f"OtslDimension {var_name};",
                f"if ({axis_var}.kind == OTSL_DIMENSION_VALUE && "
                f"{rank_var}.kind == OTSL_DIMENSION_VALUE && {rank_var}.value > 0) {{",
                f"    int64_t axis_value = {axis_var}.value;",
                "    if (axis_value < 0) {",
                f"        axis_value += {rank_var}.value;",
                "    }",
                f"    if (axis_value >= 0 && axis_value < {rank_var}.value) {{",
                f"        otsl_dimension_set_value(&{var_name}, axis_value);",
                "    } else {",
                f"        otsl_dimension_set_unknown(&{var_name});",
                "    }",
                "} else {",
                f"    otsl_dimension_set_unknown(&{var_name});",
                "}",
                f"otsl_dimension_destroy_contents(&{rank_var}, value_map->allocator);",
                f"otsl_dimension_destroy_contents(&{axis_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*axis_inputs, *rank_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "output_count", 0):
        return (
            [
                f"OtslDimension {var_name};",
                f"otsl_dimension_set_value(&{var_name}, (int64_t)node->n_output);",
            ],
            var_name,
            (),
            index + 1,
        )
    if isinstance(expr, BinOp) and expr.op in {"+", "-", "*", "/"}:
        return _compile_dimension_binary(
            expr.left,
            expr.right,
            expr.op,
            prefix,
            index,
            let_bindings,
            attribute_names,
        )
    if isinstance(expr, IfExpr):
        condition = _compile_condition_expr(expr.condition, let_bindings, attribute_names)
        then_dim = _compile_dimension_expr(
            expr.then_expr,
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        else_dim = _compile_dimension_expr(
            expr.else_expr,
            prefix,
            then_dim[3] if then_dim else index + 1,
            let_bindings,
            attribute_names,
        )
        if condition is None or then_dim is None or else_dim is None:
            return None
        then_lines, then_var, then_inputs, next_index = then_dim
        else_lines, else_var, else_inputs, next_index = else_dim
        lines = [f"OtslDimension {var_name};"]
        lines.append(f"if ({condition}) {{")
        lines.extend(f"    {line}" for line in then_lines)
        lines.append(
            f"    if (!otsl_dimension_copy(&{var_name}, &{then_var}, "
            "value_map->allocator)) {"
        )
        lines.append(f"        otsl_dimension_destroy_contents(&{then_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_dimension_destroy_contents(&{then_var}, value_map->allocator);")
        lines.append("} else {")
        lines.extend(f"    {line}" for line in else_lines)
        lines.append(
            f"    if (!otsl_dimension_copy(&{var_name}, &{else_var}, "
            "value_map->allocator)) {"
        )
        lines.append(f"        otsl_dimension_destroy_contents(&{else_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_dimension_destroy_contents(&{else_var}, value_map->allocator);")
        lines.append("}")
        input_names = tuple(dict.fromkeys((*then_inputs, *else_inputs)))
        return lines, var_name, input_names, next_index
    return None


def _compile_dimension_binary(
    left_expr: object,
    right_expr: object,
    op: str,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    left = _compile_dimension_expr(
        left_expr,
        prefix,
        index + 1,
        let_bindings,
        attribute_names,
    )
    if left is None:
        return None
    left_lines, left_var, left_inputs, next_index = left
    right = _compile_dimension_expr(
        right_expr,
        prefix,
        next_index,
        let_bindings,
        attribute_names,
    )
    if right is None:
        return None
    right_lines, right_var, right_inputs, next_index = right
    var_name = f"{prefix}_{index}"
    c_op = "/" if op == "/" else op
    guard = (
        f"{left_var}.kind == OTSL_DIMENSION_VALUE && "
        f"{right_var}.kind == OTSL_DIMENSION_VALUE"
    )
    if op == "/":
        guard += f" && {right_var}.value != 0"
    lines = list(left_lines)
    lines.extend(right_lines)
    lines.extend(
        [
            f"OtslDimension {var_name};",
            f"if ({guard}) {{",
            f"    otsl_dimension_set_value(&{var_name}, {left_var}.value {c_op} {right_var}.value);",
            "} else {",
            f"    otsl_dimension_set_unknown(&{var_name});",
            "}",
            f"otsl_dimension_destroy_contents(&{right_var}, value_map->allocator);",
            f"otsl_dimension_destroy_contents(&{left_var}, value_map->allocator);",
        ]
    )
    input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
    return lines, var_name, input_names, next_index


def _compile_int_arg(
    expr: object,
    prefix: str,
    index: int,
    default_value: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int, list[str]] | None:
    if isinstance(expr, NumberLit):
        return [], str(expr.value), (), index, []
    attr_name = _attribute_identifier_name(expr, attribute_names)
    if attr_name is not None:
        return (
            [],
            f"otsl_generated_int_attribute_or_default(node, {_c_string(attr_name)}, {default_value})",
            (),
            index,
            [],
        )
    compiled = _compile_dimension_expr(expr, prefix, index, let_bindings, attribute_names)
    if compiled is None:
        return None
    lines, var_name, input_names, next_index = compiled
    value = (
        f"({var_name}.kind == OTSL_DIMENSION_VALUE ? "
        f"{var_name}.value : {default_value})"
    )
    cleanup = [f"otsl_dimension_destroy_contents(&{var_name}, value_map->allocator);"]
    return lines, value, input_names, next_index, cleanup


def _compile_condition_expr(
    expr: object,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> str | None:
    if isinstance(expr, BinOp) and expr.op == "and":
        left = _compile_condition_expr(expr.left, let_bindings, attribute_names)
        right = _compile_condition_expr(expr.right, let_bindings, attribute_names)
        if left is not None and right is not None:
            return f"({left} && {right})"
    if isinstance(expr, BinOp) and expr.op in {"==", "!="}:
        if (
            isinstance(expr.left, FuncCall)
            and expr.left.name == "rank"
            and len(expr.left.args) == 1
            and isinstance(expr.left.args[0], Identifier)
            and isinstance(expr.right, NumberLit)
        ):
            op = "" if expr.op == "==" else "!"
            return (
                f"{op}otsl_generated_rank_equals(value_map, "
                f"{_input_var(expr.left.args[0].name)}, {expr.right.value})"
            )
        if isinstance(expr.right, UnknownDim):
            left = _dimension_condition_operand(expr.left, let_bindings, attribute_names)
            if left is not None:
                op = "==" if expr.op == "==" else "!="
                return f"{left}.kind {op} OTSL_DIMENSION_UNKNOWN"
        if isinstance(expr.right, NumberLit):
            left = _dimension_condition_operand(expr.left, let_bindings, attribute_names)
            if left is not None:
                op = "==" if expr.op == "==" else "!="
                return f"({left}.kind == OTSL_DIMENSION_VALUE && {left}.value {op} {expr.right.value})"
        if isinstance(expr.left, Identifier) and isinstance(expr.right, ShapeLiteral) and not expr.right.dims:
            binding = let_bindings.get(expr.left.name)
            if binding is not None and binding.value_kind == "shape":
                op = "==" if expr.op == "==" else "!="
                return f"(!{binding.c_name}.has_shape || {binding.c_name}.rank {op} 0)"
    operand = _dimension_condition_operand(expr, let_bindings, attribute_names)
    if operand is not None:
        return f"({operand}.kind == OTSL_DIMENSION_VALUE && {operand}.value != 0)"
    return None


def _dimension_condition_operand(
    expr: object,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> str | None:
    if isinstance(expr, Identifier):
        binding = let_bindings.get(expr.name)
        if binding is not None and binding.value_kind == "dim":
            return binding.c_name
        if binding is None and expr.name in attribute_names:
            return (
                f"(OtslDimension){{OTSL_DIMENSION_VALUE, "
                f"otsl_generated_int_attribute_or_default(node, {_c_string(expr.name)}, 0), "
                "OTSL_STRING_NULL}"
            )
    return None


def _compile_shape_value_expr(
    expr: object,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    var_name = f"{prefix}_{index}"
    if isinstance(expr, Identifier):
        binding = let_bindings.get(expr.name)
        if binding is not None:
            if binding.value_kind != "shape":
                return None
            return (
                [
                    f"OtslInferredShape {var_name} = {{0}};",
                    f"if (!otsl_shape_copy_dims(&{var_name}, &{binding.c_name}, "
                    "value_map->allocator)) {",
                    "    return 0;",
                    "}",
                ],
                var_name,
                (),
                index + 1,
            )
        return (
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_shape(value_map, "
                f"{_input_var(expr.name)}, &{var_name})) {{",
                "    return 0;",
                "}",
            ],
            var_name,
            (expr.name,),
            index + 1,
        )
    if isinstance(expr, ShapeLiteral):
        next_index = index + 1
        lines = [f"OtslInferredShape {var_name} = {{0}};"]
        input_names: tuple[str, ...] = ()
        dim_vars: list[str] = []
        for dim in expr.dims:
            compiled = _compile_dimension_expr(
                dim, prefix, next_index, let_bindings, attribute_names
            )
            if compiled is None:
                return None
            dim_lines, dim_var, dim_inputs, next_index = compiled
            lines.extend(dim_lines)
            dim_vars.append(dim_var)
            input_names = tuple(dict.fromkeys((*input_names, *dim_inputs)))
        lines.extend(
            [
                f"if (!otsl_shape_prepare_dims(&{var_name}, {len(dim_vars)}, "
                "value_map->allocator)) {",
            ]
        )
        for dim_var in reversed(dim_vars):
            lines.append(
                f"    otsl_dimension_destroy_contents(&{dim_var}, value_map->allocator);"
            )
        lines.extend(["    return 0;", "}"])
        for i, dim_var in enumerate(dim_vars):
            lines.extend(
                [
                    f"if (!otsl_dimension_copy(&{var_name}.dims[{i}], &{dim_var}, "
                    "value_map->allocator)) {",
                ]
            )
            for cleanup_var in reversed(dim_vars):
                lines.append(
                    f"    otsl_dimension_destroy_contents(&{cleanup_var}, "
                    "value_map->allocator);"
                )
            lines.extend(
                [
                    f"    otsl_shape_destroy(&{var_name}, value_map->allocator);",
                    "    return 0;",
                    "}",
                ]
            )
        for dim_var in reversed(dim_vars):
            lines.append(f"otsl_dimension_destroy_contents(&{dim_var}, value_map->allocator);")
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "shape", 1):
        input_name = _input_reference_name(expr.args[0])
        if input_name is None:
            if isinstance(expr.args[0], Identifier):
                binding = let_bindings.get(expr.args[0].name)
                if binding is not None and binding.value_kind == "shape":
                    return (
                        [
                            f"OtslInferredShape {var_name} = {{0}};",
                            f"if (!otsl_shape_copy_dims(&{var_name}, &{binding.c_name}, "
                            "value_map->allocator)) {",
                            "    return 0;",
                            "}",
                        ],
                        var_name,
                        (),
                        index + 1,
                    )
            return None
        return (
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_shape(value_map, "
                f"{_input_var(input_name)}, &{var_name})) {{",
                "    return 0;",
                "}",
            ],
            var_name,
            (input_name,),
            index + 1,
        )
    if _is_func_call(expr, "shape_value", 1):
        input_name = _input_reference_name(expr.args[0])
        if input_name is None:
            return None
        return (
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_tensor_value(value_map, "
                f"{_input_var(input_name)}, &{var_name})) {{",
                "    return 0;",
                "}",
            ],
            var_name,
            (input_name,),
            index + 1,
        )
    if _is_func_call(expr, "attribute", 2):
        if not isinstance(expr.args[0], StringLit):
            return None
        default = _compile_shape_value_expr(
            expr.args[1],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if default is None:
            return None
        default_lines, default_var, default_inputs, next_index = default
        lines = list(default_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_ints_attribute_or_default(",
                f"    node, {_c_string(expr.args[0].value)}, &{default_var}, "
                f"&{var_name}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{default_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{default_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, default_inputs, next_index
    if isinstance(expr, IfExpr):
        condition = _compile_condition_expr(expr.condition, let_bindings, attribute_names)
        then_shape = _compile_shape_value_expr(
            expr.then_expr,
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        else_shape = _compile_shape_value_expr(
            expr.else_expr,
            prefix,
            then_shape[3] if then_shape is not None else index + 1,
            let_bindings,
            attribute_names,
        )
        if condition is None or then_shape is None or else_shape is None:
            return None
        then_lines, then_var, then_inputs, next_index = then_shape
        else_lines, else_var, else_inputs, next_index = else_shape
        lines = [f"OtslInferredShape {var_name} = {{0}};"]
        lines.append(f"if ({condition}) {{")
        lines.extend(f"    {line}" for line in then_lines)
        lines.append(
            f"    if (!otsl_shape_copy_dims(&{var_name}, &{then_var}, "
            "value_map->allocator)) {"
        )
        lines.append(f"        otsl_shape_destroy(&{then_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_shape_destroy(&{then_var}, value_map->allocator);")
        lines.append("} else {")
        lines.extend(f"    {line}" for line in else_lines)
        lines.append(
            f"    if (!otsl_shape_copy_dims(&{var_name}, &{else_var}, "
            "value_map->allocator)) {"
        )
        lines.append(f"        otsl_shape_destroy(&{else_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_shape_destroy(&{else_var}, value_map->allocator);")
        lines.append("}")
        input_names = tuple(dict.fromkeys((*then_inputs, *else_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "reverse_perm", 1):
        count = _compile_dimension_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if count is None:
            return None
        count_lines, count_var, count_inputs, next_index = count
        lines = list(count_lines)
        lines.extend(_generated_counted_shape_lines(var_name, count_var, "reverse"))
        return lines, var_name, count_inputs, next_index
    if _is_func_call(expr, "ones", 1):
        count = _compile_dimension_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if count is None:
            return None
        count_lines, count_var, count_inputs, next_index = count
        lines = list(count_lines)
        lines.extend(_generated_counted_shape_lines(var_name, count_var, "ones"))
        return lines, var_name, count_inputs, next_index
    if _is_func_call(expr, "iota", 1):
        count = _compile_dimension_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if count is None:
            return None
        count_lines, count_var, count_inputs, next_index = count
        lines = list(count_lines)
        lines.extend(_generated_counted_shape_lines(var_name, count_var, "iota"))
        return lines, var_name, count_inputs, next_index
    if _is_func_call(expr, "repeat", 2):
        value = _compile_dimension_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if value is None:
            return None
        value_lines, value_var, value_inputs, next_index = value
        count = _compile_dimension_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if count is None:
            return None
        count_lines, count_var, count_inputs, next_index = count
        lines = list(value_lines)
        lines.extend(count_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if ({count_var}.kind == OTSL_DIMENSION_VALUE && {count_var}.value >= 0) {{",
                f"    if (!otsl_shape_prepare_dims(&{var_name}, (size_t){count_var}.value, "
                "value_map->allocator)) {",
                f"        otsl_dimension_destroy_contents(&{count_var}, value_map->allocator);",
                f"        otsl_dimension_destroy_contents(&{value_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "    {",
                "        size_t repeat_i;",
                f"        for (repeat_i = 0; repeat_i < {var_name}.rank; ++repeat_i) {{",
                f"            if (!otsl_dimension_copy(&{var_name}.dims[repeat_i], "
                f"&{value_var}, value_map->allocator)) {{",
                f"                otsl_dimension_destroy_contents(&{count_var}, value_map->allocator);",
                f"                otsl_dimension_destroy_contents(&{value_var}, value_map->allocator);",
                f"                otsl_shape_destroy(&{var_name}, value_map->allocator);",
                "                return 0;",
                "            }",
                "        }",
                "    }",
                "}",
                f"otsl_dimension_destroy_contents(&{count_var}, value_map->allocator);",
                f"otsl_dimension_destroy_contents(&{value_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*value_inputs, *count_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "subshape", 3):
        return _compile_subshape_expr(expr, prefix, index, let_bindings, attribute_names)
    if _is_func_call(expr, "overlay", 3):
        return _compile_overlay_expr(expr, prefix, index, let_bindings, attribute_names)
    if _is_func_call(expr, "broadcast", 2):
        left = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if left is None:
            return None
        left_lines, left_var, left_inputs, next_index = left
        right = _compile_shape_value_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if right is None:
            return None
        right_lines, right_var, right_inputs, next_index = right
        lines = list(left_lines)
        lines.extend(right_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_broadcast("
                f"&{var_name}, &{left_var}, &{right_var}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "global_pool_shape", 1):
        arg = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        lines = list(arg_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_global_pool_shape("
                f"&{var_name}, &{arg_var}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "concat", 2):
        left = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if left is None:
            return None
        left_lines, left_var, left_inputs, next_index = left
        right = _compile_shape_value_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if right is None:
            return None
        right_lines, right_var, right_inputs, next_index = right
        lines = list(left_lines)
        lines.extend(right_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_concat("
                f"&{var_name}, &{left_var}, &{right_var}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "permute", 2):
        source = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if source is None:
            return None
        source_lines, source_var, source_inputs, next_index = source
        perm = _compile_shape_value_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if perm is None:
            return None
        perm_lines, perm_var, perm_inputs, next_index = perm
        lines = list(source_lines)
        lines.extend(perm_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if ({source_var}.has_shape && {perm_var}.has_shape) {{",
                f"    if (!otsl_shape_prepare_dims(&{var_name}, {perm_var}.rank, "
                "value_map->allocator)) {",
                f"        otsl_shape_destroy(&{perm_var}, value_map->allocator);",
                f"        otsl_shape_destroy(&{source_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "    {",
                "        size_t perm_i;",
                f"        for (perm_i = 0; perm_i < {perm_var}.rank; ++perm_i) {{",
                f"            if ({perm_var}.dims[perm_i].kind == OTSL_DIMENSION_VALUE) {{",
                f"                int64_t src_index = {perm_var}.dims[perm_i].value;",
                f"                if (src_index >= 0 && src_index < (int64_t){source_var}.rank &&",
                f"                    !otsl_dimension_copy(&{var_name}.dims[perm_i], "
                f"&{source_var}.dims[src_index], value_map->allocator)) {{",
                f"                    otsl_shape_destroy(&{perm_var}, value_map->allocator);",
                f"                    otsl_shape_destroy(&{source_var}, value_map->allocator);",
                f"                    otsl_shape_destroy(&{var_name}, value_map->allocator);",
                "                    return 0;",
                "                }",
                "            }",
                "        }",
                "    }",
                "}",
                f"otsl_shape_destroy(&{perm_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{source_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*source_inputs, *perm_inputs)))
        return lines, var_name, input_names, next_index
    if (
        _is_func_call(expr, "prefix", 2)
    ):
        arg = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        limit = _compile_dimension_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if limit is None:
            return None
        limit_lines, limit_var, limit_inputs, next_index = limit
        lines = list(arg_lines)
        lines.extend(limit_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if ({limit_var}.kind == OTSL_DIMENSION_VALUE && "
                "!otsl_expression_shape_from_prefix("
                f"&{var_name}, &{arg_var}, {limit_var}.value, value_map->allocator)) {{",
                f"    otsl_dimension_destroy_contents(&{limit_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_dimension_destroy_contents(&{limit_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *limit_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "suffix", 2):
        arg = _compile_shape_value_expr(
            expr.args[0],
            prefix,
            index + 1,
            let_bindings,
            attribute_names,
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        start = _compile_dimension_expr(
            expr.args[1],
            prefix,
            next_index,
            let_bindings,
            attribute_names,
        )
        if start is None:
            return None
        start_lines, start_var, start_inputs, next_index = start
        lines = list(arg_lines)
        lines.extend(start_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if ({start_var}.kind == OTSL_DIMENSION_VALUE && {arg_var}.has_shape) {{",
                f"    int64_t start_index = {start_var}.value;",
                f"    if (start_index < 0) {{",
                f"        start_index += (int64_t){arg_var}.rank;",
                "    }",
                "    if (start_index < 0) {",
                "        start_index = 0;",
                "    }",
                f"    if (start_index > (int64_t){arg_var}.rank) {{",
                f"        start_index = (int64_t){arg_var}.rank;",
                "    }",
                f"    if (!otsl_shape_prepare_dims(&{var_name}, "
                f"{arg_var}.rank - (size_t)start_index, value_map->allocator)) {{",
                f"        otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
                f"        otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "    {",
                "        size_t suffix_i;",
                f"        for (suffix_i = 0; suffix_i < {var_name}.rank; ++suffix_i) {{",
                f"            if (!otsl_dimension_copy(&{var_name}.dims[suffix_i], "
                f"&{arg_var}.dims[(size_t)start_index + suffix_i], "
                "value_map->allocator)) {",
                f"                otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
                f"                otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                f"                otsl_shape_destroy(&{var_name}, value_map->allocator);",
                "                return 0;",
                "            }",
                "        }",
                "    }",
                "}",
                f"otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *start_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "depthtospace_shape", 2) or _is_func_call(
        expr, "spacetodepth_shape", 2
    ):
        c_function = {
            "depthtospace_shape": "otsl_expression_shape_from_depthtospace_shape",
            "spacetodepth_shape": "otsl_expression_shape_from_spacetodepth_shape",
        }[expr.name]
        arg_expr = expr.args[0]
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        blocksize = _compile_int_arg(
            expr.args[1], prefix, next_index, 1, let_bindings, attribute_names
        )
        if blocksize is None:
            return None
        blocksize_lines, blocksize_value, blocksize_inputs, next_index, blocksize_cleanup = blocksize
        lines = list(arg_lines)
        lines.extend(blocksize_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if (!{c_function}(",
                f"    &{var_name}, &{arg_var},",
                f"    {blocksize_value},",
                "    value_map->allocator)) {",
                *(f"    {line}" for line in blocksize_cleanup),
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *blocksize_cleanup,
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *blocksize_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "reduce_shape", 3):
        arg_expr = expr.args[0]
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        axes = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if axes is None:
            return None
        axes_lines, axes_var, axes_inputs, next_index = axes
        keepdims_arg = _compile_int_arg(
            expr.args[2], prefix, next_index, 1, let_bindings, attribute_names
        )
        if keepdims_arg is None:
            return None
        keepdims_lines, keepdims_value, keepdims_inputs, next_index, keepdims_cleanup = keepdims_arg
        cleanup = [*keepdims_cleanup]
        lines = list(arg_lines)
        lines.extend(axes_lines)
        lines.extend(keepdims_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_reduce_axes_shape(",
                f"    &{var_name}, &{arg_var}, &{axes_var},",
                f"    {keepdims_value},",
                "    value_map->allocator)) {",
                *(f"    {line}" for line in cleanup),
                f"    otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *cleanup,
                f"otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *axes_inputs, *keepdims_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "squeeze_shape", 2) or _is_func_call(expr, "unsqueeze_shape", 2):
        c_function = {
            "squeeze_shape": "otsl_expression_shape_from_squeeze_shape",
            "unsqueeze_shape": "otsl_expression_shape_from_unsqueeze_shape",
        }[expr.name]
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        axes = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if axes is None:
            return None
        axes_lines, axes_var, axes_inputs, next_index = axes
        lines = list(arg_lines)
        lines.extend(axes_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if (!{c_function}(",
                f"    &{var_name}, &{arg_var}, &{axes_var},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *axes_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "tile_shape", 2):
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        repeats = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if repeats is None:
            return None
        repeats_lines, repeats_var, repeats_inputs, next_index = repeats
        lines = list(arg_lines)
        lines.extend(repeats_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_tile_shape(",
                f"    &{var_name}, &{arg_var}, &{repeats_var},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{repeats_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{repeats_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *repeats_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "pad_shape", 3):
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        pads = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if pads is None:
            return None
        pads_lines, pads_var, pads_inputs, next_index = pads
        axes = _compile_shape_value_expr(
            expr.args[2], prefix, next_index, let_bindings, attribute_names
        )
        if axes is None:
            return None
        axes_lines, axes_var, axes_inputs, next_index = axes
        axes_missing = "0"
        if isinstance(expr.args[2], Identifier):
            binding = let_bindings.get(expr.args[2].name)
            if binding is not None and binding.source_input_name is not None:
                axes_missing = f"otsl_string_is_empty({_input_var(binding.source_input_name)})"
        lines = list(arg_lines)
        lines.extend(pads_lines)
        lines.extend(axes_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_pad_shape(",
                f"    &{var_name}, &{arg_var}, &{pads_var}, &{axes_var},",
                f"    {axes_missing}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{pads_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{pads_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *pads_inputs, *axes_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "slice_shape", 5):
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        starts = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if starts is None:
            return None
        starts_lines, starts_var, starts_inputs, next_index = starts
        ends = _compile_shape_value_expr(
            expr.args[2], prefix, next_index, let_bindings, attribute_names
        )
        if ends is None:
            return None
        ends_lines, ends_var, ends_inputs, next_index = ends
        axes = _compile_shape_value_expr(
            expr.args[3], prefix, next_index, let_bindings, attribute_names
        )
        if axes is None:
            return None
        axes_lines, axes_var, axes_inputs, next_index = axes
        steps = _compile_shape_value_expr(
            expr.args[4], prefix, next_index, let_bindings, attribute_names
        )
        if steps is None:
            return None
        steps_lines, steps_var, steps_inputs, next_index = steps
        lines = list(arg_lines)
        lines.extend(starts_lines)
        lines.extend(ends_lines)
        lines.extend(axes_lines)
        lines.extend(steps_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_slice_shape(",
                f"    &{var_name}, &{arg_var}, &{starts_var}, &{ends_var},",
                f"    &{axes_var}, &{steps_var}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{steps_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{ends_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{starts_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{steps_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{axes_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{ends_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{starts_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(
            dict.fromkeys(
                (*input_names, *starts_inputs, *ends_inputs, *axes_inputs, *steps_inputs)
            )
        )
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "resolve_reshape", 3):
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        target = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if target is None:
            return None
        target_lines, target_var, target_inputs, next_index = target
        allowzero = _compile_int_arg(
            expr.args[2], prefix, next_index, 0, let_bindings, attribute_names
        )
        if allowzero is None:
            return None
        allowzero_lines, allowzero_value, allowzero_inputs, next_index, allowzero_cleanup = allowzero
        lines = list(arg_lines)
        lines.extend(target_lines)
        lines.extend(allowzero_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_resolve_reshape(",
                f"    &{var_name}, &{arg_var}, &{target_var},",
                f"    {allowzero_value}, value_map->allocator)) {{",
                *(f"    {line}" for line in allowzero_cleanup),
                f"    otsl_shape_destroy(&{target_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *allowzero_cleanup,
                f"otsl_shape_destroy(&{target_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *target_inputs, *allowzero_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "topk_shape", 3):
        arg = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        axis = _compile_int_arg(
            expr.args[1], prefix, next_index, 0, let_bindings, attribute_names
        )
        if axis is None:
            return None
        axis_lines, axis_value, axis_inputs, next_index, axis_cleanup = axis
        k_value = _compile_shape_value_expr(
            expr.args[2], prefix, next_index, let_bindings, attribute_names
        )
        if k_value is None:
            return None
        k_lines, k_var, k_inputs, next_index = k_value
        lines = list(arg_lines)
        lines.extend(axis_lines)
        lines.extend(k_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_topk_shape(",
                f"    &{var_name}, &{arg_var}, {axis_value}, &{k_var},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{k_var}, value_map->allocator);",
                *(f"    {line}" for line in axis_cleanup),
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{k_var}, value_map->allocator);",
                *axis_cleanup,
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *axis_inputs, *k_inputs)))
        return lines, var_name, all_inputs, next_index
    if _is_func_call(expr, "range_output_shape", 3):
        start = _compile_shape_value_expr(
            expr.args[0], prefix, index + 1, let_bindings, attribute_names
        )
        if start is None:
            return None
        start_lines, start_var, start_inputs, next_index = start
        limit = _compile_shape_value_expr(
            expr.args[1], prefix, next_index, let_bindings, attribute_names
        )
        if limit is None:
            return None
        limit_lines, limit_var, limit_inputs, next_index = limit
        delta = _compile_shape_value_expr(
            expr.args[2], prefix, next_index, let_bindings, attribute_names
        )
        if delta is None:
            return None
        delta_lines, delta_var, delta_inputs, next_index = delta
        lines = list(start_lines)
        lines.extend(limit_lines)
        lines.extend(delta_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_range_output_shape(",
                f"    &{var_name}, &{start_var}, &{limit_var}, &{delta_var},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{delta_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{limit_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{start_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{delta_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{limit_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{start_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*start_inputs, *limit_inputs, *delta_inputs)))
        return lines, var_name, all_inputs, next_index
    if (
        _is_func_call(expr, "dft_shape", 3)
    ):
        arg_expr = expr.args[0]
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        axis = _compile_int_arg(expr.args[1], prefix, next_index, 1, let_bindings, attribute_names)
        if axis is None:
            return None
        axis_lines, axis_value, axis_inputs, next_index, axis_cleanup = axis
        onesided = _compile_int_arg(
            expr.args[2], prefix, next_index, 0, let_bindings, attribute_names
        )
        if onesided is None:
            return None
        onesided_lines, onesided_value, onesided_inputs, next_index, onesided_cleanup = onesided
        cleanup = [*onesided_cleanup, *axis_cleanup]
        lines = list(arg_lines)
        lines.extend(axis_lines)
        lines.extend(onesided_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_dft_shape(",
                f"    &{var_name}, &{arg_var},",
                f"    {axis_value},",
                f"    {onesided_value},",
                "    value_map->allocator)) {",
                *(f"    {line}" for line in cleanup),
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *cleanup,
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *axis_inputs, *onesided_inputs)))
        return lines, var_name, all_inputs, next_index
    if (
        _is_func_call(expr, "gathernd_shape", 3)
    ):
        data_expr = expr.args[0]
        indices_expr = expr.args[1]
        data = _compile_shape_value_expr(data_expr, prefix, index + 1, let_bindings, attribute_names)
        if data is None:
            return None
        data_lines, data_var, data_inputs, next_index = data
        indices = _compile_shape_value_expr(indices_expr, prefix, next_index, let_bindings, attribute_names)
        if indices is None:
            return None
        indices_lines, indices_var, indices_inputs, next_index = indices
        batch_dims = _compile_int_arg(
            expr.args[2], prefix, next_index, 0, let_bindings, attribute_names
        )
        if batch_dims is None:
            return None
        batch_dims_lines, batch_dims_value, batch_dims_inputs, next_index, batch_dims_cleanup = batch_dims
        lines = list(data_lines)
        lines.extend(indices_lines)
        lines.extend(batch_dims_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_gathernd_shape(",
                f"    &{var_name}, &{data_var}, &{indices_var},",
                f"    {batch_dims_value},",
                "    value_map->allocator)) {",
                *(f"    {line}" for line in batch_dims_cleanup),
                f"    otsl_shape_destroy(&{indices_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{data_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *batch_dims_cleanup,
                f"otsl_shape_destroy(&{indices_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{data_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*data_inputs, *indices_inputs, *batch_dims_inputs)))
        return lines, var_name, input_names, next_index
    if (
        _is_func_call(expr, "nll_loss_shape", 3)
    ):
        reduction_attr = _attribute_identifier_name(expr.args[2], attribute_names)
        if reduction_attr is None:
            return None
        input_expr = expr.args[0]
        target_expr = expr.args[1]
        input_shape = _compile_shape_value_expr(input_expr, prefix, index + 1, let_bindings, attribute_names)
        if input_shape is None:
            return None
        input_lines, input_var, input_names, next_index = input_shape
        target_shape = _compile_shape_value_expr(target_expr, prefix, next_index, let_bindings, attribute_names)
        if target_shape is None:
            return None
        target_lines, target_var, target_inputs, next_index = target_shape
        lines = list(input_lines)
        lines.extend(target_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_nll_loss_shape(",
                f"    &{var_name}, &{input_var}, &{target_var},",
                f"    node, {_c_string(reduction_attr)}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{target_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{target_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *target_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "pool_shape", 7):
        attrs = _identifier_names(expr.args[1:])
        if attrs is None or any(attr not in attribute_names for attr in attrs):
            return None
        arg_expr = expr.args[0]
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        lines = list(arg_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_pool_shape(",
                f"    &{var_name}, &{arg_var}, node,",
                f"    {_c_string(attrs[0])}, {_c_string(attrs[1])},",
                f"    {_c_string(attrs[2])}, {_c_string(attrs[3])},",
                f"    {_c_string(attrs[4])}, {_c_string(attrs[5])},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "conv_shape", 8):
        attrs = _identifier_names(expr.args[2:])
        if attrs is None or any(attr not in attribute_names for attr in attrs):
            return None
        input_expr = expr.args[0]
        weight_expr = expr.args[1]
        input_shape = _compile_shape_value_expr(input_expr, prefix, index + 1, let_bindings, attribute_names)
        if input_shape is None:
            return None
        input_lines, input_var, input_names, next_index = input_shape
        weight_shape = _compile_shape_value_expr(weight_expr, prefix, next_index, let_bindings, attribute_names)
        if weight_shape is None:
            return None
        weight_lines, weight_var, weight_inputs, next_index = weight_shape
        lines = list(input_lines)
        lines.extend(weight_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_conv_shape(",
                f"    &{var_name}, &{input_var}, &{weight_var}, node,",
                f"    {_c_string(attrs[0])}, {_c_string(attrs[1])},",
                f"    {_c_string(attrs[2])}, {_c_string(attrs[3])},",
                f"    {_c_string(attrs[4])}, {_c_string(attrs[5])},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{weight_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{weight_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *weight_inputs)))
        return lines, var_name, input_names, next_index
    if (
        _is_func_call(expr, "convtranspose_shape", 10)
    ):
        attrs = _identifier_names(expr.args[2:])
        if attrs is None or any(attr not in attribute_names for attr in attrs):
            return None
        input_expr = expr.args[0]
        weight_expr = expr.args[1]
        input_shape = _compile_shape_value_expr(input_expr, prefix, index + 1, let_bindings, attribute_names)
        if input_shape is None:
            return None
        input_lines, input_var, input_names, next_index = input_shape
        weight_shape = _compile_shape_value_expr(weight_expr, prefix, next_index, let_bindings, attribute_names)
        if weight_shape is None:
            return None
        weight_lines, weight_var, weight_inputs, next_index = weight_shape
        lines = list(input_lines)
        lines.extend(weight_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_convtranspose_shape(",
                f"    &{var_name}, &{input_var}, &{weight_var}, node,",
                f"    {_c_string(attrs[0])}, {_c_string(attrs[1])},",
                f"    {_c_string(attrs[2])}, {_c_string(attrs[3])},",
                f"    {_c_string(attrs[4])}, {_c_string(attrs[5])},",
                f"    {_c_string(attrs[6])}, {_c_string(attrs[7])},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy(&{weight_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{weight_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *weight_inputs)))
        return lines, var_name, input_names, next_index
    if _is_func_call(expr, "gridsample_shape", 2):
        left_expr = expr.args[0]
        right_expr = expr.args[1]
        left = _compile_shape_value_expr(left_expr, prefix, index + 1, let_bindings, attribute_names)
        if left is None:
            return None
        left_lines, left_var, left_inputs, next_index = left
        right = _compile_shape_value_expr(right_expr, prefix, next_index, let_bindings, attribute_names)
        if right is None:
            return None
        right_lines, right_var, right_inputs, next_index = right
        lines = list(left_lines)
        lines.extend(right_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_gridsample_shape(",
                f"    &{var_name}, &{left_var}, &{right_var}, value_map->allocator)) {{",
                f"    otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    if (
        _is_func_call(expr, "roialign_shape", 4)
    ):
        input_expr = expr.args[0]
        rois_expr = expr.args[1]
        input_shape = _compile_shape_value_expr(input_expr, prefix, index + 1, let_bindings, attribute_names)
        if input_shape is None:
            return None
        input_lines, input_var, input_names, next_index = input_shape
        rois_shape = _compile_shape_value_expr(rois_expr, prefix, next_index, let_bindings, attribute_names)
        if rois_shape is None:
            return None
        rois_lines, rois_var, rois_inputs, next_index = rois_shape
        output_height = _compile_int_arg(
            expr.args[2], prefix, next_index, 1, let_bindings, attribute_names
        )
        if output_height is None:
            return None
        height_lines, height_value, height_inputs, next_index, height_cleanup = output_height
        output_width = _compile_int_arg(
            expr.args[3], prefix, next_index, 1, let_bindings, attribute_names
        )
        if output_width is None:
            return None
        width_lines, width_value, width_inputs, next_index, width_cleanup = output_width
        cleanup = [*width_cleanup, *height_cleanup]
        lines = list(input_lines)
        lines.extend(rois_lines)
        lines.extend(height_lines)
        lines.extend(width_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_roialign_shape(",
                f"    &{var_name}, &{input_var}, &{rois_var},",
                f"    {height_value}, {width_value},",
                "    value_map->allocator)) {",
                *(f"    {line}" for line in cleanup),
                f"    otsl_shape_destroy(&{rois_var}, value_map->allocator);",
                f"    otsl_shape_destroy(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                *cleanup,
                f"otsl_shape_destroy(&{rois_var}, value_map->allocator);",
                f"otsl_shape_destroy(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(
            dict.fromkeys((*input_names, *rois_inputs, *height_inputs, *width_inputs))
        )
        return lines, var_name, input_names, next_index
    return None


def _generated_counted_shape_lines(var_name: str, count_var: str, mode: str) -> list[str]:
    if mode == "reverse":
        value_line = f"otsl_dimension_set_value(&{var_name}.dims[count_i], {count_var}.value - 1 - (int64_t)count_i);"
    elif mode == "iota":
        value_line = f"otsl_dimension_set_value(&{var_name}.dims[count_i], (int64_t)count_i);"
    else:
        value_line = f"otsl_dimension_set_value(&{var_name}.dims[count_i], 1);"
    return [
        f"OtslInferredShape {var_name} = {{0}};",
        f"if ({count_var}.kind == OTSL_DIMENSION_VALUE && {count_var}.value >= 0) {{",
        f"    if (!otsl_shape_prepare_dims(&{var_name}, (size_t){count_var}.value, "
        "value_map->allocator)) {",
        f"        otsl_dimension_destroy_contents(&{count_var}, value_map->allocator);",
        "        return 0;",
        "    }",
        "    {",
        "        size_t count_i;",
        f"        for (count_i = 0; count_i < {var_name}.rank; ++count_i) {{",
        f"            {value_line}",
        "        }",
        "    }",
        "}",
        f"otsl_dimension_destroy_contents(&{count_var}, value_map->allocator);",
    ]


def _compile_subshape_expr(
    expr: FuncCall,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    source = _compile_shape_value_expr(
        expr.args[0], prefix, index + 1, let_bindings, attribute_names
    )
    if source is None:
        return None
    source_lines, source_var, source_inputs, next_index = source
    start = _compile_dimension_expr(
        expr.args[1], prefix, next_index, let_bindings, attribute_names
    )
    if start is None:
        return None
    start_lines, start_var, start_inputs, next_index = start
    end = _compile_dimension_expr(
        expr.args[2], prefix, next_index, let_bindings, attribute_names
    )
    if end is None:
        return None
    end_lines, end_var, end_inputs, next_index = end
    var_name = f"{prefix}_{index}"
    lines = list(source_lines)
    lines.extend(start_lines)
    lines.extend(end_lines)
    lines.extend(
        [
            f"OtslInferredShape {var_name} = {{0}};",
            f"if ({source_var}.has_shape && {start_var}.kind == OTSL_DIMENSION_VALUE && "
            f"{end_var}.kind == OTSL_DIMENSION_VALUE) {{",
            f"    int64_t start_index = {start_var}.value;",
            f"    int64_t end_index = {end_var}.value;",
            f"    if (start_index < 0) start_index += (int64_t){source_var}.rank;",
            f"    if (end_index < 0) end_index += (int64_t){source_var}.rank;",
            "    if (start_index < 0) start_index = 0;",
            "    if (end_index < 0) end_index = 0;",
            f"    if (start_index > (int64_t){source_var}.rank) start_index = (int64_t){source_var}.rank;",
            f"    if (end_index > (int64_t){source_var}.rank) end_index = (int64_t){source_var}.rank;",
            "    if (end_index < start_index) end_index = start_index;",
            f"    if (!otsl_shape_prepare_dims(&{var_name}, "
            "(size_t)(end_index - start_index), value_map->allocator)) {",
            f"        otsl_dimension_destroy_contents(&{end_var}, value_map->allocator);",
            f"        otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
            f"        otsl_shape_destroy(&{source_var}, value_map->allocator);",
            "        return 0;",
            "    }",
            "    {",
            "        size_t sub_i;",
            f"        for (sub_i = 0; sub_i < {var_name}.rank; ++sub_i) {{",
            f"            if (!otsl_dimension_copy(&{var_name}.dims[sub_i], "
            f"&{source_var}.dims[(size_t)start_index + sub_i], value_map->allocator)) {{",
            f"                otsl_dimension_destroy_contents(&{end_var}, value_map->allocator);",
            f"                otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
            f"                otsl_shape_destroy(&{source_var}, value_map->allocator);",
            f"                otsl_shape_destroy(&{var_name}, value_map->allocator);",
            "                return 0;",
            "            }",
            "        }",
            "    }",
            "}",
            f"otsl_dimension_destroy_contents(&{end_var}, value_map->allocator);",
            f"otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
            f"otsl_shape_destroy(&{source_var}, value_map->allocator);",
        ]
    )
    input_names = tuple(dict.fromkeys((*source_inputs, *start_inputs, *end_inputs)))
    return lines, var_name, input_names, next_index


def _compile_overlay_expr(
    expr: FuncCall,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    values = _compile_shape_value_expr(
        expr.args[0], prefix, index + 1, let_bindings, attribute_names
    )
    if values is None:
        return None
    values_lines, values_var, values_inputs, next_index = values
    base = _compile_shape_value_expr(
        expr.args[1], prefix, next_index, let_bindings, attribute_names
    )
    if base is None:
        return None
    base_lines, base_var, base_inputs, next_index = base
    axes = _compile_shape_value_expr(
        expr.args[2], prefix, next_index, let_bindings, attribute_names
    )
    if axes is None:
        return None
    axes_lines, axes_var, axes_inputs, next_index = axes
    var_name = f"{prefix}_{index}"
    lines = list(values_lines)
    lines.extend(base_lines)
    lines.extend(axes_lines)
    lines.extend(
        [
            f"OtslInferredShape {var_name} = {{0}};",
            f"if ({values_var}.has_shape && {base_var}.has_shape && {axes_var}.has_shape) {{",
            f"    if (!otsl_shape_copy_dims(&{var_name}, &{base_var}, value_map->allocator)) {{",
            f"        otsl_shape_destroy(&{axes_var}, value_map->allocator);",
            f"        otsl_shape_destroy(&{base_var}, value_map->allocator);",
            f"        otsl_shape_destroy(&{values_var}, value_map->allocator);",
            "        return 0;",
            "    }",
            f"    if ({axes_var}.rank == 0) {{",
            f"        otsl_shape_destroy(&{var_name}, value_map->allocator);",
            f"        if (!otsl_shape_copy_dims(&{var_name}, &{values_var}, value_map->allocator)) {{",
            f"            otsl_shape_destroy(&{axes_var}, value_map->allocator);",
            f"            otsl_shape_destroy(&{base_var}, value_map->allocator);",
            f"            otsl_shape_destroy(&{values_var}, value_map->allocator);",
            "            return 0;",
            "        }",
            "    } else {",
            "        size_t overlay_i;",
            f"        for (overlay_i = 0; overlay_i < {values_var}.rank && "
            f"overlay_i < {axes_var}.rank; ++overlay_i) {{",
            f"            if ({axes_var}.dims[overlay_i].kind == OTSL_DIMENSION_VALUE) {{",
            f"                int64_t axis = {axes_var}.dims[overlay_i].value;",
            f"                if (axis < 0) axis += (int64_t){var_name}.rank;",
            f"                if (axis >= 0 && axis < (int64_t){var_name}.rank) {{",
            f"                    otsl_dimension_destroy_contents(&{var_name}.dims[axis], value_map->allocator);",
            f"                    if (!otsl_dimension_copy(&{var_name}.dims[axis], "
            f"&{values_var}.dims[overlay_i], value_map->allocator)) {{",
            f"                        otsl_shape_destroy(&{axes_var}, value_map->allocator);",
            f"                        otsl_shape_destroy(&{base_var}, value_map->allocator);",
            f"                        otsl_shape_destroy(&{values_var}, value_map->allocator);",
            f"                        otsl_shape_destroy(&{var_name}, value_map->allocator);",
            "                        return 0;",
            "                    }",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            f"otsl_shape_destroy(&{axes_var}, value_map->allocator);",
            f"otsl_shape_destroy(&{base_var}, value_map->allocator);",
            f"otsl_shape_destroy(&{values_var}, value_map->allocator);",
        ]
    )
    input_names = tuple(dict.fromkeys((*values_inputs, *base_inputs, *axes_inputs)))
    return lines, var_name, input_names, next_index


def _builtin_type_identifier(name: str) -> str | None:
    return {
        "bool": "ONNX__TENSOR_PROTO__DATA_TYPE__BOOL",
        "float": "ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT",
        "int32": "ONNX__TENSOR_PROTO__DATA_TYPE__INT32",
        "int64": "ONNX__TENSOR_PROTO__DATA_TYPE__INT64",
        "string": "ONNX__TENSOR_PROTO__DATA_TYPE__STRING",
        "uint8": "ONNX__TENSOR_PROTO__DATA_TYPE__UINT8",
    }.get(name)


def _c_ident(name: str) -> str:
    result = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
    if not result or result[0].isdigit() or keyword.iskeyword(result):
        result = f"otsl_{result}"
    return result


def _input_var(name: str) -> str:
    return f"input_{_c_ident(name)}"


def _output_var(name: str) -> str:
    return f"output_{_c_ident(name)}"


def _c_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _emit_function(function: GeneratedFunction) -> list[str]:
    lines = [
        f"static int {function.function_name}(OtslValueMap *value_map,",
        "                    const Onnx__NodeProto *node) {",
    ]

    if not function.supported:
        lines.append("    (void)value_map;")
        lines.append("    (void)node;")
        lines.append("    return 1;")
        lines.append("}")
        return lines

    used_inputs = {
        name
        for statement in function.statements
        for name in statement.input_names
    }
    used_outputs = {
        name
        for statement in function.statements
        for name in statement.output_names
    }

    for index, name in enumerate(function.inputs):
        if name not in used_inputs:
            continue
        lines.append(
            f"    OtslString {_input_var(name)} = otsl_generated_node_input(node, {index});"
        )
    for index, name in enumerate(function.outputs):
        if name not in used_outputs:
            continue
        lines.append(
            f"    OtslString {_output_var(name)} = otsl_generated_node_output(node, {index});"
        )

    for statement in function.statements:
        lines.extend(statement.code.splitlines())
    lines.append("    return 1;")
    lines.append("}")
    return lines


def _emit_dispatch_arm(function: GeneratedFunction) -> list[str]:
    op = function.op_type
    lines = [
        f"    if (otsl_string_equals_ignore_ascii_case(op_type, "
        f"otsl_literal({_c_string(op)}))) {{",
        f"        return {function.function_name}(value_map, node);",
    ]
    lines.append("    }")
    return lines


def _emit_header(functions: list[GeneratedFunction]) -> str:
    lines = [
        "/* Generated by tools/generate_otsl_c_rules.py. */",
        "#ifndef OTSL_GENERATED_RULES_H",
        "#define OTSL_GENERATED_RULES_H",
        "",
    ]

    for function in functions:
        lines.extend(_emit_function(function))
        lines.append("")

    lines.extend(
        [
            "static int otsl_dispatch_generated_rule(OtslValueMap *value_map,",
            "                                        const Onnx__NodeProto *node) {",
            "    OtslString op_type = otsl_string_from_cstring(node->op_type);",
            "",
        ]
    )
    for function in functions:
        lines.extend(_emit_dispatch_arm(function))
    lines.extend(["    return 1;", "}", "", "#endif", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    specs = load_all_specs()
    functions = [
        _compile_function(stem, spec)
        for stem, spec in sorted(specs.items())
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_emit_header(functions), encoding="utf-8")


if __name__ == "__main__":
    main()
