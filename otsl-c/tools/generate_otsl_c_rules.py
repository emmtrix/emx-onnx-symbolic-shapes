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


@dataclass(frozen=True)
class GeneratedFunction:
    op_type: str
    function_name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    supported: bool
    statements: tuple[GeneratedStatement, ...] = ()
    error: str | None = None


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
        binding = LetBinding(stmt.name, "shape", var_name)
        code = "\n".join(f"    {line}" for line in lines)
        cleanup = GeneratedStatement(
            f"    otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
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
    for input_name in sorted(input_names):
        if stmt.field == "shape" and _is_func_of_input(stmt.expr, "shape", input_name):
            return GeneratedStatement(
                "    if (!otsl_shape_from_shape(value_map, "
                f"{_output_var(stmt.target)}, {_input_var(input_name)})) {{\n"
                "        return 0;\n"
                "    }",
                input_names=(input_name,),
                output_names=(stmt.target,),
            )
        if stmt.field == "type" and _is_func_of_input(stmt.expr, "type", input_name):
            return GeneratedStatement(
                "    if (!otsl_result_type_from_type(value_map, "
                f"{_output_var(stmt.target)}, {_input_var(input_name)})) {{\n"
                "        return 0;\n"
                "    }",
                input_names=(input_name,),
                output_names=(stmt.target,),
            )
    if stmt.field == "shape":
        concat_shape = _concat_shape_result_call(stmt.expr, variadic_starts)
        if concat_shape is not None:
            input_start, axis_attr = concat_shape
            return GeneratedStatement(
                "    if (!otsl_shape_from_concat_variadic(value_map, "
                f"{_output_var(stmt.target)}, node, {input_start}, {_c_string(axis_attr)})) {{\n"
                "        return 0;\n"
                "    }",
                input_names=(),
                output_names=(stmt.target,),
            )
        literal_dims = _literal_shape_dims(stmt.expr)
        if literal_dims is not None:
            return GeneratedStatement(
                _literal_shape_code(stmt.target, literal_dims),
                input_names=tuple(
                    dict.fromkeys(input_name for _, _, input_name in literal_dims if input_name)
                ),
                output_names=(stmt.target,),
            )
        shape_expr = _compile_shape_expr(stmt.target, stmt.expr, let_bindings, attribute_names)
        if shape_expr is not None:
            code, expr_inputs = shape_expr
            return GeneratedStatement(
                code,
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
    raise NotImplementedError(f"unsupported result {stmt.target}.{stmt.field}")


def _concat_shape_result_call(
    expr: object,
    variadic_starts: dict[str, int],
) -> tuple[int, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "concat_shape" or len(expr.args) != 2:
        return None
    if not isinstance(expr.args[0], Identifier) or not isinstance(expr.args[1], Identifier):
        return None
    input_start = variadic_starts.get(expr.args[0].name)
    if input_start is None:
        return None
    return input_start, expr.args[1].name


def _is_func_of_input(expr: object, func_name: str, identifier: str) -> bool:
    return (
        isinstance(expr, FuncCall)
        and expr.name == func_name
        and len(expr.args) == 1
        and _is_input_reference(expr.args[0], identifier)
    )


def _is_input_reference(expr: object, identifier: str) -> bool:
    if isinstance(expr, Identifier):
        return expr.name == identifier
    return (
        isinstance(expr, IndexExpr)
        and isinstance(expr.obj, Identifier)
        and expr.obj.name == identifier
        and isinstance(expr.index, NumberLit)
        and expr.index.value == 0
    )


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
    input_name = _type_input_reference(expr)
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
    input_type_expr = _input_type_expr(expr)
    if input_type_expr is not None:
        input_name, default_elem_type = input_type_expr
        return (
            [
                "if (!otsl_result_type_from_input_type_or_element_type(value_map, "
                f"{output}, {_input_var(input_name)}, {default_elem_type})) {{",
                "    return 0;",
                "}",
            ],
            (input_name,),
        )
    if isinstance(expr, IfExpr):
        condition = _compile_type_condition(expr.condition, attribute_names)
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


def _compile_type_condition(expr: object, attribute_names: set[str]) -> str | None:
    if (
        isinstance(expr, BinOp)
        and expr.op == "!="
        and isinstance(expr.right, NumberLit)
    ):
        left = _int_value_expr(expr.left, attribute_names)
        if left is not None:
            return f"{left} != {expr.right.value}"
    return None


def _int_value_expr(expr: object, attribute_names: set[str]) -> str | None:
    if isinstance(expr, Identifier) and expr.name in attribute_names:
        return f"otsl_generated_int_attribute_or_default(node, {_c_string(expr.name)}, 0)"
    attr_expr = _attribute_int_expr(expr)
    if attr_expr is not None:
        attr_name, default_value = attr_expr
        return (
            "otsl_generated_int_attribute_or_default("
            f"node, {_c_string(attr_name)}, {default_value})"
        )
    if isinstance(expr, NumberLit):
        return str(expr.value)
    return None


def _type_input_reference(expr: object) -> str | None:
    if isinstance(expr, FuncCall) and expr.name == "type" and len(expr.args) == 1:
        return _input_reference_name(expr.args[0])
    return None


def _attribute_int_expr(expr: object) -> tuple[str, int] | None:
    if (
        isinstance(expr, FuncCall)
        and expr.name == "attribute"
        and len(expr.args) == 2
        and isinstance(expr.args[0], StringLit)
        and isinstance(expr.args[1], NumberLit)
    ):
        return expr.args[0].value, expr.args[1].value
    return None


def _input_type_expr(expr: object) -> tuple[str, str] | None:
    if (
        isinstance(expr, FuncCall)
        and expr.name == "input_type"
        and len(expr.args) == 2
        and isinstance(expr.args[0], StringLit)
        and isinstance(expr.args[1], Identifier)
    ):
        default_elem_type = _builtin_type_identifier(expr.args[1].name)
        if default_elem_type is not None:
            return expr.args[0].value, default_elem_type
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
    if isinstance(expr, UnknownDim) or (
        isinstance(expr, FuncCall)
        and expr.name == "unknown_nonnegative"
        and len(expr.args) == 0
    ):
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
                f"        otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "}",
                f"otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if isinstance(expr, FuncCall) and expr.name == "dim" and len(expr.args) == 2:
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
                f"        otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "}",
                f"otsl_dimension_destroy_contents(&{idx_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*shape_inputs, *idx_inputs)))
        return lines, var_name, input_names, next_index
    if isinstance(expr, FuncCall) and expr.name == "rank" and len(expr.args) == 1:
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
                f"otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if isinstance(expr, FuncCall) and expr.name == "attribute" and len(expr.args) == 2:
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
    if isinstance(expr, FuncCall) and expr.name == "floordiv" and len(expr.args) == 2:
        return _compile_dimension_binary(
            expr.args[0],
            expr.args[1],
            "/",
            prefix,
            index,
            let_bindings,
            attribute_names,
        )
    if isinstance(expr, FuncCall) and expr.name == "prod" and len(expr.args) == 1:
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
                f"otsl_shape_destroy_contents(&{shape_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, shape_inputs, next_index
    if isinstance(expr, FuncCall) and expr.name == "normalize_axis" and len(expr.args) == 2:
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
    if isinstance(expr, FuncCall) and expr.name == "output_count" and len(expr.args) == 0:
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
            return f"(OtslDimension){{OTSL_DIMENSION_VALUE, otsl_generated_int_attribute_or_default(node, {_c_string(expr.name)}, 0), 0}}"
    return None


def _compile_shape_expr(
    target: str,
    expr: object,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[str, tuple[str, ...]] | None:
    compiled = _compile_shape_value_expr(expr, "expr", 0, let_bindings, attribute_names)
    if compiled is None:
        return None
    lines, var_name, input_names, _ = compiled
    code_lines = ["    {"]
    code_lines.extend(f"        {line}" for line in lines)
    code_lines.extend(
        [
            "        if (!otsl_shape_from_expression(value_map, "
            f"{_output_var(target)}, &{var_name})) {{",
            "            return 0;",
            "        }",
            f"        otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
            "    }",
        ]
    )
    return "\n".join(code_lines), input_names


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
    literal_dims = _literal_shape_dims(expr)
    if literal_dims is not None:
        lines = [f"OtslInferredShape {var_name} = {{0}};"]
        input_names = tuple(
            dict.fromkeys(input_name for _, _, input_name in literal_dims if input_name)
        )
        if literal_dims:
            dims_var = f"dims_{var_name}"
            lines.append(f"OtslGeneratedDimensionSpec {dims_var}[] = {{")
            for kind, value, input_name in literal_dims:
                input_value = _input_var(input_name) if input_name is not None else "OTSL_STRING_NULL"
                lines.append(f"    {{{kind}, {value}, {input_value}}},")
            lines.append("};")
            lines.append(
                "if (!otsl_expression_shape_from_literal(value_map, "
                f"{dims_var}, {len(literal_dims)}, &{var_name})) {{"
            )
        else:
            lines.append(
                "if (!otsl_expression_shape_from_literal(value_map, "
                f"0, 0, &{var_name})) {{"
            )
        lines.extend(["    return 0;", "}"])
        return lines, var_name, input_names, index + 1
    if isinstance(expr, ShapeLiteral):
        return _compile_dynamic_shape_literal(expr, prefix, index, let_bindings, attribute_names)
    if isinstance(expr, FuncCall) and expr.name == "shape" and len(expr.args) == 1:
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
    if isinstance(expr, FuncCall) and expr.name == "shape_value" and len(expr.args) == 1:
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
    if isinstance(expr, FuncCall) and expr.name == "attribute" and len(expr.args) == 2:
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
                f"    otsl_shape_destroy_contents(&{default_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{default_var}, value_map->allocator);",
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
        lines.append(f"        otsl_shape_destroy_contents(&{then_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_shape_destroy_contents(&{then_var}, value_map->allocator);")
        lines.append("} else {")
        lines.extend(f"    {line}" for line in else_lines)
        lines.append(
            f"    if (!otsl_shape_copy_dims(&{var_name}, &{else_var}, "
            "value_map->allocator)) {"
        )
        lines.append(f"        otsl_shape_destroy_contents(&{else_var}, value_map->allocator);")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    otsl_shape_destroy_contents(&{else_var}, value_map->allocator);")
        lines.append("}")
        input_names = tuple(dict.fromkeys((*then_inputs, *else_inputs)))
        return lines, var_name, input_names, next_index
    if isinstance(expr, FuncCall) and expr.name == "reverse_perm" and len(expr.args) == 1:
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
    if isinstance(expr, FuncCall) and expr.name == "ones" and len(expr.args) == 1:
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
    if isinstance(expr, FuncCall) and expr.name == "iota" and len(expr.args) == 1:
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
    if isinstance(expr, FuncCall) and expr.name == "repeat" and len(expr.args) == 2:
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
                f"                otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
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
    if isinstance(expr, FuncCall) and expr.name == "subshape" and len(expr.args) == 3:
        return _compile_subshape_expr(expr, prefix, index, let_bindings, attribute_names)
    if isinstance(expr, FuncCall) and expr.name == "overlay" and len(expr.args) == 3:
        return _compile_overlay_expr(expr, prefix, index, let_bindings, attribute_names)
    if isinstance(expr, FuncCall) and expr.name == "broadcast" and len(expr.args) == 2:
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
                f"    otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    if isinstance(expr, FuncCall) and expr.name == "global_pool_shape" and len(expr.args) == 1:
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
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    if isinstance(expr, FuncCall) and expr.name == "concat" and len(expr.args) == 2:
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
                f"    otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    if isinstance(expr, FuncCall) and expr.name == "permute" and len(expr.args) == 2:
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
                f"        otsl_shape_destroy_contents(&{perm_var}, value_map->allocator);",
                f"        otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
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
                f"                    otsl_shape_destroy_contents(&{perm_var}, value_map->allocator);",
                f"                    otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
                f"                    otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
                "                    return 0;",
                "                }",
                "            }",
                "        }",
                "    }",
                "}",
                f"otsl_shape_destroy_contents(&{perm_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*source_inputs, *perm_inputs)))
        return lines, var_name, input_names, next_index
    permute_call = _permute_shape_call(expr)
    if permute_call is not None:
        arg_expr, perm_attr = permute_call
        arg = _compile_shape_value_expr(
            arg_expr,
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
                "if (!otsl_expression_shape_from_permute_attribute(",
                f"    &{var_name}, &{arg_var}, node, {_c_string(perm_attr)},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    if (
        isinstance(expr, FuncCall)
        and expr.name == "prefix"
        and len(expr.args) == 2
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
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_dimension_destroy_contents(&{limit_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *limit_inputs)))
        return lines, var_name, all_inputs, next_index
    if isinstance(expr, FuncCall) and expr.name == "suffix" and len(expr.args) == 2:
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
                f"        otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "        return 0;",
                "    }",
                "    {",
                "        size_t suffix_i;",
                f"        for (suffix_i = 0; suffix_i < {var_name}.rank; ++suffix_i) {{",
                f"            if (!otsl_dimension_copy(&{var_name}.dims[suffix_i], "
                f"&{arg_var}.dims[(size_t)start_index + suffix_i], "
                "value_map->allocator)) {",
                f"                otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
                f"                otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                f"                otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
                "                return 0;",
                "            }",
                "        }",
                "    }",
                "}",
                f"otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        all_inputs = tuple(dict.fromkeys((*input_names, *start_inputs)))
        return lines, var_name, all_inputs, next_index
    spatial_builtin = _spatial_relayout_shape_call(expr)
    if spatial_builtin is not None:
        c_function, arg_expr, blocksize_attr = spatial_builtin
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        lines = list(arg_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                f"if (!{c_function}(",
                f"    &{var_name}, &{arg_var},",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(blocksize_attr)}, 1),",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    reduce_call = _reduce_shape_call(expr)
    if reduce_call is not None:
        arg_expr, axis_attr, keepdims_attr = reduce_call
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        lines = list(arg_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_reduce_shape(",
                f"    &{var_name}, &{arg_var},",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(axis_attr)}, 0),",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(keepdims_attr)}, 1),",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    dft_call = _dft_shape_call(expr)
    if dft_call is not None:
        arg_expr, axis_attr, onesided_attr = dft_call
        arg = _compile_shape_value_expr(arg_expr, prefix, index + 1, let_bindings, attribute_names)
        if arg is None:
            return None
        arg_lines, arg_var, input_names, next_index = arg
        lines = list(arg_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_dft_shape(",
                f"    &{var_name}, &{arg_var},",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(axis_attr)}, 1),",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(onesided_attr)}, 0),",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    gathernd_call = _gathernd_shape_call(expr)
    if gathernd_call is not None:
        data_expr, indices_expr, batch_dims_attr = gathernd_call
        data = _compile_shape_value_expr(data_expr, prefix, index + 1, let_bindings, attribute_names)
        if data is None:
            return None
        data_lines, data_var, data_inputs, next_index = data
        indices = _compile_shape_value_expr(indices_expr, prefix, next_index, let_bindings, attribute_names)
        if indices is None:
            return None
        indices_lines, indices_var, indices_inputs, next_index = indices
        lines = list(data_lines)
        lines.extend(indices_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_gathernd_shape(",
                f"    &{var_name}, &{data_var}, &{indices_var},",
                "    otsl_generated_int_attribute_or_default("
                f"node, {_c_string(batch_dims_attr)}, 0),",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{indices_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{data_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{indices_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{data_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*data_inputs, *indices_inputs)))
        return lines, var_name, input_names, next_index
    nll_call = _nll_loss_shape_call(expr)
    if nll_call is not None:
        input_expr, target_expr, reduction_attr = nll_call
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
                f"    otsl_shape_destroy_contents(&{target_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{target_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *target_inputs)))
        return lines, var_name, input_names, next_index
    pool_call = _pool_shape_call(expr)
    if pool_call is not None:
        arg_expr, attrs = pool_call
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
                f"    otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{arg_var}, value_map->allocator);",
            ]
        )
        return lines, var_name, input_names, next_index
    conv_call = _conv_shape_call(expr)
    if conv_call is not None:
        input_expr, weight_expr, attrs = conv_call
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
                f"    otsl_shape_destroy_contents(&{weight_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{weight_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *weight_inputs)))
        return lines, var_name, input_names, next_index
    convtranspose_call = _convtranspose_shape_call(expr)
    if convtranspose_call is not None:
        input_expr, weight_expr, attrs = convtranspose_call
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
                f"    otsl_shape_destroy_contents(&{weight_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{weight_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *weight_inputs)))
        return lines, var_name, input_names, next_index
    gridsample_call = _binary_shape_call(expr, "gridsample_shape")
    if gridsample_call is not None:
        left_expr, right_expr = gridsample_call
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
                f"    otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{right_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{left_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*left_inputs, *right_inputs)))
        return lines, var_name, input_names, next_index
    roialign_call = _roialign_shape_call(expr)
    if roialign_call is not None:
        input_expr, rois_expr, output_height_attr, output_width_attr = roialign_call
        input_shape = _compile_shape_value_expr(input_expr, prefix, index + 1, let_bindings, attribute_names)
        if input_shape is None:
            return None
        input_lines, input_var, input_names, next_index = input_shape
        rois_shape = _compile_shape_value_expr(rois_expr, prefix, next_index, let_bindings, attribute_names)
        if rois_shape is None:
            return None
        rois_lines, rois_var, rois_inputs, next_index = rois_shape
        lines = list(input_lines)
        lines.extend(rois_lines)
        lines.extend(
            [
                f"OtslInferredShape {var_name} = {{0}};",
                "if (!otsl_expression_shape_from_roialign_shape(",
                f"    &{var_name}, &{input_var}, &{rois_var}, node,",
                f"    {_c_string(output_height_attr)}, {_c_string(output_width_attr)},",
                "    value_map->allocator)) {",
                f"    otsl_shape_destroy_contents(&{rois_var}, value_map->allocator);",
                f"    otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
                "    return 0;",
                "}",
                f"otsl_shape_destroy_contents(&{rois_var}, value_map->allocator);",
                f"otsl_shape_destroy_contents(&{input_var}, value_map->allocator);",
            ]
        )
        input_names = tuple(dict.fromkeys((*input_names, *rois_inputs)))
        return lines, var_name, input_names, next_index
    return None


def _compile_dynamic_shape_literal(
    expr: ShapeLiteral,
    prefix: str,
    index: int,
    let_bindings: dict[str, LetBinding],
    attribute_names: set[str],
) -> tuple[list[str], str, tuple[str, ...], int] | None:
    var_name = f"{prefix}_{index}"
    next_index = index + 1
    lines = [f"OtslInferredShape {var_name} = {{0}};"]
    input_names: tuple[str, ...] = ()
    dim_vars: list[str] = []
    for dim in expr.dims:
        compiled = _compile_dimension_expr(dim, prefix, next_index, let_bindings, attribute_names)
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
        lines.append(f"    otsl_dimension_destroy_contents(&{dim_var}, value_map->allocator);")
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
                f"    otsl_dimension_destroy_contents(&{cleanup_var}, value_map->allocator);"
            )
        lines.extend(
            [
                f"    otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
                "    return 0;",
                "}",
            ]
        )
    for dim_var in reversed(dim_vars):
        lines.append(f"otsl_dimension_destroy_contents(&{dim_var}, value_map->allocator);")
    return lines, var_name, input_names, next_index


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
            f"        otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
            "        return 0;",
            "    }",
            "    {",
            "        size_t sub_i;",
            f"        for (sub_i = 0; sub_i < {var_name}.rank; ++sub_i) {{",
            f"            if (!otsl_dimension_copy(&{var_name}.dims[sub_i], "
            f"&{source_var}.dims[(size_t)start_index + sub_i], value_map->allocator)) {{",
            f"                otsl_dimension_destroy_contents(&{end_var}, value_map->allocator);",
            f"                otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
            f"                otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
            f"                otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
            "                return 0;",
            "            }",
            "        }",
            "    }",
            "}",
            f"otsl_dimension_destroy_contents(&{end_var}, value_map->allocator);",
            f"otsl_dimension_destroy_contents(&{start_var}, value_map->allocator);",
            f"otsl_shape_destroy_contents(&{source_var}, value_map->allocator);",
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
            f"        otsl_shape_destroy_contents(&{axes_var}, value_map->allocator);",
            f"        otsl_shape_destroy_contents(&{base_var}, value_map->allocator);",
            f"        otsl_shape_destroy_contents(&{values_var}, value_map->allocator);",
            "        return 0;",
            "    }",
            f"    if ({axes_var}.rank == 0) {{",
            f"        otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
            f"        if (!otsl_shape_copy_dims(&{var_name}, &{values_var}, value_map->allocator)) {{",
            f"            otsl_shape_destroy_contents(&{axes_var}, value_map->allocator);",
            f"            otsl_shape_destroy_contents(&{base_var}, value_map->allocator);",
            f"            otsl_shape_destroy_contents(&{values_var}, value_map->allocator);",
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
            f"                        otsl_shape_destroy_contents(&{axes_var}, value_map->allocator);",
            f"                        otsl_shape_destroy_contents(&{base_var}, value_map->allocator);",
            f"                        otsl_shape_destroy_contents(&{values_var}, value_map->allocator);",
            f"                        otsl_shape_destroy_contents(&{var_name}, value_map->allocator);",
            "                        return 0;",
            "                    }",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            f"otsl_shape_destroy_contents(&{axes_var}, value_map->allocator);",
            f"otsl_shape_destroy_contents(&{base_var}, value_map->allocator);",
            f"otsl_shape_destroy_contents(&{values_var}, value_map->allocator);",
        ]
    )
    input_names = tuple(dict.fromkeys((*values_inputs, *base_inputs, *axes_inputs)))
    return lines, var_name, input_names, next_index


def _spatial_relayout_shape_call(expr: object) -> tuple[str, object, str] | None:
    if not isinstance(expr, FuncCall) or len(expr.args) != 2:
        return None
    if not isinstance(expr.args[1], Identifier):
        return None
    if expr.name == "depthtospace_shape":
        return "otsl_expression_shape_from_depthtospace_shape", expr.args[0], expr.args[1].name
    if expr.name == "spacetodepth_shape":
        return "otsl_expression_shape_from_spacetodepth_shape", expr.args[0], expr.args[1].name
    return None


def _permute_shape_call(expr: object) -> tuple[object, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "permute" or len(expr.args) != 2:
        return None
    perm = expr.args[1]
    if (
        isinstance(perm, FuncCall)
        and perm.name == "attribute"
        and len(perm.args) == 2
        and isinstance(perm.args[0], StringLit)
    ):
        return expr.args[0], perm.args[0].value
    if isinstance(perm, Identifier):
        return expr.args[0], perm.name
    return None


def _reduce_shape_call(expr: object) -> tuple[object, str, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "reduce_shape" or len(expr.args) != 3:
        return None
    axes = expr.args[1]
    keepdims = expr.args[2]
    if (
        isinstance(axes, ShapeLiteral)
        and len(axes.dims) == 1
        and isinstance(axes.dims[0], Identifier)
        and isinstance(keepdims, Identifier)
    ):
        return expr.args[0], axes.dims[0].name, keepdims.name
    return None


def _dft_shape_call(expr: object) -> tuple[object, str, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "dft_shape" or len(expr.args) != 3:
        return None
    if isinstance(expr.args[1], Identifier) and isinstance(expr.args[2], Identifier):
        return expr.args[0], expr.args[1].name, expr.args[2].name
    return None


def _gathernd_shape_call(expr: object) -> tuple[object, object, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "gathernd_shape" or len(expr.args) != 3:
        return None
    if isinstance(expr.args[2], Identifier):
        return expr.args[0], expr.args[1], expr.args[2].name
    return None


def _nll_loss_shape_call(expr: object) -> tuple[object, object, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "nll_loss_shape" or len(expr.args) != 3:
        return None
    if isinstance(expr.args[2], Identifier):
        return expr.args[0], expr.args[1], expr.args[2].name
    return None


def _pool_shape_call(expr: object) -> tuple[object, tuple[str, str, str, str, str, str]] | None:
    if not isinstance(expr, FuncCall) or expr.name != "pool_shape" or len(expr.args) != 7:
        return None
    attrs: list[str] = []
    for arg in expr.args[1:]:
        if not isinstance(arg, Identifier):
            return None
        attrs.append(arg.name)
    return expr.args[0], tuple(attrs)  # type: ignore[return-value]


def _conv_shape_call(
    expr: object,
) -> tuple[object, object, tuple[str, str, str, str, str, str]] | None:
    if not isinstance(expr, FuncCall) or expr.name != "conv_shape" or len(expr.args) != 8:
        return None
    attrs: list[str] = []
    for arg in expr.args[2:]:
        if not isinstance(arg, Identifier):
            return None
        attrs.append(arg.name)
    return expr.args[0], expr.args[1], tuple(attrs)  # type: ignore[return-value]


def _convtranspose_shape_call(
    expr: object,
) -> tuple[object, object, tuple[str, str, str, str, str, str, str, str]] | None:
    if not isinstance(expr, FuncCall) or expr.name != "convtranspose_shape" or len(expr.args) != 10:
        return None
    attrs: list[str] = []
    for arg in expr.args[2:]:
        if not isinstance(arg, Identifier):
            return None
        attrs.append(arg.name)
    return expr.args[0], expr.args[1], tuple(attrs)  # type: ignore[return-value]


def _binary_shape_call(expr: object, name: str) -> tuple[object, object] | None:
    if isinstance(expr, FuncCall) and expr.name == name and len(expr.args) == 2:
        return expr.args[0], expr.args[1]
    return None


def _roialign_shape_call(expr: object) -> tuple[object, object, str, str] | None:
    if not isinstance(expr, FuncCall) or expr.name != "roialign_shape" or len(expr.args) != 4:
        return None
    if isinstance(expr.args[2], Identifier) and isinstance(expr.args[3], Identifier):
        return expr.args[0], expr.args[1], expr.args[2].name, expr.args[3].name
    return None


def _literal_shape_dims(expr: object) -> tuple[tuple[str, int, str | None], ...] | None:
    if not isinstance(expr, ShapeLiteral):
        return None
    dims: list[tuple[str, int, str | None]] = []
    for dim in expr.dims:
        if isinstance(dim, NumberLit):
            dims.append(("OTSL_GENERATED_DIM_VALUE", dim.value, None))
        elif isinstance(dim, UnknownDim):
            dims.append(("OTSL_GENERATED_DIM_UNKNOWN", 0, None))
        elif (
            isinstance(dim, FuncCall)
            and dim.name == "unknown_nonnegative"
            and len(dim.args) == 0
        ):
            dims.append(("OTSL_GENERATED_DIM_UNKNOWN", 0, None))
        elif isinstance(dim, FuncCall) and dim.name == "rank" and len(dim.args) == 1:
            input_name = _input_reference_name(dim.args[0])
            if input_name is None:
                return None
            dims.append(("OTSL_GENERATED_DIM_INPUT_RANK", 0, input_name))
        elif isinstance(dim, FuncCall) and dim.name == "dim" and len(dim.args) == 2:
            input_name = _input_reference_name(dim.args[0])
            if input_name is None or not isinstance(dim.args[1], NumberLit):
                return None
            dims.append(("OTSL_GENERATED_DIM_INPUT_DIM", dim.args[1].value, input_name))
        else:
            return None
    return tuple(dims)


def _literal_shape_code(target: str, dims: tuple[tuple[str, int, str | None], ...]) -> str:
    if not dims:
        return (
            "    if (!otsl_shape_from_literal(value_map, "
            f"{_output_var(target)}, 0, 0)) {{\n"
            "        return 0;\n"
            "    }"
        )
    var_name = f"dims_{_c_ident(target)}"
    lines = [
        "    {",
        f"        OtslGeneratedDimensionSpec {var_name}[] = {{",
    ]
    for kind, value, input_name in dims:
        input_value = _input_var(input_name) if input_name is not None else "OTSL_STRING_NULL"
        lines.append(f"            {{{kind}, {value}, {input_value}}},")
    lines.extend(
        [
            "        };",
            "        if (!otsl_shape_from_literal(value_map, "
            f"{_output_var(target)}, {var_name}, {len(dims)})) {{",
            "            return 0;",
            "        }",
            "    }",
        ]
    )
    return "\n".join(lines)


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
