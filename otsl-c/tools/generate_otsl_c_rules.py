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
    FuncCall,
    Identifier,
    IndexExpr,
    NumberLit,
    ResultStmt,
    ShapeLiteral,
    ShapeSpec,
    UnknownDim,
)
from otsl.loader import load_all_specs


@dataclass(frozen=True)
class GeneratedStatement:
    code: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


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
    output_names = set(spec.outputs)
    statements: list[GeneratedStatement] = []

    for stmt in spec.statements:
        if not isinstance(stmt, ResultStmt):
            raise NotImplementedError(f"unsupported statement {type(stmt).__name__}")
        if stmt.target not in output_names:
            raise NotImplementedError(f"unknown output {stmt.target!r}")
        statements.append(_compile_result_stmt(stmt, input_names))

    return statements


def _compile_result_stmt(stmt: ResultStmt, input_names: set[str]) -> GeneratedStatement:
    for input_name in sorted(input_names):
        if stmt.field == "shape" and _is_func_of_input(stmt.expr, "shape", input_name):
            return GeneratedStatement(
                "    if (!otsl_result_shape_from_shape(value_map, "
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
        literal_dims = _literal_shape_dims(stmt.expr)
        if literal_dims is not None:
            return GeneratedStatement(
                _literal_shape_code(stmt.target, literal_dims),
                input_names=(),
                output_names=(stmt.target,),
            )
        shape_expr = _compile_shape_expr(stmt.target, stmt.expr)
        if shape_expr is not None:
            code, expr_inputs = shape_expr
            return GeneratedStatement(
                code,
                input_names=expr_inputs,
                output_names=(stmt.target,),
            )
    raise NotImplementedError(f"unsupported result {stmt.target}.{stmt.field}")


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
    return _is_first_index_of_identifier(expr, identifier)


def _is_first_index_of_identifier(expr: object, identifier: str) -> bool:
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


def _compile_shape_expr(
    target: str,
    expr: object,
) -> tuple[str, tuple[str, ...]] | None:
    compiled = _compile_shape_value_expr(expr, "expr", 0)
    if compiled is None:
        return None
    lines, var_name, input_names = compiled
    code_lines = ["    {"]
    code_lines.extend(f"        {line}" for line in lines)
    code_lines.extend(
        [
            "        if (!otsl_result_shape_from_expression(value_map, "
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
) -> tuple[list[str], str, tuple[str, ...]] | None:
    var_name = f"{prefix}_{index}"
    if isinstance(expr, FuncCall) and expr.name == "shape" and len(expr.args) == 1:
        input_name = _input_reference_name(expr.args[0])
        if input_name is None:
            return None
        return (
            [
                f"OtslInferredShape {var_name};",
                f"otsl_shape_init(&{var_name});",
                "if (!otsl_expression_shape_from_shape(value_map, "
                f"{_input_var(input_name)}, &{var_name})) {{",
                "    return 0;",
                "}",
            ],
            var_name,
            (input_name,),
        )
    return None


def _literal_shape_dims(expr: object) -> tuple[tuple[str, int], ...] | None:
    if not isinstance(expr, ShapeLiteral):
        return None
    dims: list[tuple[str, int]] = []
    for dim in expr.dims:
        if isinstance(dim, NumberLit):
            dims.append(("OTSL_GENERATED_DIM_VALUE", dim.value))
        elif isinstance(dim, UnknownDim):
            dims.append(("OTSL_GENERATED_DIM_UNKNOWN", 0))
        elif (
            isinstance(dim, FuncCall)
            and dim.name == "unknown_nonnegative"
            and len(dim.args) == 0
        ):
            dims.append(("OTSL_GENERATED_DIM_UNKNOWN", 0))
        else:
            return None
    return tuple(dims)


def _literal_shape_code(target: str, dims: tuple[tuple[str, int], ...]) -> str:
    if not dims:
        return (
            "    if (!otsl_result_shape_from_literal(value_map, "
            f"{_output_var(target)}, 0, 0)) {{\n"
            "        return 0;\n"
            "    }"
        )
    var_name = f"dims_{_c_ident(target)}"
    lines = [
        "    {",
        f"        OtslGeneratedDimensionSpec {var_name}[] = {{",
    ]
    for kind, value in dims:
        lines.append(f"            {{{kind}, {value}}},")
    lines.extend(
        [
            "        };",
            "        if (!otsl_result_shape_from_literal(value_map, "
            f"{_output_var(target)}, {var_name}, {len(dims)})) {{",
            "            return 0;",
            "        }",
            "    }",
        ]
    )
    return "\n".join(lines)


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
        f"(OtslString){{{_c_string(op)}, {len(op)}}})) {{",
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
