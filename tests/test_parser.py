"""Tests for the OTSL parser."""

from pathlib import Path

import pytest

from otsl.ast import (
    BinOp,
    FuncCall,
    Identifier,
    IfExpr,
    IndexExpr,
    InputDecl,
    LetStmt,
    NumberLit,
    RequireStmt,
    ResultStmt,
    ShapeLiteral,
    ShapeSpec,
    StringLit,
    UnknownDim,
)
from otsl.conditions import select_spec
from otsl.parser import ParseError, parse, parse_rules


# ---------------------------------------------------------------
# Basic structure
# ---------------------------------------------------------------

class TestBasicParsing:
    def test_empty_rules(self) -> None:
        spec = parse("rules { }")
        assert spec == ShapeSpec()

    def test_inputs_outputs(self) -> None:
        spec = parse("rules { inputs A, B; outputs Y; }")
        assert spec.inputs == [InputDecl("A"), InputDecl("B")]
        assert spec.outputs == ["Y"]

    def test_variadic_input(self) -> None:
        spec = parse("rules { inputs Xs[]; outputs Y; }")
        assert spec.inputs == [InputDecl("Xs", variadic=True)]

    def test_variadic_output(self) -> None:
        spec = parse("rules { inputs Xs[]; outputs Ys[]; }")
        assert spec.outputs == ["Ys"]
        assert spec.variadic_output is True
        assert parse("rules { outputs Y, Z; }").variadic_output is False

    def test_attributes(self) -> None:
        spec = parse("rules { attributes axis, perm; }")
        assert spec.attributes == ["axis", "perm"]


# ---------------------------------------------------------------
# Statements
# ---------------------------------------------------------------

class TestStatements:
    def test_require(self) -> None:
        spec = parse("rules { require dim(A,-1) == dim(B,-2); }")
        stmt = spec.statements[0]
        assert isinstance(stmt, RequireStmt)
        assert isinstance(stmt.expr, BinOp)
        assert stmt.expr.op == "=="

    def test_let(self) -> None:
        spec = parse("rules { let x = dim(A,0); }")
        stmt = spec.statements[0]
        assert isinstance(stmt, LetStmt)
        assert stmt.name == "x"
        assert isinstance(stmt.expr, FuncCall)

    def test_result(self) -> None:
        spec = parse("rules { outputs Y; result Y.shape = shape(X); }")
        stmt = spec.statements[0]
        assert isinstance(stmt, ResultStmt)
        assert stmt.target == "Y"
        assert stmt.field == "shape"


# ---------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------

class TestExpressions:
    def test_number(self) -> None:
        spec = parse("rules { let x = 42; }")
        assert isinstance(spec.statements[0].expr, NumberLit)
        assert spec.statements[0].expr.value == 42

    def test_negative_number(self) -> None:
        spec = parse("rules { let x = dim(A,-1); }")
        call = spec.statements[0].expr
        assert isinstance(call, FuncCall)
        assert isinstance(call.args[1], NumberLit)
        assert call.args[1].value == -1

    def test_unknown_dim(self) -> None:
        spec = parse("rules { let x = ?; }")
        assert isinstance(spec.statements[0].expr, UnknownDim)

    def test_string_literal(self) -> None:
        spec = parse('rules { let x = "N"; }')
        assert isinstance(spec.statements[0].expr, StringLit)
        assert spec.statements[0].expr.value == "N"

    def test_func_call(self) -> None:
        spec = parse("rules { let x = broadcast(shape(A), shape(B)); }")
        call = spec.statements[0].expr
        assert isinstance(call, FuncCall)
        assert call.name == "broadcast"
        assert len(call.args) == 2

    def test_shape_literal(self) -> None:
        spec = parse("rules { let x = [dim(A,0), dim(B,1)]; }")
        lit = spec.statements[0].expr
        assert isinstance(lit, ShapeLiteral)
        assert len(lit.dims) == 2

    def test_index_expr(self) -> None:
        spec = parse("rules { let x = Xs[0]; }")
        idx = spec.statements[0].expr
        assert isinstance(idx, IndexExpr)
        assert isinstance(idx.obj, Identifier)
        assert idx.obj.name == "Xs"

    def test_if_expr(self) -> None:
        spec = parse("rules { let x = if transA then dim(A,-1) else dim(A,-2); }")
        expr = spec.statements[0].expr
        assert isinstance(expr, IfExpr)

    def test_binary_ops(self) -> None:
        spec = parse("rules { require a + b == c * d; }")
        expr = spec.statements[0].expr
        assert isinstance(expr, BinOp)
        assert expr.op == "=="

    def test_logical_ops(self) -> None:
        spec = parse("rules { require a == 1 and b == 2 or c == 3; }")
        expr = spec.statements[0].expr
        # or has lowest precedence: (a==1 and b==2) or (c==3)
        assert isinstance(expr, BinOp)
        assert expr.op == "or"
        assert isinstance(expr.left, BinOp)
        assert expr.left.op == "and"

    def test_parenthesised_expr(self) -> None:
        spec = parse("rules { let x = (a + b) * c; }")
        expr = spec.statements[0].expr
        assert isinstance(expr, BinOp)
        assert expr.op == "*"
        assert isinstance(expr.left, BinOp)
        assert expr.left.op == "+"

    def test_arithmetic_addition(self) -> None:
        spec = parse("rules { let x = ax + 1; }")
        expr = spec.statements[0].expr
        assert isinstance(expr, BinOp)
        assert expr.op == "+"


# ---------------------------------------------------------------
# RFC example specs
# ---------------------------------------------------------------

class TestRFCExamples:
    def test_matmul(self) -> None:
        src = """
        rules {
          inputs A, B;
          outputs Y;
          require dim(A,-1) == dim(B,-2);
          let batch = broadcast(prefix(A,-2), prefix(B,-2));
          result Y.shape = concat(batch, [dim(A,-2), dim(B,-1)]);
        }
        """
        spec = parse(src)
        assert len(spec.inputs) == 2
        assert spec.outputs == ["Y"]
        assert len(spec.statements) == 3

    def test_concat(self) -> None:
        src = """
        rules {
          inputs Xs[];
          outputs Y;
          attributes axis;
          result Y.shape = concat_shape(Xs, axis);
        }
        """
        spec = parse(src)
        assert spec.inputs[0].variadic is True
        result_stmt = spec.statements[0]
        assert isinstance(result_stmt, ResultStmt)
        assert isinstance(result_stmt.expr, FuncCall)
        assert result_stmt.expr.name == "concat_shape"

    def test_reshape(self) -> None:
        src = """
        rules {
          inputs data, shape_input;
          outputs reshaped;
          let target = shape_value(shape_input);
          result reshaped.shape = resolve_reshape(shape(data), target);
        }
        """
        spec = parse(src)
        assert len(spec.inputs) == 2
        assert spec.outputs == ["reshaped"]

    def test_nonzero(self) -> None:
        src = """
        rules {
          inputs X;
          outputs Y;
          result Y.shape = [rank(X), unknown_nonnegative()];
        }
        """
        spec = parse(src)
        result_stmt = spec.statements[0]
        assert isinstance(result_stmt, ResultStmt)
        assert isinstance(result_stmt.expr, ShapeLiteral)

    def test_gemm(self) -> None:
        src = """
        rules {
          inputs A, B, C;
          outputs Y;
          attributes transA, transB;
          let m = if transA then dim(A,-1) else dim(A,-2);
          let k1 = if transA then dim(A,-2) else dim(A,-1);
          let k2 = if transB then dim(B,-1) else dim(B,-2);
          let n = if transB then dim(B,-2) else dim(B,-1);
          require k1 == k2;
          result Y.shape = [m, n];
        }
        """
        spec = parse(src)
        assert len(spec.statements) == 6


# ---------------------------------------------------------------
# All shipped spec files parse successfully
# ---------------------------------------------------------------

_SPECS_DIR = Path(__file__).resolve().parent.parent / "otsl" / "specs"


@pytest.mark.parametrize(
    "spec_file",
    sorted(_SPECS_DIR.glob("**/*.otsl")),
    ids=lambda p: p.relative_to(_SPECS_DIR).with_suffix("").as_posix(),
)
def test_all_spec_files_parse(spec_file: Path) -> None:
    src = spec_file.read_text(encoding="utf-8")
    blocks = parse_rules(src)
    assert blocks
    for spec in blocks:
        assert isinstance(spec, ShapeSpec)
        assert len(spec.outputs) >= 1


# ---------------------------------------------------------------
# Rule block conditions
# ---------------------------------------------------------------

_BODY = "{ inputs X; outputs Y; result Y.shape = shape(X); }"


def _opsets(blocks: list[ShapeSpec], upto: int = 20) -> list[int | None]:
    """Index of the block that applies to each opset 1..upto (None: none)."""
    found: list[int | None] = []
    for opset in range(1, upto + 1):
        spec = select_spec(blocks, opset)
        found.append(None if spec is None else blocks.index(spec))
    return found


class TestConditions:
    def test_no_condition(self) -> None:
        assert parse(f"rules {_BODY}").condition is None

    def test_single_comparison(self) -> None:
        spec = parse(f"rules opset < 10 {_BODY}")
        assert spec.condition == BinOp("<", Identifier("opset"), NumberLit(10))

    def test_chained_range(self) -> None:
        spec = parse(f"rules 7 <= opset < 10 {_BODY}")
        assert spec.condition == BinOp(
            "and",
            BinOp("<=", NumberLit(7), Identifier("opset")),
            BinOp("<", Identifier("opset"), NumberLit(10)),
        )
        assert _opsets([spec], 11) == [None] * 6 + [0, 0, 0] + [None, None]

    def test_blocks_select_by_opset(self) -> None:
        blocks = parse_rules(
            f"rules opset < 7 {_BODY}\n"
            f"rules 7 <= opset < 13 {_BODY}\n"
            f"rules opset >= 13 {_BODY}"
        )
        assert _opsets(blocks) == [0] * 6 + [1] * 6 + [2] * 8
        # A model that imports no opset of the domain: the latest block.
        assert select_spec(blocks, None) is blocks[2]

    def test_parenthesized_condition(self) -> None:
        spec = parse(f"rules (7 <= opset < 10) or opset == 1 {_BODY}")
        assert _opsets([spec], 11) == [0] + [None] * 5 + [0, 0, 0] + [None, None]

    def test_large_bounds_are_checked_at_the_boundaries(self) -> None:
        blocks = parse_rules(f"rules opset < 1000000 {_BODY}\nrules opset >= 1000000 {_BODY}")
        assert select_spec(blocks, 999999) is blocks[0]
        assert select_spec(blocks, None) is blocks[1]
        with pytest.raises(ParseError, match="opset 1000000"):
            parse_rules(f"rules opset <= 1000000 {_BODY}\nrules opset >= 1000000 {_BODY}")

    def test_gap_selects_nothing(self) -> None:
        blocks = parse_rules(f"rules opset == 1 or opset >= 5 {_BODY}")
        assert _opsets(blocks, 6) == [0, None, None, None, 0, 0]

    def test_overlapping_blocks_are_rejected(self) -> None:
        with pytest.raises(ParseError, match="both apply to opset 9"):
            parse_rules(f"rules opset < 10 {_BODY}\nrules opset >= 9 {_BODY}")
        with pytest.raises(ParseError, match="both apply to opset 4"):
            parse_rules(f"rules opset > 3 {_BODY}\nrules opset != 2 {_BODY}")
        with pytest.raises(ParseError, match="both apply"):
            parse_rules(f"rules {_BODY}\nrules opset < 10 {_BODY}")

    @pytest.mark.parametrize(
        "condition",
        ["domain < 3", "opset < N", "opset + 1 < 3", "opset", "dim(X, 0) == 1", "3 < 4"],
    )
    def test_invalid_conditions(self, condition: str) -> None:
        with pytest.raises(ParseError):
            parse(f"rules {condition} {_BODY}")

    def test_parse_needs_a_single_block(self) -> None:
        with pytest.raises(ParseError, match="at 2:1: .*parse_rules"):
            parse(f"rules opset < 10 {_BODY}\nrules opset >= 10 {_BODY}")

    def test_trailing_tokens(self) -> None:
        with pytest.raises(ParseError, match="trailing"):
            parse_rules(f"rules {_BODY} let")


# ---------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------

class TestParseErrors:
    def test_missing_lbrace(self) -> None:
        with pytest.raises(ParseError):
            parse("rules }")

    def test_missing_semicolon(self) -> None:
        with pytest.raises(ParseError):
            parse("rules { let x = 1 }")

    def test_unexpected_token(self) -> None:
        with pytest.raises(ParseError):
            parse("rules { 42; }")

    def test_error_has_position(self) -> None:
        with pytest.raises(ParseError) as exc_info:
            parse("rules { let x = ; }")
        assert exc_info.value.line >= 1
        assert exc_info.value.col >= 1

    def test_set_membership_is_not_supported(self) -> None:
        with pytest.raises(ParseError):
            parse("rules { require type(X) in {float, double}; }")

    def test_optional_input_marker_is_not_supported(self) -> None:
        with pytest.raises(ParseError):
            parse("rules { inputs X, W, B?; outputs Y; }")

    @pytest.mark.parametrize(
        "src",
        [
            "rules { outputs Ys[], Z; }",
            "rules { outputs Z, Ys[]; }",
            "rules { outputs Z; outputs Ys[]; }",
            "rules { outputs Ys[]; outputs Z; }",
        ],
    )
    def test_variadic_output_must_be_the_only_output(self, src: str) -> None:
        with pytest.raises(ParseError):
            parse(src)


# ---------------------------------------------------------------
# Comments
# ---------------------------------------------------------------

class TestComments:
    def test_hash_comment(self) -> None:
        src = """
        # This is a comment
        rules {
          inputs A; # inline comment
          outputs Y;
        }
        """
        spec = parse(src)
        assert spec.inputs == [InputDecl("A")]

    def test_slash_comment(self) -> None:
        src = """
        // This is a comment
        rules {
          inputs A; // inline comment
          outputs Y;
        }
        """
        spec = parse(src)
        assert spec.inputs == [InputDecl("A")]
