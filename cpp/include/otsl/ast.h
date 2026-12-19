// AST of OTSL, mirroring otsl/ast.py (RFC section 16).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace otsl {

struct Expr;
using ExprPtr = std::shared_ptr<const Expr>;

struct Expr {
  enum class Kind {
    Number,      // NumberLit: number
    Unknown,     // UnknownDim: the `?` literal
    Identifier,  // Identifier: text is the name
    String,      // StringLit: text is the value
    BinOp,       // BinOp: text is the operator, args = {left, right}
    Call,        // FuncCall: text is the function name, args are the arguments
    Shape,       // ShapeLiteral: args are the elements
    Index,       // IndexExpr: args = {object, index}
    If,          // IfExpr: args = {condition, then, else}
  };

  Kind kind;
  int64_t number = 0;
  std::string text;
  std::vector<ExprPtr> args;
  int line = 0;
  int col = 0;
};

struct Statement {
  enum class Kind { Require, Let, Result };
  Kind kind;
  std::string name;   // let: the bound name; result: the output name
  std::string field;  // result: shape, type, value or onnx_type
  ExprPtr expr;
  int line = 0;
};

struct InputDecl {
  std::string name;
  bool variadic = false;
};

// One rule block (otsl.ast.ShapeSpec).
struct ShapeSpec {
  std::vector<InputDecl> inputs;
  std::vector<std::string> outputs;
  std::vector<std::string> attributes;
  std::vector<Statement> statements;
  bool variadic_output = false;
  ExprPtr condition;  // null: the block applies to every node
};

}  // namespace otsl
