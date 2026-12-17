// Lexer, parser and rule block conditions of OTSL, mirroring otsl/lexer.py,
// otsl/parser.py and otsl/conditions.py.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "otsl/ast.h"

namespace otsl {

// A lexical or syntax error; the message starts like the Python one
// ("Lex error at L:C: ..." / "Parse error at L:C: ...").
class SyntaxError : public std::runtime_error {
 public:
  SyntaxError(const std::string& kind, const std::string& message, int line, int col);
  int line;
  int col;
};

// Parse an OTSL source with one or more rule blocks (otsl.parse_rules).
// Throws SyntaxError, also when two blocks apply to the same opset.
std::vector<ShapeSpec> parse_rules(const std::string& source);

// Evaluate a validated block condition for the given opset; a null condition
// is true. An absent opset (the model does not import the domain) selects
// the block for the latest opset.
bool eval_condition(const ExprPtr& condition, std::optional<int64_t> opset);

// The block of `blocks` that applies to `opset`, or null (otsl.conditions.select_spec).
const ShapeSpec* select_spec(const std::vector<ShapeSpec>& blocks, std::optional<int64_t> opset);

}  // namespace otsl
