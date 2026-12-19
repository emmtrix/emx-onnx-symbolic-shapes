// Lexer, parser and rule block conditions; a line-by-line port of
// otsl/lexer.py, otsl/parser.py and otsl/conditions.py.
#include "otsl/parser.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>

namespace otsl {

SyntaxError::SyntaxError(const std::string& kind, const std::string& message, int line_, int col_)
    : std::runtime_error(kind + " error at " + std::to_string(line_) + ":" + std::to_string(col_) + ": " + message),
      line(line_),
      col(col_) {}

namespace {

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

enum class Tok {
  RULES, INPUTS, OUTPUTS, ATTRIBUTES, REQUIRE, LET, RESULT, IF, THEN, ELSE, AND, OR,
  LBRACE, RBRACE, LPAREN, RPAREN, LBRACKET, RBRACKET, SEMICOLON, COMMA, COLON, DOT,
  EQ, NEQ, LT, GT, LTE, GTE, ASSIGN, PLUS, MINUS, STAR, QUESTION,
  NUMBER, IDENT, STRING, END,
};

const char* tok_name(Tok t) {
  static const char* names[] = {
      "RULES", "INPUTS", "OUTPUTS", "ATTRIBUTES", "REQUIRE", "LET", "RESULT", "IF", "THEN", "ELSE", "AND", "OR",
      "LBRACE", "RBRACE", "LPAREN", "RPAREN", "LBRACKET", "RBRACKET", "SEMICOLON", "COMMA", "COLON", "DOT",
      "EQ", "NEQ", "LT", "GT", "LTE", "GTE", "ASSIGN", "PLUS", "MINUS", "STAR", "QUESTION",
      "NUMBER", "IDENT", "STRING", "EOF",
  };
  return names[static_cast<int>(t)];
}

struct Token {
  Tok type;
  std::string value;
  int line;
  int col;
};

std::string repr(const std::string& s) {
  return "'" + s + "'";
}

[[noreturn]] void lex_error(const std::string& message, int line, int col) {
  throw SyntaxError("Lex", message, line, col);
}

[[noreturn]] void parse_error(const std::string& message, int line, int col) {
  throw SyntaxError("Parse", message, line, col);
}

bool is_neg_num_predecessor(Tok t) {
  switch (t) {
    case Tok::COMMA: case Tok::LPAREN: case Tok::LBRACKET: case Tok::ASSIGN: case Tok::PLUS:
    case Tok::MINUS: case Tok::STAR: case Tok::EQ: case Tok::NEQ: case Tok::LT: case Tok::GT:
    case Tok::LTE: case Tok::GTE: case Tok::COLON: case Tok::REQUIRE: case Tok::IF: case Tok::THEN:
    case Tok::ELSE: case Tok::AND: case Tok::OR:
      return true;
    default:
      return false;
  }
}

bool is_digit(char c) {
  return c >= '0' && c <= '9';
}

bool is_alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

std::vector<Token> tokenize(const std::string& source) {
  static const std::map<std::string, Tok> keywords = {
      {"rules", Tok::RULES}, {"inputs", Tok::INPUTS}, {"outputs", Tok::OUTPUTS},
      {"attributes", Tok::ATTRIBUTES}, {"require", Tok::REQUIRE}, {"let", Tok::LET},
      {"result", Tok::RESULT}, {"if", Tok::IF}, {"then", Tok::THEN}, {"else", Tok::ELSE},
      {"and", Tok::AND}, {"or", Tok::OR},
  };
  static const std::map<std::string, Tok> two_char = {
      {"==", Tok::EQ}, {"!=", Tok::NEQ}, {"<=", Tok::LTE}, {">=", Tok::GTE},
  };
  static const std::map<char, Tok> single_char = {
      {'{', Tok::LBRACE}, {'}', Tok::RBRACE}, {'(', Tok::LPAREN}, {')', Tok::RPAREN},
      {'[', Tok::LBRACKET}, {']', Tok::RBRACKET}, {';', Tok::SEMICOLON}, {',', Tok::COMMA},
      {':', Tok::COLON}, {'.', Tok::DOT}, {'=', Tok::ASSIGN}, {'+', Tok::PLUS},
      {'-', Tok::MINUS}, {'*', Tok::STAR}, {'?', Tok::QUESTION}, {'<', Tok::LT}, {'>', Tok::GT},
  };

  std::vector<Token> tokens;
  size_t i = 0;
  int line = 1;
  int col = 1;
  const size_t length = source.size();
  while (i < length) {
    const char ch = source[i];
    if (ch == ' ' || ch == '\t' || ch == '\r') {
      ++i;
      ++col;
      continue;
    }
    if (ch == '\n') {
      ++i;
      ++line;
      col = 1;
      continue;
    }
    if (ch == '#' || (ch == '/' && i + 1 < length && source[i + 1] == '/')) {
      while (i < length && source[i] != '\n') ++i;
      continue;
    }
    const int start_col = col;
    if (ch == '"') {
      size_t j = i + 1;
      while (j < length && source[j] != '"') {
        if (source[j] == '\n') lex_error("Unterminated string literal", line, start_col);
        ++j;
      }
      if (j >= length) lex_error("Unterminated string literal", line, start_col);
      tokens.push_back({Tok::STRING, source.substr(i + 1, j - i - 1), line, start_col});
      col += static_cast<int>(j - i + 1);
      i = j + 1;
      continue;
    }
    if (is_digit(ch)) {
      size_t j = i;
      while (j < length && is_digit(source[j])) ++j;
      tokens.push_back({Tok::NUMBER, source.substr(i, j - i), line, start_col});
      col += static_cast<int>(j - i);
      i = j;
      continue;
    }
    if (ch == '-' && i + 1 < length && is_digit(source[i + 1])) {
      if (tokens.empty() || is_neg_num_predecessor(tokens.back().type)) {
        size_t j = i + 1;
        while (j < length && is_digit(source[j])) ++j;
        tokens.push_back({Tok::NUMBER, source.substr(i, j - i), line, start_col});
        col += static_cast<int>(j - i);
        i = j;
        continue;
      }
    }
    if (is_alpha(ch) || ch == '_') {
      size_t j = i;
      while (j < length && (is_alpha(source[j]) || is_digit(source[j]) || source[j] == '_')) ++j;
      std::string word = source.substr(i, j - i);
      auto kw = keywords.find(word);
      tokens.push_back({kw == keywords.end() ? Tok::IDENT : kw->second, word, line, start_col});
      col += static_cast<int>(j - i);
      i = j;
      continue;
    }
    if (i + 1 < length) {
      auto two = two_char.find(source.substr(i, 2));
      if (two != two_char.end()) {
        tokens.push_back({two->second, two->first, line, start_col});
        i += 2;
        col += 2;
        continue;
      }
    }
    auto single = single_char.find(ch);
    if (single != single_char.end()) {
      tokens.push_back({single->second, std::string(1, ch), line, start_col});
      ++i;
      ++col;
      continue;
    }
    lex_error("Unexpected character " + repr(std::string(1, ch)), line, start_col);
  }
  tokens.push_back({Tok::END, "", line, col});
  return tokens;
}

// ---------------------------------------------------------------------------
// Conditions
// ---------------------------------------------------------------------------

const std::set<std::string> kConditionVariables = {"opset"};

bool is_comparison(const std::string& op) {
  return op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=";
}

void validate_condition(const ExprPtr& expr) {
  if (expr->kind == Expr::Kind::BinOp && (expr->text == "and" || expr->text == "or")) {
    validate_condition(expr->args[0]);
    validate_condition(expr->args[1]);
    return;
  }
  if (expr->kind == Expr::Kind::BinOp && is_comparison(expr->text)) {
    const Expr* name = nullptr;
    int names = 0;
    int numbers = 0;
    for (const auto& operand : expr->args) {
      if (operand->kind == Expr::Kind::Identifier) {
        name = operand.get();
        ++names;
      } else if (operand->kind == Expr::Kind::Number) {
        ++numbers;
      }
    }
    if (names == 1 && numbers == 1) {
      if (!kConditionVariables.count(name->text)) {
        throw std::invalid_argument(
            "Unknown condition variable " + repr(name->text) + "; expected one of ['opset']");
      }
      return;
    }
  }
  throw std::invalid_argument(
      "A rule block condition compares a condition variable with an integer "
      "(opset >= 13, 7 <= opset < 10), combined with 'and' / 'or'");
}

// Opset value for "latest": compares above every literal.
constexpr double kLatest = std::numeric_limits<double>::infinity();

bool eval_condition_at(const ExprPtr& expr, double opset) {
  if (!expr) return true;
  if (expr->text == "and") return eval_condition_at(expr->args[0], opset) && eval_condition_at(expr->args[1], opset);
  if (expr->text == "or") return eval_condition_at(expr->args[0], opset) || eval_condition_at(expr->args[1], opset);
  auto value = [&](const ExprPtr& operand) {
    return operand->kind == Expr::Kind::Number ? static_cast<double>(operand->number) : opset;
  };
  const double a = value(expr->args[0]);
  const double b = value(expr->args[1]);
  const std::string& op = expr->text;
  if (op == "==") return a == b;
  if (op == "!=") return a != b;
  if (op == "<") return a < b;
  if (op == "<=") return a <= b;
  if (op == ">") return a > b;
  return a >= b;
}

void literals(const ExprPtr& expr, std::set<int64_t>& out) {
  if (!expr) return;
  if (expr->kind == Expr::Kind::Number) out.insert(expr->number);
  if (expr->kind == Expr::Kind::BinOp) {
    literals(expr->args[0], out);
    literals(expr->args[1], out);
  }
}

// Index of a block that applies to the same opset as an earlier one, with a message.
std::optional<std::pair<size_t, std::string>> check_disjoint(const std::vector<ShapeSpec>& blocks) {
  if (blocks.size() < 2) return std::nullopt;
  std::set<int64_t> bounds;
  for (const auto& b : blocks) literals(b.condition, bounds);
  std::set<int64_t> candidates = {1};
  for (int64_t n : bounds) {
    for (int64_t m : {n - 1, n, n + 1}) {
      if (m >= 1) candidates.insert(m);
    }
  }
  for (int64_t opset : candidates) {
    std::vector<size_t> matching;
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (eval_condition_at(blocks[i].condition, static_cast<double>(opset))) matching.push_back(i);
    }
    if (matching.size() > 1) {
      return std::make_pair(
          matching[1], "Rule blocks " + std::to_string(matching[0] + 1) + " and " +
                           std::to_string(matching[1] + 1) + " both apply to opset " + std::to_string(opset));
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

const char* cmp_op(Tok t) {
  switch (t) {
    case Tok::EQ: return "==";
    case Tok::NEQ: return "!=";
    case Tok::LT: return "<";
    case Tok::GT: return ">";
    case Tok::LTE: return "<=";
    case Tok::GTE: return ">=";
    default: return nullptr;
  }
}

std::shared_ptr<Expr> make(Expr::Kind kind, const Token& at, std::string text = "", std::vector<ExprPtr> args = {}) {
  auto e = std::make_shared<Expr>();
  e->kind = kind;
  e->text = std::move(text);
  e->args = std::move(args);
  e->line = at.line;
  e->col = at.col;
  return e;
}

ExprPtr binop(const std::string& op, ExprPtr left, ExprPtr right) {
  auto e = std::make_shared<Expr>();
  e->kind = Expr::Kind::BinOp;
  e->text = op;
  e->line = left->line;
  e->col = left->col;
  e->args = {std::move(left), std::move(right)};
  return e;
}

class Parser {
 public:
  explicit Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

  const Token& cur() const { return tokens_[pos_]; }
  bool peek(Tok t) const { return tokens_[pos_].type == t; }

  const Token& expect(Tok t) {
    const Token& tok = tokens_[pos_];
    if (tok.type != t) {
      parse_error(std::string("Expected ") + tok_name(t) + ", got " + tok_name(tok.type) + " (" + repr(tok.value) + ")",
                  tok.line, tok.col);
    }
    ++pos_;
    return tok;
  }

  const Token& advance() { return tokens_[pos_++]; }

  ShapeSpec parse_spec() {
    expect(Tok::RULES);
    ShapeSpec spec;
    if (!peek(Tok::LBRACE)) {
      const Token tok = cur();
      spec.condition = parse_condition();
      try {
        validate_condition(spec.condition);
      } catch (const std::invalid_argument& e) {
        parse_error(e.what(), tok.line, tok.col);
      }
    }
    expect(Tok::LBRACE);
    while (!peek(Tok::RBRACE) && !peek(Tok::END)) {
      if (peek(Tok::INPUTS)) {
        parse_input_decl(spec.inputs);
      } else if (peek(Tok::OUTPUTS)) {
        const Token tok = cur();
        bool variadic = parse_output_decl(spec.outputs);
        spec.variadic_output = spec.variadic_output || variadic;
        if (spec.variadic_output && spec.outputs.size() != 1) {
          parse_error("A variadic output must be the only output", tok.line, tok.col);
        }
      } else if (peek(Tok::ATTRIBUTES)) {
        expect(Tok::ATTRIBUTES);
        spec.attributes.push_back(expect(Tok::IDENT).value);
        while (peek(Tok::COMMA)) {
          advance();
          spec.attributes.push_back(expect(Tok::IDENT).value);
        }
        expect(Tok::SEMICOLON);
      } else {
        spec.statements.push_back(parse_statement());
      }
    }
    expect(Tok::RBRACE);
    return spec;
  }

 private:
  void parse_input_decl(std::vector<InputDecl>& out) {
    expect(Tok::INPUTS);
    if (!peek(Tok::SEMICOLON)) {
      out.push_back(parse_one_input());
      while (peek(Tok::COMMA)) {
        advance();
        out.push_back(parse_one_input());
      }
    }
    expect(Tok::SEMICOLON);
  }

  InputDecl parse_one_input() {
    InputDecl decl;
    decl.name = expect(Tok::IDENT).value;
    if (peek(Tok::LBRACKET)) {
      advance();
      expect(Tok::RBRACKET);
      decl.variadic = true;
    }
    return decl;
  }

  bool parse_output_decl(std::vector<std::string>& out) {
    expect(Tok::OUTPUTS);
    out.push_back(expect(Tok::IDENT).value);
    bool variadic = false;
    if (peek(Tok::LBRACKET)) {
      advance();
      expect(Tok::RBRACKET);
      variadic = true;
    }
    while (peek(Tok::COMMA)) {
      const Token tok = advance();
      if (variadic) parse_error("A variadic output must be the only output", tok.line, tok.col);
      out.push_back(expect(Tok::IDENT).value);
      if (peek(Tok::LBRACKET)) {
        parse_error("A variadic output must be the only output", cur().line, cur().col);
      }
    }
    expect(Tok::SEMICOLON);
    return variadic;
  }

  Statement parse_statement() {
    const Token tok = cur();
    Statement stmt;
    stmt.line = tok.line;
    if (tok.type == Tok::REQUIRE) {
      advance();
      stmt.kind = Statement::Kind::Require;
      stmt.expr = parse_expr();
    } else if (tok.type == Tok::LET) {
      advance();
      stmt.kind = Statement::Kind::Let;
      stmt.name = expect(Tok::IDENT).value;
      expect(Tok::ASSIGN);
      stmt.expr = parse_expr();
    } else if (tok.type == Tok::RESULT) {
      advance();
      stmt.kind = Statement::Kind::Result;
      stmt.name = expect(Tok::IDENT).value;
      expect(Tok::DOT);
      stmt.field = expect(Tok::IDENT).value;
      expect(Tok::ASSIGN);
      stmt.expr = parse_expr();
    } else {
      parse_error(std::string("Expected statement, got ") + tok_name(tok.type) + " (" + repr(tok.value) + ")",
                  tok.line, tok.col);
    }
    expect(Tok::SEMICOLON);
    return stmt;
  }

  // Rule block conditions -----------------------------------------------------

  ExprPtr parse_condition() {
    if (++depth_ > kMaxDepth) parse_error("the spec nests too deeply", cur().line, cur().col);
    ExprPtr left = parse_condition_and();
    while (peek(Tok::OR)) {
      advance();
      left = binop("or", left, parse_condition_and());
    }
    --depth_;
    return left;
  }

  ExprPtr parse_condition_and() {
    ExprPtr left = parse_condition_term();
    while (peek(Tok::AND)) {
      advance();
      left = binop("and", left, parse_condition_term());
    }
    return left;
  }

  ExprPtr parse_condition_term() {
    if (peek(Tok::LPAREN)) {
      advance();
      ExprPtr inner = parse_condition();
      expect(Tok::RPAREN);
      return inner;
    }
    ExprPtr operand = parse_add();
    std::vector<ExprPtr> comparisons;
    while (const char* op = cmp_op(cur().type)) {
      advance();
      ExprPtr right = parse_add();
      comparisons.push_back(binop(op, operand, right));
      operand = right;
    }
    if (comparisons.empty()) return operand;
    ExprPtr result = comparisons[0];
    for (size_t i = 1; i < comparisons.size(); ++i) result = binop("and", result, comparisons[i]);
    return result;
  }

  // Expressions ---------------------------------------------------------------

  // Nesting depth of expressions: deeper sources are rejected instead of
  // exhausting the stack (an embedded spec comes from the model).
  static constexpr int kMaxDepth = 200;

  ExprPtr parse_expr() {
    if (++depth_ > kMaxDepth) parse_error("the spec nests too deeply", cur().line, cur().col);
    ExprPtr e = parse_or();
    --depth_;
    return e;
  }

  ExprPtr parse_or() {
    ExprPtr left = parse_and();
    while (peek(Tok::OR)) {
      advance();
      left = binop("or", left, parse_and());
    }
    return left;
  }

  ExprPtr parse_and() {
    ExprPtr left = parse_comparison();
    while (peek(Tok::AND)) {
      advance();
      left = binop("and", left, parse_comparison());
    }
    return left;
  }

  ExprPtr parse_comparison() {
    ExprPtr left = parse_add();
    if (const char* op = cmp_op(cur().type)) {
      advance();
      left = binop(op, left, parse_add());
    }
    return left;
  }

  ExprPtr parse_add() {
    ExprPtr left = parse_mul();
    while (peek(Tok::PLUS) || peek(Tok::MINUS)) {
      std::string op = peek(Tok::PLUS) ? "+" : "-";
      advance();
      left = binop(op, left, parse_mul());
    }
    return left;
  }

  ExprPtr parse_mul() {
    ExprPtr left = parse_primary();
    while (peek(Tok::STAR)) {
      advance();
      left = binop("*", left, parse_primary());
    }
    return left;
  }

  ExprPtr parse_primary() {
    const Token tok = cur();
    switch (tok.type) {
      case Tok::NUMBER: {
        advance();
        auto e = make(Expr::Kind::Number, tok);
        errno = 0;
        const long long v = std::strtoll(tok.value.c_str(), nullptr, 10);
        if (errno == ERANGE) parse_error("Integer literal out of range " + repr(tok.value), tok.line, tok.col);
        e->number = v;
        return e;
      }
      case Tok::QUESTION:
        advance();
        return make(Expr::Kind::Unknown, tok);
      case Tok::STRING:
        advance();
        return make(Expr::Kind::String, tok, tok.value);
      case Tok::LBRACKET: {
        advance();
        std::vector<ExprPtr> dims;
        if (!peek(Tok::RBRACKET)) {
          dims.push_back(parse_expr());
          while (peek(Tok::COMMA)) {
            advance();
            dims.push_back(parse_expr());
          }
        }
        expect(Tok::RBRACKET);
        return make(Expr::Kind::Shape, tok, "", std::move(dims));
      }
      case Tok::LPAREN: {
        advance();
        ExprPtr e = parse_expr();
        expect(Tok::RPAREN);
        return e;
      }
      case Tok::IF: {
        advance();
        ExprPtr cond = parse_expr();
        expect(Tok::THEN);
        ExprPtr then_expr = parse_expr();
        expect(Tok::ELSE);
        ExprPtr else_expr = parse_expr();
        return make(Expr::Kind::If, tok, "", {cond, then_expr, else_expr});
      }
      case Tok::IDENT: {
        advance();
        if (peek(Tok::LPAREN)) {
          advance();
          std::vector<ExprPtr> args;
          if (!peek(Tok::RPAREN)) {
            args.push_back(parse_expr());
            while (peek(Tok::COMMA)) {
              advance();
              args.push_back(parse_expr());
            }
          }
          expect(Tok::RPAREN);
          return make(Expr::Kind::Call, tok, tok.value, std::move(args));
        }
        if (peek(Tok::LBRACKET)) {
          advance();
          ExprPtr index = parse_expr();
          expect(Tok::RBRACKET);
          return make(Expr::Kind::Index, tok, "", {make(Expr::Kind::Identifier, tok, tok.value), index});
        }
        return make(Expr::Kind::Identifier, tok, tok.value);
      }
      default:
        parse_error(std::string("Expected expression, got ") + tok_name(tok.type) + " (" + repr(tok.value) + ")",
                    tok.line, tok.col);
    }
  }

  std::vector<Token> tokens_;
  size_t pos_ = 0;
  int depth_ = 0;
};

}  // namespace

std::vector<ShapeSpec> parse_rules(const std::string& source) {
  Parser parser(tokenize(source));
  std::vector<ShapeSpec> blocks;
  std::vector<int> lines;
  while (true) {
    lines.push_back(parser.cur().line);
    blocks.push_back(parser.parse_spec());
    if (parser.peek(Tok::END)) break;
    if (!parser.peek(Tok::RULES)) {
      const Token& tok = parser.cur();
      parse_error(std::string("Unexpected trailing token ") + tok_name(tok.type) + " (" + repr(tok.value) + ")",
                  tok.line, tok.col);
    }
  }
  if (auto overlap = check_disjoint(blocks)) {
    parse_error(overlap->second, lines[overlap->first], 1);
  }
  return blocks;
}

bool eval_condition(const ExprPtr& condition, std::optional<int64_t> opset) {
  return eval_condition_at(condition, opset ? static_cast<double>(*opset) : kLatest);
}

const ShapeSpec* select_spec(const std::vector<ShapeSpec>& blocks, std::optional<int64_t> opset) {
  for (const auto& block : blocks) {
    if (eval_condition(block.condition, opset)) return &block;
  }
  return nullptr;
}

}  // namespace otsl
