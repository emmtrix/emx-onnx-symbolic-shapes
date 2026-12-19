// Values of the OTSL evaluator and the numerical dimension algebra.
//
// The reference implementation evaluates OTSL on Python values; this file
// reproduces the subset the specs use, with Python's semantics:
//
//   None   anonymous unknown dimension, absent value
//   Bool   Python bool (an int in arithmetic, but not a known dimension)
//   Int    Python int: a known dimension or an integer attribute/element
//   Float  Python float
//   Str    Python str: a dimension name (dim_param, fresh `?` name) or a
//          string attribute; the numerical algebra treats every str as a name
//   List   Python list: shapes, lists of shapes, attribute lists, values
//   Type   onnx.TypeProto: a full ONNX type (otsl/types.h)
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace otsl {

// A node-local evaluation error; `kind` is the Python exception class the
// reference implementation raises (ValueError, TypeError, IndexError,
// NameError, ZeroDivisionError, KeyError). Model-level inference treats it
// as the failure of one statement (RFC sections 17, 18).
class EvalError : public std::runtime_error {
 public:
  EvalError(std::string kind_, const std::string& message)
      : std::runtime_error(kind_ + ": " + message), kind(std::move(kind_)) {}
  std::string kind;
};

// A falsy `require` or conflicting results: the node is invalid.
class ConstraintViolation : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

[[noreturn]] void value_error(const std::string& message);
[[noreturn]] void type_error(const std::string& message);
[[noreturn]] void index_error(const std::string& message);

struct Type;

class Value {
 public:
  enum class Kind { None, Bool, Int, Float, Str, List, Type };

  Value() = default;
  static Value boolean(bool b);
  static Value integer(int64_t i);
  static Value real(double f);
  static Value str(std::string s);
  static Value list(std::vector<Value> items = {});
  static Value type(Type t);

  Kind kind() const { return kind_; }
  bool is_none() const { return kind_ == Kind::None; }
  bool is_bool() const { return kind_ == Kind::Bool; }
  bool is_int() const { return kind_ == Kind::Int; }
  bool is_float() const { return kind_ == Kind::Float; }
  bool is_str() const { return kind_ == Kind::Str; }
  bool is_list() const { return kind_ == Kind::List; }
  bool is_type() const { return kind_ == Kind::Type; }
  // int, bool or float: a Python number.
  bool is_number() const { return kind_ == Kind::Int || kind_ == Kind::Bool || kind_ == Kind::Float; }

  int64_t int_value() const { return i_; }  // Int or Bool
  double float_value() const { return f_; }
  const std::string& str_value() const { return s_; }
  const std::vector<Value>& items() const;
  std::vector<Value>& items();
  const Type& type_value() const;

  // repr() of the value, for messages.
  std::string repr() const;

 private:
  Kind kind_ = Kind::None;
  int64_t i_ = 0;
  double f_ = 0.0;
  std::string s_;
  std::vector<Value> list_;
  std::shared_ptr<const Type> type_;
};

using List = std::vector<Value>;

// --- Python semantics ------------------------------------------------------

std::string type_name(const Value& v);
bool truth(const Value& v);                        // bool(v)
bool py_eq(const Value& a, const Value& b);        // a == b
bool py_lt(const Value& a, const Value& b);        // a < b (TypeError if unordered)
int64_t py_int(const Value& v);                    // int(v)
double py_float(const Value& v);                   // float(v)
List py_list(const Value& v);                      // list(v)
size_t py_len(const Value& v);                     // len(v)
Value py_getitem(const Value& obj, const Value& index);  // obj[index]
const Value& item_at(const List& list, int64_t index);   // list[index], negative from the end
Value py_add(const Value& a, const Value& b);      // a + b
Value py_sub(const Value& a, const Value& b);
Value py_mul(const Value& a, const Value& b);
Value py_floordiv(const Value& a, const Value& b);
Value py_mod(const Value& a, const Value& b);
Value py_truediv(const Value& a, const Value& b);  // a / b, a float
Value py_neg(const Value& a);
bool py_compare(const std::string& op, const Value& a, const Value& b);

// --- Numerical dimension algebra (otsl/dim_algebra.py) ----------------------

bool is_known(const Value& v);               // a concrete dimension: int, not bool
bool is_name(const Value& v);                // a dimension name: any str
bool is_symbolic_or_unknown(const Value& v);  // a name or None
bool is_const(const Value& v, int64_t c);
Value dim_add(const Value& a, const Value& b);
Value dim_sub(const Value& a, const Value& b);
Value dim_mul(const Value& a, const Value& b);
Value dim_floordiv(const Value& a, const Value& b);
Value dim_ceildiv(const Value& a, const Value& b);
Value dim_prod(const List& dims);
// The comparison `op` of two dimensions: 1 true, 0 false, -1 not decided.
int dim_decide(const std::string& op, const Value& a, const Value& b);
// The OTSL comparison operator (algebra.compare): returns a Bool value.
Value dim_compare(const std::string& op, const Value& a, const Value& b);

List to_shape(const Value& v);  // _to_shape: a list, else TypeError

}  // namespace otsl
