// OTSL specs as onnx type and shape inference functions (RFC section 19).
//
// OtslSchemaRegistry wraps onnx's schema registry. For an operator with a
// spec it hands out a copy of the operator's schema whose
// TypeAndShapeInferenceFunction evaluates the spec on onnx's
// InferenceContext; for a custom operator without a schema it hands out a
// schema that only carries that function. onnx's own InferShapes then runs
// the specs instead of its C++ inference functions.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/defs/shape_inference.h"
#include "onnx/onnx_pb.h"
#include "onnx/shape_inference/implementation.h"
#include "otsl/ast.h"

namespace otsl {

// "" and "ai.onnx" both name the default ONNX domain.
std::string normalize_domain(const std::string& domain);

// Specs keyed by (normalized domain, lowercase op_type).
class SpecLibrary {
 public:
  // Load <dir>/<op>.otsl (default domain) and <dir>/<domain>/<op>.otsl.
  // Throws on a file that does not parse.
  void load_directory(const std::string& dir);
  void add(const std::string& domain, const std::string& op_type, std::vector<ShapeSpec> blocks);
  const std::vector<ShapeSpec>* find(const std::string& domain, const std::string& op_type) const;
  bool contains(const std::string& domain, const std::string& op_type) const { return find(domain, op_type); }
  size_t size() const { return specs_.size(); }

 private:
  std::map<std::pair<std::string, std::string>, std::vector<ShapeSpec>> specs_;
};

// The specs a model embeds for its custom operators: metadata_props entries
// with the key otsl/<domain>/<op_type> (otsl/embedding.py). An invalid entry
// is skipped and described in `warnings`.
SpecLibrary embedded_specs(const onnx::ModelProto& model, std::vector<std::string>* warnings);

// What happened to the nodes whose schema the registry replaced. The nodes
// of a control-flow body count every time the body is inferred.
struct InferenceStats {
  std::atomic<int64_t> evaluated{0};    // a rule block ran
  std::atomic<int64_t> no_block{0};     // no rule block applies to the opset: node skipped
  std::atomic<int64_t> invalid{0};      // a require failed or results conflict
};

// Names for the fresh dimensions of `?` (unk__N in the reference
// implementation): unique within a model, so that two outputs of a node can
// share one. Names the model already uses are skipped.
class DimNamer {
 public:
  void reserve(const onnx::ModelProto& model);
  std::string next();

 private:
  std::mutex mutex_;
  std::set<std::string> reserved_;
  int64_t count_ = 0;
};

// Evaluate `spec` on the node of `ctx` and write the inferred output types.
// A fresh dimension gets a name from `namer`, or stays anonymous without one.
// Throws onnx::InferenceError (fail_shape_inference) when the node violates
// a require.
void infer_with_spec(const ShapeSpec& spec, onnx::InferenceContext& ctx, DimNamer* namer = nullptr);

// Record the contents of the integer and boolean initializers of `graph` (at
// most 64 elements) as propagated values. onnx hands the types of a graph to
// a control-flow body inside it but not its initializers; call this for the
// main graph on the DataValueMap passed to InferShapes, so that the bodies
// see them.
void add_initializer_values(const onnx::GraphProto& graph, onnx::shape_inference::DataValueMap& values);

class OtslSchemaRegistry : public onnx::ISchemaRegistry {
 public:
  // When no rule block of an operator's spec applies to the opset: kSkip
  // leaves the node uninferred, kOnnx runs onnx's inference function.
  enum class Fallback { kSkip, kOnnx };

  OtslSchemaRegistry(const SpecLibrary& bundled, SpecLibrary embedded, Fallback fallback = Fallback::kSkip,
                     const onnx::ISchemaRegistry* base = onnx::OpSchemaRegistry::Instance());

  const onnx::OpSchema* GetSchema(const std::string& key, int maxInclusiveVersion,
                                  const std::string& domain) const override;

  InferenceStats& stats() const { return stats_; }
  // Names for fresh dimensions; reserve the names of the model to infer.
  DimNamer& namer() const { return namer_; }

 private:
  const SpecLibrary& bundled_;
  SpecLibrary embedded_;
  Fallback fallback_;
  const onnx::ISchemaRegistry* base_;
  mutable std::mutex mutex_;
  mutable std::map<std::tuple<std::string, std::string, int>, std::unique_ptr<onnx::OpSchema>> cache_;
  mutable InferenceStats stats_;
  mutable DimNamer namer_;
};

}  // namespace otsl
