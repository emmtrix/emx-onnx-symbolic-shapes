#ifndef OTSL_C_H
#define OTSL_C_H

#include <stddef.h>
#include <stdint.h>

typedef struct OtslModel OtslModel;

typedef struct OtslAllocator {
    void *(*alloc)(void *allocator_data, size_t size);
    void (*free)(void *allocator_data, void *pointer);
    void *allocator_data;
} OtslAllocator;

typedef struct OtslString {
    const char *data;
    size_t length;
} OtslString;

typedef enum OtslDimensionKind {
    OTSL_DIMENSION_UNKNOWN = 0,
    OTSL_DIMENSION_VALUE = 1,
    OTSL_DIMENSION_PARAM = 2
} OtslDimensionKind;

typedef struct OtslDimension {
    OtslDimensionKind kind;
    int64_t value;
    const char *param;
} OtslDimension;

typedef struct OtslInferredShape {
    OtslString name;
    int has_elem_type;
    int32_t elem_type;
    int has_shape;
    size_t rank;
    OtslDimension *dims;
    size_t dim_capacity;
} OtslInferredShape;

typedef struct OtslInferenceResult {
    OtslInferredShape *outputs;
    size_t output_count;
    size_t output_capacity;
} OtslInferenceResult;

OtslModel *otsl_model_create(const unsigned char *data, size_t length, OtslAllocator *allocator);
void otsl_model_destroy(OtslModel *model, OtslAllocator *allocator);

OtslInferenceResult *otsl_infer_shapes(OtslModel *model, OtslAllocator *allocator);
void otsl_inference_result_destroy(OtslInferenceResult *result, OtslAllocator *allocator);

#endif
