#include "otsl-c.h"

#include "onnx.pb-c.h"

/* Internal data model */

typedef struct OtslValueShape {
    OtslInferredShape shape;
    OtslInferredShape value;
    int inferred;
} OtslValueShape;

typedef struct OtslValueMapEntry {
    OtslString name;
    size_t value_index;
} OtslValueMapEntry;

typedef struct OtslValueMap {
    OtslValueMapEntry *entries;
    OtslValueShape *values;
    size_t count;
    size_t capacity;
    OtslAllocator *allocator;
} OtslValueMap;

typedef enum OtslGeneratedDimensionKind {
    OTSL_GENERATED_DIM_UNKNOWN = 0,
    OTSL_GENERATED_DIM_VALUE = 1,
    OTSL_GENERATED_DIM_INPUT_RANK = 2,
    OTSL_GENERATED_DIM_INPUT_DIM = 3
} OtslGeneratedDimensionKind;

typedef struct OtslGeneratedDimensionSpec {
    OtslGeneratedDimensionKind kind;
    int64_t value;
    OtslString input_name;
} OtslGeneratedDimensionSpec;

#define otsl_literal(text) (OtslString){text, sizeof(text) - 1}
#define OTSL_STRING_NULL (OtslString){0, 0}

/* Protobuf allocation bridge */

static void *otsl_pb_alloc(void *allocator_data, size_t size) {
    OtslAllocator *allocator = (OtslAllocator *)allocator_data;

    if (allocator == 0 || allocator->alloc == 0) {
        return 0;
    }
    return allocator->alloc(allocator->allocator_data, size);
}

static void otsl_pb_free(void *allocator_data, void *pointer) {
    OtslAllocator *allocator = (OtslAllocator *)allocator_data;

    if (allocator != 0 && allocator->free != 0) {
        allocator->free(allocator->allocator_data, pointer);
    }
}

static ProtobufCAllocator otsl_pb_allocator(OtslAllocator *allocator) {
    ProtobufCAllocator pb_allocator = {otsl_pb_alloc, otsl_pb_free, allocator};
    return pb_allocator;
}

/* String helpers */

static OtslString otsl_string_from_cstring(const char *text) {
    OtslString string = {text, 0};

    if (text != 0) {
        while (text[string.length] != '\0') {
            string.length += 1;
        }
    }
    return string;
}

static int otsl_string_is_empty(OtslString string) {
    return string.data == 0 || string.length == 0;
}

static int otsl_string_equals(OtslString left, OtslString right) {
    if (left.length != right.length) {
        return 0;
    }
    if (left.data == 0 || right.data == 0) {
        return left.data == right.data;
    }
    for (size_t i = 0; i < left.length; ++i) {
        if (left.data[i] != right.data[i]) {
            return 0;
        }
    }
    return 1;
}

static char otsl_ascii_lower(char value) {
    if (value >= 'A' && value <= 'Z') {
        return (char)(value - 'A' + 'a');
    }
    return value;
}

static int otsl_string_equals_ignore_ascii_case(OtslString left, OtslString right) {
    if (left.length != right.length) {
        return 0;
    }
    if (left.data == 0 || right.data == 0) {
        return left.data == right.data;
    }
    for (size_t i = 0; i < left.length; ++i) {
        if (otsl_ascii_lower(left.data[i]) != otsl_ascii_lower(right.data[i])) {
            return 0;
        }
    }
    return 1;
}

static OtslString otsl_string_copy(OtslString text, OtslAllocator *allocator) {
    OtslString result = {0, 0};

    if (text.data == 0 || allocator == 0 || allocator->alloc == 0) {
        return result;
    }

    char *copy = (char *)allocator->alloc(allocator->allocator_data, text.length + 1);
    if (copy == 0) {
        return result;
    }
    for (size_t i = 0; i < text.length; ++i) {
        copy[i] = text.data[i];
    }
    copy[text.length] = '\0';
    result.data = copy;
    result.length = text.length;
    return result;
}

static void otsl_string_destroy(OtslString *string, OtslAllocator *allocator) {
    if (string != 0 && string->data != 0 && allocator != 0 && allocator->free != 0) {
        allocator->free(allocator->allocator_data, (void *)string->data);
    }
    if (string != 0) {
        *string = OTSL_STRING_NULL;
    }
}

/* Dimension helpers */

static int otsl_dimension_copy(OtslDimension *dst, const OtslDimension *src,
                               OtslAllocator *allocator) {
    dst->kind = src->kind;
    dst->value = src->value;
    dst->param = OTSL_STRING_NULL;
    if (src->kind == OTSL_DIMENSION_PARAM && src->param.data != 0) {
        dst->param = otsl_string_copy(src->param, allocator);
        if (dst->param.data == 0) {
            return 0;
        }
    } else if (src->kind == OTSL_DIMENSION_PARAM) {
        dst->kind = OTSL_DIMENSION_UNKNOWN;
    }
    return 1;
}

static int otsl_dimension_is_one(const OtslDimension *dim) {
    return dim->kind == OTSL_DIMENSION_VALUE && dim->value == 1;
}

static int otsl_dimension_same_symbol(const OtslDimension *left,
                                      const OtslDimension *right) {
    if (left->kind != right->kind) {
        return 0;
    }
    if (left->kind == OTSL_DIMENSION_VALUE) {
        return left->value == right->value;
    }
    if (left->kind == OTSL_DIMENSION_UNKNOWN) {
        return 1;
    }
    return otsl_string_equals(left->param, right->param);
}

static int otsl_dimension_broadcast(OtslDimension *dst, const OtslDimension *left,
                                    const OtslDimension *right, OtslAllocator *allocator) {
    if (otsl_dimension_same_symbol(left, right) || otsl_dimension_is_one(right)) {
        return otsl_dimension_copy(dst, left, allocator);
    }
    if (otsl_dimension_is_one(left)) {
        return otsl_dimension_copy(dst, right, allocator);
    }
    if (left->kind == OTSL_DIMENSION_VALUE && right->kind == OTSL_DIMENSION_VALUE) {
        return 0;
    }
    dst->kind = OTSL_DIMENSION_UNKNOWN;
    dst->value = 0;
    dst->param = OTSL_STRING_NULL;
    return 1;
}

static void otsl_dimension_set_unknown(OtslDimension *dim) {
    dim->kind = OTSL_DIMENSION_UNKNOWN;
    dim->value = 0;
    dim->param = OTSL_STRING_NULL;
}

static void otsl_dimension_multiply_value(OtslDimension *dim, int64_t value) {
    if (dim->kind == OTSL_DIMENSION_VALUE) {
        dim->value *= value;
    } else if (dim->kind == OTSL_DIMENSION_PARAM) {
        otsl_dimension_set_unknown(dim);
    }
}

static void otsl_dimension_set_value(OtslDimension *dim, int64_t value) {
    dim->kind = OTSL_DIMENSION_VALUE;
    dim->value = value;
    dim->param = OTSL_STRING_NULL;
}

static void otsl_dimension_destroy_contents(OtslDimension *dim,
                                            OtslAllocator *allocator) {
    if (dim != 0 && dim->kind == OTSL_DIMENSION_PARAM) {
        otsl_string_destroy(&dim->param, allocator);
    }
    if (dim != 0) {
        otsl_dimension_set_unknown(dim);
    }
}

static void otsl_dimension_divide_value(OtslDimension *dim, int64_t value) {
    if (value == 0) {
        otsl_dimension_set_unknown(dim);
    } else if (dim->kind == OTSL_DIMENSION_VALUE) {
        dim->value /= value;
    } else if (dim->kind == OTSL_DIMENSION_PARAM) {
        otsl_dimension_set_unknown(dim);
    }
}

/* Shape lifecycle and ONNX conversion */

static void otsl_shape_init(OtslInferredShape *shape) {
    shape->name.data = 0;
    shape->name.length = 0;
    shape->has_elem_type = 0;
    shape->elem_type = 0;
    shape->has_shape = 0;
    shape->rank = 0;
    shape->dims = 0;
    shape->dim_capacity = 0;
}

static void otsl_shape_destroy_dims(OtslInferredShape *shape, OtslAllocator *allocator) {
    size_t i;

    if (shape == 0 || allocator == 0 || allocator->free == 0) {
        return;
    }
    if (shape->dims != 0) {
        for (i = 0; i < shape->rank; ++i) {
            if (shape->dims[i].kind == OTSL_DIMENSION_PARAM) {
                otsl_string_destroy(&shape->dims[i].param, allocator);
            }
        }
        allocator->free(allocator->allocator_data, shape->dims);
    }
    shape->dims = 0;
    shape->rank = 0;
    shape->dim_capacity = 0;
    shape->has_shape = 0;
}

static void otsl_shape_destroy(OtslInferredShape *shape, OtslAllocator *allocator) {
    if (shape == 0 || allocator == 0 || allocator->free == 0) {
        return;
    }
    otsl_string_destroy(&shape->name, allocator);
    otsl_shape_destroy_dims(shape, allocator);
    otsl_shape_init(shape);
}

static int otsl_shape_copy(OtslInferredShape *dst, const OtslInferredShape *src,
                           OtslString name, OtslAllocator *allocator) {
    size_t i;

    otsl_shape_init(dst);
    dst->name = otsl_string_copy(name, allocator);
    if (dst->name.data == 0) {
        return 0;
    }
    dst->has_elem_type = src->has_elem_type;
    dst->elem_type = src->elem_type;
    dst->has_shape = src->has_shape;
    dst->rank = src->rank;
    dst->dim_capacity = src->rank;

    if (src->rank == 0) {
        dst->dims = 0;
        return 1;
    }

    dst->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                  src->rank * sizeof(OtslDimension));
    if (dst->dims == 0) {
        otsl_shape_destroy(dst, allocator);
        return 0;
    }

    for (i = 0; i < src->rank; ++i) {
        dst->dims[i].kind = src->dims[i].kind;
        dst->dims[i].value = src->dims[i].value;
        dst->dims[i].param = OTSL_STRING_NULL;
        if (src->dims[i].kind == OTSL_DIMENSION_PARAM &&
            src->dims[i].param.data != 0) {
            dst->dims[i].param = otsl_string_copy(src->dims[i].param, allocator);
            if (dst->dims[i].param.data == 0) {
                otsl_shape_destroy(dst, allocator);
                return 0;
            }
        } else if (src->dims[i].kind == OTSL_DIMENSION_PARAM) {
            dst->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        }
    }
    return 1;
}

static int otsl_shape_from_type(OtslInferredShape *dst, OtslString name,
                                const Onnx__TypeProto *type, OtslAllocator *allocator) {
    size_t i;
    const Onnx__TypeProto__Tensor *tensor_type;
    const Onnx__TensorShapeProto *shape;

    otsl_shape_init(dst);
    if (type == 0 || type->value_case != ONNX__TYPE_PROTO__VALUE_TENSOR_TYPE ||
        type->tensor_type == 0) {
        return 0;
    }

    dst->name = otsl_string_copy(name, allocator);
    if (dst->name.data == 0) {
        return 0;
    }

    tensor_type = type->tensor_type;
    dst->has_elem_type = tensor_type->has_elem_type ||
        tensor_type->elem_type != ONNX__TENSOR_PROTO__DATA_TYPE__UNDEFINED;
    dst->elem_type = tensor_type->elem_type;

    shape = tensor_type->shape;
    if (shape == 0) {
        return 1;
    }

    dst->has_shape = 1;
    dst->rank = shape->n_dim;
    dst->dim_capacity = shape->n_dim;
    if (shape->n_dim == 0) {
        return 1;
    }

    dst->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                  shape->n_dim * sizeof(OtslDimension));
    if (dst->dims == 0) {
        otsl_shape_destroy(dst, allocator);
        return 0;
    }

    for (i = 0; i < shape->n_dim; ++i) {
        const Onnx__TensorShapeProto__Dimension *dim = shape->dim[i];
        dst->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        dst->dims[i].value = 0;
        dst->dims[i].param = OTSL_STRING_NULL;
        if (dim == 0) {
            continue;
        }
        if (dim->value_case == ONNX__TENSOR_SHAPE_PROTO__DIMENSION__VALUE_DIM_VALUE) {
            dst->dims[i].kind = OTSL_DIMENSION_VALUE;
            dst->dims[i].value = dim->dim_value;
        } else if (dim->value_case ==
                   ONNX__TENSOR_SHAPE_PROTO__DIMENSION__VALUE_DIM_PARAM) {
            if (dim->dim_param != 0) {
                OtslString param = otsl_string_copy(
                    otsl_string_from_cstring(dim->dim_param), allocator);
                dst->dims[i].kind = OTSL_DIMENSION_PARAM;
                dst->dims[i].param = param;
                if (dst->dims[i].param.data == 0) {
                    otsl_shape_destroy(dst, allocator);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int64_t otsl_generated_int_attribute_or_default(const Onnx__NodeProto *node,
                                                       const char *attribute_name,
                                                       int64_t default_value);
static int otsl_generated_string_attribute_equals_or_default(const Onnx__NodeProto *node,
                                                             const char *attribute_name,
                                                             const char *default_value,
                                                             const char *expected);
static int64_t otsl_generated_ints_attribute_value_or_default(const Onnx__NodeProto *node,
                                                              const char *attribute_name,
                                                              size_t index,
                                                              int64_t default_value);
static const Onnx__AttributeProto *otsl_generated_node_attribute(
    const Onnx__NodeProto *node, OtslString name);

static int otsl_shape_prepare_dims(OtslInferredShape *shape, size_t rank,
                                   OtslAllocator *allocator) {
    size_t i;

    otsl_shape_destroy_dims(shape, allocator);
    shape->has_shape = 1;
    shape->rank = rank;
    shape->dim_capacity = rank;
    if (rank == 0) {
        shape->dims = 0;
        return 1;
    }

    shape->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                    rank * sizeof(OtslDimension));
    if (shape->dims == 0) {
        shape->has_shape = 0;
        shape->rank = 0;
        shape->dim_capacity = 0;
        return 0;
    }
    for (i = 0; i < rank; ++i) {
        otsl_dimension_set_unknown(&shape->dims[i]);
    }
    return 1;
}

/* Shape expression implementations */

static int otsl_shape_copy_dims(OtslInferredShape *output, const OtslInferredShape *input,
                                OtslAllocator *allocator) {
    size_t i;

    if (!input->has_shape) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(output, input->rank, allocator)) {
        return 0;
    }

    for (i = 0; i < input->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_broadcast(OtslInferredShape *output,
                                                const OtslInferredShape *left,
                                                const OtslInferredShape *right,
                                                OtslAllocator *allocator) {
    size_t rank;
    size_t i;

    if (output == 0 || left == 0 || right == 0) {
        return 1;
    }
    if (!left->has_shape || !right->has_shape) {
        return 1;
    }

    rank = left->rank > right->rank ? left->rank : right->rank;
    if (!otsl_shape_prepare_dims(output, rank, allocator)) {
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        size_t from_end = rank - i;
        OtslDimension left_one;
        OtslDimension right_one;
        const OtslDimension *left_dim;
        const OtslDimension *right_dim;

        otsl_dimension_set_value(&left_one, 1);
        right_one = left_one;
        left_dim = from_end <= left->rank ? &left->dims[left->rank - from_end] : &left_one;
        right_dim = from_end <= right->rank ? &right->dims[right->rank - from_end] : &right_one;
        if (!otsl_dimension_broadcast(&output->dims[i], left_dim, right_dim, allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 1;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_global_pool_shape(OtslInferredShape *output,
                                                        const OtslInferredShape *input,
                                                        OtslAllocator *allocator) {
    size_t i;

    if (output == 0 || input == 0) {
        return 1;
    }
    if (!input->has_shape) {
        return 1;
    }

    if (!otsl_shape_prepare_dims(output, input->rank, allocator)) {
        return 0;
    }

    for (i = 0; i < input->rank; ++i) {
        otsl_dimension_set_value(&output->dims[i], 1);
        if (i < 2 && !otsl_dimension_copy(&output->dims[i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_concat(OtslInferredShape *output,
                                             const OtslInferredShape *left,
                                             const OtslInferredShape *right,
                                             OtslAllocator *allocator) {
    size_t i;

    if (output == 0 || left == 0 || right == 0) {
        return 1;
    }
    if (!left->has_shape || !right->has_shape) {
        return 1;
    }

    if (!otsl_shape_prepare_dims(output, left->rank + right->rank, allocator)) {
        return 0;
    }

    for (i = 0; i < left->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[i], &left->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    for (i = 0; i < right->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[left->rank + i], &right->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_prefix(OtslInferredShape *output,
                                             const OtslInferredShape *input,
                                             int64_t count,
                                             OtslAllocator *allocator) {
    size_t i;
    size_t end;

    if (output == 0 || input == 0) {
        return 1;
    }
    if (!input->has_shape) {
        return 1;
    }
    if (count < 0) {
        int64_t signed_end = (int64_t)input->rank + count;
        end = signed_end > 0 ? (size_t)signed_end : 0;
    } else {
        end = (size_t)count;
    }
    if (end > input->rank) {
        end = input->rank;
    }

    if (!otsl_shape_prepare_dims(output, end, allocator)) {
        return 0;
    }
    for (i = 0; i < end; ++i) {
        if (!otsl_dimension_copy(&output->dims[i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_depthtospace_shape(OtslInferredShape *output,
                                                         const OtslInferredShape *input,
                                                         int64_t blocksize,
                                                         OtslAllocator *allocator) {
    int ok;
    int64_t spatial_factor;

    if (output == 0 || input == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank < 4) {
        return ok;
    }
    if (blocksize <= 0) {
        blocksize = 1;
    }
    spatial_factor = blocksize * blocksize;
    otsl_dimension_divide_value(&output->dims[1], spatial_factor);
    otsl_dimension_multiply_value(&output->dims[2], blocksize);
    otsl_dimension_multiply_value(&output->dims[3], blocksize);
    return 1;
}

static int otsl_expression_shape_from_spacetodepth_shape(OtslInferredShape *output,
                                                         const OtslInferredShape *input,
                                                         int64_t blocksize,
                                                         OtslAllocator *allocator) {
    int ok;
    int64_t spatial_factor;

    if (output == 0 || input == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank < 4) {
        return ok;
    }
    if (blocksize <= 0) {
        blocksize = 1;
    }
    spatial_factor = blocksize * blocksize;
    otsl_dimension_multiply_value(&output->dims[1], spatial_factor);
    otsl_dimension_divide_value(&output->dims[2], blocksize);
    otsl_dimension_divide_value(&output->dims[3], blocksize);
    return 1;
}

static int otsl_expression_shape_from_reduce_shape(OtslInferredShape *output,
                                                   const OtslInferredShape *input,
                                                   int64_t axis,
                                                   int64_t keepdims,
                                                   OtslAllocator *allocator) {
    size_t i;
    size_t out_i;
    size_t normal_axis;

    if (output == 0 || input == 0) {
        return 1;
    }
    if (!input->has_shape) {
        return 1;
    }
    if (input->rank == 0) {
        return otsl_shape_copy_dims(output, input, allocator);
    }
    if (axis < 0) {
        axis += (int64_t)input->rank;
    }
    if (axis < 0 || axis >= (int64_t)input->rank) {
        return otsl_shape_copy_dims(output, input, allocator);
    }
    normal_axis = (size_t)axis;

    if (!otsl_shape_prepare_dims(output, keepdims ? input->rank : input->rank - 1,
                                 allocator)) {
        return 0;
    }

    out_i = 0;
    for (i = 0; i < input->rank; ++i) {
        if (i == normal_axis) {
            if (keepdims) {
                otsl_dimension_set_value(&output->dims[out_i], 1);
                out_i += 1;
            }
            continue;
        }
        if (!otsl_dimension_copy(&output->dims[out_i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    return 1;
}

static int otsl_reduce_axes_contains(const OtslInferredShape *axes, size_t rank,
                                     size_t index) {
    size_t axis_i;

    if (axes == 0 || !axes->has_shape) {
        return 0;
    }
    if (axes->rank == 0) {
        return 1;
    }
    for (axis_i = 0; axis_i < axes->rank; ++axis_i) {
        int64_t axis;

        if (axes->dims[axis_i].kind != OTSL_DIMENSION_VALUE) {
            return 0;
        }
        axis = axes->dims[axis_i].value;
        if (axis < 0) {
            axis += (int64_t)rank;
        }
        if (axis >= 0 && axis < (int64_t)rank && (size_t)axis == index) {
            return 1;
        }
    }
    return 0;
}

static int otsl_axes_shape_has_only_values(const OtslInferredShape *axes) {
    size_t axis_i;

    if (axes == 0 || !axes->has_shape) {
        return 0;
    }
    for (axis_i = 0; axis_i < axes->rank; ++axis_i) {
        if (axes->dims[axis_i].kind != OTSL_DIMENSION_VALUE) {
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_reduce_axes_shape(OtslInferredShape *output,
                                                        const OtslInferredShape *input,
                                                        const OtslInferredShape *axes,
                                                        int64_t keepdims,
                                                        OtslAllocator *allocator) {
    size_t i;
    size_t out_i;
    size_t output_rank;

    if (output == 0 || input == 0 || axes == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(axes)) {
        return 1;
    }
    output_rank = 0;
    for (i = 0; i < input->rank; ++i) {
        if (otsl_reduce_axes_contains(axes, input->rank, i)) {
            if (keepdims) {
                output_rank += 1;
            }
        } else {
            output_rank += 1;
        }
    }
    if (!otsl_shape_prepare_dims(output, output_rank, allocator)) {
        return 0;
    }
    out_i = 0;
    for (i = 0; i < input->rank; ++i) {
        if (otsl_reduce_axes_contains(axes, input->rank, i)) {
            if (keepdims) {
                otsl_dimension_set_value(&output->dims[out_i], 1);
                out_i += 1;
            }
            continue;
        }
        if (!otsl_dimension_copy(&output->dims[out_i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    return 1;
}

static int otsl_expression_shape_from_squeeze_shape(OtslInferredShape *output,
                                                    const OtslInferredShape *input,
                                                    const OtslInferredShape *axes,
                                                    OtslAllocator *allocator) {
    size_t i;
    size_t out_i;
    size_t output_rank;

    if (output == 0 || input == 0 || axes == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(axes)) {
        return 1;
    }
    output_rank = 0;
    for (i = 0; i < input->rank; ++i) {
        if (!otsl_reduce_axes_contains(axes, input->rank, i)) {
            output_rank += 1;
        }
    }
    if (!otsl_shape_prepare_dims(output, output_rank, allocator)) {
        return 0;
    }
    out_i = 0;
    for (i = 0; i < input->rank; ++i) {
        if (otsl_reduce_axes_contains(axes, input->rank, i)) {
            continue;
        }
        if (!otsl_dimension_copy(&output->dims[out_i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    return 1;
}

static int otsl_unsqueeze_axes_contains(const OtslInferredShape *axes,
                                        size_t output_rank,
                                        size_t index) {
    size_t axis_i;

    if (axes == 0 || !axes->has_shape) {
        return 0;
    }
    for (axis_i = 0; axis_i < axes->rank; ++axis_i) {
        int64_t axis;

        if (axes->dims[axis_i].kind != OTSL_DIMENSION_VALUE) {
            return 0;
        }
        axis = axes->dims[axis_i].value;
        if (axis < 0) {
            axis += (int64_t)output_rank;
        }
        if (axis >= 0 && axis < (int64_t)output_rank && (size_t)axis == index) {
            return 1;
        }
    }
    return 0;
}

static int otsl_expression_shape_from_unsqueeze_shape(OtslInferredShape *output,
                                                      const OtslInferredShape *input,
                                                      const OtslInferredShape *axes,
                                                      OtslAllocator *allocator) {
    size_t i;
    size_t source_i;
    size_t output_rank;

    if (output == 0 || input == 0 || axes == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(axes)) {
        return 1;
    }
    output_rank = input->rank + axes->rank;
    if (!otsl_shape_prepare_dims(output, output_rank, allocator)) {
        return 0;
    }
    source_i = 0;
    for (i = 0; i < output_rank; ++i) {
        if (otsl_unsqueeze_axes_contains(axes, output_rank, i)) {
            otsl_dimension_set_value(&output->dims[i], 1);
            continue;
        }
        if (source_i >= input->rank ||
            !otsl_dimension_copy(&output->dims[i], &input->dims[source_i],
                                 allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        source_i += 1;
    }
    return 1;
}

static int otsl_expression_shape_from_tile_shape(OtslInferredShape *output,
                                                 const OtslInferredShape *input,
                                                 const OtslInferredShape *repeats,
                                                 OtslAllocator *allocator) {
    size_t i;
    size_t output_rank;
    size_t input_offset;
    size_t repeats_offset;

    if (output == 0 || input == 0 || repeats == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(repeats)) {
        return 1;
    }
    output_rank = input->rank > repeats->rank ? input->rank : repeats->rank;
    input_offset = output_rank - input->rank;
    repeats_offset = output_rank - repeats->rank;
    if (!otsl_shape_prepare_dims(output, output_rank, allocator)) {
        return 0;
    }
    for (i = 0; i < output_rank; ++i) {
        const OtslDimension *input_dim = 0;
        int64_t repeat = 1;

        if (i >= input_offset) {
            input_dim = &input->dims[i - input_offset];
        }
        if (i >= repeats_offset) {
            repeat = repeats->dims[i - repeats_offset].value;
        }
        if (input_dim == 0) {
            otsl_dimension_set_value(&output->dims[i], repeat);
        } else if (input_dim->kind == OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_value(&output->dims[i], input_dim->value * repeat);
        } else {
            otsl_dimension_set_unknown(&output->dims[i]);
        }
    }
    return 1;
}

static int otsl_expression_shape_from_pad_shape(OtslInferredShape *output,
                                                const OtslInferredShape *input,
                                                const OtslInferredShape *pads,
                                                const OtslInferredShape *axes,
                                                int axes_missing,
                                                OtslAllocator *allocator) {
    size_t i;

    if (output == 0 || input == 0 || pads == 0 || axes == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(pads)) {
        return 1;
    }
    if (!axes_missing && !otsl_axes_shape_has_only_values(axes)) {
        return 1;
    }
    if (!otsl_shape_copy_dims(output, input, allocator)) {
        return 0;
    }
    if (!output->has_shape) {
        return 1;
    }
    if (axes_missing) {
        for (i = 0; i < output->rank; ++i) {
            int64_t begin = i < pads->rank ? pads->dims[i].value : 0;
            int64_t end = i + output->rank < pads->rank ?
                pads->dims[i + output->rank].value : 0;

            if (output->dims[i].kind == OTSL_DIMENSION_VALUE) {
                output->dims[i].value += begin + end;
            } else {
                otsl_dimension_set_unknown(&output->dims[i]);
            }
        }
        return 1;
    }
    for (i = 0; i < axes->rank; ++i) {
        int64_t axis = axes->dims[i].value;
        int64_t begin = i < pads->rank ? pads->dims[i].value : 0;
        int64_t end = i + axes->rank < pads->rank ?
            pads->dims[i + axes->rank].value : 0;

        if (axis < 0) {
            axis += (int64_t)output->rank;
        }
        if (axis < 0 || axis >= (int64_t)output->rank) {
            continue;
        }
        if (output->dims[axis].kind == OTSL_DIMENSION_VALUE) {
            output->dims[axis].value += begin + end;
        } else {
            otsl_dimension_set_unknown(&output->dims[axis]);
        }
    }
    return 1;
}

static int64_t otsl_ceil_div_positive(int64_t numerator, int64_t denominator) {
    if (denominator <= 0 || numerator <= 0) {
        return 0;
    }
    return (numerator + denominator - 1) / denominator;
}

static int64_t otsl_clamp_int64(int64_t value, int64_t min_value,
                                int64_t max_value) {
    if (value < min_value) {
        return min_value;
    }
    if (value > max_value) {
        return max_value;
    }
    return value;
}

static int otsl_expression_shape_from_slice_shape(OtslInferredShape *output,
                                                  const OtslInferredShape *input,
                                                  const OtslInferredShape *starts,
                                                  const OtslInferredShape *ends,
                                                  const OtslInferredShape *axes,
                                                  const OtslInferredShape *steps,
                                                  OtslAllocator *allocator) {
    size_t i;

    if (output == 0 || input == 0 || starts == 0 || ends == 0 ||
        axes == 0 || steps == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(starts) ||
        !otsl_axes_shape_has_only_values(ends) ||
        !otsl_axes_shape_has_only_values(axes) ||
        !otsl_axes_shape_has_only_values(steps)) {
        return 1;
    }
    if (!otsl_shape_copy_dims(output, input, allocator)) {
        return 0;
    }
    if (!output->has_shape) {
        return 1;
    }
    for (i = 0; i < axes->rank && i < starts->rank && i < ends->rank; ++i) {
        int64_t axis = axes->dims[i].value;
        int64_t start = starts->dims[i].value;
        int64_t end = ends->dims[i].value;
        int64_t step = i < steps->rank ? steps->dims[i].value : 1;
        int64_t dim_size;

        if (axis < 0) {
            axis += (int64_t)output->rank;
        }
        if (axis < 0 || axis >= (int64_t)output->rank || step == 0) {
            if (axis >= 0 && axis < (int64_t)output->rank) {
                otsl_dimension_set_unknown(&output->dims[axis]);
            }
            continue;
        }
        if (output->dims[axis].kind != OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_unknown(&output->dims[axis]);
            continue;
        }
        dim_size = output->dims[axis].value;
        if (step > 0) {
            start = start < 0 ? start + dim_size : start;
            end = end < 0 ? end + dim_size : end;
            start = otsl_clamp_int64(start, 0, dim_size);
            end = otsl_clamp_int64(end, 0, dim_size);
            otsl_dimension_set_value(&output->dims[axis],
                                     otsl_ceil_div_positive(end - start, step));
        } else {
            int64_t negative_step = -step;

            start = start < 0 ? start + dim_size : start;
            end = end < 0 ? end + dim_size : end;
            start = otsl_clamp_int64(start, -1, dim_size - 1);
            end = otsl_clamp_int64(end, -1, dim_size - 1);
            if (start > end) {
                otsl_dimension_set_value(
                    &output->dims[axis],
                    otsl_ceil_div_positive(start - end, negative_step));
            } else {
                otsl_dimension_set_value(&output->dims[axis], 0);
            }
        }
    }
    return 1;
}

static int otsl_shape_known_product(const OtslInferredShape *shape, int64_t *product) {
    size_t i;
    int64_t value = 1;

    if (shape == 0 || !shape->has_shape || product == 0) {
        return 0;
    }
    for (i = 0; i < shape->rank; ++i) {
        if (shape->dims[i].kind != OTSL_DIMENSION_VALUE) {
            return 0;
        }
        value *= shape->dims[i].value;
    }
    *product = value;
    return 1;
}

static int otsl_expression_shape_from_resolve_reshape(OtslInferredShape *output,
                                                      const OtslInferredShape *input,
                                                      const OtslInferredShape *target,
                                                      int64_t allowzero,
                                                      OtslAllocator *allocator) {
    size_t i;
    int neg_index = -1;
    int64_t input_total = 0;
    int have_input_total;

    if (output == 0 || input == 0 || target == 0) {
        return 1;
    }
    if (!input->has_shape || !otsl_axes_shape_has_only_values(target)) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(output, target->rank, allocator)) {
        return 0;
    }
    for (i = 0; i < target->rank; ++i) {
        int64_t value = target->dims[i].value;

        if (value == -1) {
            if (neg_index >= 0) {
                otsl_dimension_set_unknown(&output->dims[i]);
            } else {
                neg_index = (int)i;
                otsl_dimension_set_unknown(&output->dims[i]);
            }
        } else if (value == 0 && !allowzero && i < input->rank) {
            if (!otsl_dimension_copy(&output->dims[i], &input->dims[i], allocator)) {
                otsl_shape_destroy_dims(output, allocator);
                return 0;
            }
        } else if (value >= 0) {
            otsl_dimension_set_value(&output->dims[i], value);
        } else {
            otsl_dimension_set_unknown(&output->dims[i]);
        }
    }
    if (neg_index < 0) {
        return 1;
    }
    have_input_total = otsl_shape_known_product(input, &input_total);
    if (have_input_total) {
        int64_t known_output = 1;
        int have_known_output = 1;

        for (i = 0; i < output->rank; ++i) {
            if ((int)i == neg_index) {
                continue;
            }
            if (output->dims[i].kind != OTSL_DIMENSION_VALUE) {
                have_known_output = 0;
                break;
            }
            known_output *= output->dims[i].value;
        }
        if (have_known_output && known_output > 0 &&
            input_total % known_output == 0) {
            otsl_dimension_set_value(&output->dims[neg_index],
                                     input_total / known_output);
        }
    }
    return 1;
}

static int otsl_expression_shape_from_topk_shape(OtslInferredShape *output,
                                                 const OtslInferredShape *input,
                                                 int64_t axis,
                                                 const OtslInferredShape *k_value,
                                                 OtslAllocator *allocator) {
    if (output == 0 || input == 0 || k_value == 0) {
        return 1;
    }
    if (!input->has_shape || !k_value->has_shape) {
        return 1;
    }
    if (!otsl_shape_copy_dims(output, input, allocator)) {
        return 0;
    }
    if (!output->has_shape || output->rank == 0) {
        return 1;
    }
    if (axis < 0) {
        axis += (int64_t)output->rank;
    }
    if (axis < 0 || axis >= (int64_t)output->rank) {
        return 1;
    }
    otsl_dimension_destroy_contents(&output->dims[axis], allocator);
    if (k_value->rank > 0 && k_value->dims[0].kind == OTSL_DIMENSION_VALUE) {
        otsl_dimension_set_value(&output->dims[axis], k_value->dims[0].value);
    } else {
        otsl_dimension_set_unknown(&output->dims[axis]);
    }
    return 1;
}

static int otsl_expression_shape_from_range_output_shape(OtslInferredShape *output,
                                                         const OtslInferredShape *start,
                                                         const OtslInferredShape *limit,
                                                         const OtslInferredShape *delta,
                                                         OtslAllocator *allocator) {
    int64_t start_value;
    int64_t limit_value;
    int64_t delta_value;
    int64_t count = 0;

    if (output == 0 || start == 0 || limit == 0 || delta == 0) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(output, 1, allocator)) {
        return 0;
    }
    if (start->has_shape && start->rank == 1 &&
        limit->has_shape && limit->rank == 1 &&
        delta->has_shape && delta->rank == 1 &&
        start->dims[0].kind == OTSL_DIMENSION_VALUE &&
        limit->dims[0].kind == OTSL_DIMENSION_VALUE &&
        delta->dims[0].kind == OTSL_DIMENSION_VALUE &&
        delta->dims[0].value != 0) {
        start_value = start->dims[0].value;
        limit_value = limit->dims[0].value;
        delta_value = delta->dims[0].value;
        if (delta_value > 0 && limit_value > start_value) {
            int64_t diff = limit_value - start_value;
            count = (diff + delta_value - 1) / delta_value;
        } else if (delta_value < 0 && limit_value < start_value) {
            int64_t diff = start_value - limit_value;
            int64_t step = -delta_value;

            count = (diff + step - 1) / step;
        }
        otsl_dimension_set_value(&output->dims[0], count);
    }
    return 1;
}

static int otsl_expression_shape_from_dft_shape(OtslInferredShape *output,
                                                const OtslInferredShape *input,
                                                int64_t axis,
                                                int64_t onesided,
                                                OtslAllocator *allocator) {
    int ok;

    if (output == 0 || input == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank == 0 || !onesided) {
        return ok;
    }
    if (axis < 0) {
        axis += (int64_t)output->rank;
    }
    if (axis < 0 || axis >= (int64_t)output->rank) {
        return 1;
    }
    if (output->dims[axis].kind == OTSL_DIMENSION_VALUE) {
        output->dims[axis].value = output->dims[axis].value / 2 + 1;
    } else if (output->dims[axis].kind == OTSL_DIMENSION_PARAM) {
        output->dims[axis].kind = OTSL_DIMENSION_UNKNOWN;
        output->dims[axis].value = 0;
        output->dims[axis].param = OTSL_STRING_NULL;
    }
    return 1;
}

static int otsl_expression_shape_from_gathernd_shape(OtslInferredShape *output,
                                                     const OtslInferredShape *data,
                                                     const OtslInferredShape *indices,
                                                     int64_t batch_dims,
                                                     OtslAllocator *allocator) {
    size_t i;
    size_t out_i;
    size_t last_index_dim;
    size_t data_tail_start;
    size_t out_rank;

    if (output == 0 || data == 0 || indices == 0) {
        return 1;
    }
    if (!data->has_shape || !indices->has_shape) {
        return 1;
    }
    if (indices->rank == 0 ||
        indices->dims[indices->rank - 1].kind != OTSL_DIMENSION_VALUE) {
        if (!otsl_shape_prepare_dims(output, 1, allocator)) {
            return 0;
        }
        otsl_dimension_set_unknown(&output->dims[0]);
        return 1;
    }
    if (batch_dims < 0) {
        batch_dims = 0;
    }
    if ((size_t)batch_dims > indices->rank) {
        batch_dims = (int64_t)indices->rank;
    }
    last_index_dim = (size_t)indices->dims[indices->rank - 1].value;
    data_tail_start = (size_t)batch_dims + last_index_dim;
    if (data_tail_start > data->rank) {
        data_tail_start = data->rank;
    }
    out_rank = (size_t)batch_dims;
    if (indices->rank > (size_t)batch_dims + 1) {
        out_rank += indices->rank - (size_t)batch_dims - 1;
    }
    out_rank += data->rank - data_tail_start;

    if (!otsl_shape_prepare_dims(output, out_rank, allocator)) {
        return 0;
    }
    out_i = 0;
    for (i = 0; i < (size_t)batch_dims && i < indices->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[out_i], &indices->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    for (i = (size_t)batch_dims; i + 1 < indices->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[out_i], &indices->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    for (i = data_tail_start; i < data->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[out_i], &data->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        out_i += 1;
    }
    return 1;
}

static int otsl_expression_shape_from_nll_loss_shape(OtslInferredShape *output,
                                                     const OtslInferredShape *input,
                                                     const OtslInferredShape *target,
                                                     const Onnx__NodeProto *node,
                                                     const char *reduction_attr,
                                                     OtslAllocator *allocator) {
    (void)input;
    if (output == 0 || target == 0) {
        return 1;
    }
    if (otsl_generated_string_attribute_equals_or_default(
            node, reduction_attr, "mean", "mean") ||
        otsl_generated_string_attribute_equals_or_default(
            node, reduction_attr, "mean", "sum")) {
        return otsl_shape_prepare_dims(output, 0, allocator);
    }
    return otsl_shape_copy_dims(output, target, allocator);
}

static int64_t otsl_floor_div_i64(int64_t numerator, int64_t denominator) {
    int64_t quotient;
    int64_t remainder;

    if (denominator == 0) {
        return 0;
    }
    quotient = numerator / denominator;
    remainder = numerator % denominator;
    if (remainder != 0 && ((remainder < 0) != (denominator < 0))) {
        quotient -= 1;
    }
    return quotient;
}

static int64_t otsl_ceil_div_i64(int64_t numerator, int64_t denominator) {
    return -otsl_floor_div_i64(-numerator, denominator);
}

static int otsl_expression_shape_from_pool_shape(OtslInferredShape *output,
                                                 const OtslInferredShape *input,
                                                 const Onnx__NodeProto *node,
                                                 const char *kernel_shape_attr,
                                                 const char *strides_attr,
                                                 const char *pads_attr,
                                                 const char *dilations_attr,
                                                 const char *ceil_mode_attr,
                                                 const char *auto_pad_attr,
                                                 OtslAllocator *allocator) {
    int ok;
    size_t spatial_rank;
    size_t i;
    int64_t ceil_mode;

    if (output == 0 || input == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank < 2) {
        return ok;
    }
    spatial_rank = output->rank - 2;
    ceil_mode = otsl_generated_int_attribute_or_default(node, ceil_mode_attr, 0);
    for (i = 0; i < spatial_rank; ++i) {
        OtslDimension *dim = &output->dims[i + 2];
        int64_t d;
        int64_t k;
        int64_t stride;
        int64_t dilation;
        int64_t pad_begin;
        int64_t pad_end;
        int64_t effective_kernel;
        int64_t out;

        if (dim->kind != OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_unknown(dim);
            continue;
        }
        d = dim->value;
        k = otsl_generated_ints_attribute_value_or_default(node, kernel_shape_attr, i, 1);
        stride = otsl_generated_ints_attribute_value_or_default(node, strides_attr, i, 1);
        dilation = otsl_generated_ints_attribute_value_or_default(node, dilations_attr, i, 1);
        pad_begin = otsl_generated_ints_attribute_value_or_default(node, pads_attr, i, 0);
        pad_end = otsl_generated_ints_attribute_value_or_default(
            node, pads_attr, i + spatial_rank, 0);
        if (stride == 0) {
            otsl_dimension_set_unknown(dim);
            continue;
        }
        effective_kernel = (k - 1) * dilation + 1;
        if (otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_UPPER") ||
            otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_LOWER")) {
            out = otsl_ceil_div_i64(d, stride);
        } else if (otsl_generated_string_attribute_equals_or_default(
                       node, auto_pad_attr, "NOTSET", "VALID")) {
            out = otsl_ceil_div_i64(d - effective_kernel + 1, stride);
        } else if (ceil_mode) {
            out = otsl_ceil_div_i64(d + pad_begin + pad_end - effective_kernel, stride) + 1;
            if ((out - 1) * stride >= d + pad_begin) {
                out -= 1;
            }
        } else {
            out = otsl_floor_div_i64(d + pad_begin + pad_end - effective_kernel, stride) + 1;
        }
        if (out < 0) {
            out = 0;
        }
        otsl_dimension_set_value(dim, out);
    }
    return 1;
}

static int otsl_expression_shape_from_conv_shape(OtslInferredShape *output,
                                                 const OtslInferredShape *input,
                                                 const OtslInferredShape *weights,
                                                 const Onnx__NodeProto *node,
                                                 const char *kernel_shape_attr,
                                                 const char *strides_attr,
                                                 const char *pads_attr,
                                                 const char *dilations_attr,
                                                 const char *group_attr,
                                                 const char *auto_pad_attr,
                                                 OtslAllocator *allocator) {
    int ok;
    size_t spatial_rank;
    size_t i;

    (void)group_attr;
    if (output == 0 || input == 0 || weights == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank < 2) {
        return ok;
    }
    if (weights->has_shape && weights->rank > 0) {
        if (!otsl_dimension_copy(&output->dims[1], &weights->dims[0], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    } else {
        otsl_dimension_set_unknown(&output->dims[1]);
    }

    spatial_rank = output->rank - 2;
    for (i = 0; i < spatial_rank; ++i) {
        OtslDimension *dim = &output->dims[i + 2];
        int64_t d;
        int64_t k;
        int64_t stride;
        int64_t dilation;
        int64_t pad_begin;
        int64_t pad_end;
        int64_t effective_kernel;
        int64_t out;

        if (dim->kind != OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_unknown(dim);
            continue;
        }
        d = dim->value;
        if (weights->has_shape && weights->rank > i + 2 &&
            weights->dims[i + 2].kind == OTSL_DIMENSION_VALUE) {
            k = weights->dims[i + 2].value;
        } else {
            k = 1;
        }
        k = otsl_generated_ints_attribute_value_or_default(node, kernel_shape_attr, i, k);
        stride = otsl_generated_ints_attribute_value_or_default(node, strides_attr, i, 1);
        dilation = otsl_generated_ints_attribute_value_or_default(node, dilations_attr, i, 1);
        pad_begin = otsl_generated_ints_attribute_value_or_default(node, pads_attr, i, 0);
        pad_end = otsl_generated_ints_attribute_value_or_default(
            node, pads_attr, i + spatial_rank, 0);
        if (stride == 0) {
            otsl_dimension_set_unknown(dim);
            continue;
        }
        effective_kernel = (k - 1) * dilation + 1;
        if (otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_UPPER") ||
            otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_LOWER")) {
            out = otsl_ceil_div_i64(d, stride);
        } else if (otsl_generated_string_attribute_equals_or_default(
                       node, auto_pad_attr, "NOTSET", "VALID")) {
            out = otsl_ceil_div_i64(d - effective_kernel + 1, stride);
        } else {
            out = otsl_floor_div_i64(d + pad_begin + pad_end - effective_kernel, stride) + 1;
        }
        if (out < 0) {
            out = 0;
        }
        otsl_dimension_set_value(dim, out);
    }
    return 1;
}

static int otsl_expression_shape_from_convtranspose_shape(OtslInferredShape *output,
                                                          const OtslInferredShape *input,
                                                          const OtslInferredShape *weights,
                                                          const Onnx__NodeProto *node,
                                                          const char *kernel_shape_attr,
                                                          const char *strides_attr,
                                                          const char *pads_attr,
                                                          const char *dilations_attr,
                                                          const char *group_attr,
                                                          const char *auto_pad_attr,
                                                          const char *output_padding_attr,
                                                          const char *output_shape_attr,
                                                          OtslAllocator *allocator) {
    int ok;
    size_t spatial_rank;
    size_t i;
    int64_t group;

    if (output == 0 || input == 0 || weights == 0) {
        return 1;
    }
    ok = otsl_shape_copy_dims(output, input, allocator);
    if (!ok || !output->has_shape || output->rank < 2) {
        return ok;
    }
    group = otsl_generated_int_attribute_or_default(node, group_attr, 1);
    if (weights->has_shape && weights->rank > 1) {
        if (!otsl_dimension_copy(&output->dims[1], &weights->dims[1], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
        otsl_dimension_multiply_value(&output->dims[1], group);
    } else {
        otsl_dimension_set_unknown(&output->dims[1]);
    }

    spatial_rank = output->rank - 2;
    for (i = 0; i < spatial_rank; ++i) {
        OtslDimension *dim = &output->dims[i + 2];
        int64_t d;
        int64_t k;
        int64_t stride;
        int64_t dilation;
        int64_t pad_begin;
        int64_t pad_end;
        int64_t output_padding;
        int64_t explicit_output;
        int64_t effective_kernel;
        int64_t out;

        explicit_output = otsl_generated_ints_attribute_value_or_default(
            node, output_shape_attr, i, -1);
        if (explicit_output >= 0) {
            otsl_dimension_set_value(dim, explicit_output);
            continue;
        }
        if (dim->kind != OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_unknown(dim);
            continue;
        }
        d = dim->value;
        if (weights->has_shape && weights->rank > i + 2 &&
            weights->dims[i + 2].kind == OTSL_DIMENSION_VALUE) {
            k = weights->dims[i + 2].value;
        } else {
            k = 1;
        }
        k = otsl_generated_ints_attribute_value_or_default(node, kernel_shape_attr, i, k);
        stride = otsl_generated_ints_attribute_value_or_default(node, strides_attr, i, 1);
        dilation = otsl_generated_ints_attribute_value_or_default(node, dilations_attr, i, 1);
        pad_begin = otsl_generated_ints_attribute_value_or_default(node, pads_attr, i, 0);
        pad_end = otsl_generated_ints_attribute_value_or_default(
            node, pads_attr, i + spatial_rank, 0);
        output_padding = otsl_generated_ints_attribute_value_or_default(
            node, output_padding_attr, i, 0);
        effective_kernel = (k - 1) * dilation + 1;
        if (otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_UPPER") ||
            otsl_generated_string_attribute_equals_or_default(
                node, auto_pad_attr, "NOTSET", "SAME_LOWER")) {
            out = d * stride;
        } else if (otsl_generated_string_attribute_equals_or_default(
                       node, auto_pad_attr, "NOTSET", "VALID")) {
            out = d * stride + (effective_kernel > stride ? effective_kernel - stride : 0);
        } else {
            out = (d - 1) * stride + effective_kernel - pad_begin - pad_end + output_padding;
        }
        if (out < 0) {
            out = 0;
        }
        otsl_dimension_set_value(dim, out);
    }
    return 1;
}

static int otsl_expression_shape_from_gridsample_shape(OtslInferredShape *output,
                                                       const OtslInferredShape *input,
                                                       const OtslInferredShape *grid,
                                                       OtslAllocator *allocator) {
    size_t i;
    size_t out_rank;

    if (output == 0 || input == 0 || grid == 0) {
        return 1;
    }
    if (!input->has_shape || !grid->has_shape) {
        return 1;
    }
    out_rank = grid->rank > 0 ? grid->rank : 2;
    if (out_rank < 2) {
        out_rank = 2;
    }
    if (!otsl_shape_prepare_dims(output, out_rank, allocator)) {
        return 0;
    }
    if (input->rank > 0) {
        if (!otsl_dimension_copy(&output->dims[0], &input->dims[0], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    } else {
        otsl_dimension_set_unknown(&output->dims[0]);
    }
    if (input->rank > 1) {
        if (!otsl_dimension_copy(&output->dims[1], &input->dims[1], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    } else {
        otsl_dimension_set_unknown(&output->dims[1]);
    }
    for (i = 1; i + 1 < grid->rank; ++i) {
        if (!otsl_dimension_copy(&output->dims[i + 1], &grid->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_expression_shape_from_roialign_shape(OtslInferredShape *output,
                                                     const OtslInferredShape *input,
                                                     const OtslInferredShape *rois,
                                                     int64_t output_height,
                                                     int64_t output_width,
                                                     OtslAllocator *allocator) {
    if (output == 0 || input == 0 || rois == 0) {
        return 1;
    }
    if (!input->has_shape || !rois->has_shape) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(output, 4, allocator)) {
        return 0;
    }
    if (rois->rank > 0) {
        if (!otsl_dimension_copy(&output->dims[0], &rois->dims[0], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    } else {
        otsl_dimension_set_unknown(&output->dims[0]);
    }
    if (input->rank > 1) {
        if (!otsl_dimension_copy(&output->dims[1], &input->dims[1], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    } else {
        otsl_dimension_set_unknown(&output->dims[1]);
    }
    otsl_dimension_set_value(
        &output->dims[2],
        output_height);
    otsl_dimension_set_value(
        &output->dims[3],
        output_width);
    return 1;
}

/* Value map */

static void otsl_value_map_destroy(OtslValueMap *map) {
    size_t i;

    if (map == 0 || map->allocator == 0 || map->allocator->free == 0) {
        return;
    }
    for (i = 0; i < map->count; ++i) {
        otsl_shape_destroy(&map->values[i].shape, map->allocator);
    }
    if (map->entries != 0) {
        map->allocator->free(map->allocator->allocator_data, map->entries);
    }
    if (map->values != 0) {
        size_t i;
        for (i = 0; i < map->count; ++i) {
            otsl_shape_destroy(&map->values[i].shape, map->allocator);
            otsl_shape_destroy(&map->values[i].value, map->allocator);
        }
        map->allocator->free(map->allocator->allocator_data, map->values);
    }
    map->entries = 0;
    map->values = 0;
    map->count = 0;
    map->capacity = 0;
}

static OtslValueMapEntry *otsl_value_map_find_entry(OtslValueMap *map, OtslString name) {
    size_t i;

    if (map == 0 || name.data == 0) {
        return 0;
    }
    for (i = 0; i < map->count; ++i) {
        if (otsl_string_equals(map->entries[i].name, name)) {
            return &map->entries[i];
        }
    }
    return 0;
}

static OtslValueShape *otsl_value_map_find(OtslValueMap *map, OtslString name) {
    OtslValueMapEntry *entry = otsl_value_map_find_entry(map, name);
    if (entry == 0) {
        return 0;
    }
    return &map->values[entry->value_index];
}

static int otsl_value_map_reserve(OtslValueMap *map, size_t capacity) {
    OtslValueMapEntry *new_entries;
    OtslValueShape *new_values;
    size_t i;

    if (capacity <= map->capacity) {
        return 1;
    }

    new_entries = (OtslValueMapEntry *)map->allocator->alloc(
        map->allocator->allocator_data, capacity * sizeof(OtslValueMapEntry));
    if (new_entries == 0) {
        return 0;
    }
    new_values = (OtslValueShape *)map->allocator->alloc(
        map->allocator->allocator_data, capacity * sizeof(OtslValueShape));
    if (new_values == 0) {
        if (map->allocator->free != 0) {
            map->allocator->free(map->allocator->allocator_data, new_entries);
        }
        return 0;
    }
    for (i = 0; i < map->count; ++i) {
        new_entries[i] = map->entries[i];
        new_values[i] = map->values[i];
    }
    if (map->entries != 0 && map->allocator->free != 0) {
        map->allocator->free(map->allocator->allocator_data, map->entries);
    }
    if (map->values != 0 && map->allocator->free != 0) {
        map->allocator->free(map->allocator->allocator_data, map->values);
    }
    map->entries = new_entries;
    map->values = new_values;
    map->capacity = capacity;
    return 1;
}

static int otsl_value_map_put(OtslValueMap *map, OtslString name,
                              const OtslInferredShape *shape, int inferred) {
    OtslValueMapEntry *map_entry;
    OtslValueShape *entry;

    map_entry = otsl_value_map_find_entry(map, name);
    if (map_entry != 0) {
        entry = &map->values[map_entry->value_index];
        otsl_shape_destroy(&entry->shape, map->allocator);
    } else {
        if (map->count == map->capacity) {
            size_t capacity = map->capacity == 0 ? 8 : map->capacity * 2;
            if (!otsl_value_map_reserve(map, capacity)) {
                return 0;
            }
        }
        map_entry = &map->entries[map->count];
        entry = &map->values[map->count];
        map_entry->value_index = map->count;
        map->count += 1;
    }

    if (!otsl_shape_copy(&entry->shape, shape, name, map->allocator)) {
        return 0;
    }
    otsl_shape_init(&entry->value);
    map_entry->name = entry->shape.name;
    entry->inferred = inferred;
    return 1;
}

static int otsl_value_map_put_type(OtslValueMap *map, OtslString name,
                                   const Onnx__TypeProto *type, int inferred) {
    OtslInferredShape shape;
    int ok;

    if (!otsl_shape_from_type(&shape, name, type, map->allocator)) {
        return 1;
    }
    ok = otsl_value_map_put(map, name, &shape, inferred);
    otsl_shape_destroy(&shape, map->allocator);
    return ok;
}

static int64_t otsl_read_raw_int32_le(const uint8_t *data) {
    uint32_t value = ((uint32_t)data[0]) |
                     ((uint32_t)data[1] << 8) |
                     ((uint32_t)data[2] << 16) |
                     ((uint32_t)data[3] << 24);

    return (int64_t)(int32_t)value;
}

static int64_t otsl_read_raw_int64_le(const uint8_t *data) {
    uint64_t value = ((uint64_t)data[0]) |
                     ((uint64_t)data[1] << 8) |
                     ((uint64_t)data[2] << 16) |
                     ((uint64_t)data[3] << 24) |
                     ((uint64_t)data[4] << 32) |
                     ((uint64_t)data[5] << 40) |
                     ((uint64_t)data[6] << 48) |
                     ((uint64_t)data[7] << 56);

    return (int64_t)value;
}

static int otsl_read_raw_float_as_int_le(const uint8_t *data, int64_t *result) {
    union {
        uint32_t bits;
        float value;
    } raw;

    if (result == 0) {
        return 0;
    }
    raw.bits = ((uint32_t)data[0]) |
               ((uint32_t)data[1] << 8) |
               ((uint32_t)data[2] << 16) |
               ((uint32_t)data[3] << 24);
    if (!(raw.value == raw.value) ||
        raw.value > 9223372036854775807.0f ||
        raw.value < -9223372036854775807.0f) {
        return 0;
    }
    *result = (int64_t)raw.value;
    return 1;
}

static int otsl_value_map_put_raw_integer_tensor_value(OtslValueMap *map,
                                                       OtslValueShape *entry,
                                                       const Onnx__TensorProto *tensor,
                                                       size_t elem_size,
                                                       int is_float) {
    const uint8_t *data;
    size_t count;
    size_t i;

    if (!tensor->has_raw_data || tensor->raw_data.data == 0 || elem_size == 0) {
        return 1;
    }
    count = tensor->raw_data.len / elem_size;
    if (count == 0 || tensor->raw_data.len % elem_size != 0) {
        return 1;
    }
    if (is_float && count != 1) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(&entry->value, count, map->allocator)) {
        return 0;
    }
    data = (const uint8_t *)tensor->raw_data.data;
    for (i = 0; i < count; ++i) {
        int64_t value;

        if (is_float) {
            if (otsl_read_raw_float_as_int_le(data + i * elem_size, &value)) {
                otsl_dimension_set_value(&entry->value.dims[i], value);
            } else {
                otsl_dimension_set_unknown(&entry->value.dims[i]);
            }
        } else {
            value = elem_size == 8 ? otsl_read_raw_int64_le(data + i * elem_size) :
                otsl_read_raw_int32_le(data + i * elem_size);
            otsl_dimension_set_value(&entry->value.dims[i], value);
        }
    }
    return 1;
}

static OtslValueShape *otsl_value_map_get_or_add_empty(OtslValueMap *map, OtslString name,
                                                       int inferred) {
    OtslValueShape *entry;

    entry = otsl_value_map_find(map, name);
    if (entry != 0) {
        if (inferred) {
            entry->inferred = 1;
        }
        return entry;
    }

    if (map->count == map->capacity) {
        size_t capacity = map->capacity == 0 ? 8 : map->capacity * 2;
        if (!otsl_value_map_reserve(map, capacity)) {
            return 0;
        }
    }

    entry = &map->values[map->count];
    map->entries[map->count].value_index = map->count;
    map->count += 1;
    otsl_shape_init(&entry->shape);
    otsl_shape_init(&entry->value);
    entry->shape.name = otsl_string_copy(name, map->allocator);
    if (entry->shape.name.data == 0) {
        map->count -= 1;
        return 0;
    }
    map->entries[map->count - 1].name = entry->shape.name;
    entry->inferred = inferred;
    return entry;
}

static int otsl_value_map_put_tensor_value(OtslValueMap *map,
                                           const Onnx__TensorProto *tensor) {
    OtslValueShape *entry;
    OtslString name;
    size_t i;

    if (map == 0 || tensor == 0 || tensor->name == 0) {
        return 1;
    }
    name = otsl_string_from_cstring(tensor->name);
    entry = otsl_value_map_get_or_add_empty(map, name, 0);
    if (entry == 0) {
        return 0;
    }
    if (tensor->has_data_type &&
        tensor->data_type != ONNX__TENSOR_PROTO__DATA_TYPE__UNDEFINED) {
        entry->shape.has_elem_type = 1;
        entry->shape.elem_type = tensor->data_type;
    }
    otsl_shape_destroy(&entry->value, map->allocator);
    otsl_shape_init(&entry->value);

    if (tensor->n_int64_data > 0 && tensor->int64_data != 0) {
        if (!otsl_shape_prepare_dims(&entry->value, tensor->n_int64_data, map->allocator)) {
            return 0;
        }
        for (i = 0; i < tensor->n_int64_data; ++i) {
            otsl_dimension_set_value(&entry->value.dims[i], tensor->int64_data[i]);
        }
        return 1;
    }
    if (tensor->n_int32_data > 0 && tensor->int32_data != 0) {
        if (!otsl_shape_prepare_dims(&entry->value, tensor->n_int32_data, map->allocator)) {
            return 0;
        }
        for (i = 0; i < tensor->n_int32_data; ++i) {
            otsl_dimension_set_value(&entry->value.dims[i], tensor->int32_data[i]);
        }
        return 1;
    }
    if (tensor->has_data_type &&
        tensor->data_type == ONNX__TENSOR_PROTO__DATA_TYPE__INT64) {
        return otsl_value_map_put_raw_integer_tensor_value(map, entry, tensor, 8, 0);
    }
    if (tensor->has_data_type &&
        tensor->data_type == ONNX__TENSOR_PROTO__DATA_TYPE__INT32) {
        return otsl_value_map_put_raw_integer_tensor_value(map, entry, tensor, 4, 0);
    }
    if (tensor->has_data_type &&
        tensor->data_type == ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT) {
        return otsl_value_map_put_raw_integer_tensor_value(map, entry, tensor, 4, 1);
    }
    return 1;
}

/* Generated-rule support */

static OtslString otsl_generated_node_input(const Onnx__NodeProto *node, size_t index) {
    if (node == 0 || index >= node->n_input) {
        return otsl_string_from_cstring(0);
    }
    return otsl_string_from_cstring(node->input[index]);
}

static OtslString otsl_generated_node_output(const Onnx__NodeProto *node, size_t index) {
    if (node == 0 || index >= node->n_output) {
        return otsl_string_from_cstring(0);
    }
    return otsl_string_from_cstring(node->output[index]);
}

static const Onnx__AttributeProto *otsl_generated_node_attribute(
    const Onnx__NodeProto *node, OtslString name) {
    size_t i;

    if (node == 0 || otsl_string_is_empty(name)) {
        return 0;
    }
    for (i = 0; i < node->n_attribute; ++i) {
        const Onnx__AttributeProto *attribute = node->attribute[i];
        if (attribute != 0 &&
            otsl_string_equals(otsl_string_from_cstring(attribute->name), name)) {
            return attribute;
        }
    }
    return 0;
}

static int64_t otsl_generated_int_attribute_or_default(const Onnx__NodeProto *node,
                                                       const char *attribute_name,
                                                       int64_t default_value) {
    const Onnx__AttributeProto *attribute;

    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || !attribute->has_i) {
        return default_value;
    }
    return attribute->i;
}

static int otsl_generated_string_attribute_equals_or_default(const Onnx__NodeProto *node,
                                                             const char *attribute_name,
                                                             const char *default_value,
                                                             const char *expected) {
    const Onnx__AttributeProto *attribute;
    OtslString value;

    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || !attribute->has_s || attribute->s.data == 0) {
        return otsl_string_equals(
            otsl_string_from_cstring(default_value),
            otsl_string_from_cstring(expected));
    }
    value.data = (const char *)attribute->s.data;
    value.length = attribute->s.len;
    return otsl_string_equals(value, otsl_string_from_cstring(expected));
}

static int64_t otsl_generated_ints_attribute_value_or_default(const Onnx__NodeProto *node,
                                                              const char *attribute_name,
                                                              size_t index,
                                                              int64_t default_value) {
    const Onnx__AttributeProto *attribute;

    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || index >= attribute->n_ints || attribute->ints == 0) {
        return default_value;
    }
    return attribute->ints[index];
}

/* OTSL result and expression adapters */

/*
 * Reference AST shape-result contract (docs/rfc-otsl.md, "Reference AST"):
 * - ResultStmt assigns an expression to a declared output field such as Y.shape.
 * - Supported expression nodes here are Identifier, FuncCall(shape),
 *   ShapeLiteral, and built-in FuncCall combinations lowered by the generator.
 * - Evaluation is eager and conservative: missing input information leaves the
 *   output less inferred instead of aborting model-level inference.
 *
 * The otsl_shape_* adapters below implement ResultStmt targets for .shape:
 * - otsl_shape_from_shape:     result Y.shape = shape(X) or equivalent X alias
 * - otsl_shape_from_literal:   result Y.shape = [literal dims...]
 * - otsl_shape_from_expression: result Y.shape = <already-evaluated shape expr>
 */
static int otsl_shape_from_shape(OtslValueMap *values, OtslString output_name,
                                 OtslString input_name) {
    OtslValueShape *input;
    OtslValueShape *output;

    if (values == 0 || otsl_string_is_empty(input_name) || otsl_string_is_empty(output_name)) {
        return 1;
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0) {
        return 1;
    }
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0) {
        return 1;
    }
    (void)otsl_shape_copy_dims(&output->shape, &input->shape, values->allocator);
    return 1;
}

static int otsl_result_type_from_type(OtslValueMap *values, OtslString output_name,
                                      OtslString input_name) {
    OtslValueShape *input;
    OtslValueShape *output;
    int has_elem_type;
    int32_t elem_type;

    if (values == 0 || otsl_string_is_empty(input_name) || otsl_string_is_empty(output_name)) {
        return 1;
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0) {
        return 1;
    }
    has_elem_type = input->shape.has_elem_type;
    elem_type = input->shape.elem_type;
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    output->shape.has_elem_type = has_elem_type;
    output->shape.elem_type = elem_type;
    return 1;
}

static int otsl_shape_from_literal(OtslValueMap *values, OtslString output_name,
                                   const OtslGeneratedDimensionSpec *dims,
                                   size_t rank) {
    OtslValueShape *output;
    size_t i;

    if (values == 0 || otsl_string_is_empty(output_name)) {
        return 1;
    }
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }

    if (!otsl_shape_prepare_dims(&output->shape, rank, values->allocator)) {
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        if (dims[i].kind == OTSL_GENERATED_DIM_VALUE) {
            otsl_dimension_set_value(&output->shape.dims[i], dims[i].value);
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_RANK) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            if (input != 0 && input->shape.has_shape) {
                otsl_dimension_set_value(&output->shape.dims[i],
                                         (int64_t)input->shape.rank);
            }
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_DIM) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            int64_t dim_index = dims[i].value;
            if (input != 0 && input->shape.has_shape) {
                if (dim_index < 0) {
                    dim_index += (int64_t)input->shape.rank;
                }
                if (dim_index >= 0 && dim_index < (int64_t)input->shape.rank &&
                    !otsl_dimension_copy(&output->shape.dims[i],
                                         &input->shape.dims[dim_index],
                                         values->allocator)) {
                    otsl_shape_destroy_dims(&output->shape, values->allocator);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int otsl_expression_shape_from_shape(OtslValueMap *values, OtslString input_name,
                                            OtslInferredShape *result) {
    OtslValueShape *input;

    if (result == 0 || values == 0 || otsl_string_is_empty(input_name)) {
        return 1;
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0) {
        return 1;
    }
    return otsl_shape_copy_dims(result, &input->shape, values->allocator);
}

static int otsl_expression_shape_from_tensor_value(OtslValueMap *values,
                                                   OtslString input_name,
                                                   OtslInferredShape *result) {
    OtslValueShape *input;

    if (result == 0 || values == 0 || otsl_string_is_empty(input_name)) {
        return 1;
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0 || !input->value.has_shape) {
        return 1;
    }
    return otsl_shape_copy_dims(result, &input->value, values->allocator);
}

static int otsl_generated_rank_equals(OtslValueMap *values, OtslString input_name,
                                      int64_t rank) {
    OtslValueShape *input;

    if (values == 0 || otsl_string_is_empty(input_name) || rank < 0) {
        return 0;
    }
    input = otsl_value_map_find(values, input_name);
    return input != 0 && input->shape.has_shape && input->shape.rank == (size_t)rank;
}

static int otsl_expression_shape_from_ints_attribute_or_default(
    const Onnx__NodeProto *node, const char *attribute_name,
    const OtslInferredShape *default_value, OtslInferredShape *result,
    OtslAllocator *allocator) {
    const Onnx__AttributeProto *attribute;
    size_t i;

    if (result == 0) {
        return 1;
    }
    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || attribute->ints == 0) {
        if (default_value == 0) {
            return 1;
        }
        return otsl_shape_copy_dims(result, default_value, allocator);
    }
    if (!otsl_shape_prepare_dims(result, attribute->n_ints, allocator)) {
        return 0;
    }
    for (i = 0; i < attribute->n_ints; ++i) {
        otsl_dimension_set_value(&result->dims[i], attribute->ints[i]);
    }
    return 1;
}

static int otsl_expression_shape_from_literal(OtslValueMap *values,
                                              const OtslGeneratedDimensionSpec *dims,
                                              size_t rank,
                                              OtslInferredShape *result) {
    size_t i;

    if (values == 0 || result == 0) {
        return 1;
    }
    if (!otsl_shape_prepare_dims(result, rank, values->allocator)) {
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        if (dims[i].kind == OTSL_GENERATED_DIM_VALUE) {
            otsl_dimension_set_value(&result->dims[i], dims[i].value);
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_RANK) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            if (input != 0 && input->shape.has_shape) {
                otsl_dimension_set_value(&result->dims[i], (int64_t)input->shape.rank);
            }
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_DIM) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            int64_t dim_index = dims[i].value;
            if (input != 0 && input->shape.has_shape) {
                if (dim_index < 0) {
                    dim_index += (int64_t)input->shape.rank;
                }
                if (dim_index >= 0 && dim_index < (int64_t)input->shape.rank &&
                    !otsl_dimension_copy(&result->dims[i], &input->shape.dims[dim_index],
                                         values->allocator)) {
                    otsl_shape_destroy_dims(result, values->allocator);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int otsl_shape_from_expression(OtslValueMap *values, OtslString output_name,
                                      const OtslInferredShape *expr) {
    OtslValueShape *output;

    if (values == 0 || expr == 0 || !expr->has_shape || otsl_string_is_empty(output_name)) {
        return 1;
    }
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    return otsl_shape_copy_dims(&output->shape, expr, values->allocator);
}

static int otsl_shapes_from_split_shapes(OtslValueMap *values,
                                         const Onnx__NodeProto *node,
                                         const OtslInferredShape *input_shape,
                                         int64_t axis,
                                         const OtslInferredShape *sizes,
                                         int64_t count) {
    size_t output_count;
    size_t rank;
    size_t axis_index;
    int use_explicit_sizes = 0;
    int axis_dim_known = 0;
    int64_t axis_dim = 0;
    int64_t base = 0;
    int64_t remainder = 0;
    size_t i;

    if (values == 0 || node == 0 || input_shape == 0 || !input_shape->has_shape) {
        return 1;
    }
    if (node->n_output == 0) {
        return 1;
    }
    rank = input_shape->rank;
    if (rank == 0) {
        return 1;
    }
    if (axis < 0) {
        axis += (int64_t)rank;
    }
    if (axis < 0 || axis >= (int64_t)rank) {
        return 1;
    }
    axis_index = (size_t)axis;

    output_count = node->n_output;
    if (count > 0 && (size_t)count < output_count) {
        output_count = (size_t)count;
    }
    if (sizes != 0 && sizes->has_shape && sizes->rank > 0) {
        use_explicit_sizes = 1;
        if (sizes->rank < output_count) {
            output_count = sizes->rank;
        }
    } else if (count > 0) {
        output_count = (size_t)count;
        if (output_count > node->n_output) {
            output_count = node->n_output;
        }
    }
    if (output_count == 0) {
        return 1;
    }

    if (!use_explicit_sizes &&
        input_shape->dims[axis_index].kind == OTSL_DIMENSION_VALUE) {
        axis_dim_known = 1;
        axis_dim = input_shape->dims[axis_index].value;
        base = axis_dim / (int64_t)output_count;
        remainder = axis_dim % (int64_t)output_count;
    }

    for (i = 0; i < output_count; ++i) {
        OtslValueShape *output;
        size_t j;

        if (node->output[i] == 0 || node->output[i][0] == '\0') {
            continue;
        }
        output = otsl_value_map_get_or_add_empty(
            values, otsl_string_from_cstring(node->output[i]), 1);
        if (output == 0) {
            return 0;
        }
        if (!otsl_shape_prepare_dims(&output->shape, rank, values->allocator)) {
            return 0;
        }
        output->shape.has_elem_type = input_shape->has_elem_type;
        output->shape.elem_type = input_shape->elem_type;
        for (j = 0; j < rank; ++j) {
            if (!otsl_dimension_copy(&output->shape.dims[j], &input_shape->dims[j],
                                     values->allocator)) {
                otsl_shape_destroy_dims(&output->shape, values->allocator);
                return 0;
            }
        }
        otsl_dimension_destroy_contents(&output->shape.dims[axis_index],
                                        values->allocator);
        if (use_explicit_sizes &&
            sizes->dims[i].kind == OTSL_DIMENSION_VALUE) {
            otsl_dimension_set_value(&output->shape.dims[axis_index],
                                     sizes->dims[i].value);
        } else if (axis_dim_known) {
            otsl_dimension_set_value(
                &output->shape.dims[axis_index],
                base + ((int64_t)i < remainder ? 1 : 0));
        } else {
            otsl_dimension_set_unknown(&output->shape.dims[axis_index]);
        }
    }
    return 1;
}

static int otsl_value_from_expression(OtslValueMap *values, OtslString output_name,
                                      const OtslInferredShape *expr) {
    OtslValueShape *output;

    if (values == 0 || expr == 0 || !expr->has_shape || otsl_string_is_empty(output_name)) {
        return 1;
    }
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    return otsl_shape_copy_dims(&output->value, expr, values->allocator);
}

static int otsl_shape_from_concat_variadic(OtslValueMap *values,
                                           OtslString output_name,
                                           const Onnx__NodeProto *node,
                                           size_t input_start,
                                           int64_t axis) {
    OtslValueShape *first_value;
    OtslValueShape *output;
    const OtslInferredShape *first_shape;
    int64_t axis_total = 0;
    int axis_known = 1;
    size_t axis_index;
    size_t i;
    size_t j;

    if (values == 0 || node == 0 || otsl_string_is_empty(output_name) ||
        input_start >= node->n_input) {
        return 1;
    }

    first_value = otsl_value_map_find(
        values, otsl_string_from_cstring(node->input[input_start]));
    if (first_value == 0 || !first_value->shape.has_shape) {
        return 1;
    }
    first_shape = &first_value->shape;

    if (axis < 0) {
        axis += (int64_t)first_shape->rank;
    }
    if (axis < 0 || axis >= (int64_t)first_shape->rank) {
        return otsl_shape_from_shape(
            values, output_name, otsl_string_from_cstring(node->input[input_start]));
    }
    axis_index = (size_t)axis;

    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    first_value = otsl_value_map_find(
        values, otsl_string_from_cstring(node->input[input_start]));
    if (first_value == 0 || !first_value->shape.has_shape) {
        return 1;
    }
    first_shape = &first_value->shape;
    if (!otsl_shape_prepare_dims(&output->shape, first_shape->rank, values->allocator)) {
        return 0;
    }
    for (j = 0; j < first_shape->rank; ++j) {
        if (!otsl_dimension_copy(&output->shape.dims[j], &first_shape->dims[j],
                                 values->allocator)) {
            otsl_shape_destroy_dims(&output->shape, values->allocator);
            return 0;
        }
    }

    if (first_shape->dims[axis_index].kind == OTSL_DIMENSION_VALUE) {
        axis_total = first_shape->dims[axis_index].value;
    } else {
        axis_known = 0;
    }

    for (i = input_start + 1; i < node->n_input; ++i) {
        OtslValueShape *input_value;
        const OtslInferredShape *input_shape;

        input_value = otsl_value_map_find(values, otsl_string_from_cstring(node->input[i]));
        if (input_value == 0 || !input_value->shape.has_shape) {
            axis_known = 0;
            continue;
        }
        input_shape = &input_value->shape;
        if (input_shape->rank != first_shape->rank) {
            axis_known = 0;
            continue;
        }

        if (input_shape->dims[axis_index].kind == OTSL_DIMENSION_VALUE && axis_known) {
            axis_total += input_shape->dims[axis_index].value;
        } else {
            axis_known = 0;
        }

        for (j = 0; j < input_shape->rank; ++j) {
            OtslDimension *out_dim;

            if (j == axis_index) {
                continue;
            }
            out_dim = &output->shape.dims[j];
            if (out_dim->kind == OTSL_DIMENSION_UNKNOWN &&
                input_shape->dims[j].kind == OTSL_DIMENSION_VALUE) {
                otsl_dimension_set_value(out_dim, input_shape->dims[j].value);
            } else if (out_dim->kind == OTSL_DIMENSION_VALUE &&
                       input_shape->dims[j].kind == OTSL_DIMENSION_VALUE &&
                       out_dim->value != input_shape->dims[j].value) {
                otsl_dimension_set_unknown(out_dim);
            }
        }
    }

    if (axis_known) {
        otsl_dimension_set_value(&output->shape.dims[axis_index], axis_total);
    } else {
        otsl_dimension_set_unknown(&output->shape.dims[axis_index]);
    }
    return 1;
}

static int otsl_result_type_from_element_type(OtslValueMap *values, OtslString output_name,
                                              int32_t elem_type) {
    OtslValueShape *output;

    if (values == 0 || otsl_string_is_empty(output_name)) {
        return 1;
    }
    output = otsl_value_map_get_or_add_empty(values, output_name, 1);
    if (output == 0) {
        return 0;
    }
    output->shape.has_elem_type = 1;
    output->shape.elem_type = elem_type;
    return 1;
}

static int otsl_result_type_from_int_attribute(OtslValueMap *values, OtslString output_name,
                                               const Onnx__NodeProto *node,
                                               const char *attribute_name) {
    const Onnx__AttributeProto *attribute;

    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || !attribute->has_i) {
        return 1;
    }
    return otsl_result_type_from_element_type(values, output_name, (int32_t)attribute->i);
}

static int otsl_result_type_from_tensor_attribute_or_element_type(
    OtslValueMap *values, OtslString output_name, const Onnx__NodeProto *node,
    const char *attribute_name, int32_t default_elem_type) {
    const Onnx__AttributeProto *attribute;

    attribute = otsl_generated_node_attribute(
        node, otsl_string_from_cstring(attribute_name));
    if (attribute == 0 || attribute->t == 0 || !attribute->t->has_data_type) {
        return otsl_result_type_from_element_type(values, output_name, default_elem_type);
    }
    return otsl_result_type_from_element_type(values, output_name,
                                             attribute->t->data_type);
}

static int otsl_result_type_from_input_type_or_element_type(OtslValueMap *values,
                                                            OtslString output_name,
                                                            OtslString input_name,
                                                            int32_t default_elem_type) {
    OtslValueShape *input;

    if (values == 0 || otsl_string_is_empty(input_name)) {
        return otsl_result_type_from_element_type(values, output_name, default_elem_type);
    }
    input = otsl_value_map_find(values, input_name);
    if (input == 0 || !input->shape.has_elem_type) {
        return otsl_result_type_from_element_type(values, output_name, default_elem_type);
    }
    return otsl_result_type_from_element_type(values, output_name, input->shape.elem_type);
}

#include "otsl-generated-rules.h"

/* Result assembly and public API */

static int otsl_append_result_output(OtslInferenceResult *result, OtslString name,
                                     const OtslInferredShape *shape,
                                     OtslAllocator *allocator) {
    OtslInferredShape *output;

    if (result->output_count == result->output_capacity) {
        return 0;
    }
    output = &result->outputs[result->output_count];
    if (!otsl_shape_copy(output, shape, name, allocator)) {
        return 0;
    }
    result->output_count += 1;
    return 1;
}

OtslModel *otsl_model_create(const unsigned char *data, size_t length, OtslAllocator *allocator) {
    Onnx__ModelProto *model;
    ProtobufCAllocator pb_allocator;

    if (data == 0) {
        return 0;
    }

    if (allocator == 0) {
        model = onnx__model_proto__unpack(NULL, length, data);
    } else {
        pb_allocator = otsl_pb_allocator(allocator);
        model = onnx__model_proto__unpack(&pb_allocator, length, data);
    }

    return (OtslModel *)model;
}

void otsl_model_destroy(OtslModel *model, OtslAllocator *allocator) {
    if (model != 0) {
        Onnx__ModelProto *impl = (Onnx__ModelProto *)model;
        if (allocator == 0) {
            onnx__model_proto__free_unpacked(impl, NULL);
        } else {
            ProtobufCAllocator pb_allocator = otsl_pb_allocator(allocator);
            onnx__model_proto__free_unpacked(impl, &pb_allocator);
        }
    }
}

OtslInferenceResult *otsl_infer_shapes(OtslModel *model, OtslAllocator *allocator) {
    Onnx__ModelProto *impl;
    Onnx__GraphProto *graph;
    OtslValueMap values;
    OtslInferenceResult *result;
    size_t i;

    if (model == 0 || allocator == 0 || allocator->alloc == 0 || allocator->free == 0) {
        return 0;
    }

    result = (OtslInferenceResult *)allocator->alloc(allocator->allocator_data,
                                                     sizeof(OtslInferenceResult));
    if (result == 0) {
        return 0;
    }
    result->outputs = 0;
    result->output_count = 0;
    result->output_capacity = 0;

    impl = (Onnx__ModelProto *)model;
    graph = impl->graph;
    if (graph == 0) {
        return result;
    }

    result->output_capacity = graph->n_output;
    if (result->output_capacity > 0) {
        result->outputs = (OtslInferredShape *)allocator->alloc(
            allocator->allocator_data, result->output_capacity * sizeof(OtslInferredShape));
        if (result->outputs == 0) {
            allocator->free(allocator->allocator_data, result);
            return 0;
        }
        for (i = 0; i < result->output_capacity; ++i) {
            otsl_shape_init(&result->outputs[i]);
        }
    }

    values.entries = 0;
    values.values = 0;
    values.count = 0;
    values.capacity = 0;
    values.allocator = allocator;

    for (i = 0; i < graph->n_input; ++i) {
        Onnx__ValueInfoProto *input = graph->input[i];
        if (input != 0) {
            (void)otsl_value_map_put_type(
                &values, otsl_string_from_cstring(input->name), input->type, 0);
        }
    }
    for (i = 0; i < graph->n_value_info; ++i) {
        Onnx__ValueInfoProto *value_info = graph->value_info[i];
        if (value_info != 0) {
            (void)otsl_value_map_put_type(
                &values, otsl_string_from_cstring(value_info->name), value_info->type, 0);
        }
    }
    for (i = 0; i < graph->n_initializer; ++i) {
        (void)otsl_value_map_put_tensor_value(&values, graph->initializer[i]);
    }

    for (i = 0; i < graph->n_node; ++i) {
        Onnx__NodeProto *node = graph->node[i];

        if (node == 0 || (node->domain != 0 && node->domain[0] != '\0')) {
            continue;
        }
        if (!otsl_dispatch_generated_rule(&values, node)) {
            otsl_value_map_destroy(&values);
            otsl_inference_result_destroy(result, allocator);
            return 0;
        }
    }

    for (i = 0; i < graph->n_output; ++i) {
        Onnx__ValueInfoProto *output = graph->output[i];
        OtslValueShape *value;

        if (output == 0 || output->name == 0) {
            continue;
        }
        value = otsl_value_map_find(&values, otsl_string_from_cstring(output->name));
        if (value != 0 && value->inferred) {
            if (!otsl_append_result_output(
                    result, otsl_string_from_cstring(output->name), &value->shape, allocator)) {
                otsl_value_map_destroy(&values);
                otsl_inference_result_destroy(result, allocator);
                return 0;
            }
        }
    }

    otsl_value_map_destroy(&values);
    return result;
}

void otsl_inference_result_destroy(OtslInferenceResult *result, OtslAllocator *allocator) {
    if (result != 0 && allocator != 0 && allocator->free != 0) {
        size_t i;
        for (i = 0; i < result->output_count; ++i) {
            otsl_shape_destroy(&result->outputs[i], allocator);
        }
        if (result->outputs != 0) {
            allocator->free(allocator->allocator_data, result->outputs);
        }
        allocator->free(allocator->allocator_data, result);
    }
}
