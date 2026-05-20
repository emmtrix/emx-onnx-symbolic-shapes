#include "otsl-c.h"

#include "onnx.pb-c.h"

/* Internal data model */

typedef struct OtslValueShape {
    OtslInferredShape shape;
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
    OTSL_GENERATED_DIM_INPUT_RANK = 2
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
    ProtobufCAllocator pb_allocator;

    pb_allocator.alloc = otsl_pb_alloc;
    pb_allocator.free = otsl_pb_free;
    pb_allocator.allocator_data = allocator;
    return pb_allocator;
}

/* String helpers */

static OtslString otsl_string_from_cstring(const char *text) {
    OtslString string;

    string.data = text;
    string.length = 0;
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
    size_t i;

    if (left.length != right.length) {
        return 0;
    }
    if (left.data == 0 || right.data == 0) {
        return left.data == right.data;
    }
    for (i = 0; i < left.length; ++i) {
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
    size_t i;

    if (left.length != right.length) {
        return 0;
    }
    if (left.data == 0 || right.data == 0) {
        return left.data == right.data;
    }
    for (i = 0; i < left.length; ++i) {
        if (otsl_ascii_lower(left.data[i]) != otsl_ascii_lower(right.data[i])) {
            return 0;
        }
    }
    return 1;
}

static OtslString otsl_string_copy(OtslString text, OtslAllocator *allocator) {
    size_t i;
    char *copy;
    OtslString result;

    result.data = 0;
    result.length = 0;

    if (text.data == 0 || allocator == 0 || allocator->alloc == 0) {
        return result;
    }

    copy = (char *)allocator->alloc(allocator->allocator_data, text.length + 1);
    if (copy == 0) {
        return result;
    }
    for (i = 0; i < text.length; ++i) {
        copy[i] = text.data[i];
    }
    copy[text.length] = '\0';
    result.data = copy;
    result.length = text.length;
    return result;
}

/* Dimension helpers */

static int otsl_dimension_copy(OtslDimension *dst, const OtslDimension *src,
                               OtslAllocator *allocator) {
    dst->kind = src->kind;
    dst->value = src->value;
    dst->param = 0;
    if (src->kind == OTSL_DIMENSION_PARAM && src->param != 0) {
        OtslString param = otsl_string_copy(otsl_string_from_cstring(src->param), allocator);
        dst->param = param.data;
        if (dst->param == 0) {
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
    if (left->param == 0 || right->param == 0) {
        return left->param == right->param;
    }
    return otsl_string_equals(otsl_string_from_cstring(left->param),
                              otsl_string_from_cstring(right->param));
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
    dst->param = 0;
    return 1;
}

static void otsl_dimension_multiply_value(OtslDimension *dim, int64_t value) {
    if (dim->kind == OTSL_DIMENSION_VALUE) {
        dim->value *= value;
    } else if (dim->kind == OTSL_DIMENSION_PARAM) {
        dim->kind = OTSL_DIMENSION_UNKNOWN;
        dim->value = 0;
        dim->param = 0;
    }
}

static void otsl_dimension_divide_value(OtslDimension *dim, int64_t value) {
    if (value == 0) {
        dim->kind = OTSL_DIMENSION_UNKNOWN;
        dim->value = 0;
        dim->param = 0;
    } else if (dim->kind == OTSL_DIMENSION_VALUE) {
        dim->value /= value;
    } else if (dim->kind == OTSL_DIMENSION_PARAM) {
        dim->kind = OTSL_DIMENSION_UNKNOWN;
        dim->value = 0;
        dim->param = 0;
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

static void otsl_shape_destroy_contents(OtslInferredShape *shape, OtslAllocator *allocator) {
    size_t i;

    if (shape == 0 || allocator == 0 || allocator->free == 0) {
        return;
    }
    if (shape->name.data != 0) {
        allocator->free(allocator->allocator_data, (void *)shape->name.data);
    }
    if (shape->dims != 0) {
        for (i = 0; i < shape->rank; ++i) {
            if (shape->dims[i].kind == OTSL_DIMENSION_PARAM && shape->dims[i].param != 0) {
                allocator->free(allocator->allocator_data, (void *)shape->dims[i].param);
            }
        }
        allocator->free(allocator->allocator_data, shape->dims);
    }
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
        otsl_shape_destroy_contents(dst, allocator);
        return 0;
    }

    for (i = 0; i < src->rank; ++i) {
        dst->dims[i].kind = src->dims[i].kind;
        dst->dims[i].value = src->dims[i].value;
        dst->dims[i].param = 0;
        if (src->dims[i].kind == OTSL_DIMENSION_PARAM && src->dims[i].param != 0) {
            OtslString param = otsl_string_copy(
                otsl_string_from_cstring(src->dims[i].param), allocator);
            dst->dims[i].param = param.data;
            if (dst->dims[i].param == 0) {
                otsl_shape_destroy_contents(dst, allocator);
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
    dst->has_elem_type = tensor_type->has_elem_type;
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
        otsl_shape_destroy_contents(dst, allocator);
        return 0;
    }

    for (i = 0; i < shape->n_dim; ++i) {
        const Onnx__TensorShapeProto__Dimension *dim = shape->dim[i];
        dst->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        dst->dims[i].value = 0;
        dst->dims[i].param = 0;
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
                dst->dims[i].param = param.data;
                if (dst->dims[i].param == 0) {
                    otsl_shape_destroy_contents(dst, allocator);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static void otsl_shape_destroy_dims(OtslInferredShape *shape, OtslAllocator *allocator) {
    size_t i;

    if (shape == 0 || allocator == 0 || allocator->free == 0 || shape->dims == 0) {
        return;
    }
    for (i = 0; i < shape->rank; ++i) {
        if (shape->dims[i].kind == OTSL_DIMENSION_PARAM && shape->dims[i].param != 0) {
            allocator->free(allocator->allocator_data, (void *)shape->dims[i].param);
        }
    }
    allocator->free(allocator->allocator_data, shape->dims);
    shape->dims = 0;
    shape->rank = 0;
    shape->dim_capacity = 0;
    shape->has_shape = 0;
}

/* OTSL primitive implementations */

static int otsl_primitive_result_shape_from_input_shape(OtslInferredShape *output,
                                                        const OtslInferredShape *input,
                                                        OtslAllocator *allocator) {
    size_t i;

    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = input->has_shape;
    output->rank = input->rank;
    output->dim_capacity = input->rank;
    if (!input->has_shape || input->rank == 0) {
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     input->rank * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
        return 0;
    }

    for (i = 0; i < input->rank; ++i) {
        output->dims[i].kind = input->dims[i].kind;
        output->dims[i].value = input->dims[i].value;
        output->dims[i].param = 0;
        if (input->dims[i].kind == OTSL_DIMENSION_PARAM && input->dims[i].param != 0) {
            OtslString param = otsl_string_copy(
                otsl_string_from_cstring(input->dims[i].param), allocator);
            output->dims[i].param = param.data;
            if (output->dims[i].param == 0) {
                otsl_shape_destroy_dims(output, allocator);
                return 0;
            }
        } else if (input->dims[i].kind == OTSL_DIMENSION_PARAM) {
            output->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        }
    }
    return 1;
}

static void otsl_primitive_result_type_from_input_type(OtslInferredShape *output,
                                                       const OtslInferredShape *input) {
    output->has_elem_type = input->has_elem_type;
    output->elem_type = input->elem_type;
}

static int otsl_primitive_result_shape_from_broadcast(OtslInferredShape *output,
                                                      const OtslInferredShape *left,
                                                      const OtslInferredShape *right,
                                                      OtslAllocator *allocator) {
    size_t rank;
    size_t i;

    if (!left->has_shape || !right->has_shape) {
        return 1;
    }

    rank = left->rank > right->rank ? left->rank : right->rank;
    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = 1;
    output->rank = rank;
    output->dim_capacity = rank;
    if (rank == 0) {
        output->dims = 0;
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     rank * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        size_t from_end = rank - i;
        OtslDimension left_one;
        OtslDimension right_one;
        const OtslDimension *left_dim;
        const OtslDimension *right_dim;

        left_one.kind = OTSL_DIMENSION_VALUE;
        left_one.value = 1;
        left_one.param = 0;
        right_one = left_one;
        left_dim = from_end <= left->rank ? &left->dims[left->rank - from_end] : &left_one;
        right_dim = from_end <= right->rank ? &right->dims[right->rank - from_end] : &right_one;
        output->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        output->dims[i].value = 0;
        output->dims[i].param = 0;
        if (!otsl_dimension_broadcast(&output->dims[i], left_dim, right_dim, allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 1;
        }
    }
    return 1;
}

static int otsl_primitive_result_shape_from_global_pool_shape(OtslInferredShape *output,
                                                              const OtslInferredShape *input,
                                                              OtslAllocator *allocator) {
    size_t i;

    if (!input->has_shape) {
        return 1;
    }

    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = 1;
    output->rank = input->rank;
    output->dim_capacity = input->rank;
    if (input->rank == 0) {
        output->dims = 0;
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     input->rank * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
        return 0;
    }

    for (i = 0; i < input->rank; ++i) {
        output->dims[i].kind = OTSL_DIMENSION_VALUE;
        output->dims[i].value = 1;
        output->dims[i].param = 0;
        if (i < 2 && !otsl_dimension_copy(&output->dims[i], &input->dims[i], allocator)) {
            otsl_shape_destroy_dims(output, allocator);
            return 0;
        }
    }
    return 1;
}

static int otsl_primitive_result_shape_from_concat(OtslInferredShape *output,
                                                   const OtslInferredShape *left,
                                                   const OtslInferredShape *right,
                                                   OtslAllocator *allocator) {
    size_t i;

    if (!left->has_shape || !right->has_shape) {
        return 1;
    }

    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = 1;
    output->rank = left->rank + right->rank;
    output->dim_capacity = output->rank;
    if (output->rank == 0) {
        output->dims = 0;
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     output->rank * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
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

static int otsl_primitive_result_shape_from_prefix(OtslInferredShape *output,
                                                   const OtslInferredShape *input,
                                                   int64_t count,
                                                   OtslAllocator *allocator) {
    size_t i;
    size_t end;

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

    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = 1;
    output->rank = end;
    output->dim_capacity = end;
    if (end == 0) {
        output->dims = 0;
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     end * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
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

static int otsl_primitive_result_shape_from_depth_to_space(OtslInferredShape *output,
                                                           const OtslInferredShape *input,
                                                           int64_t blocksize,
                                                           OtslAllocator *allocator) {
    int ok;
    int64_t spatial_factor;

    ok = otsl_primitive_result_shape_from_input_shape(output, input, allocator);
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

static int otsl_primitive_result_shape_from_space_to_depth(OtslInferredShape *output,
                                                           const OtslInferredShape *input,
                                                           int64_t blocksize,
                                                           OtslAllocator *allocator) {
    int ok;
    int64_t spatial_factor;

    ok = otsl_primitive_result_shape_from_input_shape(output, input, allocator);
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

static int otsl_primitive_result_shape_from_reduce(OtslInferredShape *output,
                                                   const OtslInferredShape *input,
                                                   int64_t axis,
                                                   int64_t keepdims,
                                                   OtslAllocator *allocator) {
    size_t i;
    size_t out_i;
    size_t normal_axis;

    if (!input->has_shape) {
        return 1;
    }
    if (input->rank == 0) {
        return otsl_primitive_result_shape_from_input_shape(output, input, allocator);
    }
    if (axis < 0) {
        axis += (int64_t)input->rank;
    }
    if (axis < 0 || axis >= (int64_t)input->rank) {
        return otsl_primitive_result_shape_from_input_shape(output, input, allocator);
    }
    normal_axis = (size_t)axis;

    otsl_shape_destroy_dims(output, allocator);
    output->has_shape = 1;
    output->rank = keepdims ? input->rank : input->rank - 1;
    output->dim_capacity = output->rank;
    if (output->rank == 0) {
        output->dims = 0;
        return 1;
    }

    output->dims = (OtslDimension *)allocator->alloc(allocator->allocator_data,
                                                     output->rank * sizeof(OtslDimension));
    if (output->dims == 0) {
        output->has_shape = 0;
        output->rank = 0;
        output->dim_capacity = 0;
        return 0;
    }

    out_i = 0;
    for (i = 0; i < input->rank; ++i) {
        if (i == normal_axis) {
            if (keepdims) {
                output->dims[out_i].kind = OTSL_DIMENSION_VALUE;
                output->dims[out_i].value = 1;
                output->dims[out_i].param = 0;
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

static int otsl_primitive_result_shape_from_dft(OtslInferredShape *output,
                                                const OtslInferredShape *input,
                                                int64_t axis,
                                                int64_t onesided,
                                                OtslAllocator *allocator) {
    int ok;

    ok = otsl_primitive_result_shape_from_input_shape(output, input, allocator);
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
        output->dims[axis].param = 0;
    }
    return 1;
}

/* Value map */

static void otsl_value_map_destroy(OtslValueMap *map) {
    size_t i;

    if (map == 0 || map->allocator == 0 || map->allocator->free == 0) {
        return;
    }
    for (i = 0; i < map->count; ++i) {
        otsl_shape_destroy_contents(&map->values[i].shape, map->allocator);
    }
    if (map->entries != 0) {
        map->allocator->free(map->allocator->allocator_data, map->entries);
    }
    if (map->values != 0) {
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
        otsl_shape_destroy_contents(&entry->shape, map->allocator);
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
    otsl_shape_destroy_contents(&shape, map->allocator);
    return ok;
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
    entry->shape.name = otsl_string_copy(name, map->allocator);
    if (entry->shape.name.data == 0) {
        map->count -= 1;
        return 0;
    }
    map->entries[map->count - 1].name = entry->shape.name;
    entry->inferred = inferred;
    return entry;
}

/* Generated-rule support */

static int otsl_domain_is_default(const char *domain) {
    return domain == 0 || domain[0] == '\0';
}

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
    (void)otsl_primitive_result_shape_from_input_shape(
        &output->shape, &input->shape, values->allocator);
    return 1;
}

static int otsl_result_type_from_type(OtslValueMap *values, OtslString output_name,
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
    otsl_primitive_result_type_from_input_type(&output->shape, &input->shape);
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

    otsl_shape_destroy_dims(&output->shape, values->allocator);
    output->shape.has_shape = 1;
    output->shape.rank = rank;
    output->shape.dim_capacity = rank;
    if (rank == 0) {
        output->shape.dims = 0;
        return 1;
    }

    output->shape.dims = (OtslDimension *)values->allocator->alloc(
        values->allocator->allocator_data, rank * sizeof(OtslDimension));
    if (output->shape.dims == 0) {
        output->shape.has_shape = 0;
        output->shape.rank = 0;
        output->shape.dim_capacity = 0;
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        output->shape.dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        output->shape.dims[i].value = 0;
        output->shape.dims[i].param = 0;
        if (dims[i].kind == OTSL_GENERATED_DIM_VALUE) {
            output->shape.dims[i].kind = OTSL_DIMENSION_VALUE;
            output->shape.dims[i].value = dims[i].value;
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_RANK) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            if (input != 0 && input->shape.has_shape) {
                output->shape.dims[i].kind = OTSL_DIMENSION_VALUE;
                output->shape.dims[i].value = (int64_t)input->shape.rank;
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
    return otsl_primitive_result_shape_from_input_shape(
        result, &input->shape, values->allocator);
}

static int otsl_expression_shape_from_broadcast(OtslInferredShape *result,
                                                const OtslInferredShape *left,
                                                const OtslInferredShape *right,
                                                OtslAllocator *allocator) {
    if (result == 0 || left == 0 || right == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_broadcast(result, left, right, allocator);
}

static int otsl_expression_shape_from_global_pool_shape(OtslInferredShape *result,
                                                        const OtslInferredShape *input,
                                                        OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_global_pool_shape(result, input, allocator);
}

static int otsl_expression_shape_from_concat(OtslInferredShape *result,
                                             const OtslInferredShape *left,
                                             const OtslInferredShape *right,
                                             OtslAllocator *allocator) {
    if (result == 0 || left == 0 || right == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_concat(result, left, right, allocator);
}

static int otsl_expression_shape_from_prefix(OtslInferredShape *result,
                                             const OtslInferredShape *input,
                                             int64_t count,
                                             OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_prefix(result, input, count, allocator);
}

static int otsl_expression_shape_from_depthtospace_shape(OtslInferredShape *result,
                                                         const OtslInferredShape *input,
                                                         int64_t blocksize,
                                                         OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_depth_to_space(
        result, input, blocksize, allocator);
}

static int otsl_expression_shape_from_spacetodepth_shape(OtslInferredShape *result,
                                                         const OtslInferredShape *input,
                                                         int64_t blocksize,
                                                         OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_space_to_depth(
        result, input, blocksize, allocator);
}

static int otsl_expression_shape_from_reduce_shape(OtslInferredShape *result,
                                                   const OtslInferredShape *input,
                                                   int64_t axis,
                                                   int64_t keepdims,
                                                   OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_reduce(
        result, input, axis, keepdims, allocator);
}

static int otsl_expression_shape_from_dft_shape(OtslInferredShape *result,
                                                const OtslInferredShape *input,
                                                int64_t axis,
                                                int64_t onesided,
                                                OtslAllocator *allocator) {
    if (result == 0 || input == 0) {
        return 1;
    }
    return otsl_primitive_result_shape_from_dft(result, input, axis, onesided, allocator);
}

static int otsl_expression_shape_from_literal(OtslValueMap *values,
                                              const OtslGeneratedDimensionSpec *dims,
                                              size_t rank,
                                              OtslInferredShape *result) {
    size_t i;

    if (values == 0 || result == 0) {
        return 1;
    }
    otsl_shape_destroy_dims(result, values->allocator);
    result->has_shape = 1;
    result->rank = rank;
    result->dim_capacity = rank;
    if (rank == 0) {
        result->dims = 0;
        return 1;
    }

    result->dims = (OtslDimension *)values->allocator->alloc(
        values->allocator->allocator_data, rank * sizeof(OtslDimension));
    if (result->dims == 0) {
        result->has_shape = 0;
        result->rank = 0;
        result->dim_capacity = 0;
        return 0;
    }

    for (i = 0; i < rank; ++i) {
        result->dims[i].kind = OTSL_DIMENSION_UNKNOWN;
        result->dims[i].value = 0;
        result->dims[i].param = 0;
        if (dims[i].kind == OTSL_GENERATED_DIM_VALUE) {
            result->dims[i].kind = OTSL_DIMENSION_VALUE;
            result->dims[i].value = dims[i].value;
        } else if (dims[i].kind == OTSL_GENERATED_DIM_INPUT_RANK) {
            OtslValueShape *input = otsl_value_map_find(values, dims[i].input_name);
            if (input != 0 && input->shape.has_shape) {
                result->dims[i].kind = OTSL_DIMENSION_VALUE;
                result->dims[i].value = (int64_t)input->shape.rank;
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
    return otsl_primitive_result_shape_from_input_shape(
        &output->shape, expr, values->allocator);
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

    for (i = 0; i < graph->n_node; ++i) {
        Onnx__NodeProto *node = graph->node[i];

        if (node == 0 || !otsl_domain_is_default(node->domain)) {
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
            otsl_shape_destroy_contents(&result->outputs[i], allocator);
        }
        if (result->outputs != 0) {
            allocator->free(allocator->allocator_data, result->outputs);
        }
        allocator->free(allocator->allocator_data, result);
    }
}
