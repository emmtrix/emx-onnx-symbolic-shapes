#include "otsl-c.h"

#include "onnx.pb-c.h"

typedef Onnx__ModelProto OtslModelImpl;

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
        OtslModelImpl *impl = (OtslModelImpl *)model;
        if (allocator == 0) {
            onnx__model_proto__free_unpacked(impl, NULL);
        } else {
            ProtobufCAllocator pb_allocator = otsl_pb_allocator(allocator);
            onnx__model_proto__free_unpacked(impl, &pb_allocator);
        }
    }
}

OtslInferenceResult *otsl_infer_shapes(OtslModel *model, OtslAllocator *allocator) {
    OtslInferenceResult *result;

    if (model == 0 || allocator == 0 || allocator->alloc == 0) {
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
    return result;
}

void otsl_inference_result_destroy(OtslInferenceResult *result, OtslAllocator *allocator) {
    if (result != 0 && allocator != 0 && allocator->free != 0) {
        allocator->free(allocator->allocator_data, result);
    }
}
