#include "onnx.pb-c.h"
#include "otsl-c.h"

#include <stdio.h>
#include <stdlib.h>

typedef struct JsonWriter {
    char *buffer;
    size_t capacity;
    size_t length;
} JsonWriter;

#define otsl_literal(text) (OtslString){text, sizeof(text) - 1}

enum TestRunnerStatus {
    TEST_RUNNER_OK = 0,
    TEST_RUNNER_ERROR_IO = 1,
    TEST_RUNNER_ERROR_PARSE = 2,
    TEST_RUNNER_ERROR_MEMORY = 3,
    TEST_RUNNER_ERROR_ARGUMENT = 4
};

static void *test_runner_alloc(void *allocator_data, size_t size) {
    (void)allocator_data;
    return malloc(size);
}

static void test_runner_free(void *allocator_data, void *pointer) {
    (void)allocator_data;
    free(pointer);
}

static int jw_putc(JsonWriter *writer, char value) {
    if (writer->length + 1 >= writer->capacity) {
        return 0;
    }
    writer->buffer[writer->length] = value;
    writer->length += 1;
    writer->buffer[writer->length] = '\0';
    return 1;
}

static int jw_puts(JsonWriter *writer, const char *text) {
    size_t index = 0;
    while (text[index] != '\0') {
        if (!jw_putc(writer, text[index])) {
            return 0;
        }
        index += 1;
    }
    return 1;
}

static int jw_put_i64(JsonWriter *writer, long long value) {
    char digits[32];
    size_t count = 0;
    unsigned long long remaining;

    if (value < 0) {
        if (!jw_putc(writer, '-')) {
            return 0;
        }
        remaining = (unsigned long long)(-(value + 1)) + 1;
    } else {
        remaining = (unsigned long long)value;
    }

    do {
        digits[count] = (char)('0' + (remaining % 10));
        remaining /= 10;
        count += 1;
    } while (remaining != 0 && count < sizeof(digits));

    while (count > 0) {
        count -= 1;
        if (!jw_putc(writer, digits[count])) {
            return 0;
        }
    }
    return 1;
}

static int jw_put_hex4(JsonWriter *writer, unsigned char value) {
    const char *hex = "0123456789abcdef";
    return jw_puts(writer, "\\u00") && jw_putc(writer, hex[(value >> 4) & 0xf]) &&
           jw_putc(writer, hex[value & 0xf]);
}

static int jw_put_json_otsl_string(JsonWriter *writer, OtslString text) {
    size_t index;

    if (!jw_putc(writer, '"')) {
        return 0;
    }
    if (text.data == NULL) {
        text.length = 0;
    }
    for (index = 0; index < text.length; ++index) {
        unsigned char ch = (unsigned char)text.data[index];
        switch (ch) {
        case '"':
            if (!jw_puts(writer, "\\\"")) {
                return 0;
            }
            break;
        case '\\':
            if (!jw_puts(writer, "\\\\")) {
                return 0;
            }
            break;
        case '\b':
            if (!jw_puts(writer, "\\b")) {
                return 0;
            }
            break;
        case '\f':
            if (!jw_puts(writer, "\\f")) {
                return 0;
            }
            break;
        case '\n':
            if (!jw_puts(writer, "\\n")) {
                return 0;
            }
            break;
        case '\r':
            if (!jw_puts(writer, "\\r")) {
                return 0;
            }
            break;
        case '\t':
            if (!jw_puts(writer, "\\t")) {
                return 0;
            }
            break;
        default:
            if (ch < 0x20) {
                if (!jw_put_hex4(writer, ch)) {
                    return 0;
                }
            } else if (!jw_putc(writer, (char)ch)) {
                return 0;
            }
            break;
        }
    }
    return jw_putc(writer, '"');
}

static OtslString elem_type_name(int32_t elem_type) {
    switch (elem_type) {
    case ONNX__TENSOR_PROTO__DATA_TYPE__UNDEFINED:
        return otsl_literal("UNDEFINED");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT:
        return otsl_literal("FLOAT");
    case ONNX__TENSOR_PROTO__DATA_TYPE__UINT8:
        return otsl_literal("UINT8");
    case ONNX__TENSOR_PROTO__DATA_TYPE__INT8:
        return otsl_literal("INT8");
    case ONNX__TENSOR_PROTO__DATA_TYPE__UINT16:
        return otsl_literal("UINT16");
    case ONNX__TENSOR_PROTO__DATA_TYPE__INT16:
        return otsl_literal("INT16");
    case ONNX__TENSOR_PROTO__DATA_TYPE__INT32:
        return otsl_literal("INT32");
    case ONNX__TENSOR_PROTO__DATA_TYPE__INT64:
        return otsl_literal("INT64");
    case ONNX__TENSOR_PROTO__DATA_TYPE__STRING:
        return otsl_literal("STRING");
    case ONNX__TENSOR_PROTO__DATA_TYPE__BOOL:
        return otsl_literal("BOOL");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT16:
        return otsl_literal("FLOAT16");
    case ONNX__TENSOR_PROTO__DATA_TYPE__DOUBLE:
        return otsl_literal("DOUBLE");
    case ONNX__TENSOR_PROTO__DATA_TYPE__UINT32:
        return otsl_literal("UINT32");
    case ONNX__TENSOR_PROTO__DATA_TYPE__UINT64:
        return otsl_literal("UINT64");
    case ONNX__TENSOR_PROTO__DATA_TYPE__COMPLEX64:
        return otsl_literal("COMPLEX64");
    case ONNX__TENSOR_PROTO__DATA_TYPE__COMPLEX128:
        return otsl_literal("COMPLEX128");
    case ONNX__TENSOR_PROTO__DATA_TYPE__BFLOAT16:
        return otsl_literal("BFLOAT16");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT8E4M3FN:
        return otsl_literal("FLOAT8E4M3FN");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT8E4M3FNUZ:
        return otsl_literal("FLOAT8E4M3FNUZ");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT8E5M2:
        return otsl_literal("FLOAT8E5M2");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT8E5M2FNUZ:
        return otsl_literal("FLOAT8E5M2FNUZ");
    case ONNX__TENSOR_PROTO__DATA_TYPE__UINT4:
        return otsl_literal("UINT4");
    case ONNX__TENSOR_PROTO__DATA_TYPE__INT4:
        return otsl_literal("INT4");
    case ONNX__TENSOR_PROTO__DATA_TYPE__FLOAT4E2M1:
        return otsl_literal("FLOAT4E2M1");
    default:
        return otsl_literal("UNKNOWN");
    }
}

static int append_inferred_shape(JsonWriter *writer, const OtslInferredShape *shape) {
    size_t i;

    if (!jw_puts(writer, ",\"shape\":[")) {
        return 0;
    }
    if (shape != NULL && shape->has_shape) {
        for (i = 0; i < shape->rank; ++i) {
            const OtslDimension *dim = &shape->dims[i];
            if (i > 0 && !jw_putc(writer, ',')) {
                return 0;
            }
            if (dim->kind == OTSL_DIMENSION_VALUE) {
                if (!jw_put_i64(writer, (long long)dim->value)) {
                    return 0;
                }
            } else if (dim->kind == OTSL_DIMENSION_PARAM) {
                if (!jw_put_json_otsl_string(writer, dim->param)) {
                    return 0;
                }
            } else if (!jw_put_json_otsl_string(writer, otsl_literal("?"))) {
                return 0;
            }
        }
    }
    return jw_putc(writer, ']');
}

static int append_inferred_type_signature(JsonWriter *writer, const OtslInferredShape *shape) {
    if (!jw_puts(writer, "{\"kind\":\"tensor\",\"elem_type\":")) {
        return 0;
    }
    if (!jw_put_json_otsl_string(writer, shape != NULL && shape->has_elem_type
                                             ? elem_type_name(shape->elem_type)
                                             : otsl_literal("UNDEFINED"))) {
        return 0;
    }
    if (shape != NULL && shape->has_shape) {
        if (!append_inferred_shape(writer, shape)) {
            return 0;
        }
    }
    return jw_putc(writer, '}');
}

static int write_inference_result_json(const OtslInferenceResult *result, char *buffer,
                                       size_t buffer_size) {
    size_t i;
    JsonWriter writer;

    if (result == NULL || buffer == NULL || buffer_size == 0) {
        return TEST_RUNNER_ERROR_ARGUMENT;
    }

    writer.buffer = buffer;
    writer.capacity = buffer_size;
    writer.length = 0;
    writer.buffer[0] = '\0';

    if (!jw_putc(&writer, '{')) {
        return TEST_RUNNER_ERROR_MEMORY;
    }
    for (i = 0; i < result->output_count; ++i) {
        const OtslInferredShape *output = &result->outputs[i];
        if (i > 0 && !jw_putc(&writer, ',')) {
            return TEST_RUNNER_ERROR_MEMORY;
        }
        if (!jw_put_json_otsl_string(&writer, output->name)) {
            return TEST_RUNNER_ERROR_MEMORY;
        }
        if (!jw_putc(&writer, ':')) {
            return TEST_RUNNER_ERROR_MEMORY;
        }
        if (!append_inferred_type_signature(&writer, output)) {
            return TEST_RUNNER_ERROR_MEMORY;
        }
    }
    if (!jw_putc(&writer, '}')) {
        return TEST_RUNNER_ERROR_MEMORY;
    }

    return TEST_RUNNER_OK;
}

int main(int argc, char **argv) {
    int status;
    FILE *file;
    long file_size;
    unsigned char *payload;
    char *json;
    size_t bytes_read;
    OtslAllocator allocator;
    OtslInferenceResult *result;
    OtslModel *model;

    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.onnx\n", argv[0]);
        return 2;
    }

    file = fopen(argv[1], "rb");
    if (file == NULL) {
        fprintf(stderr, "otsl-c-test-runner: %s: i/o error\n", argv[1]);
        return TEST_RUNNER_ERROR_IO;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        fprintf(stderr, "otsl-c-test-runner: %s: i/o error\n", argv[1]);
        return TEST_RUNNER_ERROR_IO;
    }
    file_size = ftell(file);
    if (file_size < 0) {
        fclose(file);
        fprintf(stderr, "otsl-c-test-runner: %s: i/o error\n", argv[1]);
        return TEST_RUNNER_ERROR_IO;
    }
    rewind(file);

    payload = (unsigned char *)malloc((size_t)file_size);
    if (payload == NULL && file_size > 0) {
        fclose(file);
        fprintf(stderr, "otsl-c-test-runner: out of memory\n");
        return TEST_RUNNER_ERROR_MEMORY;
    }
    bytes_read = fread(payload, 1, (size_t)file_size, file);
    fclose(file);
    if (bytes_read != (size_t)file_size) {
        free(payload);
        fprintf(stderr, "otsl-c-test-runner: %s: i/o error\n", argv[1]);
        return TEST_RUNNER_ERROR_IO;
    }

    allocator.alloc = test_runner_alloc;
    allocator.free = test_runner_free;
    allocator.allocator_data = NULL;

    model = otsl_model_create(payload, (size_t)file_size, &allocator);
    free(payload);
    if (model == NULL) {
        fprintf(stderr, "otsl-c-test-runner: %s: onnx parse error\n", argv[1]);
        return TEST_RUNNER_ERROR_PARSE;
    }

    json = (char *)malloc(1024 * 1024);
    if (json == NULL) {
        otsl_model_destroy(model, &allocator);
        fprintf(stderr, "otsl-c-test-runner: out of memory\n");
        return TEST_RUNNER_ERROR_MEMORY;
    }

    result = otsl_infer_shapes(model, &allocator);
    if (result == NULL) {
        free(json);
        otsl_model_destroy(model, &allocator);
        fprintf(stderr, "otsl-c-test-runner: shape inference failed or ran out of memory\n");
        return TEST_RUNNER_ERROR_MEMORY;
    }

    status = write_inference_result_json(result, json, 1024 * 1024);
    otsl_inference_result_destroy(result, &allocator);
    otsl_model_destroy(model, &allocator);
    if (status != TEST_RUNNER_OK) {
        free(json);
        fprintf(stderr, "otsl-c-test-runner: failed to write result\n");
        return status;
    }

    puts(json);
    free(json);
    return TEST_RUNNER_OK;
}
