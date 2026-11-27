#include "board_init.h"
#include "fsl_debug_console.h"
#include "fsl_common.h"
#include "timer.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/kernels/neutron/neutron.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

static constexpr uint32_t kInputElementCount = 1;

static constexpr float kTestInputs[] = {-10.0f, -8.0f, -6.0f, -4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 10.0f};
static constexpr uint32_t kTestCount = sizeof(kTestInputs) / sizeof(kTestInputs[0]);

static uint8_t s_tensorArena[kTensorArenaSize] __ALIGNED(16);

static bool SetInputTensor(TfLiteTensor *tensor, const float *data, uint32_t count) {
    if (tensor->type == kTfLiteFloat32) {
        if (tensor->bytes != count * sizeof(float)) {
            return false;
        }
        for (uint32_t i = 0; i < count; i++) {
            tensor->data.f[i] = data[i];
        }
        return true;
    }

    if ((tensor->type != kTfLiteInt8) || (tensor->bytes != count) || (tensor->params.scale <= 0.0f)) {
        return false;
    }

    for (uint32_t i = 0; i < count; i++) {
        float scaled = data[i] / tensor->params.scale;
        int32_t q    = static_cast<int32_t>(scaled + ((scaled >= 0.0f) ? 0.5f : -0.5f));
        q += tensor->params.zero_point;
        if (q < -128) {
            q = -128;
        } else if (q > 127) {
            q = 127;
        }
        tensor->data.int8[i] = static_cast<int8_t>(q);
    }
    return true;
}

static bool GetOutputValue(const TfLiteTensor *tensor, uint32_t index, float *value) {
    if (tensor->type == kTfLiteFloat32) {
        if (index >= tensor->bytes / sizeof(float)) {
            return false;
        }
        *value = tensor->data.f[index];
        return true;
    }

    if ((tensor->type == kTfLiteInt8) && (index < tensor->bytes) && (tensor->params.scale > 0.0f)) {
        *value = (static_cast<int32_t>(tensor->data.int8[index]) - tensor->params.zero_point) * tensor->params.scale;
        return true;
    }
    return false;
}

int main(void) {
    BOARD_Init();
    TIMER_Init();

    PRINTF("\r\n");
    PRINTF("TensorFlow Lite y = x*x Model Test\r\n");

    const tflite::Model *model = tflite::GetModel(model_data);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        PRINTF("Model provided is schema version %d not equal to supported version %d!\r\n", model->version(),
               TFLITE_SCHEMA_VERSION);
        for (;;) {         }
    }

    static tflite::MicroMutableOpResolver<1> opResolver;
    opResolver.AddCustom(tflite::GetString_NEUTRON_GRAPH(), tflite::Register_NEUTRON_GRAPH());

    static tflite::MicroInterpreter interpreter(model, opResolver, s_tensorArena, kTensorArenaSize);

    if (interpreter.AllocateTensors() != kTfLiteOk) {
        PRINTF("AllocateTensors() failed!\r\n");
        for (;;) {         }
    }

    PRINTF("Core/NPU Frequency: %d MHz\r\n", CLOCK_GetFreq(kCLOCK_CoreSysClk) / 1000000);
    PRINTF("TensorArena Size: Total %d B; Used %d B\r\n", kTensorArenaSize,
           static_cast<int>(interpreter.arena_used_bytes()));
    PRINTF("Model Size: %d B\r\n", static_cast<int>(sizeof(model_data)));

    while (1) {
        PRINTF("\r\n  x   | expected |  model output | time\r\n");

        for (uint32_t t = 0; t < kTestCount; t++) {
            float x = kTestInputs[t];

            if (!SetInputTensor(interpreter.input(0), &x, kInputElementCount)) {
                PRINTF("Failed setting model input\r\n");
                break;
            }

            uint64_t startTime = TIMER_GetTimeInUS();

            if (interpreter.Invoke() != kTfLiteOk) {
                PRINTF("Inference failed\r\n");
                break;
            }

            uint64_t endTime = TIMER_GetTimeInUS();

            float y;
            if (!GetOutputValue(interpreter.output(0), 0, &y)) {
                PRINTF("Output read failed\r\n");
                break;
            }

            float scaledValue    = y * 1000.0f;
            int32_t scaledOutput = static_cast<int32_t>(scaledValue + ((scaledValue >= 0.0f) ? 0.5f : -0.5f));
            uint32_t magnitude   = (scaledOutput < 0) ? static_cast<uint32_t>(-(scaledOutput + 1)) + 1U :
                                                        static_cast<uint32_t>(scaledOutput);
            int xDisplay = static_cast<int>(x);
            unsigned int xMagnitude = (xDisplay < 0) ? 0U - static_cast<unsigned int>(xDisplay) :
                                                       static_cast<unsigned int>(xDisplay);
            PRINTF("%s%u | %8d | %s%u.%03u | %u us\r\n", (xDisplay < 0) ? "-" : "", xMagnitude,
                   static_cast<int>(x * x),
                   (scaledOutput < 0) ? "-" : "", magnitude / 1000U, magnitude % 1000U,
                   static_cast<uint32_t>(endTime - startTime));
        }

        SDK_DelayAtLeastUs(1000000U, CLOCK_GetCoreSysClkFreq());
    }
}
