#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_helpers.h>
#include <cuda_runtime.h>

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <csignal>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "inference.grpc.pb.h"
#include "inference.pb.h"

using namespace nvinfer1;

class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {}
} gLogger;

template <typename T> using TrtUniquePtr = std::unique_ptr<T>;

struct InferenceEngine {
    TrtUniquePtr<IRuntime> runtime;
    TrtUniquePtr<ICudaEngine> engine;
    std::string input_name;
    std::string output_name;

    InferenceEngine() = default;
};

struct ThreadContext {
    TrtUniquePtr<IExecutionContext> context;
    float *d_input = nullptr;
    float *d_output = nullptr;
    cudaStream_t stream{};

    ThreadContext() { cudaStreamCreate(&stream); }

    ~ThreadContext() {
        if (d_input) {
            cudaFree(d_input);
        }
        if (d_output) {
            cudaFree(d_output);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
};

TrtUniquePtr<IHostMemory> buildSerializedEngine(const std::string &onnx_file,
                                                IBuilder *builder) {
    uint32_t flag = 1 << (int)NetworkDefinitionCreationFlag::kEXPLICIT_BATCH;
    TrtUniquePtr<INetworkDefinition> network(builder->createNetworkV2(flag));
    TrtUniquePtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, gLogger));
    parser->parseFromFile(onnx_file.c_str(), (int)(ILogger::Severity::kWARNING));
    TrtUniquePtr<IBuilderConfig> config(builder->createBuilderConfig());
    if (builder->platformHasFastFp16()) {
        config->setFlag(BuilderFlag::kFP16);
    }
    auto profile = builder->createOptimizationProfile();
    const char* size = network->getInput(0)->getName();
    profile->setDimensions(size, OptProfileSelector::kMIN, Dims4{1, 3, 224, 224});
    profile->setDimensions(size, OptProfileSelector::kOPT, Dims4{8, 3, 224, 224});
    profile->setDimensions(size, OptProfileSelector::kMAX, Dims4{16, 3, 224, 224});
    config->addOptimizationProfile(profile);
    IHostMemory* plan = builder->buildSerializedNetwork(*network, *config);
    return TrtUniquePtr<IHostMemory>(plan);
}

void preprocess(const std::vector<uint8_t> &input_image,
                std::vector<float> &output, int width, int height) {
    output.resize(3 * 224 * 224);
    float x1 = float(width) / 224;
    float y1 = float(height) / 224;
    float mean[] = {0.485, 0.456, 0.406};
    float std_dev[] = {0.229, 0.224, 0.225};
    int stride = 224 * 224;
    for(int y = 0; y < 224; ++y) {
        int y2 = (y * y1);
        if (y2 > height - 1) {
            y2 = height - 1;
        }
        int src_row_offset = y2 * width * 3;
        for (int x = 0; x < 224; ++x) {
            int x2 = (x * x1);
            if(x2 > width - 1) {
                x2 = width - 1;
            }
            int pixel_index = src_row_offset + x2 * 3;
            float r = input_image[pixel_index + 0];
            float g = input_image[pixel_index + 1];
            float b = input_image[pixel_index + 2];
            int dst_pixel_idx = y * 224 + x;
            output[dst_pixel_idx + 0 * stride] = ((r / 255) - mean[0]) / std_dev[0];
            output[dst_pixel_idx + 1 * stride] = ((g / 255) - mean[1]) / std_dev[1];
            output[dst_pixel_idx + 2 * stride] = ((b / 255) - mean[2]) / std_dev[2];
        }
    }
}

std::unique_ptr<InferenceEngine> loadEngine(const std::string &onnx_file) {
    auto inf_engine = std::make_unique<InferenceEngine>();
    std::string engine_file = "resnet50.engine";
    std::ifstream file(engine_file, std::ios::binary);
    if (!file.good()) {
        TrtUniquePtr<IBuilder> builder(nvinfer1::createInferBuilder(gLogger));
        auto serialized_model = buildSerializedEngine(onnx_file, builder.get());
        if(!serialized_model) {
            return inf_engine;
        }
        std::ofstream out_file(engine_file, std::ios::binary);
        if (out_file.good()) {
            out_file.write((const char*)(serialized_model->data()), serialized_model->size());
            out_file.close();
        }
        inf_engine->runtime.reset(nvinfer1::createInferRuntime(gLogger));
        inf_engine->engine.reset(inf_engine->runtime->deserializeCudaEngine(
            serialized_model->data(), serialized_model->size()
        ));
    } else {
        std::vector<char> buffer((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        file.close();
        inf_engine->runtime.reset(nvinfer1::createInferRuntime(gLogger));
        inf_engine->engine.reset(inf_engine->runtime->deserializeCudaEngine(buffer.data(), buffer.size()));
    }


    if(inf_engine->engine) {
        inf_engine->input_name = inf_engine->engine->getIOTensorName(0);
        inf_engine->output_name = inf_engine->engine->getIOTensorName(1);
    }

    return inf_engine;
}

std::unique_ptr<ThreadContext> createThreadContext(InferenceEngine *engine) {
    auto ctx = std::make_unique<ThreadContext>();
    ctx->context.reset(engine->engine->createExecutionContext());
    size_t max_batch = 16;
    size_t in_sz = max_batch * 3 * 224 * 224 * sizeof(float);
    size_t out_sz = max_batch * 1000 * sizeof(float);
    cudaMalloc(&ctx->d_input, in_sz);
    cudaMalloc(&ctx->d_output, out_sz);
    return ctx;
}

std::vector<std::pair<int, float>>
inferImage(InferenceEngine *engine, ThreadContext *ctx,
           const std::vector<uint8_t> &image_data, int width, int height) {
    std::vector<float> host_input;
    preprocess(image_data, host_input, width, height);
    size_t size = host_input.size() * sizeof(float);
    cudaMemcpyAsync(ctx->d_input, host_input.data(), size, cudaMemcpyHostToDevice, ctx->stream);
    ctx->context->setInputShape(engine->input_name.c_str(), Dims4{1, 3, 224, 224});
    ctx->context->setTensorAddress(engine->input_name.c_str(), ctx->d_input);
    ctx->context->setTensorAddress(engine->output_name.c_str(), ctx->d_output);
    ctx->context->enqueueV3(ctx->stream);
    std::vector<float> host_output(1000);
    cudaMemcpyAsync(host_output.data(), ctx->d_output, 1000 * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    std::vector<std::pair<int, float>> outputs(1000);
    for (int i = 0; i < 1000; ++i) {
        outputs[i] = {i, host_output[i]};
    }
    std::partial_sort(outputs.begin(), outputs.begin() + 5, outputs.end(),
                      [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                          return a.second > b.second;
                      });
    return std::vector<std::pair<int, float>>(outputs.begin(), outputs.begin() + 5);
}

class InferenceServiceImpl final
    : public trt::inference::v1::InferenceService::Service {
  public:
    InferenceServiceImpl(InferenceEngine *engine, ThreadContext *ctx,
                         std::mutex *infer_mutex)
        : engine_(engine), ctx_(ctx), mutex_(infer_mutex) {}

    grpc::Status
    Classify(grpc::ServerContext * /*context*/,
             const trt::inference::v1::InferRequest *request,
             trt::inference::v1::InferResponse *response) override {
        const int width = request->width();
        const int height = request->height();
        if (width <= 0 || height <= 0 || width > 10000 || height > 10000) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                                "invalid width/height");
        }
        const size_t expected =
            static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
        if (static_cast<size_t>(request->rgb_image().size()) != expected) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                                "rgb_image size mismatch");
        }

        std::vector<uint8_t> image(request->rgb_image().begin(),
                                   request->rgb_image().end());
        std::vector<std::pair<int, float>> top5;
        try {
            std::lock_guard<std::mutex> lock(*mutex_);
            top5 = inferImage(engine_, ctx_, image, width, height);
        } catch (const std::exception &e) {
            return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
        } catch (...) {
            return grpc::Status(grpc::StatusCode::INTERNAL, "inference failed");
        }

        for (const auto &p : top5) {
            trt::inference::v1::ClassPrediction *cp = response->add_top5();
            cp->set_class_index(p.first);
            cp->set_score(p.second);
        }
        return grpc::Status::OK;
    }

  private:
    InferenceEngine *engine_;
    ThreadContext *ctx_;
    std::mutex *mutex_;
};

namespace {
grpc::Server *g_server = nullptr;

void handleShutdownSignal(int /*signum*/) {
    if (g_server != nullptr) {
        g_server->Shutdown();
    }
}
} // namespace

void runServer(int port, const std::string &onnx_file) {
    std::cerr << "Loading engine..." << std::endl;
    auto engine = loadEngine(onnx_file);
    if (!engine->engine) {
        throw std::runtime_error("Engine is null after loadEngine");
    }

    auto ctx = createThreadContext(engine.get());
    std::mutex infer_mutex;

    InferenceServiceImpl service(engine.get(), ctx.get(), &infer_mutex);

    const std::string addr = "0.0.0.0:" + std::to_string(port);
    grpc::ServerBuilder builder;
    builder.AddListeningPort(addr, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<grpc::Server> server(builder.BuildAndStart());
    if (!server) {
        throw std::runtime_error("gRPC: BuildAndStart failed");
    }

    std::cerr << "gRPC InferenceService listening on " << addr << std::endl;
    g_server = server.get();
    std::signal(SIGINT, handleShutdownSignal);
    std::signal(SIGTERM, handleShutdownSignal);
    server->Wait();
    g_server = nullptr;
}

int main(int argc, char *argv[]) {
    int port = 50051;
    std::string onnx_file = "resnet50.onnx";

    if (argc > 1) {
        port = std::stoi(argv[1]);
    }
    if (argc > 2) {
        onnx_file = argv[2];
    }

    if (!std::ifstream(onnx_file).good()) {
        onnx_file = "../15-inference/resnet50.onnx";
    }
    if (!std::ifstream(onnx_file).good()) {
        onnx_file = "../../15-inference/resnet50.onnx";
    }

    try {
        runServer(port, onnx_file);
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
