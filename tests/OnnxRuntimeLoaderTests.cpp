// ============================================================================
//  OnnxRuntimeLoaderTests.cpp
//  Проверка DLL.
// ============================================================================

#include "core/inference/DirectMlSession.hpp"
#include "core/inference/OnnxRuntimeLoader.hpp"
#include "core/platform/Utf8.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace
{

bool Contains(const std::vector<std::string>& values, const std::string& expected)
{
    return std::find(values.begin(), values.end(), expected) != values.end();
}

}


int main(int argc, char* argv[])
{
    try
    {
        if ((argc != 2 && argc != 3) || std::string(argv[1]) != "directml")
        {
            throw std::runtime_error("Usage: onnxruntime_loader_tests directml [model.onnx].");
        }

        yolo_nexus::LoadOnnxRuntime();
        const std::string expected_provider = "DmlExecutionProvider";

        const std::vector<std::string> providers = Ort::GetAvailableProviders();
        if (!Contains(providers, expected_provider))
        {
            throw std::runtime_error("Selected runtime does not expose " + expected_provider + ".");
        }
        if (!Contains(providers, "CPUExecutionProvider"))
        {
            throw std::runtime_error("Selected runtime does not expose CPUExecutionProvider.");
        }
        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "YoloNexusRuntimeLoaderTest");
        if (argc == 3)
        {
            Ort::SessionOptions options;
            options.DisableMemPattern();
            options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            yolo_nexus::AppendAmdDirectMlProvider(options);

            const std::wstring model_path = yolo_nexus::Utf8ToPath(argv[2]).wstring();
            Ort::Session       session(environment, model_path.c_str(), options);
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
