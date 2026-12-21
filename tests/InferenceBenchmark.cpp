// ============================================================================
//  InferenceBenchmark.cpp
//  Замер модели.
// ============================================================================

#include "TestImage.hpp"
#include "core/inference/OnnxRuntimeLoader.hpp"
#include "core/inference/YoloInference.hpp"
#include "core/platform/Utf8.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

int PositiveInt(const wchar_t* argument)
{
    std::size_t        end = 0;
    const std::wstring text(argument);
    const int          value = std::stoi(text, &end);
    if (end != text.size() || value <= 0)
    {
        throw std::invalid_argument("Expected a positive integer.");
    }
    return value;
}

}


int wmain(int argc, wchar_t* argv[])
{
    try
    {
        if (argc < 4 || argc > 7)
        {
            std::cerr << "Usage: inference_benchmark model.onnx width height [runs] [image] "
                         "[stretch|letterbox]\n";
            return 2;
        }
        const int width  = PositiveInt(argv[2]);
        const int height = PositiveInt(argv[3]);
        const int runs   = argc >= 5 ? PositiveInt(argv[4]) : 500;
        cv::Mat   frame;
        if (argc >= 6)
        {
            const auto bgr = yolo_nexus::test::ReadBgrImage(argv[5]);
            if (bgr.empty())
            {
                throw std::runtime_error("Could not decode the benchmark image.");
            }
            cv::cvtColor(bgr, frame, cv::COLOR_BGR2BGRA);
        }
        else
        {
            frame.create(1080, 1920, CV_8UC4);
            cv::RNG(12345).fill(frame, cv::RNG::UNIFORM, 0, 256);
        }

        yolo_nexus::LoadOnnxRuntime();
        yolo_nexus::YoloInference         inference;
        yolo_nexus::YoloInferenceSettings settings{yolo_nexus::PathToUtf8(argv[1]), width, height};
        if (argc == 7)
        {
            const std::wstring mode = argv[6];
            if (mode != L"letterbox" && mode != L"stretch")
            {
                throw std::invalid_argument("Expected stretch or letterbox.");
            }
            settings.letterbox_detection = mode == L"letterbox";
        }
        inference.Init(settings);
        yolo_nexus::VisionResult result;
        using Clock          = std::chrono::steady_clock;
        constexpr int warmup = 100;
        for (int index = 0; index < warmup; ++index)
        {
            inference.Run(frame, Clock::now(), result);
        }
        std::vector<double> samples;
        samples.reserve(runs);
        for (int index = 0; index < runs; ++index)
        {
            const auto start = Clock::now();
            inference.Run(frame, start, result);
            samples.push_back(
                std::chrono::duration<double, std::milli>(Clock::now() - start).count()
            );
        }
        std::sort(samples.begin(), samples.end());
        const double average = std::accumulate(samples.begin(), samples.end(), 0.0) / runs;
        const double median  = (samples[(runs - 1) / 2] + samples[runs / 2]) * 0.5;
        std::cout << std::fixed << std::setprecision(4)
                  << "backend=" << inference.GetActiveBackend() << '\n'
                  << "input_packing="
                  << (inference.GetModelInfo().packed_rgb ? "RGB8" : "NCHW-FP32") << '\n'
                  << "letterbox_detection=" << settings.letterbox_detection << '\n'
                  << "input=" << width << 'x' << height << '\n'
                  << "frame_bgra=" << frame.cols << 'x' << frame.rows << '\n'
                  << "warmup=" << warmup << '\n'
                  << "runs=" << runs << '\n'
                  << "average_ms=" << average << '\n'
                  << "median_ms=" << median << '\n'
                  << "p95_ms=" << samples[static_cast<std::size_t>(std::ceil(0.95 * runs)) - 1]
                  << '\n'
                  << "average_fps=" << (1000.0 / average) << '\n'
                  << "detections=" << result.detections.size() << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Inference benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
