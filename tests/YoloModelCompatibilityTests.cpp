// ============================================================================
//  YoloModelCompatibilityTests.cpp
//  Совместимость моделей.
// ============================================================================

#include "TestImage.hpp"
#include "core/inference/OnnxRuntimeLoader.hpp"
#include "core/inference/YoloInference.hpp"
#include "core/overlay/Overlay.hpp"
#include "core/platform/Utf8.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

constexpr int kInferenceRunCount = 5;

struct TestOptions
{
    std::optional<std::filesystem::path> image_path;
    std::optional<std::filesystem::path> output_directory;
    std::vector<std::filesystem::path>   model_paths;
};

std::pair<int, int> ReadInputDimensions(const std::filesystem::path& model_path)
{
    Ort::Env            environment(ORT_LOGGING_LEVEL_ERROR, "ModelShapeTest");
    Ort::SessionOptions options;
    Ort::Session        session(environment, model_path.c_str(), options);
    const auto          shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || shape[2] <= 0 || shape[3] <= 0)
    {
        throw std::runtime_error("Compatibility tests require a static NCHW input.");
    }
    return {static_cast<int>(shape[3]), static_cast<int>(shape[2])};
}


void ValidateDetection(const yolo_nexus::Detection& detection)
{
    if (!std::isfinite(detection.x1) || !std::isfinite(detection.y1) ||
        !std::isfinite(detection.x2) || !std::isfinite(detection.y2) ||
        !std::isfinite(detection.score) || detection.score < 0.0f || detection.score > 1.0f ||
        detection.x2 < detection.x1 || detection.y2 < detection.y1)
    {
        throw std::runtime_error("The model produced an invalid detection.");
    }
}


void ValidateResult(const yolo_nexus::VisionResult& result, int input_width, int input_height)
{
    switch (result.task)
    {
        case yolo_nexus::VisionTask::Detection:
            for (const auto& detection : result.detections)
            {
                ValidateDetection(detection);
            }
            break;
        case yolo_nexus::VisionTask::InstanceSegmentation:
            for (const auto& segmentation : result.segmentations)
            {
                ValidateDetection(segmentation.detection);
                if (segmentation.mask.type() != CV_8U || segmentation.mask.cols != input_width ||
                    segmentation.mask.rows != input_height)
                {
                    throw std::runtime_error("The model produced an invalid instance mask.");
                }
            }
            break;
        case yolo_nexus::VisionTask::SemanticSegmentation:
            if (result.semantic_map.empty() || result.semantic_map.cols != input_width ||
                result.semantic_map.rows != input_height ||
                (result.semantic_map.type() != CV_8U && result.semantic_map.type() != CV_32S))
            {
                throw std::runtime_error("The model produced an invalid semantic map.");
            }
            break;
        case yolo_nexus::VisionTask::DepthEstimation:
            if (result.depth_map.empty() || result.depth_map.type() != CV_32F ||
                result.depth_map.cols != input_width || result.depth_map.rows != input_height ||
                !cv::checkRange(result.depth_map))
            {
                throw std::runtime_error("The model produced an invalid depth map.");
            }
            break;
        case yolo_nexus::VisionTask::Classification:
            if (result.classifications.empty())
            {
                throw std::runtime_error("The model produced no classification scores.");
            }
            for (std::size_t index = 0; index < result.classifications.size(); ++index)
            {
                const auto& score = result.classifications[index];
                if (!std::isfinite(score.score) || score.score < 0.0f || score.score > 1.0f ||
                    (index > 0 && score.score > result.classifications[index - 1].score))
                {
                    throw std::runtime_error("The model produced invalid classification scores.");
                }
            }
            break;
        case yolo_nexus::VisionTask::PoseEstimation:
            for (const auto& pose : result.poses)
            {
                ValidateDetection(pose.detection);
                if (pose.keypoints.empty())
                {
                    throw std::runtime_error("The model produced a pose without keypoints.");
                }
            }
            break;
        case yolo_nexus::VisionTask::OrientedDetection:
            for (const auto& detection : result.oriented_detections)
            {
                if (!std::isfinite(detection.center_x) || !std::isfinite(detection.center_y) ||
                    !std::isfinite(detection.width) || !std::isfinite(detection.height) ||
                    !std::isfinite(detection.angle_radians) || !std::isfinite(detection.score))
                {
                    throw std::runtime_error("The model produced an invalid oriented detection.");
                }
            }
            break;
    }
}


std::size_t ResultCount(const yolo_nexus::VisionResult& result)
{
    switch (result.task)
    {
        case yolo_nexus::VisionTask::Detection:
            return result.detections.size();
        case yolo_nexus::VisionTask::InstanceSegmentation:
            return result.segmentations.size();
        case yolo_nexus::VisionTask::SemanticSegmentation:
            return result.semantic_map.empty() ? 0 : 1;
        case yolo_nexus::VisionTask::DepthEstimation:
            return result.depth_map.empty() ? 0 : 1;
        case yolo_nexus::VisionTask::Classification:
            return result.classifications.size();
        case yolo_nexus::VisionTask::PoseEstimation:
            return result.poses.size();
        case yolo_nexus::VisionTask::OrientedDetection:
            return result.oriented_detections.size();
    }
    return 0;
}


std::optional<std::size_t> TestImage(
    yolo_nexus::YoloInference&   inference,
    const std::filesystem::path& model_path,
    const TestOptions&           options,
    int                          input_width,
    int                          input_height
)
{
    if (!options.image_path)
    {
        return std::nullopt;
    }

    cv::Mat frame = yolo_nexus::test::ReadBgrImage(*options.image_path);

    yolo_nexus::VisionResult result;
    inference.Run(frame, std::chrono::steady_clock::now(), result);
    ValidateResult(result, input_width, input_height);

    const bool expects_objects = result.task == yolo_nexus::VisionTask::Detection ||
                                 result.task == yolo_nexus::VisionTask::InstanceSegmentation ||
                                 result.task == yolo_nexus::VisionTask::PoseEstimation;
    if (expects_objects && ResultCount(result) == 0)
    {
        throw std::runtime_error(
            "The model produced no objects for the compatibility image: " +
            yolo_nexus::PathToUtf8(model_path.filename())
        );
    }

    if (!options.output_directory)
    {
        return ResultCount(result);
    }
    std::filesystem::create_directories(*options.output_directory);
    yolo_nexus::DrawOverlay(
        frame,
        result,
        input_width,
        input_height,
        inference.GetDetectionClasses(),
        0.45f
    );
    const auto output_path = *options.output_directory / (model_path.stem().wstring() + L".bmp");
    std::vector<unsigned char> encoded;
    std::ofstream              output(output_path, std::ios::binary);
    if (!cv::imencode(".bmp", frame, encoded) ||
        !output.write(reinterpret_cast<const char*>(encoded.data()), encoded.size()))
    {
        throw std::runtime_error(
            "Could not write rendered compatibility image: " + yolo_nexus::PathToUtf8(output_path)
        );
    }
    return ResultCount(result);
}


void TestModel(const std::filesystem::path& model_path, const TestOptions& options)
{
    const auto [input_width, input_height] = ReadInputDimensions(model_path);
    yolo_nexus::YoloInference inference;
    inference.Init({yolo_nexus::PathToUtf8(model_path), input_width, input_height, {}, true});

    const yolo_nexus::YoloModelInfo& model_info = inference.GetModelInfo();
    if (model_info.version.empty())
    {
        throw std::runtime_error("The ONNX model has no version description.");
    }
    if (inference.GetDetectionClasses().empty())
    {
        throw std::runtime_error("The ONNX model has no class metadata.");
    }
    if (inference.GetActiveBackend() != "DirectML")
    {
        throw std::runtime_error(
            "The model did not initialize with DirectML: " +
            yolo_nexus::PathToUtf8(model_path.filename())
        );
    }

    cv::Mat frame(input_height, input_width, CV_8UC3);
    cv::randu(frame, cv::Scalar::all(0), cv::Scalar::all(256));
    yolo_nexus::VisionResult result;
    for (int run = 0; run < kInferenceRunCount; ++run)
    {
        inference.Run(frame, std::chrono::steady_clock::now(), result);
        if (result.task != model_info.task)
        {
            throw std::runtime_error("The result task does not match metadata.");
        }
        ValidateResult(result, input_width, input_height);
    }
    const auto image_count = TestImage(inference, model_path, options, input_width, input_height);

    std::cout << yolo_nexus::PathToUtf8(model_path.filename()) << ": version=" << model_info.version
              << ", task=" << yolo_nexus::VisionTaskName(model_info.task) << ", parameters="
              << (model_info.parameter_count == 0 ? "unknown"
                                                  : std::to_string(model_info.parameter_count))
              << ", backend=" << inference.GetActiveBackend() << ", input=" << input_width << 'x'
              << input_height << ", runs=" << kInferenceRunCount
              << ", latency_ms=" << inference.GetInferenceLatencyMs()
              << ", synthetic_results=" << ResultCount(result);
    if (image_count)
    {
        std::cout << ", image_results=" << *image_count;
    }
    std::cout << '\n';
}


TestOptions ParseOptions(int argc, wchar_t* argv[])
{
    TestOptions options;
    for (int index = 1; index < argc; ++index)
    {
        const std::wstring_view argument = argv[index];
        if (argument == L"--image" || argument == L"--output-dir")
        {
            if (++index >= argc)
            {
                throw std::runtime_error("A path must follow the option.");
            }
            const auto path = std::filesystem::path(argv[index]);
            if (argument == L"--image")
            {
                options.image_path = path;
            }
            else
            {
                options.output_directory = path;
            }
            continue;
        }
        options.model_paths.push_back(std::filesystem::path(argument));
    }
    if (options.output_directory && !options.image_path)
    {
        throw std::runtime_error("--output-dir requires a compatibility image.");
    }
    return options;
}

}


int wmain(int argc, wchar_t* argv[])
{
    try
    {
        const TestOptions options = ParseOptions(argc, argv);
        if (options.model_paths.empty())
        {
            std::cerr << "Usage: yolo_model_compatibility_tests "
                      << "[--image image.jpg] [--output-dir directory] "
                      << "<model.onnx> [...]\n";
            return 2;
        }
        yolo_nexus::LoadOnnxRuntime();
        for (const auto& model_path : options.model_paths)
        {
            TestModel(model_path, options);
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "YOLO model compatibility test failed: " << error.what() << '\n';
        return 1;
    }
}
