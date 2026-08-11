#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>

#include "core/inference/yolo_postprocessor.h"
#include "core/overlay/overlay.h"

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void TestEndToEndDetection() {
    const std::array<float, 12> output{
        10.0f, 20.0f, 110.0f, 220.0f, 0.9f, 1.0f,
        0.0f, 0.0f, 10.0f, 10.0f, 0.1f, 0.0f};
    yolo_nexus::YoloPostprocessor processor({
        yolo_nexus::VisionTask::Detection,
        yolo_nexus::YoloOutputFormat::EndToEnd,
        2,
        0,
        0,
        640,
        640});
    yolo_nexus::VisionResult result;
    processor.Process(
        {{output.data(), {1, 2, 6},
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}},
        std::chrono::steady_clock::now(),
        result);
    Require(result.detections.size() == 1,
        "End-to-end detection thresholding failed.");
    Require(result.detections[0].cls == 1 &&
            std::abs(result.detections[0].x2 - 110.0f) < 0.001f,
        "End-to-end detection decoding failed.");
}

void TestClassification() {
    const std::array<float, 4> output{0.1f, 0.7f, 0.15f, 0.05f};
    yolo_nexus::PostprocessSettings settings;
    settings.task = yolo_nexus::VisionTask::Classification;
    settings.class_count = 4;
    settings.input_width = 224;
    settings.input_height = 224;
    settings.classification_top_k = 2;
    yolo_nexus::YoloPostprocessor processor(settings);
    yolo_nexus::VisionResult result;
    processor.Process(
        {{output.data(), {1, 4}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}},
        std::chrono::steady_clock::now(),
        result);
    Require(result.classifications.size() == 2 &&
            result.classifications[0].cls == 1 &&
            result.classifications[1].cls == 2,
        "Classification Top-K ordering failed.");
}

void TestDenseMaps() {
    const std::array<std::uint8_t, 4> semantic{0, 1, 2, 3};
    yolo_nexus::PostprocessSettings semantic_settings;
    semantic_settings.task = yolo_nexus::VisionTask::SemanticSegmentation;
    semantic_settings.class_count = 4;
    semantic_settings.input_width = 2;
    semantic_settings.input_height = 2;
    yolo_nexus::YoloPostprocessor semantic_processor(semantic_settings);
    yolo_nexus::VisionResult semantic_result;
    semantic_processor.Process(
        {{semantic.data(), {1, 2, 2},
          ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}},
        std::chrono::steady_clock::now(),
        semantic_result);
    Require(semantic_result.semantic_map.at<std::uint8_t>(1, 1) == 3,
        "Semantic class map decoding failed.");

    const std::array<float, 4> depth{1.0f, 2.0f, 3.0f, 4.0f};
    yolo_nexus::PostprocessSettings depth_settings;
    depth_settings.task = yolo_nexus::VisionTask::DepthEstimation;
    depth_settings.class_count = 1;
    depth_settings.input_width = 2;
    depth_settings.input_height = 2;
    yolo_nexus::YoloPostprocessor depth_processor(depth_settings);
    yolo_nexus::VisionResult depth_result;
    depth_processor.Process(
        {{depth.data(), {1, 1, 2, 2},
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}},
        std::chrono::steady_clock::now(),
        depth_result);
    Require(std::abs(depth_result.depth_map.at<float>(1, 1) - 4.0f) < 0.001f,
        "Depth map decoding failed.");
}

void TestDenseMapOverlayOnBgraFrame() {
    cv::Mat semantic_frame(2, 2, CV_8UC4, cv::Scalar::all(255));
    yolo_nexus::VisionResult semantic_result;
    semantic_result.task = yolo_nexus::VisionTask::SemanticSegmentation;
    semantic_result.semantic_map =
        (cv::Mat_<std::uint8_t>(2, 2) << 0, 1, 2, 3);
    yolo_nexus::DrawOverlay(
        semantic_frame,
        semantic_result,
        2,
        2,
        {},
        0.45f);
    Require(semantic_frame.type() == CV_8UC4,
        "Semantic overlay changed the BGRA frame format.");

    cv::Mat depth_frame(2, 2, CV_8UC4, cv::Scalar::all(255));
    yolo_nexus::VisionResult depth_result;
    depth_result.task = yolo_nexus::VisionTask::DepthEstimation;
    depth_result.depth_map =
        (cv::Mat_<float>(2, 2) << 1.0f, 2.0f, 3.0f, 4.0f);
    yolo_nexus::DrawOverlay(
        depth_frame,
        depth_result,
        2,
        2,
        {},
        0.45f);
    Require(depth_frame.type() == CV_8UC4,
        "Depth overlay changed the BGRA frame format.");
}

void TestSplitSegmentationCoefficients() {
    const std::array<float, 48> detections{
        2.0f, 2.0f, 2.0f, 2.0f, 1.0f, 0.9f};
    const std::array<float, 8> prototypes{
        5.0f, 5.0f, 5.0f, 5.0f,
        -5.0f, -5.0f, -5.0f, -5.0f};
    std::array<float, 24> coefficients{};
    coefficients[1] = 1.0f;

    yolo_nexus::PostprocessSettings settings;
    settings.task = yolo_nexus::VisionTask::InstanceSegmentation;
    settings.output_format =
        yolo_nexus::YoloOutputFormat::SplitMaskCoefficients;
    settings.class_count = 1;
    settings.input_width = 4;
    settings.input_height = 4;
    yolo_nexus::YoloPostprocessor processor(settings);
    yolo_nexus::VisionResult result;
    processor.Process(
        {
            {detections.data(), {1, 8, 6},
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},
            {prototypes.data(), {1, 2, 2, 2},
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},
            {coefficients.data(), {1, 8, 3},
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},
        },
        std::chrono::steady_clock::now(),
        result);

    Require(result.segmentations.size() == 1,
        "Split segmentation result was not decoded.");
    Require(cv::countNonZero(result.segmentations[0].mask) > 0,
        "Split segmentation mask is empty.");
}

}

int main() {
    try {
        TestEndToEndDetection();
        TestClassification();
        TestDenseMaps();
        TestDenseMapOverlayOnBgraFrame();
        TestSplitSegmentationCoefficients();
        std::cout << "YOLO postprocessor tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
