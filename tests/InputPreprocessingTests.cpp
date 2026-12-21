// ============================================================================
//  InputPreprocessingTests.cpp
//  Проверка входного тензора.
// ============================================================================

#include "core/inference/InputPreprocessing.hpp"

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{

void Verify(int channels, cv::Size source_size, cv::Size model_size, bool classification)
{
    cv::Mat backing(source_size.height + 4, source_size.width + 7, CV_MAKETYPE(CV_8U, channels));
    cv::randu(backing, cv::Scalar::all(0), cv::Scalar::all(256));
    const cv::Mat source = backing(cv::Rect({2, 1}, source_size));

    cv::Mat reference = source;
    if (channels == 4)
    {
        cv::cvtColor(source, reference, cv::COLOR_BGRA2BGR);
    }
    cv::Size scaled = model_size;
    if (classification)
    {
        const double factor = (std::max)(static_cast<double>(model_size.width) / source.cols,
                                         static_cast<double>(model_size.height) / source.rows);
        scaled              = {static_cast<int>(std::round(source.cols * factor)),
                               static_cast<int>(std::round(source.rows * factor))};
    }
    cv::Mat interpolated;
    cv::resize(reference, interpolated, scaled);
    const cv::Rect crop(
        (scaled.width - model_size.width) / 2,
        (scaled.height - model_size.height) / 2,
        model_size.width,
        model_size.height
    );
    const cv::Mat expected =
        cv::dnn::blobFromImage(interpolated(crop), 1.0 / 255.0, {}, {}, true, false, CV_32F);

    cv::Mat scratch;
    cv::Mat actual;
    auto    prepare =
        classification ? yolo_nexus::PrepareClassificationInput : yolo_nexus::PrepareYoloInput;
    prepare(source, model_size.width, model_size.height, scratch, actual, false);
    const auto* allocated = actual.data;
    prepare(source, model_size.width, model_size.height, scratch, actual, false);
    if (actual.data != allocated || actual.dims != 4 || actual.size[0] != 1 ||
        actual.size[1] != 3 || actual.size[2] != model_size.height ||
        actual.size[3] != model_size.width)
    {
        throw std::runtime_error("Unexpected input blob allocation or shape.");
    }
    if (cv::norm(expected, actual, cv::NORM_INF) > 1.0e-6)
    {
        throw std::runtime_error("Preprocessing differs from the reference.");
    }
}


void VerifyLetterbox(const cv::Mat& source, cv::Size target, cv::Rect expected_content)
{
    cv::Mat expected(target, source.type(), cv::Scalar::all(114));
    cv::resize(source, expected(expected_content), expected_content.size());
    cv::Mat rgb;
    cv::cvtColor(expected, rgb, source.channels() == 4 ? cv::COLOR_BGRA2RGB : cv::COLOR_BGR2RGB);
    cv::Mat    scratch, packed, planar;
    const auto content = yolo_nexus::PrepareLetterboxInput(
        source,
        target.width,
        target.height,
        scratch,
        packed,
        true
    );
    yolo_nexus::PrepareLetterboxInput(source, target.width, target.height, scratch, planar);
    const auto ref = cv::dnn::blobFromImage(rgb, 1.0 / 255.0);
    if (content != expected_content || cv::norm(rgb, packed, cv::NORM_INF) != 0 ||
        cv::norm(ref, planar, cv::NORM_INF) > 1e-6)
    {
        throw std::runtime_error("Letterbox geometry or channel conversion mismatch.");
    }
    std::vector<yolo_nexus::Detection> boxes{{static_cast<float>(content.x),
                                              static_cast<float>(content.y),
                                              static_cast<float>(content.br().x),
                                              static_cast<float>(content.br().y)},
                                             {-5, -5, 0, 0}};
    yolo_nexus::UndoDetectionLetterbox(content, target, boxes);
    if (boxes.size() != 1 || boxes[0].x1 != 0 || boxes[0].y1 != 0 ||
        std::abs(boxes[0].x2 - target.width) > 1e-5 || std::abs(boxes[0].y2 - target.height) > 1e-5)
    {
        throw std::runtime_error("Letterbox inverse transform mismatch.");
    }
}

}


int main()
{
    try
    {
        for (const int channels : {3, 4})
        {
            cv::Mat backing(17, 21, CV_MAKETYPE(CV_8U, channels));
            cv::randu(backing, cv::Scalar::all(0), cv::Scalar::all(256));
            VerifyLetterbox(backing(cv::Rect(1, 2, 13, 7)), {19, 17}, {0, 3, 19, 10});
            VerifyLetterbox(backing(cv::Rect(1, 2, 7, 13)), {19, 17}, {5, 0, 9, 17});
            Verify(channels, {1920, 1080}, {736, 736}, false);
            for (const bool classification : {false, true})
            {
                Verify(channels, {19, 5}, {19, 5}, classification);
                Verify(channels, {13, 19}, {7, 9}, classification);
                Verify(channels, {32, 17}, {17, 15}, classification);
            }
        }
        cv::Mat scratch;
        cv::Mat blob;
        bool    rejected = false;
        try
        {
            yolo_nexus::PrepareYoloInput(cv::Mat(1, 1, CV_32FC3), 1, 1, scratch, blob);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        if (!rejected)
        {
            throw std::runtime_error("Expected an invalid depth error for float images.");
        }
        std::cout << "Input preprocessing tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Input preprocessing tests failed: " << error.what() << '\n';
        return 1;
    }
}
