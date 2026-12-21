// ============================================================================
//  TestImage.hpp
//  Декодирование WIC.
// ============================================================================

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <opencv2/core.hpp>

#include <filesystem>
#include <limits>
#include <stdexcept>

#include <wincodec.h>
#include <windows.h>
#include <wrl/client.h>

namespace yolo_nexus::test
{

inline cv::Mat ReadBgrImage(const std::filesystem::path& path)
{
    // В минимальной сборке OpenCV нет кодеков JPEG и PNG.
    struct ComApartment
    {
        HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~ComApartment()
        {
            if (SUCCEEDED(status))
            {
                CoUninitialize();
            }
        }
    } apartment;
    if (FAILED(apartment.status) && apartment.status != RPC_E_CHANGED_MODE)
    {
        throw std::runtime_error("Cannot initialize COM for image decoding.");
    }
    using Microsoft::WRL::ComPtr;
    ComPtr<IWICImagingFactory>    factory;
    ComPtr<IWICBitmapDecoder>     decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter>   converter;
    if (FAILED(CoCreateInstance(
            CLSID_WICImagingFactory,
            nullptr,
            CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(factory.GetAddressOf())
        )) ||
        FAILED(factory->CreateDecoderFromFilename(
            path.c_str(),
            nullptr,
            GENERIC_READ,
            WICDecodeMetadataCacheOnDemand,
            decoder.GetAddressOf()
        )) ||
        FAILED(decoder->GetFrame(0, frame.GetAddressOf())) ||
        FAILED(factory->CreateFormatConverter(converter.GetAddressOf())) ||
        FAILED(converter->Initialize(
            frame.Get(),
            GUID_WICPixelFormat24bppBGR,
            WICBitmapDitherTypeNone,
            nullptr,
            0.0,
            WICBitmapPaletteTypeCustom
        )))
    {
        throw std::runtime_error("Cannot open or decode image: " + path.string());
    }
    UINT width  = 0;
    UINT height = 0;
    if (FAILED(converter->GetSize(&width, &height)) || width == 0 || height == 0 ||
        width > (std::numeric_limits<int>::max)() || height > (std::numeric_limits<int>::max)() ||
        width > (std::numeric_limits<UINT>::max)() / height / 3)
    {
        throw std::runtime_error("Unsupported image dimensions.");
    }
    cv::Mat bgr(static_cast<int>(height), static_cast<int>(width), CV_8UC3);
    if (FAILED(converter->CopyPixels(nullptr, width * 3, width * height * 3, bgr.data)))
    {
        throw std::runtime_error("Cannot read image pixels: " + path.string());
    }
    return bgr;
}

}
