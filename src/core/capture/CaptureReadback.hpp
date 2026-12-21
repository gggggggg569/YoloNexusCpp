// ============================================================================
//  CaptureReadback.hpp
//  Чтение GPU.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <chrono>
#include <memory>

#include <d3d11_4.h>
#include <wrl/client.h>

namespace yolo_nexus
{

// Поверхностью staging владеет поток захвата.
// После чтения модель и окно получают независимый от GPU буфер.
class CaptureReadback
{
public:
    void Init(ID3D11Device& device, ID3D11DeviceContext& context)
    {
        Microsoft::WRL::ComPtr<ID3D11Device5> device5;
        if (SUCCEEDED(device.QueryInterface(IID_PPV_ARGS(&device5))) &&
            SUCCEEDED(context.QueryInterface(IID_PPV_ARGS(&context4_))) &&
            SUCCEEDED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))))
        {
            completion_event_.reset(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        }
    }

    HANDLE CompletionEvent() const
    {
        return Pending() ? completion_event_.get() : nullptr;
    }
    bool Pending() const
    {
        return pending_;
    }

    HRESULT Submit(
        ID3D11Device&                         device,
        ID3D11DeviceContext&                  context,
        ID3D11Texture2D&                      source,
        const D3D11_BOX&                      region,
        std::chrono::steady_clock::time_point presentation
    )
    {
        const UINT width  = region.right - region.left;
        const UINT height = region.bottom - region.top;
        if (!staging_ || staging_width_ != width || staging_height_ != height)
        {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width     = width;
            desc.Height    = height;
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
            desc.Format                                             = DXGI_FORMAT_B8G8R8A8_UNORM;
            desc.Usage                                              = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags                                     = D3D11_CPU_ACCESS_READ;
            const HRESULT result =
                device.CreateTexture2D(&desc, nullptr, staging_.ReleaseAndGetAddressOf());
            if (FAILED(result))
            {
                return result;
            }
            staging_width_  = width;
            staging_height_ = height;
        }
        snapshot_presentation_ = presentation;
        read_started_          = std::chrono::steady_clock::now();
        context.CopySubresourceRegion(staging_.Get(), 0, 0, 0, 0, &source, 0, &region);
        pending_ = true;
        if (completion_event_)
        {
            const HRESULT signal = context4_->Signal(fence_.Get(), ++submission_);
            if (FAILED(signal))
            {
                return signal;
            }
            const HRESULT arm = fence_->SetEventOnCompletion(submission_, completion_event_.get());
            if (FAILED(arm))
            {
                return arm;
            }
        }
        context.Flush();
        return S_OK;
    }

    HRESULT ReadLatest(ID3D11DeviceContext& context, FramePacket& frame, float& latency_ms)
    {
        if (!pending_)
        {
            return S_FALSE;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT            result =
            context.Map(staging_.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
        if (result == DXGI_ERROR_WAS_STILL_DRAWING)
        {
            return S_FALSE;
        }
        if (FAILED(result))
        {
            return result;
        }
        struct Mapping
        {
            ID3D11DeviceContext& context;
            ID3D11Texture2D*     texture;
            ~Mapping()
            {
                context.Unmap(texture, 0);
            }
        } mapping{context, staging_.Get()};
        frame.bgr        = cv::Mat(
                               static_cast<int>(staging_height_),
                               static_cast<int>(staging_width_),
                               CV_8UC4,
                               mapped.pData,
                               mapped.RowPitch
        )
                               .clone();
        frame.capture_ts = snapshot_presentation_;
        latency_ms       = std::chrono::duration<float, std::milli>(
                               std::chrono::steady_clock::now() - read_started_
        )
                               .count();
        pending_         = false;
        return S_OK;
    }

private:
    struct CloseEvent
    {
        void operator()(HANDLE event) const
        {
            CloseHandle(event);
        }
    };

    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> context4_;
    Microsoft::WRL::ComPtr<ID3D11Fence>          fence_;
    std::unique_ptr<void, CloseEvent>            completion_event_;
    std::chrono::steady_clock::time_point        snapshot_presentation_{};
    Microsoft::WRL::ComPtr<ID3D11Texture2D>      staging_;
    UINT                                         staging_width_  = 0;
    UINT                                         staging_height_ = 0;
    std::chrono::steady_clock::time_point        read_started_{};
    std::uint64_t                                submission_ = 0;
    bool                                         pending_    = false;
};

}
