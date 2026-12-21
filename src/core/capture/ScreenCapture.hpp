// ============================================================================
//  ScreenCapture.hpp
//  Монитор DXGI.
// ============================================================================

#pragma once

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include "core/capture/CaptureReadback.hpp"
#include "core/capture/CaptureSource.hpp"

#include <array>
#include <chrono>

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

namespace yolo_nexus
{

// Строка занимает 16 байт HLSL. Первые три компонента умножаются на (x, y, 1).
struct DesktopUvTransform
{
    std::array<float, 4> u;
    std::array<float, 4> v;
};

DesktopUvTransform DesktopTextureTransform(DXGI_MODE_ROTATION rotation);
cv::Size DesktopCaptureSize(cv::Size desktop, const CaptureOptions& options);

class ScreenCapture final : public ICaptureSource
{
public:
    void Configure(const CaptureOptions& options) override;
    void Init(const CaptureSourceDescriptor& descriptor) override;
    bool Acquire(FramePacket& out) override;
    float GetCaptureLatencyMs() const override;

private:
    void Reinit();

    Microsoft::WRL::ComPtr<ID3D11Device>           dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext>    ctx_;
    Microsoft::WRL::ComPtr<IDXGIOutputDuplication> dup_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D>        scaled_tex_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> scaled_rtv_;
    CaptureReadback                                readback_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader>     scale_vertex_shader_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader>      scale_pixel_shader_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState>     scale_sampler_;
    Microsoft::WRL::ComPtr<ID3D11Buffer>           uv_constants_;
    std::chrono::steady_clock::time_point          next_retry_{};
    UINT                                           frame_w_           = 0;
    UINT                                           frame_h_           = 0;
    bool                                           frame_acquired_    = false;
    LONGLONG                                       last_present_time_ = 0;
    CaptureOptions                                 options_;
    CaptureSourceDescriptor                        descriptor_;
    float                                          latency_ms_ = 0.0f;
};

}
