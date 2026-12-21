// ============================================================================
//  D3DDisplay.hpp
//  Представление D3D11.
// ============================================================================

#pragma once

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include "core/pipeline/FpsStatistics.hpp"

#include <opencv2/core/mat.hpp>

#include <cstdint>

#include <d3d11.h>
#include <dxgi1_2.h>
#include <windows.h>
#include <wrl/client.h>

namespace yolo_nexus
{

class D3DDisplay
{
public:
    void Init(HWND hwnd, int width, int height);
    void UpdateTexture(const cv::Mat& bgr);
    bool PresentFrame();
    void OnResize();
    bool NeedsRedraw() const
    {
        return needs_redraw_;
    }

    int GetWinW() const;
    int GetWinH() const;
    FrameRates SampleFrameRates();

private:
    void CreateRenderTargetView();
    void CreateDynamicTexture(int width, int height);
    void CreateSampler();
    void CompileShaders();

    Microsoft::WRL::ComPtr<ID3D11Device>             dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext>      ctx_;
    Microsoft::WRL::ComPtr<IDXGISwapChain1>          swap_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView>   rtv_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D>          tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> tex_srv_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader>       vertex_shader_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader>        pixel_shader_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState>       sampler_;

    HWND             hwnd_         = nullptr;
    bool             needs_redraw_ = true;
    int              tex_w_        = 0;
    int              tex_h_        = 0;
    FrameRateCounter frame_rates_;
};

}
