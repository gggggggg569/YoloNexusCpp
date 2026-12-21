// ============================================================================
//  ScreenCapture.cpp
//  Монитор DXGI.
// ============================================================================

#include "core/capture/ScreenCapture.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

#include <d3dcompiler.h>

namespace yolo_nexus
{

namespace
{

constexpr char kScaleShader[] = R"(
Texture2D source_texture : register(t0);
SamplerState source_sampler : register(s0);
cbuffer DesktopTransform : register(b0) {
    float4 source_u;
    float4 source_v;
};

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 texture_coordinate : TEXCOORD0;
};

VertexOutput VsMain(uint vertex_id : SV_VertexID) {
    VertexOutput output;
    const float2 coordinate = float2((vertex_id << 1) & 2, vertex_id & 2);
    output.position = float4(
        coordinate * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f),
        0.0f,
        1.0f);
    float3 uv_point = float3(coordinate, 1.0f);
    output.texture_coordinate = float2(dot(uv_point, source_u.xyz), dot(uv_point, source_v.xyz));
    return output;
}


float4 PsMain(VertexOutput input) : SV_TARGET {
    return source_texture.Sample(source_sampler, input.texture_coordinate);
}
)";

class CaptureApiError final : public std::runtime_error
{
public:
    CaptureApiError(HRESULT result, const char* operation)
        : std::runtime_error(
              std::string(operation) + " failed (HRESULT " +
              std::to_string(static_cast<unsigned long>(result)) + ")."
          ),
          code(result)
    {
    }
    HRESULT code;
};

double QpcFrequency()
{
    static const double frequency = []
    {
        LARGE_INTEGER value{};
        QueryPerformanceFrequency(&value);
        return static_cast<double>(value.QuadPart);
    }();
    return frequency;
}


void ThrowIfFailed(HRESULT result, const char* operation)
{
    if (FAILED(result))
    {
        throw CaptureApiError(result, operation);
    }
}


Microsoft::WRL::ComPtr<ID3DBlob> CompileScaleShader(const char* entry_point, const char* target)
{
    Microsoft::WRL::ComPtr<ID3DBlob> bytecode;
    Microsoft::WRL::ComPtr<ID3DBlob> errors;
    const HRESULT                    result = D3DCompile(
        kScaleShader,
        sizeof(kScaleShader) - 1,
        nullptr,
        nullptr,
        nullptr,
        entry_point,
        target,
        D3DCOMPILE_OPTIMIZATION_LEVEL3,
        0,
        &bytecode,
        &errors
    );
    if (FAILED(result))
    {
        const std::string details = errors
                                        ? std::string(
                                              static_cast<const char*>(errors->GetBufferPointer()),
                                              errors->GetBufferSize()
                                          )
                                        : std::string("unknown compiler error");
        throw std::runtime_error("D3D scale shader compilation failed: " + details);
    }
    return bytecode;
}

}


DesktopUvTransform DesktopTextureTransform(DXGI_MODE_ROTATION rotation)
{
    switch (rotation)
    {
        case DXGI_MODE_ROTATION_ROTATE90:
            return {{0, 1, 0, 0}, {-1, 0, 1, 0}};
        case DXGI_MODE_ROTATION_ROTATE180:
            return {{-1, 0, 1, 0}, {0, -1, 1, 0}};
        case DXGI_MODE_ROTATION_ROTATE270:
            return {{0, -1, 1, 0}, {1, 0, 0, 0}};
        default:
            return {{1, 0, 0, 0}, {0, 1, 0, 0}};
    }
}


cv::Size DesktopCaptureSize(cv::Size desktop, const CaptureOptions& options)
{
    if (desktop.width <= 0 || desktop.height <= 0)
    {
        throw std::runtime_error("The selected monitor has no desktop area.");
    }
    const int width  = options.output_width > 0 ? options.output_width : desktop.width;
    const int height = options.output_height > 0 ? options.output_height : desktop.height;
    if (!options.preserve_aspect_ratio)
    {
        return {width, height};
    }
    const double scale = (std::min)({1.0,
                                     static_cast<double>(width) / desktop.width,
                                     static_cast<double>(height) / desktop.height});
    return {(std::max)(1, static_cast<int>(std::lround(desktop.width * scale))),
            (std::max)(1, static_cast<int>(std::lround(desktop.height * scale)))};
}


void ScreenCapture::Configure(const CaptureOptions& options)
{
    ICaptureSource::Configure(options);
    options_ = options;
}


void ScreenCapture::Init(const CaptureSourceDescriptor& descriptor)
{
    descriptor_ = descriptor;
    dup_.Reset();
    frame_acquired_    = false;
    last_present_time_ = 0;
    scaled_tex_.Reset();
    scaled_rtv_.Reset();
    readback_ = {};
    scale_vertex_shader_.Reset();
    scale_pixel_shader_.Reset();
    scale_sampler_.Reset();
    uv_constants_.Reset();
    ctx_.Reset();
    dev_.Reset();

    long          luid_high    = 0;
    unsigned long luid_low     = 0;
    unsigned int  output_index = 0;
    if (sscanf_s(
            descriptor.id.c_str(),
            "monitor:%ld:%lu:%u",
            &luid_high,
            &luid_low,
            &output_index
        ) != 3)
    {
        throw std::invalid_argument("Invalid monitor source identifier: " + descriptor.id);
    }

    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    ThrowIfFailed(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");

    Microsoft::WRL::ComPtr<IDXGIAdapter1> selected_adapter;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT index = 0; SUCCEEDED(factory->EnumAdapters1(index, &adapter)); ++index)
    {
        DXGI_ADAPTER_DESC1 adapter_desc{};
        ThrowIfFailed(adapter->GetDesc1(&adapter_desc), "IDXGIAdapter1::GetDesc1");
        if (adapter_desc.AdapterLuid.HighPart == luid_high &&
            adapter_desc.AdapterLuid.LowPart == luid_low)
        {
            selected_adapter = adapter;
            break;
        }
        adapter.Reset();
    }
    if (!selected_adapter)
    {
        throw std::runtime_error("Selected monitor adapter is no longer available.");
    }

    const HRESULT device_result = D3D11CreateDevice(
        selected_adapter.Get(),
        D3D_DRIVER_TYPE_UNKNOWN,
        nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_SINGLETHREADED,
        nullptr,
        0,
        D3D11_SDK_VERSION,
        &dev_,
        nullptr,
        &ctx_
    );

    ThrowIfFailed(device_result, "D3D11CreateDevice");
    readback_.Init(*dev_.Get(), *ctx_.Get());

    Microsoft::WRL::ComPtr<IDXGIOutput>  output;
    Microsoft::WRL::ComPtr<IDXGIOutput1> output1;

    ThrowIfFailed(
        selected_adapter->EnumOutputs(output_index, &output),
        "IDXGIAdapter::EnumOutputs"
    );
    ThrowIfFailed(output.As(&output1), "IDXGIOutput::QueryInterface");

    DXGI_OUTPUT_DESC output_desc{};
    ThrowIfFailed(output->GetDesc(&output_desc), "IDXGIOutput::GetDesc");
    const cv::Size desktop{
        static_cast<int>(
            output_desc.DesktopCoordinates.right - output_desc.DesktopCoordinates.left
        ),
        static_cast<int>(
            output_desc.DesktopCoordinates.bottom - output_desc.DesktopCoordinates.top
        )};
    const auto frame_size = DesktopCaptureSize(desktop, options_);
    frame_w_              = static_cast<UINT>(frame_size.width);
    frame_h_              = static_cast<UINT>(frame_size.height);
    ThrowIfFailed(output1->DuplicateOutput(dev_.Get(), &dup_), "IDXGIOutput1::DuplicateOutput");
    DXGI_OUTDUPL_DESC duplication_desc{};
    dup_->GetDesc(&duplication_desc);
    const auto rotation = duplication_desc.Rotation;
    const bool rotated =
        rotation != DXGI_MODE_ROTATION_UNSPECIFIED && rotation != DXGI_MODE_ROTATION_IDENTITY;

    D3D11_TEXTURE2D_DESC texture_desc{};
    texture_desc.Width            = frame_w_;
    texture_desc.Height           = frame_h_;
    texture_desc.MipLevels        = 1;
    texture_desc.ArraySize        = 1;
    texture_desc.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
    texture_desc.SampleDesc.Count = 1;

    if (frame_size != desktop || rotated)
    {
        const DesktopUvTransform transform = DesktopTextureTransform(rotation);
        static_assert(sizeof(transform) == 32);
        D3D11_BUFFER_DESC buffer_desc{};
        buffer_desc.ByteWidth = sizeof(transform);
        buffer_desc.Usage     = D3D11_USAGE_IMMUTABLE;
        buffer_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        D3D11_SUBRESOURCE_DATA initial_data{};
        initial_data.pSysMem = &transform;
        ThrowIfFailed(
            dev_->CreateBuffer(&buffer_desc, &initial_data, &uv_constants_),
            "ID3D11Device::CreateBuffer (desktop rotation)"
        );
        texture_desc.Usage     = D3D11_USAGE_DEFAULT;
        texture_desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        ThrowIfFailed(
            dev_->CreateTexture2D(&texture_desc, nullptr, &scaled_tex_),
            "ID3D11Device::CreateTexture2D (scaled capture)"
        );
        ThrowIfFailed(
            dev_->CreateRenderTargetView(scaled_tex_.Get(), nullptr, &scaled_rtv_),
            "ID3D11Device::CreateRenderTargetView (scaled capture)"
        );

        const Microsoft::WRL::ComPtr<ID3DBlob> vertex_bytecode =
            CompileScaleShader("VsMain", "vs_5_0");
        const Microsoft::WRL::ComPtr<ID3DBlob> pixel_bytecode =
            CompileScaleShader("PsMain", "ps_5_0");
        ThrowIfFailed(
            dev_->CreateVertexShader(
                vertex_bytecode->GetBufferPointer(),
                vertex_bytecode->GetBufferSize(),
                nullptr,
                &scale_vertex_shader_
            ),
            "ID3D11Device::CreateVertexShader (capture scale)"
        );
        ThrowIfFailed(
            dev_->CreatePixelShader(
                pixel_bytecode->GetBufferPointer(),
                pixel_bytecode->GetBufferSize(),
                nullptr,
                &scale_pixel_shader_
            ),
            "ID3D11Device::CreatePixelShader (capture scale)"
        );

        D3D11_SAMPLER_DESC sampler_desc{};
        sampler_desc.Filter   = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sampler_desc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler_desc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler_desc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampler_desc.MaxLOD   = D3D11_FLOAT32_MAX;
        ThrowIfFailed(
            dev_->CreateSamplerState(&sampler_desc, &scale_sampler_),
            "ID3D11Device::CreateSamplerState (capture scale)"
        );
    }
}


bool ScreenCapture::Acquire(FramePacket& out)
{
    using namespace std::chrono;
    if (!dup_)
    {
        if (steady_clock::now() >= next_retry_)
        {
            Reinit();
        }
        if (!dup_)
        {
            std::this_thread::sleep_for(milliseconds(16));
        }
        return false;
    }

    const HRESULT read = readback_.ReadLatest(*ctx_.Get(), out, latency_ms_);
    if (read == S_OK)
    {
        // Чтение завершено. Возвращаем поверхность DXGI до ожидания
        // следующего интервала захвата.
        if (frame_acquired_)
        {
            frame_acquired_        = false;
            const HRESULT released = dup_->ReleaseFrame();
            if (released == DXGI_ERROR_ACCESS_LOST)
            {
                dup_.Reset();
                return false;
            }
            ThrowIfFailed(released, "IDXGIOutputDuplication::ReleaseFrame");
        }
        return true;
    }
    if (read == DXGI_ERROR_DEVICE_REMOVED || read == DXGI_ERROR_DEVICE_RESET)
    {
        dup_.Reset();
        return false;
    }
    ThrowIfFailed(read, "ID3D11DeviceContext::Map (desktop)");

    if (readback_.Pending())
    {
        if (const HANDLE completion = readback_.CompletionEvent())
        {
            WaitForSingleObject(completion, 1);
        }
        else
        {
            std::this_thread::sleep_for(milliseconds(1));
        }
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIResource> resource;
    DXGI_OUTDUPL_FRAME_INFO               frame_info{};
    const HRESULT acquire_result = dup_->AcquireNextFrame(16, &frame_info, &resource);

    if (acquire_result == DXGI_ERROR_WAIT_TIMEOUT)
    {
        return false;
    }

    if (acquire_result == DXGI_ERROR_ACCESS_LOST || acquire_result == DXGI_ERROR_DEVICE_REMOVED ||
        acquire_result == DXGI_ERROR_DEVICE_RESET)
    {
        dup_.Reset();
        return false;
    }
    ThrowIfFailed(acquire_result, "IDXGIOutputDuplication::AcquireNextFrame");
    frame_acquired_ = true;
    // Обновление только курсора не даёт нового изображения рабочего стола.
    if (frame_info.LastPresentTime.QuadPart <= last_present_time_)
    {
        frame_acquired_     = false;
        const auto released = dup_->ReleaseFrame();
        if (released == DXGI_ERROR_ACCESS_LOST)
        {
            dup_.Reset();
        }
        else
        {
            ThrowIfFailed(released, "Release pointer update");
        }
        return false;
    }
    last_present_time_       = frame_info.LastPresentTime.QuadPart;
    const auto source_frames = frame_info.AccumulatedFrames;
    observation_.source_frames += source_frames;
    if (source_frames > 1)
    {
        observation_.dropped_frames += source_frames - 1;
    }
    const auto timestamp =
        last_present_time_ == 0
            ? steady_clock::now()
            : steady_clock::time_point(
                  duration_cast<steady_clock::duration>(
                      duration<double>(static_cast<double>(last_present_time_) / QpcFrequency())
                  )
              );
    Microsoft::WRL::ComPtr<ID3D11Texture2D> desktop_texture;
    ThrowIfFailed(resource.As(&desktop_texture), "IDXGIResource::QueryInterface");

    if (scaled_tex_)
    {
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> desktop_srv;
        ThrowIfFailed(
            dev_->CreateShaderResourceView(desktop_texture.Get(), nullptr, &desktop_srv),
            "ID3D11Device::CreateShaderResourceView (desktop)"
        );

        const D3D11_VIEWPORT viewport{0.0f,
                                      0.0f,
                                      static_cast<float>(frame_w_),
                                      static_cast<float>(frame_h_),
                                      0.0f,
                                      1.0f};
        ctx_->OMSetRenderTargets(1, scaled_rtv_.GetAddressOf(), nullptr);
        ctx_->RSSetViewports(1, &viewport);
        ctx_->IASetInputLayout(nullptr);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_->VSSetShader(scale_vertex_shader_.Get(), nullptr, 0);
        ctx_->VSSetConstantBuffers(0, 1, uv_constants_.GetAddressOf());
        ctx_->PSSetShader(scale_pixel_shader_.Get(), nullptr, 0);
        ctx_->PSSetShaderResources(0, 1, desktop_srv.GetAddressOf());
        ctx_->PSSetSamplers(0, 1, scale_sampler_.GetAddressOf());
        ctx_->Draw(3, 0);

        ID3D11ShaderResourceView* null_srv = nullptr;
        ctx_->PSSetShaderResources(0, 1, &null_srv);
    }
    const D3D11_BOX region{0, 0, 0, frame_w_, frame_h_, 1};
    auto&           texture = *(scaled_tex_ ? scaled_tex_.Get() : desktop_texture.Get());
    const HRESULT   submitted =
        readback_.Submit(*dev_.Get(), *ctx_.Get(), texture, region, timestamp);
    if (submitted == DXGI_ERROR_DEVICE_REMOVED || submitted == DXGI_ERROR_DEVICE_RESET)
    {
        ++observation_.dropped_frames;
        dup_.Reset();
        return false;
    }
    ThrowIfFailed(submitted, "Submit desktop readback");
    return false;
}


float ScreenCapture::GetCaptureLatencyMs() const
{
    return latency_ms_;
}


void ScreenCapture::Reinit()
{
    dup_.Reset();

    try
    {
        Init(descriptor_);
    }
    catch (const CaptureApiError& error)
    {
        if (error.code != DXGI_ERROR_ACCESS_LOST && error.code != E_ACCESSDENIED &&
            error.code != DXGI_ERROR_DEVICE_REMOVED && error.code != DXGI_ERROR_DEVICE_RESET &&
            error.code != DXGI_ERROR_NOT_CURRENTLY_AVAILABLE &&
            error.code != DXGI_ERROR_SESSION_DISCONNECTED && error.code != DXGI_ERROR_UNSUPPORTED)
        {
            throw;
        }
        // Защищённый рабочий стол или смена режима могут задержать восстановление.
        dup_.Reset();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    }
}

}
