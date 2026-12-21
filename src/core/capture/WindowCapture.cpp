// ============================================================================
//  WindowCapture.cpp
//  Клиентская область WGC.
// ============================================================================

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "core/capture/WindowCapture.hpp"

#include "core/capture/CaptureReadback.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

#include <d3d11.h>
#include <dwmapi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <windows.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>

namespace yolo_nexus
{
namespace
{

using namespace std::chrono;
using namespace winrt::Windows::Graphics;
using namespace winrt::Windows::Graphics::Capture;
using namespace winrt::Windows::Graphics::DirectX;
using ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;
using winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
constexpr auto format    = DirectXPixelFormat::B8G8R8A8UIntNormalized;
constexpr int  pool_size = 2;

struct Apartment
{
    Apartment()
    {
        winrt::init_apartment();
    }
    ~Apartment()
    {
        winrt::uninit_apartment();
    }
};

struct DpiScope
{
    DPI_AWARENESS_CONTEXT previous =
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    ~DpiScope()
    {
        if (previous)
        {
            SetThreadDpiAwarenessContext(previous);
        }
    }
};

std::optional<D3D11_BOX> ClientArea(HWND window, SizeInt32 size)
{
    DpiScope dpi;
    RECT     client{};
    POINT    origin{};
    if (!GetClientRect(window, &client) || !ClientToScreen(window, &origin) || client.right <= 0 ||
        client.bottom <= 0)
    {
        return std::nullopt;
    }
    if (client.right == size.Width && client.bottom == size.Height)
    {
        return D3D11_BOX{0, 0, 0, static_cast<UINT>(size.Width), static_cast<UINT>(size.Height), 1};
    }

    RECT       bounds{};
    const auto matches = [&]
    {
        return bounds.right - bounds.left == size.Width &&
               bounds.bottom - bounds.top == size.Height;
    };
    // WGC обычно исключает невидимую границу изменения размера окна.
    if ((FAILED(
             DwmGetWindowAttribute(window, DWMWA_EXTENDED_FRAME_BOUNDS, &bounds, sizeof bounds)
         ) ||
         !matches()) &&
        (!GetWindowRect(window, &bounds) || !matches()))
    {
        return std::nullopt;
    }
    const auto x = origin.x - bounds.left;
    const auto y = origin.y - bounds.top;
    if (x < 0 || y < 0 || x + client.right > size.Width || y + client.bottom > size.Height)
    {
        return std::nullopt;
    }
    return D3D11_BOX{static_cast<UINT>(x),
                     static_cast<UINT>(y),
                     0,
                     static_cast<UINT>(x + client.right),
                     static_cast<UINT>(y + client.bottom),
                     1};
}


std::runtime_error CaptureError(const winrt::hresult_error& error)
{
    return std::runtime_error("Windows Graphics Capture: " + winrt::to_string(error.message()));
}

}


struct WindowCapture::Session
{
    explicit Session(HWND target) : window(target)
    {
        if (!GraphicsCaptureSession::IsSupported())
        {
            throw std::runtime_error("Windows Graphics Capture is unavailable.");
        }
        winrt::check_hresult(D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_HARDWARE,
            nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            nullptr,
            0,
            D3D11_SDK_VERSION,
            device.put(),
            nullptr,
            context.put()
        ));
        readback.Init(*device.get(), *context.get());
        winrt::com_ptr<::IInspectable> inspectable;
        winrt::check_hresult(
            CreateDirect3D11DeviceFromDXGIDevice(device.as<IDXGIDevice>().get(), inspectable.put())
        );
        capture_device = inspectable.as<IDirect3DDevice>();

        const auto factory =
            winrt::get_activation_factory<GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        // Системный поток захвата может пережить последний WinRT apartment.
        // Сохраняем модуль загруженным после закрытия пула и сеанса.
        static const bool capture_runtime_pinned = []
        {
            HMODULE module = nullptr;
            return GetModuleHandleExW(
                       GET_MODULE_HANDLE_EX_FLAG_PIN,
                       L"GraphicsCapture.dll",
                       &module
                   ) != FALSE;
        }();
        static_cast<void>(capture_runtime_pinned);

        GraphicsCaptureItem item{nullptr};
        winrt::check_hresult(factory->CreateForWindow(
            window,
            winrt::guid_of<IGraphicsCaptureItem>(),
            winrt::put_abi(item)
        ));
        size = item.Size();
        frame_pool =
            Direct3D11CaptureFramePool::CreateFreeThreaded(capture_device, format, pool_size, size);
        capture_session = frame_pool.CreateCaptureSession(item);
        if (auto settings = capture_session.try_as<IGraphicsCaptureSession2>())
        {
            settings.IsCursorCaptureEnabled(false);
        }
#if defined(NTDDI_WIN11_GE)
        if (auto settings = capture_session.try_as<IGraphicsCaptureSession5>())
        {
            settings.MinUpdateInterval(winrt::Windows::Foundation::TimeSpan::zero());
        }
#endif

        event = std::make_shared<winrt::handle>(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        if (!*event)
        {
            winrt::throw_last_error();
        }
        frame_arrived = frame_pool.FrameArrived(
            winrt::auto_revoke,
            [signal = event](auto const&, auto const&) noexcept
            {
                SetEvent(signal->get());
            }
        );
        capture_session.StartCapture();
    }

    ~Session()
    {
        frame_arrived.revoke();
        try
        {
            capture_session.Close();
            frame_pool.Close();
        }
        catch (const winrt::hresult_error&)
        {
            // Деструкторы полей также освобождают объекты WinRT.
        }
    }

    Direct3D11CaptureFrame NextFrame()
    {
        auto frame = frame_pool.TryGetNextFrame();
        if (frame)
        {
            return frame;
        }
        return WaitForSingleObject(event->get(), 16) == WAIT_OBJECT_0 ? frame_pool.TryGetNextFrame()
                                                                      : nullptr;
    }

    Apartment                                        apartment;
    HWND                                             window;
    winrt::com_ptr<ID3D11Device>                     device;
    winrt::com_ptr<ID3D11DeviceContext>              context;
    CaptureReadback                                  readback;
    IDirect3DDevice                                  capture_device{nullptr};
    Direct3D11CaptureFramePool                       frame_pool{nullptr};
    GraphicsCaptureSession                           capture_session{nullptr};
    std::shared_ptr<winrt::handle>                   event;
    Direct3D11CaptureFramePool::FrameArrived_revoker frame_arrived;
    SizeInt32                                        size{};
    winrt::Windows::Foundation::TimeSpan             last_presentation{};
};

WindowCapture::WindowCapture()  = default;
WindowCapture::~WindowCapture() = default;

void WindowCapture::Init(const CaptureSourceDescriptor& descriptor)
{
    if (!descriptor.id.starts_with("window:"))
    {
        throw std::invalid_argument("Invalid window source identifier: " + descriptor.id);
    }
    const auto window =
        reinterpret_cast<HWND>(static_cast<std::uintptr_t>(std::stoull(descriptor.id.substr(7))));
    if (!IsWindow(window))
    {
        throw std::runtime_error("The selected window no longer exists.");
    }
    session_.reset();
    try
    {
        session_ = std::make_unique<Session>(window);
    }
    catch (const winrt::hresult_error& error)
    {
        throw CaptureError(error);
    }
}


bool WindowCapture::Acquire(FramePacket& frame)
{
    auto& session = *session_;
    if (!IsWindow(session.window))
    {
        throw std::runtime_error("The captured window was closed.");
    }
    try
    {
        const HRESULT read =
            session.readback.ReadLatest(*session.context.get(), frame, latency_ms_);
        winrt::check_hresult(read);
        if (read == S_OK)
        {
            return true;
        }

        if (session.readback.Pending())
        {
            const auto completion = session.readback.CompletionEvent();
            WaitForSingleObject(completion ? completion : session.event->get(), 1);
            return false;
        }

        Direct3D11CaptureFrame captured{nullptr};
        const auto             observe = [&](Direct3D11CaptureFrame candidate)
        {
            if (!candidate || candidate.SystemRelativeTime() <= session.last_presentation)
            {
                return;
            }
            session.last_presentation = candidate.SystemRelativeTime();
            ++observation_.source_frames;
            observation_.dropped_frames += static_cast<bool>(captured);
            captured = std::move(candidate);
        };
        observe(session.NextFrame());
        // Ограничиваем выборку ёмкостью пула, даже если он пополняется на ходу.
        observe(session.frame_pool.TryGetNextFrame());
        if (!captured)
        {
            return false;
        }
        if (IsIconic(session.window))
        {
            ++observation_.dropped_frames;
            return false;
        }
        const auto size = captured.ContentSize();
        if (size.Width <= 0 || size.Height <= 0)
        {
            ++observation_.dropped_frames;
            return false;
        }
        if (size.Width != session.size.Width || size.Height != session.size.Height)
        {
            ++observation_.dropped_frames;
            captured.Close();
            session.frame_pool.Recreate(session.capture_device, format, pool_size, size);
            session.size = size;
            return false;
        }
        const auto timestamp = steady_clock::time_point(
            duration_cast<steady_clock::duration>(session.last_presentation)
        );
        // Время показа WGC иногда опережает текущий момент.
        // Исходная метка QPC нужна для различения кадров и управления частотой.
        const auto available_at = (std::min)(timestamp, steady_clock::now());
        const auto crop         = ClientArea(session.window, size);
        if (!crop)
        {
            ++observation_.dropped_frames;
            return false;
        }
        const auto access = captured.Surface().as<IDirect3DDxgiInterfaceAccess>();
        winrt::com_ptr<ID3D11Texture2D> source;
        winrt::check_hresult(access->GetInterface(IID_PPV_ARGS(source.put())));
        const HRESULT submitted = session.readback.Submit(
            *session.device.get(),
            *session.context.get(),
            *source.get(),
            *crop,
            available_at
        );
        winrt::check_hresult(submitted);
        return false;
    }
    catch (const winrt::hresult_error& error)
    {
        throw CaptureError(error);
    }
}


float WindowCapture::GetCaptureLatencyMs() const
{
    return latency_ms_;
}

}
