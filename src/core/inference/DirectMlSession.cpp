// ============================================================================
//  DirectMlSession.cpp
//  Сессия DirectML.
// ============================================================================

#include "core/inference/DirectMlSession.hpp"

#include <stdexcept>

#include <dml_provider_factory.h>

namespace yolo_nexus
{

namespace
{

bool HasStaticRgbFloatInput(const Ort::Session& session, int width, int height)
{
    if (session.GetInputCount() != 1)
    {
        return false;
    }
    const auto info = session.GetInputTypeInfo(0);
    if (info.GetONNXType() != ONNX_TYPE_TENSOR)
    {
        return false;
    }
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    return tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
           tensor.GetShape() == std::vector<int64_t>{1, 3, height, width};
}

// Повторяем в графе нормализацию RGB в NCHW FP32, которую выполняет CPU.
void AddRgb8Input(Ort::Session& session, const Ort::SessionOptions& options, int width, int height)
{
    Ort::AllocatorWithDefaultOptions allocator;
    const auto                       original_input = session.GetInputNameAllocated(0, allocator);
    const std::string                rgb            = "__yolonexus_rgb8";
    const std::string                chw            = rgb + "_chw";
    const std::string                fp32           = rgb + "_float";
    const std::string                scale_name     = rgb + "_scale";
    Ort::Graph                       graph;
    Ort::TensorTypeAndShapeInfo shape(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {1, height, width, 3});
    auto                        type = Ort::TypeInfo::CreateTensorInfo(shape.GetConst());
    std::vector<Ort::ValueInfo> inputs;
    inputs.emplace_back(rgb, type.GetConst());
    graph.SetInputs(inputs);
    const int64_t            axes[] = {0, 3, 1, 2};
    const int64_t            to     = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    std::vector<Ort::OpAttr> perm, cast_type;
    perm.emplace_back("perm", axes, 4, ORT_OP_ATTR_INTS);
    cast_type.emplace_back("to", &to, 1, ORT_OP_ATTR_INT);
    Ort::Node transpose("Transpose", "", chw, {rgb}, {chw}, perm);
    Ort::Node cast("Cast", "", fp32, {chw}, {fp32}, cast_type);
    auto      scale                      = Ort::Value::CreateTensor<float>(allocator, nullptr, 0);
    *scale.GetTensorMutableData<float>() = 1.0f / 255.0f;
    graph.AddInitializer(scale_name, scale, false);
    Ort::Node normalize("Mul", "", rgb + "_normalize", {fp32, scale_name}, {original_input.get()});
    graph.AddNode(transpose);
    graph.AddNode(cast);
    graph.AddNode(normalize);
    Ort::Model additions({{"", session.GetOpset("")}});
    additions.AddGraph(graph);
    session.FinalizeModelEditorSession(additions, options);
}

}


Ort::Session CreateDirectMlSession(
    const Ort::Env&            env,
    const wchar_t*             path,
    const Ort::SessionOptions& options,
    int                        width,
    int                        height,
    bool&                      packed_rgb
)
{
    packed_rgb = false;
    try
    {
        auto session = Ort::Session::CreateModelEditorSession(env, path, options);
        if (HasStaticRgbFloatInput(session, width, height))
        {
            AddRgb8Input(session, options, width, height);
            packed_rgb = true;
            return session;
        }
        Ort::ThrowOnError(
            Ort::GetModelEditorApi().FinalizeModelEditorSession(session, options, nullptr)
        );
        return session;
    }
    catch (const Ort::Exception&)
    {
        // При отказе редактора графа остаётся обычная сессия DirectML.
        return Ort::Session(env, path, options);
    }
}


void AppendAmdDirectMlProvider(Ort::SessionOptions& options, int device_id)
{
    const OrtDmlApi* dml_api = nullptr;
    Ort::ThrowOnError(
        Ort::GetApi().GetExecutionProviderApi(
            "DML",
            ORT_API_VERSION,
            reinterpret_cast<const void**>(&dml_api)
        )
    );

    if (dml_api == nullptr)
    {
        throw std::runtime_error(
            "DirectML execution provider is not available in this "
            "ONNX Runtime build."
        );
    }

    Ort::ThrowOnError(dml_api->SessionOptionsAppendExecutionProvider_DML(options, device_id));
}

}
