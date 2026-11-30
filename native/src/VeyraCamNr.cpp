// DLSS NR (NGX Feature 18) on a webcam-sized RGBA8 frame, exposed as a small C
// API for the Python camera app. Built on the NGX pieces forked from Veyra
// (github.com/Likely7/Veyra-NRVideo, GPL-3.0); the init, evaluate and teardown
// order mirrors Veyra's EnhanceGraph.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <nvsdk_ngx.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <string>

#include "veyra/Log.h"
#include "veyra/NgxResult.h"
#include "veyra/Result.h"
#include "veyra/ngx/DlssNrParameters.h"
#include "veyra/ngx/DlssNrRuntimeAdapter.h"
#include "veyra/ngx/NgxCoreHost.h"
#include "veyra/ngx/NgxParameters.h"

using Microsoft::WRL::ComPtr;

struct VcnParams {
    int32_t style;
    float intensity;
    float tone;
    float structure;
    float skin;
    int32_t autoMask;
};

namespace {

constexpr wchar_t kNrSubdirectory[] = L"nr-ampere";
constexpr char kEngineVersion[] = "VeyraCam-0.1.0";
constexpr UINT kListCount = 3;
constexpr D3D12_RESOURCE_STATES kShaderRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    return barrier;
}

D3D12_TEXTURE_COPY_LOCATION textureLocation(ID3D12Resource* texture)
{
    D3D12_TEXTURE_COPY_LOCATION location{};
    location.pResource = texture;
    location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    location.SubresourceIndex = 0;
    return location;
}

D3D12_TEXTURE_COPY_LOCATION bufferLocation(ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint)
{
    D3D12_TEXTURE_COPY_LOCATION location{};
    location.pResource = buffer;
    location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    location.PlacedFootprint = footprint;
    return location;
}

class NrSession {
public:
    NrSession() = default;
    NrSession(const NrSession&) = delete;
    NrSession& operator=(const NrSession&) = delete;
    ~NrSession();

    bool create(uint32_t width, uint32_t height, const std::filesystem::path& runtimeDir, const char* projectId,
                bool performanceModel);
    bool process(const uint8_t* rgba, uint8_t* out, const VcnParams& params, bool reset);

private:
    bool fail(const std::string& message);
    bool createDevice();
    bool createResources();
    bool initNr(const std::filesystem::path& runtimeDir, const char* projectId, bool performanceModel);
    ID3D12GraphicsCommandList* openList(UINT index);
    bool execute(UINT index);
    bool waitIdle();
    ComPtr<ID3D12Resource> createTexture(DXGI_FORMAT format, D3D12_RESOURCE_STATES state);
    ComPtr<ID3D12Resource> createBuffer(D3D12_HEAP_TYPE heapType, UINT64 size, D3D12_RESOURCE_STATES state);
    bool zeroTexture(ID3D12Resource* texture);

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> allocators_[kListCount];
    ComPtr<ID3D12GraphicsCommandList> lists_[kListCount];
    ComPtr<ID3D12Fence> fence_;
    HANDLE fenceEvent_ = nullptr;
    uint64_t fenceValue_ = 0;
    ComPtr<ID3D12Resource> color_;
    ComPtr<ID3D12Resource> output_;
    ComPtr<ID3D12Resource> motion_;
    ComPtr<ID3D12Resource> depth_;
    ComPtr<ID3D12Resource> upload_;
    ComPtr<ID3D12Resource> readback_;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint_{};
    UINT64 stagingBytes_ = 0;
    uint8_t* uploadData_ = nullptr;
    veyra::ngx::NgxCoreHost core_;
    veyra::ngx::DlssNrRuntimeAdapter adapter_;
    bool snippetReady_ = false;
    NVSDK_NGX_Parameter* createParameters_ = nullptr;
    NVSDK_NGX_Parameter* evaluateParameters_ = nullptr;
    NVSDK_NGX_Handle* handle_ = nullptr;
};

bool NrSession::fail(const std::string& message)
{
    veyra::log::error("veyra-cam", message);
    return false;
}

bool NrSession::create(uint32_t width, uint32_t height, const std::filesystem::path& runtimeDir, const char* projectId,
                       bool performanceModel)
{
    width_ = width;
    height_ = height;
    return createDevice() && createResources() && initNr(runtimeDir, projectId, performanceModel);
}

bool NrSession::createDevice()
{
    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return fail("CreateDXGIFactory2 failed");
    for (UINT index = 0; !device_; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) ==
            DXGI_ERROR_NOT_FOUND)
            break;
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.VendorId != 0x10DE || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)))) {
            char name[128]{};
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name), nullptr, nullptr);
            veyra::log::info("veyra-cam", std::format("device {} ({}x{})", name, width_, height_));
        }
    }
    if (!device_) return fail("no NVIDIA D3D12 adapter found");
    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device_->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue_)))) return fail("CreateCommandQueue failed");
    for (UINT index = 0; index < kListCount; ++index) {
        if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators_[index]))) ||
            FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators_[index].Get(), nullptr,
                                              IID_PPV_ARGS(&lists_[index]))))
            return fail("command list creation failed");
        lists_[index]->Close();
    }
    if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) return fail("CreateFence failed");
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    return fenceEvent_ != nullptr || fail("CreateEvent failed");
}

ComPtr<ID3D12Resource> NrSession::createTexture(DXGI_FORMAT format, D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width_;
    desc.Height = height_;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> texture;
    device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&texture));
    return texture;
}

ComPtr<ID3D12Resource> NrSession::createBuffer(D3D12_HEAP_TYPE heapType, UINT64 size, D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = heapType;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> buffer;
    device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&buffer));
    return buffer;
}

ID3D12GraphicsCommandList* NrSession::openList(UINT index)
{
    if (FAILED(allocators_[index]->Reset()) || FAILED(lists_[index]->Reset(allocators_[index].Get(), nullptr))) {
        fail("command list reset failed");
        return nullptr;
    }
    return lists_[index].Get();
}

bool NrSession::execute(UINT index)
{
    if (FAILED(lists_[index]->Close())) return fail("command list close failed");
    ID3D12CommandList* lists[] = {lists_[index].Get()};
    queue_->ExecuteCommandLists(1, lists);
    return true;
}

bool NrSession::waitIdle()
{
    const uint64_t value = ++fenceValue_;
    if (FAILED(queue_->Signal(fence_.Get(), value))) return fail("queue signal failed");
    if (fence_->GetCompletedValue() < value) {
        fence_->SetEventOnCompletion(value, fenceEvent_);
        WaitForSingleObject(fenceEvent_, INFINITE);
    }
    const HRESULT removed = device_->GetDeviceRemovedReason();
    return removed == S_OK || fail(std::format("device removed {}", veyra::hresultString(removed)));
}

bool NrSession::zeroTexture(ID3D12Resource* texture)
{
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 total = 0;
    device_->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &total);
    auto zeros = createBuffer(D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    if (!zeros || FAILED(zeros->Map(0, nullptr, &mapped))) return fail("zero upload buffer failed");
    std::memset(mapped, 0, size_t(total));
    zeros->Unmap(0, nullptr);
    auto* list = openList(0);
    if (!list) return false;
    const auto destination = textureLocation(texture);
    const auto source = bufferLocation(zeros.Get(), footprint);
    list->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
    const auto barrier = transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, kShaderRead);
    list->ResourceBarrier(1, &barrier);
    return execute(0) && waitIdle();
}

bool NrSession::createResources()
{
    color_ = createTexture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
    output_ = createTexture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    motion_ = createTexture(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
    depth_ = createTexture(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!color_ || !output_ || !motion_ || !depth_) return fail("texture creation failed");
    const D3D12_RESOURCE_DESC desc = color_->GetDesc();
    device_->GetCopyableFootprints(&desc, 0, 1, 0, &footprint_, nullptr, nullptr, &stagingBytes_);
    upload_ = createBuffer(D3D12_HEAP_TYPE_UPLOAD, stagingBytes_, D3D12_RESOURCE_STATE_GENERIC_READ);
    readback_ = createBuffer(D3D12_HEAP_TYPE_READBACK, stagingBytes_, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!upload_ || !readback_ || FAILED(upload_->Map(0, nullptr, reinterpret_cast<void**>(&uploadData_))))
        return fail("staging buffers failed");
    return zeroTexture(motion_.Get()) && zeroTexture(depth_.Get());
}

bool NrSession::initNr(const std::filesystem::path& runtimeDir, const char* projectId, bool performanceModel)
{
    namespace p = veyra::ngx::dlssnr;
    veyra::Status status = veyra::Status::Ok;
    const std::filesystem::path nrDir = runtimeDir / kNrSubdirectory;
    if (!core_.initialize(device_.Get(), runtimeDir.wstring(), projectId, kEngineVersion, status))
        return fail(std::format("NGX core init failed ({})", veyra::statusString(status)));
    if (!adapter_.load(nrDir.wstring(), status) || !adapter_.installCallerCompatibility(status) ||
        !adapter_.installAmpereCompatibility(device_.Get(), status))
        return fail(std::format("NR runtime load failed ({})", veyra::statusString(status)));
    uint64_t result = 0;
    uint32_t seh = 0;
    if (!adapter_.snippetInitExt(device_.Get(), nrDir.wstring(), result, seh) ||
        result != uint64_t(NVSDK_NGX_Result_Success))
        return fail(std::format("NR InitExt failed result=0x{:X} seh=0x{:X}", result, seh));
    snippetReady_ = true;

    createParameters_ = core_.allocateParameters(status);
    evaluateParameters_ = core_.allocateParameters(status);
    if (!createParameters_ || !evaluateParameters_) return fail("NGX parameter allocation failed");
    veyra::ngx::ParameterBlock block(createParameters_);
    block.setU32(p::kWidth, width_);
    block.setU32(p::kHeight, height_);
    block.setU32(p::kInputWidth, width_);
    block.setU32(p::kInputHeight, height_);
    block.setU32(p::kOutputWidth, width_);
    block.setU32(p::kOutputHeight, height_);
    block.setU32(p::kOutputDotWidth, width_);
    block.setU32(p::kOutputDotHeight, height_);
    block.setU32(p::kUpscaling, 0);
    block.setF32(p::kScale, 1.0f);
    block.setF32(p::kScalingRatio, 1.0f);
    block.setVoid(p::kComputeScalingRatioCallback,
                  reinterpret_cast<void*>(&veyra::ngx::DlssNrRuntimeAdapter::scalingRatioCallback));
    block.setI32(p::kHintRenderPreset, performanceModel ? 2 : 1);
    block.setU32(p::kStdWidth, width_);
    block.setU32(p::kStdHeight, height_);
    block.setI32(p::kPerfQualityValue, 1);
    block.setU32(p::kCreationNodeMask, 1);
    block.setU32(p::kVisibilityNodeMask, 1);

    auto* list = openList(0);
    if (!list) return false;
    NVSDK_NGX_Handle* created = nullptr;
    if (!adapter_.snippetCreateFeature(list, createParameters_, &created, result, seh) ||
        result != uint64_t(NVSDK_NGX_Result_Success) || !created)
        return fail(std::format("NR CreateFeature {}x{} failed result=0x{:X} seh=0x{:X}", width_, height_, result, seh));
    handle_ = created;
    veyra::log::info("veyra-cam", std::format("NR feature ready, {} model", performanceModel ? "performance" : "quality"));
    return execute(0) && waitIdle();
}

bool NrSession::process(const uint8_t* rgba, uint8_t* out, const VcnParams& params, bool reset)
{
    namespace p = veyra::ngx::dlssnr;
    const size_t rowBytes = size_t(width_) * 4;
    const size_t rowPitch = footprint_.Footprint.RowPitch;
    for (uint32_t row = 0; row < height_; ++row)
        std::memcpy(uploadData_ + footprint_.Offset + row * rowPitch, rgba + row * rowBytes, rowBytes);

    auto* upload = openList(0);
    if (!upload) return false;
    const auto colorDestination = textureLocation(color_.Get());
    const auto colorSource = bufferLocation(upload_.Get(), footprint_);
    upload->CopyTextureRegion(&colorDestination, 0, 0, 0, &colorSource, nullptr);
    const auto toShaderRead = transition(color_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kShaderRead);
    upload->ResourceBarrier(1, &toShaderRead);
    if (!execute(0)) return false;

    // The snippet only accepts Evaluate on a fresh command list (EnhanceGraph step 4b).
    auto* evaluate = openList(1);
    if (!evaluate) return false;
    veyra::ngx::ParameterBlock block(evaluateParameters_);
    block.setD3D12Resource(p::kColor, color_.Get());
    block.setD3D12Resource(p::kOutput, output_.Get());
    block.setD3D12Resource(p::kMVec, motion_.Get());
    block.setD3D12Resource(p::kDepth, depth_.Get());
    block.setU32(p::kColorSubrectWidth, width_);
    block.setU32(p::kColorSubrectHeight, height_);
    block.setU32(p::kOutputSubrectWidth, width_);
    block.setU32(p::kOutputSubrectHeight, height_);
    block.setU32(p::kMVecSubrectWidth, width_);
    block.setU32(p::kMVecSubrectHeight, height_);
    block.setU32(p::kDepthSubrectWidth, width_);
    block.setU32(p::kDepthSubrectHeight, height_);
    block.setF32(p::kMVecScaleX, 1.0f);
    block.setF32(p::kMVecScaleY, 1.0f);
    block.setI32(p::kDepthInverted, 1);
    block.setI32(p::kIndicatorInvertX, 0);
    block.setI32(p::kIndicatorInvertY, 0);
    block.setI32(p::kEnabled, 1);
    block.setI32(p::kReset, reset ? 1 : 0);
    block.setI32(p::kStyle, params.style);
    block.setF32(p::kIntensity, params.intensity);
    block.setF32(p::kLocalToneStrength, params.tone);
    block.setF32(p::kLocalStructureStrength, params.structure);
    block.setF32(p::kSkinStructureStrength, params.skin);
    block.setI32(p::kUseAutoMask, params.autoMask);
    block.setI32(p::kUICorrection, 0);
    uint64_t result = 0;
    uint32_t seh = 0;
    if (!adapter_.snippetEvaluateFeature(evaluate, handle_, evaluateParameters_, result, seh) ||
        result != uint64_t(NVSDK_NGX_Result_Success))
        return fail(std::format("NR Evaluate failed result=0x{:X} seh=0x{:X}", result, seh));
    if (!execute(1)) return false;

    auto* readback = openList(2);
    if (!readback) return false;
    const D3D12_RESOURCE_BARRIER before[] = {
        transition(color_.Get(), kShaderRead, D3D12_RESOURCE_STATE_COPY_DEST),
        transition(output_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
    };
    readback->ResourceBarrier(2, before);
    const auto outputSource = textureLocation(output_.Get());
    const auto outputDestination = bufferLocation(readback_.Get(), footprint_);
    readback->CopyTextureRegion(&outputDestination, 0, 0, 0, &outputSource, nullptr);
    const auto after = transition(output_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    readback->ResourceBarrier(1, &after);
    if (!execute(2) || !waitIdle()) return false;

    uint8_t* mapped = nullptr;
    // The last row is not padded to RowPitch, so rowPitch * height would overrun the buffer.
    const D3D12_RANGE readRange{0, size_t(stagingBytes_)};
    if (FAILED(readback_->Map(0, &readRange, reinterpret_cast<void**>(&mapped)))) return fail("readback map failed");
    for (uint32_t row = 0; row < height_; ++row)
        std::memcpy(out + row * rowBytes, mapped + footprint_.Offset + row * rowPitch, rowBytes);
    const D3D12_RANGE nothingWritten{0, 0};
    readback_->Unmap(0, &nothingWritten);
    return true;
}

NrSession::~NrSession()
{
    if (queue_ && fence_) waitIdle();
    uint64_t result = 0;
    uint32_t seh = 0;
    if (handle_) adapter_.snippetReleaseFeature(handle_, result, seh);
    if (evaluateParameters_) core_.destroyParameters(evaluateParameters_);
    if (createParameters_) core_.destroyParameters(createParameters_);
    if (snippetReady_) adapter_.snippetShutdown1(device_.Get(), result, seh);
    adapter_.restoreCallerCompatibility();
    adapter_.unload();
    core_.shutdown();
    if (upload_ && uploadData_) upload_->Unmap(0, nullptr);
    if (fenceEvent_) CloseHandle(fenceEvent_);
}

// A raw pointer on purpose: a static unique_ptr would tear NGX down inside
// DllMain at process exit, where waiting on the GPU or freeing modules is unsafe.
NrSession* gSession = nullptr;

void destroySession()
{
    delete gSession;
    gSession = nullptr;
}

} // namespace

extern "C" {

__declspec(dllexport) int vcn_create(uint32_t width, uint32_t height, const wchar_t* runtimeDir, const char* projectId,
                                     int performanceModel)
{
    destroySession();
    auto session = std::make_unique<NrSession>();
    if (!session->create(width, height, runtimeDir, projectId, performanceModel != 0)) return 0;
    gSession = session.release();
    return 1;
}

__declspec(dllexport) int vcn_process(const uint8_t* rgba, uint8_t* out, const VcnParams* params, int reset)
{
    return gSession && params && gSession->process(rgba, out, *params, reset != 0) ? 1 : 0;
}

__declspec(dllexport) void vcn_destroy() { destroySession(); }

__declspec(dllexport) const char* vcn_last_error() { return veyra::log::lastError().c_str(); }

} // extern "C"
