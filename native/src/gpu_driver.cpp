// Optional CUDA driving from the native library. libcuda and libnvrtc are
// dlopen'd at runtime, so the library builds and runs without any CUDA
// dependency; the GPU entry points simply report unavailability. The driver
// retains the device's primary context (the same one CuPy's runtime API
// uses) and launches on the legacy default stream, so device pointers taken
// from CuPy arrays are valid here and ordering with CuPy-issued work is
// automatic.
//
// The ROCm backend drives AMD GPUs through the same table: libamdhip64 and
// libhiprtc fill the CudaApi slots (see load_hip_apis), and hipRTC compiles
// the CUDA corpus behind flyweight_hip_prelude.hpp.
#include "flyweight_gpu_driver.h"

#include <flyweight_backend.hpp>
#include <flyweight_cpu_backend.hpp>
#include <flyweight_hip_prelude.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUdeviceptr = unsigned long long;

using nvrtcResult = int;
using nvrtcProgram = void*;
using cublasStatus_t = int;
using cublasHandle_t = void*;
using cudaDataType_t = int;
using cublasComputeType_t = int;
using cublasOperation_t = int;
using cublasGemmAlgo_t = int;
using cublasLtHandle_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;
struct CublasLtMatmulAlgo { std::uint64_t data[8]; };
struct CublasLtHeuristicResult {
    CublasLtMatmulAlgo algo;
    size_t workspace_size;
    cublasStatus_t state;
    float waves_count;
    int reserved[4];
};

struct CudaApi {
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    // Optional: the driver's CUDA version, to decide PTX versus cubin.
    CUresult (*cuDriverGetVersion)(int*) = nullptr;
    // Optional: names a driver result in the compile log (a PTX the driver
    // is too old to load is the common one).
    CUresult (*cuGetErrorName)(CUresult, const char**) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuModuleLoadDataEx)(
        CUmodule*, const void*, unsigned int, int*, void**
    ) = nullptr;
    CUresult (*cuModuleGetFunction)(
        CUfunction*, CUmodule, const char*
    ) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;
    // Optional: only needed by kernels asking for more than 48 KB of dynamic
    // shared memory (the double-buffered MMQ). Missing on no driver this
    // runtime supports, but a null here degrades to a launch error, not a
    // load failure.
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    // Optional: memory mapped into reserved ranges (CUDA 10.2+; ROCm leaves
    // them null). See flyweight_gpu_page_bytes.
    CUresult (*cuMemGetAllocationGranularity)(size_t*, const void*, int) = nullptr;
    CUresult (*cuMemAddressReserve)(
        CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemCreate)(
        unsigned long long*, size_t, const void*, unsigned long long) = nullptr;
    CUresult (*cuMemRelease)(unsigned long long) = nullptr;
    CUresult (*cuMemMap)(
        CUdeviceptr, size_t, size_t, unsigned long long, unsigned long long) = nullptr;
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const void*, size_t) = nullptr;
    // Optional: null where the driver does not say.
    CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (*cuMemHostRegister)(void*, size_t, unsigned int) = nullptr;
    CUresult (*cuMemHostUnregister)(void*) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventQuery)(CUevent) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, void**) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(
        void**, void*, unsigned long long
    ) = nullptr;
    CUresult (*cuGraphLaunch)(void*, CUstream) = nullptr;
    CUresult (*cuGraphDestroy)(void*) = nullptr;
    CUresult (*cuGraphExecDestroy)(void*) = nullptr;

    nvrtcResult (*nvrtcCreateProgram)(
        nvrtcProgram*, const char*, const char*, int, const char* const*,
        const char* const*
    ) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(
        nvrtcProgram, int, const char* const*
    ) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    // Optional (CUDA 11.1+): SASS for the exact device instead of PTX. A cubin
    // loads on any driver of the toolkit's CUDA major, where PTX needs a
    // driver at least as new as the toolkit that wrote it.
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;
    // Optional (CUDA 11.2+): which architectures this NVRTC can target. A
    // toolkit older than the GPU (a 12.6 NVRTC on a Blackwell card) knows
    // neither sm_120 nor compute_120 and rejects both as an invalid option.
    nvrtcResult (*nvrtcGetNumSupportedArchs)(int*) = nullptr;
    nvrtcResult (*nvrtcGetSupportedArchs)(int*) = nullptr;
    nvrtcResult (*nvrtcVersion)(int*, int*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    // Optional: names the result code when a compile fails without a
    // diagnostic in the log (a missing nvrtc-builtins DLL, an unsupported
    // architecture), which every NVRTC since 7.0 exports.
    const char* (*nvrtcGetErrorString)(nvrtcResult) = nullptr;

    bool loaded = false;
};

CudaApi g_api;
struct CublasApi {
    cublasStatus_t (*create)(cublasHandle_t*) = nullptr;
    cublasStatus_t (*destroy)(cublasHandle_t) = nullptr;
    cublasStatus_t (*set_stream)(cublasHandle_t, CUstream) = nullptr;
    cublasStatus_t (*gemm_strided_batched_ex)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const void*, const void*, cudaDataType_t, int,
        long long, const void*, cudaDataType_t, int, long long,
        const void*, void*, cudaDataType_t, int, long long, int,
        cublasComputeType_t, cublasGemmAlgo_t
    ) = nullptr;
    void* library = nullptr;
    bool attempted = false;
};
CublasApi g_cublas;
cublasHandle_t g_cublas_handle = nullptr;
struct CublasLtApi {
    cublasStatus_t (*create)(cublasLtHandle_t*) = nullptr;
    cublasStatus_t (*destroy)(cublasLtHandle_t) = nullptr;
    cublasStatus_t (*matmul_desc_create)(
        cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) = nullptr;
    cublasStatus_t (*matmul_desc_destroy)(cublasLtMatmulDesc_t) = nullptr;
    cublasStatus_t (*matmul_desc_set)(
        cublasLtMatmulDesc_t, int, const void*, size_t) = nullptr;
    cublasStatus_t (*layout_create)(
        cublasLtMatrixLayout_t*, cudaDataType_t, std::uint64_t,
        std::uint64_t, std::int64_t) = nullptr;
    cublasStatus_t (*layout_destroy)(cublasLtMatrixLayout_t) = nullptr;
    cublasStatus_t (*preference_create)(cublasLtMatmulPreference_t*) = nullptr;
    cublasStatus_t (*preference_destroy)(cublasLtMatmulPreference_t) = nullptr;
    cublasStatus_t (*preference_set)(
        cublasLtMatmulPreference_t, int, const void*, size_t) = nullptr;
    cublasStatus_t (*heuristic)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, CublasLtHeuristicResult*, int*) = nullptr;
    cublasStatus_t (*matmul)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        const void*, cublasLtMatrixLayout_t, const void*,
        const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
        const CublasLtMatmulAlgo*, void*, size_t, CUstream) = nullptr;
    void* library = nullptr;
    bool attempted = false;
};
CublasLtApi g_cublas_lt;
cublasLtHandle_t g_cublas_lt_handle = nullptr;
struct Nvfp4Scratch {
    CUdeviceptr weight_values = 0, weight_scales = 0;
    CUdeviceptr input_values = 0, input_scales = 0;
    CUdeviceptr projected = 0, expert_pointers = 0, activated = 0;
    size_t weight_values_bytes = 0, weight_scales_bytes = 0;
    size_t input_values_bytes = 0, input_scales_bytes = 0;
    size_t projected_bytes = 0, expert_pointers_bytes = 0, activated_bytes = 0;
    CUstream stream = nullptr;
    // Orders cross-stream reuse of this single-buffered scratch without a
    // host synchronization; see nvfp4_scratch_switch_stream.
    CUevent handoff = nullptr;
};
Nvfp4Scratch g_nvfp4_scratch;
struct Nvfp4LtPlan {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr, d_layout = nullptr;
    CublasLtMatmulAlgo algo{};
};
std::unordered_map<std::uint64_t, Nvfp4LtPlan> g_nvfp4_plans;
// Dense weight matrices repacked into cuBLASLt's NVFP4 layout, keyed by their
// (stable) arena address; see flyweight_gpu_nvfp4_matmul_cublas_cached.
struct Nvfp4DenseRepack {
    CUdeviceptr values = 0;
    CUdeviceptr scales = 0;
};
std::unordered_map<std::uint64_t, Nvfp4DenseRepack> g_nvfp4_dense_repacks;
// Matrices whose copy did not fit in video memory. Remembered so a matrix
// keeps its path, and with it its rounding, for the life of the runtime.
std::unordered_set<std::uint64_t> g_nvfp4_dense_refused;
// Video memory the copies leave free for what is allocated after them.
constexpr std::uint64_t kNvfp4DenseRepackMargin = 512ull << 20;
bool g_nvfp4_validation_done = false;
struct Nvfp4MoeProfile {
    CUevent events[9]{};
    bool initialized = false;
    std::uint64_t calls = 0;
    double milliseconds[8]{};
};
Nvfp4MoeProfile g_nvfp4_moe_profile;
std::mutex g_cublas_mutex;
CUcontext g_context = nullptr;
CUmodule g_module = nullptr;
CUstream g_stream = nullptr;

constexpr int kAttributeComputeMajor = 75;
constexpr int kAttributeComputeMinor = 76;
constexpr int kAttributeTccDriver = 35;
constexpr unsigned int kThreadsPerBlock = 256;

// 1 when the device runs under Windows' WDDM driver model, where every kernel
// launch pays an OS-scheduler submission. Decode-path code keys graph capture
// and command-buffer flush heuristics off this. Cached by flyweight_gpu_init.
int g_wddm = 0;
// Device whose primary context g_context holds; -1 until flyweight_gpu_init.
int g_device = -1;

// The driver API's current context is per thread. Every entry point that
// touches the driver binds it here, once per thread, so a call from a thread
// that never ran flyweight_gpu_init (the engine thread, a background
// registration worker) does not fail with CUDA_ERROR_INVALID_CONTEXT -- and
// so a call before the driver was loaded returns an error instead of jumping
// through a null API pointer.
bool driver_ready() {
    if (!g_api.loaded || g_context == nullptr) return false;
    static thread_local CUcontext bound = nullptr;
    if (bound != g_context) {
        if (g_api.cuCtxSetCurrent(g_context) != 0) return false;
        bound = g_context;
    }
    return true;
}

struct Kernels {
    CUfunction rms_norm = nullptr;
    CUfunction q4_matvec = nullptr;
    CUfunction bf16_matvec = nullptr;
    CUfunction delta_conv = nullptr;
    CUfunction delta_conv_step = nullptr;
    CUfunction delta_recurrent = nullptr;
    CUfunction scaled_add = nullptr;
    CUfunction q4_batched = nullptr;
    CUfunction q4_silu = nullptr;
    CUfunction q4_weighted = nullptr;
    CUfunction attention = nullptr;
    CUfunction kv_append = nullptr;
    CUfunction q8_matvec_transposed = nullptr;
    CUfunction route_topk = nullptr;
    CUfunction sampling_block_topk_logits = nullptr;
    CUfunction sampling_block_topk_pairs = nullptr;
    CUfunction q5_grouped_swiglu = nullptr;
    CUfunction q4k_grouped_swiglu = nullptr;
    CUfunction q4k_grouped_accumulate = nullptr;
    CUfunction q5k_grouped_accumulate = nullptr;
    CUfunction q6_grouped_accumulate = nullptr;
    CUfunction q8_grouped_accumulate = nullptr;
    CUfunction nvfp4_grouped_swiglu = nullptr;
    CUfunction nvfp4_grouped_accumulate = nullptr;
    CUfunction nvfp4_grouped_swiglu_tiled = nullptr;
    CUfunction nvfp4_grouped_accumulate_tiled = nullptr;
};

Kernels g_kernels;
std::unordered_map<std::string, CUfunction> g_functions;
// Whether g_functions holds the CPU backend's sentinel handles. A GPU compile
// after a CPU one must drop them: it only re-registers the names on its lists,
// and a kernel it would resolve lazily (flyweight_gpu_launch_named) otherwise
// finds the stale CPU handle and runs on the host against device pointers.
bool g_functions_hold_cpu = false;

template <typename T>
bool load_symbol(void* library, const char* name, T& target) {
#if defined(_WIN32)
    target = reinterpret_cast<T>(
        GetProcAddress(static_cast<HMODULE>(library), name));
    return target != nullptr;
#else
    target = reinterpret_cast<T>(dlsym(library, name));
    return target != nullptr;
#endif
}

void close_dynlib(void* library) {
    if (library == nullptr) return;
#if defined(_WIN32)
    FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
    dlclose(library);
#endif
}

void* dynsym(void* library, const char* name) {
    if (library == nullptr) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(
        GetProcAddress(reinterpret_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

// Lowest compute capability among the driver's GPUs, as major*10+minor.
// Mixed cards pick the oldest one: CUDA 12 still compiles for newer GPUs,
// while CUDA 13 cannot target anything below Turing.
int lowest_cuda_arch(void* cuda) {
    auto cu_init = reinterpret_cast<CUresult (*)(unsigned int)>(dynsym(cuda, "cuInit"));
    auto cu_count = reinterpret_cast<CUresult (*)(int*)>(dynsym(cuda, "cuDeviceGetCount"));
    auto cu_attr = reinterpret_cast<CUresult (*)(int*, int, CUdevice)>(
        dynsym(cuda, "cuDeviceGetAttribute"));
    if (cu_init == nullptr || cu_count == nullptr || cu_attr == nullptr) return -1;
    if (cu_init(0) != 0) return -1;
    int count = 0;
    if (cu_count(&count) != 0 || count <= 0) return -1;
    int lowest = 0;
    for (int index = 0; index < count; ++index) {
        int major = 0;
        int minor = 0;
        if (cu_attr(&major, kAttributeComputeMajor, index) != 0) continue;
        if (cu_attr(&minor, kAttributeComputeMinor, index) != 0) continue;
        const int arch = major * 10 + minor;
        if (arch > 0 && (lowest == 0 || arch < lowest)) lowest = arch;
    }
    return lowest > 0 ? lowest : -1;
}

bool nvrtc_supports_arch(void* nvrtc, int arch) {
    if (arch <= 0) return true;
    auto count_fn = reinterpret_cast<nvrtcResult (*)(int*)>(
        dynsym(nvrtc, "nvrtcGetNumSupportedArchs"));
    auto list_fn = reinterpret_cast<nvrtcResult (*)(int*)>(
        dynsym(nvrtc, "nvrtcGetSupportedArchs"));
    // CUDA 11.1 and older have no arch list; keep them rather than refuse.
    if (count_fn == nullptr || list_fn == nullptr) return true;
    int count = 0;
    if (count_fn(&count) != 0 || count <= 0) return true;
    std::vector<int> supported(static_cast<size_t>(count), 0);
    if (list_fn(supported.data()) != 0) return true;
    for (const int candidate : supported)
        if (candidate == arch) return true;
    return false;
}

void* open_dynlib(const std::string& path) {
    if (path.empty()) return nullptr;
#if defined(_WIN32)
    const int length = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (length <= 1) return nullptr;
    std::wstring wide(static_cast<size_t>(length - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), length);
    return reinterpret_cast<void*>(LoadLibraryExW(
        wide.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR));
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
#endif
}

void append_nvrtc_dir(std::vector<std::string>& candidates, const std::string& dir) {
    if (dir.empty()) return;
#if defined(_WIN32)
    const char* names[] = {
        "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll",
        "nvrtc64_111_0.dll", "nvrtc64_110_0.dll",
    };
    for (const char* name : names) candidates.push_back(dir + "\\" + name);
#else
    const char* names[] = {
        "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so",
    };
    for (const char* name : names) candidates.push_back(dir + "/" + name);
#endif
}

void append_private_cuda_nvrtc(std::vector<std::string>& candidates) {
#if defined(_WIN32)
    wchar_t base[4096];
    const DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", base, 4096);
    if (length == 0 || length >= 4096) return;
    const std::wstring root = std::wstring(base) + L"\\Flyweight";
    for (const wchar_t* major : {L"12", L"13"}) {
        const std::wstring bin = root + L"\\cuda-" + major + L"\\bin";
        AddDllDirectory(bin.c_str());
        AddDllDirectory((bin + L"\\x64").c_str());
        char utf8[4096];
        const int written = WideCharToMultiByte(
            CP_UTF8, 0, bin.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        if (written > 1) {
            append_nvrtc_dir(candidates, utf8);
            append_nvrtc_dir(candidates, std::string(utf8) + "\\x64");
        }
    }
#else
    const char* xdg = std::getenv("XDG_DATA_HOME");
    const char* home = std::getenv("HOME");
    std::string root;
    if (xdg != nullptr && *xdg != '\0') root = std::string(xdg) + "/flyweight";
    else if (home != nullptr && *home != '\0') root = std::string(home) + "/.local/share/flyweight";
    else return;
    append_nvrtc_dir(candidates, root + "/cuda-12/lib64");
    append_nvrtc_dir(candidates, root + "/cuda-13/lib64");
#endif
}

void* pick_nvrtc(void* cuda, const std::vector<std::string>& candidates) {
    const int arch = lowest_cuda_arch(cuda);
    void* fallback = nullptr;
    std::vector<void*> opened;
    for (const std::string& candidate : candidates) {
        void* handle = nullptr;
#if defined(_WIN32)
        if (candidate.find('\\') == std::string::npos && candidate.find('/') == std::string::npos) {
            const int length = MultiByteToWideChar(
                CP_UTF8, 0, candidate.c_str(), -1, nullptr, 0);
            if (length > 1) {
                std::wstring wide(static_cast<size_t>(length - 1), L'\0');
                MultiByteToWideChar(CP_UTF8, 0, candidate.c_str(), -1, wide.data(), length);
                handle = reinterpret_cast<void*>(LoadLibraryW(wide.c_str()));
            }
        } else {
            handle = open_dynlib(candidate);
        }
#else
        handle = open_dynlib(candidate);
#endif
        if (handle == nullptr) continue;
        opened.push_back(handle);
        if (fallback == nullptr) fallback = handle;
        if (nvrtc_supports_arch(handle, arch)) {
            for (void* other : opened)
                if (other != handle) close_dynlib(other);
            return handle;
        }
    }
    for (void* other : opened)
        if (other != fallback) close_dynlib(other);
    return fallback;
}

#if defined(_WIN32)
// NVRTC ships with the CUDA Toolkit (not the driver), so its bin directory is
// usually absent from the default DLL search path. CUDA_PATH is tried first,
// then Flyweight's private install, then bare DLL names. A library that cannot
// target this GPU is skipped so a CUDA 13 toolkit does not hide CUDA 12.
void* win_load_nvrtc(void* cuda) {
    const wchar_t* names[] = {
        L"nvrtc64_130_0.dll", L"nvrtc64_120_0.dll", L"nvrtc64_112_0.dll",
        L"nvrtc64_111_0.dll", L"nvrtc64_110_0.dll",
    };
    std::vector<std::string> candidates;
    wchar_t base[4096];
    DWORD length = GetEnvironmentVariableW(L"CUDA_PATH", base, 4096);
    if (length > 0 && length < 4096) {
        // nvrtc lazily LoadLibrary's its companion nvrtc-builtins64_*.dll by bare
        // name at compile time. Python calls SetDefaultDllDirectories, dropping
        // PATH from the search, so register the toolkit bin directories as user
        // search dirs (searched under LOAD_LIBRARY_SEARCH_USER_DIRS) to make the
        // builtins resolvable.
        const wchar_t* subdirs[] = {L"\\bin\\x64", L"\\bin"};
        for (const wchar_t* subdir : subdirs)
            AddDllDirectory((std::wstring(base) + subdir).c_str());
        char utf8[4096];
        const int written = WideCharToMultiByte(
            CP_UTF8, 0, base, -1, utf8, sizeof(utf8), nullptr, nullptr);
        if (written > 1) {
            append_nvrtc_dir(candidates, std::string(utf8) + "\\bin\\x64");
            append_nvrtc_dir(candidates, std::string(utf8) + "\\bin");
        }
    }
    append_private_cuda_nvrtc(candidates);
    for (const wchar_t* name : names) {
        char utf8[64];
        const int written = WideCharToMultiByte(
            CP_UTF8, 0, name, -1, utf8, sizeof(utf8), nullptr, nullptr);
        if (written > 1) candidates.emplace_back(utf8);
    }
    return pick_nvrtc(cuda, candidates);
}
#endif

bool load_cuda_apis() {
    void* cuda = nullptr;
    void* nvrtc = nullptr;
#if defined(_WIN32)
    cuda = reinterpret_cast<void*>(LoadLibraryW(L"nvcuda.dll"));
    nvrtc = win_load_nvrtc(cuda);
#else
    cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (cuda == nullptr) {
        cuda = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
    }
    // Runtime-only installs (the distro `cuda-nvrtc-12-x` packages and the
    // `nvidia-cuda-nvrtc-cu12` wheel) ship only the versioned soname; the
    // bare `libnvrtc.so` symlink is a -dev package artifact. CUDA_PATH is
    // tried first so Flyweight's private install wins, then the private
    // folders themselves, then the versioned names on the loader path. A
    // library that cannot target this GPU is skipped: CUDA 13 dropped
    // Maxwell, Pascal and Volta, and a newer soname must not hide CUDA 12.
    {
        std::vector<std::string> candidates;
        const char* roots[] = {std::getenv("CUDA_PATH"), std::getenv("CUDA_HOME")};
        for (const char* root : roots) {
            if (root == nullptr || *root == '\0') continue;
            append_nvrtc_dir(candidates, std::string(root) + "/lib64");
        }
        append_private_cuda_nvrtc(candidates);
        const char* names[] = {
            "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so",
        };
        for (const char* name : names) candidates.emplace_back(name);
        nvrtc = pick_nvrtc(cuda, candidates);
    }
#endif
    if (cuda == nullptr || nvrtc == nullptr) {
        // Say which half is missing: "GPU unavailable" with a working driver
        // is otherwise indistinguishable from a machine without one.
        static bool reported = false;
        if (!reported) {
            reported = true;
            std::fprintf(stderr,
                "[flyweight] CUDA disabled: %s not found\n",
                cuda == nullptr ? "the NVIDIA driver library (libcuda)"
                                : "the NVRTC library (libnvrtc, CUDA toolkit or "
                                  "nvidia-cuda-nvrtc wheel)");
        }
#if !defined(_WIN32)
        if (cuda != nullptr) dlclose(cuda);
        if (nvrtc != nullptr) dlclose(nvrtc);
#endif
        return false;
    }
    bool ok = true;
    ok &= load_symbol(cuda, "cuInit", g_api.cuInit);
    load_symbol(cuda, "cuDeviceGetCount", g_api.cuDeviceGetCount);
    load_symbol(cuda, "cuDriverGetVersion", g_api.cuDriverGetVersion);
    load_symbol(cuda, "cuGetErrorName", g_api.cuGetErrorName);
    ok &= load_symbol(
        cuda, "cuDevicePrimaryCtxRetain", g_api.cuDevicePrimaryCtxRetain
    );
    ok &= load_symbol(cuda, "cuCtxSetCurrent", g_api.cuCtxSetCurrent);
    ok &= load_symbol(
        cuda, "cuDeviceGetAttribute", g_api.cuDeviceGetAttribute
    );
    ok &= load_symbol(cuda, "cuModuleLoadDataEx", g_api.cuModuleLoadDataEx);
    ok &= load_symbol(cuda, "cuModuleGetFunction", g_api.cuModuleGetFunction);
    ok &= load_symbol(cuda, "cuLaunchKernel", g_api.cuLaunchKernel);
    load_symbol(cuda, "cuFuncSetAttribute", g_api.cuFuncSetAttribute);
    ok &= load_symbol(cuda, "cuMemcpyDtoH_v2", g_api.cuMemcpyDtoH);
    ok &= load_symbol(cuda, "cuMemcpyHtoD_v2", g_api.cuMemcpyHtoD);
    ok &= load_symbol(cuda, "cuMemcpyDtoHAsync_v2", g_api.cuMemcpyDtoHAsync);
    ok &= load_symbol(cuda, "cuMemcpyHtoDAsync_v2", g_api.cuMemcpyHtoDAsync);
    ok &= load_symbol(cuda, "cuMemcpyDtoDAsync_v2", g_api.cuMemcpyDtoDAsync);
    ok &= load_symbol(cuda, "cuMemAlloc_v2", g_api.cuMemAlloc);
    ok &= load_symbol(cuda, "cuMemFree_v2", g_api.cuMemFree);
    load_symbol(cuda, "cuMemGetAllocationGranularity", g_api.cuMemGetAllocationGranularity);
    load_symbol(cuda, "cuMemAddressReserve", g_api.cuMemAddressReserve);
    load_symbol(cuda, "cuMemAddressFree", g_api.cuMemAddressFree);
    load_symbol(cuda, "cuMemCreate", g_api.cuMemCreate);
    load_symbol(cuda, "cuMemRelease", g_api.cuMemRelease);
    load_symbol(cuda, "cuMemMap", g_api.cuMemMap);
    load_symbol(cuda, "cuMemUnmap", g_api.cuMemUnmap);
    load_symbol(cuda, "cuMemSetAccess", g_api.cuMemSetAccess);
    load_symbol(cuda, "cuMemGetInfo_v2", g_api.cuMemGetInfo);
    ok &= load_symbol(cuda, "cuMemHostAlloc", g_api.cuMemHostAlloc);
    ok &= load_symbol(cuda, "cuMemFreeHost", g_api.cuMemFreeHost);
    load_symbol(cuda, "cuMemHostGetDevicePointer_v2", g_api.cuMemHostGetDevicePointer);
    // Optional: DMA page-ins straight from a registered mmap (not fatal if absent).
    load_symbol(cuda, "cuMemHostRegister_v2", g_api.cuMemHostRegister);
    load_symbol(cuda, "cuMemHostUnregister", g_api.cuMemHostUnregister);
    ok &= load_symbol(cuda, "cuMemsetD8Async", g_api.cuMemsetD8Async);
    ok &= load_symbol(cuda, "cuStreamSynchronize", g_api.cuStreamSynchronize);
    // Optional: WDDM command-buffer nudge (not fatal if absent).
    load_symbol(cuda, "cuStreamQuery", g_api.cuStreamQuery);
    ok &= load_symbol(cuda, "cuStreamCreate", g_api.cuStreamCreate);
    ok &= load_symbol(cuda, "cuStreamDestroy_v2", g_api.cuStreamDestroy);
    ok &= load_symbol(cuda, "cuEventCreate", g_api.cuEventCreate);
    ok &= load_symbol(cuda, "cuEventRecord", g_api.cuEventRecord);
    ok &= load_symbol(cuda, "cuStreamWaitEvent", g_api.cuStreamWaitEvent);
    ok &= load_symbol(cuda, "cuEventSynchronize", g_api.cuEventSynchronize);
    load_symbol(cuda, "cuEventQuery", g_api.cuEventQuery);
    ok &= load_symbol(cuda, "cuEventDestroy_v2", g_api.cuEventDestroy);
    ok &= load_symbol(cuda, "cuEventElapsedTime", g_api.cuEventElapsedTime);
    ok &= load_symbol(
        cuda, "cuStreamBeginCapture_v2", g_api.cuStreamBeginCapture
    );
    ok &= load_symbol(cuda, "cuStreamEndCapture", g_api.cuStreamEndCapture);
    ok &= load_symbol(
        cuda, "cuGraphInstantiateWithFlags", g_api.cuGraphInstantiateWithFlags
    );
    ok &= load_symbol(cuda, "cuGraphLaunch", g_api.cuGraphLaunch);
    ok &= load_symbol(cuda, "cuGraphDestroy", g_api.cuGraphDestroy);
    ok &= load_symbol(cuda, "cuGraphExecDestroy", g_api.cuGraphExecDestroy);
    ok &= load_symbol(nvrtc, "nvrtcCreateProgram", g_api.nvrtcCreateProgram);
    ok &= load_symbol(nvrtc, "nvrtcCompileProgram", g_api.nvrtcCompileProgram);
    ok &= load_symbol(nvrtc, "nvrtcGetPTXSize", g_api.nvrtcGetPTXSize);
    ok &= load_symbol(nvrtc, "nvrtcGetPTX", g_api.nvrtcGetPTX);
    ok &= load_symbol(
        nvrtc, "nvrtcGetProgramLogSize", g_api.nvrtcGetProgramLogSize
    );
    ok &= load_symbol(nvrtc, "nvrtcGetProgramLog", g_api.nvrtcGetProgramLog);
    ok &= load_symbol(nvrtc, "nvrtcDestroyProgram", g_api.nvrtcDestroyProgram);
    load_symbol(nvrtc, "nvrtcGetErrorString", g_api.nvrtcGetErrorString);
    load_symbol(nvrtc, "nvrtcGetCUBINSize", g_api.nvrtcGetCUBINSize);
    load_symbol(nvrtc, "nvrtcGetCUBIN", g_api.nvrtcGetCUBIN);
    load_symbol(nvrtc, "nvrtcGetNumSupportedArchs", g_api.nvrtcGetNumSupportedArchs);
    load_symbol(nvrtc, "nvrtcGetSupportedArchs", g_api.nvrtcGetSupportedArchs);
    load_symbol(nvrtc, "nvrtcVersion", g_api.nvrtcVersion);
    g_api.loaded = ok;
    return ok;
}

// --- ROCm -------------------------------------------------------------------
//
// HIP's module API mirrors the CUDA driver API call for call, so the ROCm
// backend is the same CudaApi table filled from libamdhip64 and libhiprtc.
// Entries whose signatures match (streams, events, graphs, modules, launch,
// pinned memory) are the HIP functions themselves; HIP's error codes, stream,
// event, capture and host-register flags share CUDA's values for everything
// this file passes. The rest -- device addresses typed as pointers, the
// context, device attributes -- go through the adapters below.

struct HipApi {
    CUresult (*hipSetDevice)(int) = nullptr;
    CUresult (*hipDeviceGetAttribute)(int*, int, int) = nullptr;
    // The ABI-versioned properties entry point (ROCm 6+), read only for
    // gcnArchName; see hip_arch_name.
    CUresult (*hipGetDevicePropertiesR0600)(void*, int) = nullptr;
    const char* (*hipGetErrorName)(CUresult) = nullptr;
    CUresult (*hipMalloc)(void**, size_t) = nullptr;
    CUresult (*hipFree)(void*) = nullptr;
    CUresult (*hipMemcpyDtoH)(void*, void*, size_t) = nullptr;
    CUresult (*hipMemcpyHtoD)(void*, const void*, size_t) = nullptr;
    CUresult (*hipMemcpyDtoHAsync)(void*, void*, size_t, CUstream) = nullptr;
    CUresult (*hipMemcpyHtoDAsync)(void*, const void*, size_t, CUstream) = nullptr;
    CUresult (*hipMemcpyDtoDAsync)(void*, void*, size_t, CUstream) = nullptr;
    CUresult (*hipMemsetD8Async)(void*, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
};
HipApi g_hip;

// Which library set g_api holds: kFlyweightBackendCuda or
// kFlyweightBackendRocm, -1 before the first successful load.
int g_api_backend = -1;

bool platform_is_hip() { return g_api_backend == kFlyweightBackendRocm; }

void* as_pointer(CUdeviceptr address) {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
}

// hipDeviceAttribute_t values (ROCm 6/7 hip_runtime_api.h).
constexpr int kHipAttributeComputeMajor = 23;
constexpr int kHipAttributeComputeMinor = 61;
constexpr int kHipAttributeWarpSize = 87;
// Offset of gcnArchName[256] in hipDeviceProp_tR0600, whose 1472-byte
// layout is fixed by the versioned symbol name.
constexpr size_t kHipPropertiesGcnArchName = 1160;
constexpr size_t kHipPropertiesSize = 1472;

// "gfx1030", or "gfx90a:sramecc+:xnack-" with target features, as hipRTC's
// --offload-arch wants it. Empty when the runtime cannot say.
std::string hip_arch_name(int device) {
    if (g_hip.hipGetDevicePropertiesR0600 == nullptr) return {};
    // Generous slack beyond the known size, in case a later runtime writes
    // more than the R0600 layout promises.
    std::vector<char> properties(kHipPropertiesSize + 4096, '\0');
    if (g_hip.hipGetDevicePropertiesR0600(properties.data(), device) != 0) return {};
    const char* name = properties.data() + kHipPropertiesGcnArchName;
    return std::string(name, strnlen(name, 256));
}

bool load_hip_apis() {
#if defined(_WIN32)
    // The HIP SDK for Windows ships these as amdhip64_N.dll and hiprtcNNNN.dll;
    // untested, so the backend is Linux-only for now.
    return false;
#else
    void* hip = nullptr;
    void* hiprtc = nullptr;
    for (const char* name : {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"}) {
        hip = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
        if (hip != nullptr) break;
    }
    for (const char* name : {"libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"}) {
        hiprtc = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
        if (hiprtc != nullptr) break;
    }
    // A ROCm install outside the loader path: /opt/rocm is where every
    // distribution and AMD's own packages put it.
    const char* root = std::getenv("ROCM_PATH");
    const std::string lib_dir = std::string(root && *root ? root : "/opt/rocm") + "/lib/";
    if (hip == nullptr) hip = dlopen((lib_dir + "libamdhip64.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (hiprtc == nullptr) hiprtc = dlopen((lib_dir + "libhiprtc.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (hip == nullptr || hiprtc == nullptr) {
        static bool reported = false;
        if (!reported) {
            reported = true;
            std::fprintf(stderr, "[flyweight] ROCm disabled: %s not found\n",
                hip == nullptr ? "the HIP runtime library (libamdhip64)"
                               : "the hipRTC library (libhiprtc)");
        }
        if (hip != nullptr) dlclose(hip);
        if (hiprtc != nullptr) dlclose(hiprtc);
        return false;
    }
    bool ok = true;
    ok &= load_symbol(hip, "hipSetDevice", g_hip.hipSetDevice);
    ok &= load_symbol(hip, "hipDeviceGetAttribute", g_hip.hipDeviceGetAttribute);
    load_symbol(hip, "hipGetDevicePropertiesR0600", g_hip.hipGetDevicePropertiesR0600);
    load_symbol(hip, "hipGetErrorName", g_hip.hipGetErrorName);
    ok &= load_symbol(hip, "hipMalloc", g_hip.hipMalloc);
    ok &= load_symbol(hip, "hipFree", g_hip.hipFree);
    ok &= load_symbol(hip, "hipMemcpyDtoH", g_hip.hipMemcpyDtoH);
    ok &= load_symbol(hip, "hipMemcpyHtoD", g_hip.hipMemcpyHtoD);
    ok &= load_symbol(hip, "hipMemcpyDtoHAsync", g_hip.hipMemcpyDtoHAsync);
    ok &= load_symbol(hip, "hipMemcpyHtoDAsync", g_hip.hipMemcpyHtoDAsync);
    ok &= load_symbol(hip, "hipMemcpyDtoDAsync", g_hip.hipMemcpyDtoDAsync);
    ok &= load_symbol(hip, "hipMemsetD8Async", g_hip.hipMemsetD8Async);
    load_symbol(hip, "hipMemGetInfo", g_hip.hipMemGetInfo);

    ok &= load_symbol(hip, "hipInit", g_api.cuInit);
    load_symbol(hip, "hipGetDeviceCount", g_api.cuDeviceGetCount);
    load_symbol(hip, "hipDriverGetVersion", g_api.cuDriverGetVersion);
    ok &= load_symbol(hip, "hipModuleLoadDataEx", g_api.cuModuleLoadDataEx);
    ok &= load_symbol(hip, "hipModuleGetFunction", g_api.cuModuleGetFunction);
    ok &= load_symbol(hip, "hipModuleLaunchKernel", g_api.cuLaunchKernel);
    if (!load_symbol(hip, "hipHostMalloc", g_api.cuMemHostAlloc))
        ok &= load_symbol(hip, "hipHostAlloc", g_api.cuMemHostAlloc);
    ok &= load_symbol(hip, "hipHostFree", g_api.cuMemFreeHost);
    load_symbol(hip, "hipHostGetDevicePointer", g_api.cuMemHostGetDevicePointer);
    load_symbol(hip, "hipHostRegister", g_api.cuMemHostRegister);
    load_symbol(hip, "hipHostUnregister", g_api.cuMemHostUnregister);
    ok &= load_symbol(hip, "hipStreamSynchronize", g_api.cuStreamSynchronize);
    load_symbol(hip, "hipStreamQuery", g_api.cuStreamQuery);
    ok &= load_symbol(hip, "hipStreamCreateWithFlags", g_api.cuStreamCreate);
    ok &= load_symbol(hip, "hipStreamDestroy", g_api.cuStreamDestroy);
    ok &= load_symbol(hip, "hipEventCreateWithFlags", g_api.cuEventCreate);
    ok &= load_symbol(hip, "hipEventRecord", g_api.cuEventRecord);
    ok &= load_symbol(hip, "hipStreamWaitEvent", g_api.cuStreamWaitEvent);
    ok &= load_symbol(hip, "hipEventSynchronize", g_api.cuEventSynchronize);
    load_symbol(hip, "hipEventQuery", g_api.cuEventQuery);
    ok &= load_symbol(hip, "hipEventDestroy", g_api.cuEventDestroy);
    ok &= load_symbol(hip, "hipEventElapsedTime", g_api.cuEventElapsedTime);
    ok &= load_symbol(hip, "hipStreamBeginCapture", g_api.cuStreamBeginCapture);
    ok &= load_symbol(hip, "hipStreamEndCapture", g_api.cuStreamEndCapture);
    ok &= load_symbol(hip, "hipGraphInstantiateWithFlags", g_api.cuGraphInstantiateWithFlags);
    ok &= load_symbol(hip, "hipGraphLaunch", g_api.cuGraphLaunch);
    ok &= load_symbol(hip, "hipGraphDestroy", g_api.cuGraphDestroy);
    ok &= load_symbol(hip, "hipGraphExecDestroy", g_api.cuGraphExecDestroy);

    ok &= load_symbol(hiprtc, "hiprtcCreateProgram", g_api.nvrtcCreateProgram);
    ok &= load_symbol(hiprtc, "hiprtcCompileProgram", g_api.nvrtcCompileProgram);
    ok &= load_symbol(hiprtc, "hiprtcGetCodeSize", g_api.nvrtcGetPTXSize);
    ok &= load_symbol(hiprtc, "hiprtcGetCode", g_api.nvrtcGetPTX);
    ok &= load_symbol(hiprtc, "hiprtcGetProgramLogSize", g_api.nvrtcGetProgramLogSize);
    ok &= load_symbol(hiprtc, "hiprtcGetProgramLog", g_api.nvrtcGetProgramLog);
    ok &= load_symbol(hiprtc, "hiprtcDestroyProgram", g_api.nvrtcDestroyProgram);
    load_symbol(hiprtc, "hiprtcGetErrorString", g_api.nvrtcGetErrorString);
    load_symbol(hiprtc, "hiprtcVersion", g_api.nvrtcVersion);

    // HIP has no primary context to hand out beyond the one its runtime
    // keeps per device: the device ordinal stands in for the context (+1, so
    // it is never null) and binding it per thread is hipSetDevice.
    g_api.cuDevicePrimaryCtxRetain = [](CUcontext* context, CUdevice device) -> CUresult {
        const CUresult result = g_hip.hipSetDevice(device);
        if (result == 0)
            *context = reinterpret_cast<CUcontext>(static_cast<std::intptr_t>(device) + 1);
        return result;
    };
    g_api.cuCtxSetCurrent = [](CUcontext context) -> CUresult {
        return g_hip.hipSetDevice(
            static_cast<int>(reinterpret_cast<std::intptr_t>(context) - 1));
    };
    g_api.cuDeviceGetAttribute = [](int* value, int attribute, CUdevice device) -> CUresult {
        const int hip_attribute =
            attribute == kAttributeComputeMajor ? kHipAttributeComputeMajor
            : attribute == kAttributeComputeMinor ? kHipAttributeComputeMinor
            : -1;
        if (hip_attribute < 0) return 1;  // hipErrorInvalidValue
        return g_hip.hipDeviceGetAttribute(value, hip_attribute, device);
    };
    g_api.cuGetErrorName = [](CUresult result, const char** name) -> CUresult {
        *name = g_hip.hipGetErrorName ? g_hip.hipGetErrorName(result) : nullptr;
        return 0;
    };
    // RDNA has 64 KB of LDS per workgroup and no opt-in step for the part
    // above 48 KB; a request beyond the hardware fails at launch instead.
    g_api.cuFuncSetAttribute = [](CUfunction, int, int) -> CUresult { return 0; };
    g_api.cuMemAlloc = [](CUdeviceptr* address, size_t bytes) -> CUresult {
        void* pointer = nullptr;
        const CUresult result = g_hip.hipMalloc(&pointer, bytes);
        *address = reinterpret_cast<CUdeviceptr>(pointer);
        return result;
    };
    g_api.cuMemFree = [](CUdeviceptr address) -> CUresult {
        return g_hip.hipFree(as_pointer(address));
    };
    g_api.cuMemcpyDtoH = [](void* host, CUdeviceptr device, size_t bytes) -> CUresult {
        return g_hip.hipMemcpyDtoH(host, as_pointer(device), bytes);
    };
    g_api.cuMemcpyHtoD = [](CUdeviceptr device, const void* host, size_t bytes) -> CUresult {
        return g_hip.hipMemcpyHtoD(as_pointer(device), host, bytes);
    };
    g_api.cuMemcpyDtoHAsync = [](void* host, CUdeviceptr device, size_t bytes, CUstream stream) -> CUresult {
        return g_hip.hipMemcpyDtoHAsync(host, as_pointer(device), bytes, stream);
    };
    g_api.cuMemcpyHtoDAsync = [](CUdeviceptr device, const void* host, size_t bytes, CUstream stream) -> CUresult {
        return g_hip.hipMemcpyHtoDAsync(as_pointer(device), host, bytes, stream);
    };
    g_api.cuMemcpyDtoDAsync = [](CUdeviceptr target, CUdeviceptr source, size_t bytes, CUstream stream) -> CUresult {
        return g_hip.hipMemcpyDtoDAsync(as_pointer(target), as_pointer(source), bytes, stream);
    };
    g_api.cuMemsetD8Async = [](CUdeviceptr device, unsigned char value, size_t bytes, CUstream stream) -> CUresult {
        return g_hip.hipMemsetD8Async(as_pointer(device), value, bytes, stream);
    };
    g_api.loaded = ok;
    return ok;
#endif
}

// Loads the library set for the selected backend. The choice is made once a
// context exists; before that, a failed probe of one platform (auto mode
// asks CUDA first) leaves the table free for the other.
bool load_apis() {
    const int backend = flyweight_backend_active() == kFlyweightBackendRocm
        ? kFlyweightBackendRocm : kFlyweightBackendCuda;
    if (g_api.loaded && g_api_backend == backend) return true;
    if (g_context != nullptr) return false;
    g_api = CudaApi{};
    g_api_backend = -1;
    const bool ok = backend == kFlyweightBackendRocm ? load_hip_apis() : load_cuda_apis();
    if (ok) g_api_backend = backend;
    else g_api.loaded = false;
    return ok;
}

bool load_cublas() {
    if (g_cublas_handle != nullptr) return true;
    if (g_cublas.attempted) return false;
    // NVIDIA-only; every caller has a kernel path to fall back to.
    if (platform_is_hip()) return false;
    if (!driver_ready()) return false;
    g_cublas.attempted = true;
#if defined(_WIN32)
    const wchar_t* names[] = {
        L"cublas64_13.dll", L"cublas64_12.dll", L"cublas64_11.dll",
    };
    for (const wchar_t* name : names) {
        g_cublas.library = reinterpret_cast<void*>(LoadLibraryW(name));
        if (g_cublas.library != nullptr) break;
    }
#else
    const char* names[] = {
        "libcublas.so.13", "libcublas.so.12", "libcublas.so.11",
        "libcublas.so",
    };
    for (const char* name : names) {
        g_cublas.library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (g_cublas.library != nullptr) break;
    }
#endif
    if (g_cublas.library == nullptr) return false;
    bool ok = true;
    ok &= load_symbol(g_cublas.library, "cublasCreate_v2", g_cublas.create);
    ok &= load_symbol(g_cublas.library, "cublasDestroy_v2", g_cublas.destroy);
    ok &= load_symbol(
        g_cublas.library, "cublasSetStream_v2", g_cublas.set_stream
    );
    ok &= load_symbol(
        g_cublas.library, "cublasGemmStridedBatchedEx",
        g_cublas.gemm_strided_batched_ex
    );
    if (!ok || g_cublas.create(&g_cublas_handle) != 0) {
        g_cublas_handle = nullptr;
        return false;
    }
    return true;
}

bool load_cublas_lt() {
    if (g_cublas_lt_handle != nullptr) return true;
    if (g_cublas_lt.attempted) return false;
    // NVIDIA-only; every caller has a kernel path to fall back to.
    if (platform_is_hip()) return false;
    g_cublas_lt.attempted = true;
#if defined(_WIN32)
    const wchar_t* names[] = {
        L"cublasLt64_13.dll", L"cublasLt64_12.dll", L"cublasLt64_11.dll",
    };
    for (const wchar_t* name : names) {
        g_cublas_lt.library = reinterpret_cast<void*>(LoadLibraryW(name));
        if (g_cublas_lt.library != nullptr) break;
    }
    if (g_cublas_lt.library == nullptr) {
        wchar_t base[4096];
        const DWORD length = GetEnvironmentVariableW(L"CUDA_PATH", base, 4096);
        if (length > 0 && length < 4096) {
            for (const wchar_t* subdir : {L"\\bin\\x64\\", L"\\bin\\"}) {
                for (const wchar_t* name : names) {
                    const std::wstring path =
                        std::wstring(base) + subdir + name;
                    HMODULE handle = LoadLibraryExW(
                        path.c_str(), nullptr,
                        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
                    if (handle) {
                        g_cublas_lt.library =
                            reinterpret_cast<void*>(handle);
                        break;
                    }
                }
                if (g_cublas_lt.library != nullptr) break;
            }
        }
    }
#else
    const char* names[] = {
        "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11",
        "libcublasLt.so",
    };
    for (const char* name : names) {
        g_cublas_lt.library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (g_cublas_lt.library != nullptr) break;
    }
#endif
    if (g_cublas_lt.library == nullptr) return false;
    bool ok = true;
    ok &= load_symbol(g_cublas_lt.library, "cublasLtCreate", g_cublas_lt.create);
    ok &= load_symbol(g_cublas_lt.library, "cublasLtDestroy", g_cublas_lt.destroy);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulDescCreate",
        g_cublas_lt.matmul_desc_create);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulDescDestroy",
        g_cublas_lt.matmul_desc_destroy);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulDescSetAttribute",
        g_cublas_lt.matmul_desc_set);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatrixLayoutCreate",
        g_cublas_lt.layout_create);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatrixLayoutDestroy",
        g_cublas_lt.layout_destroy);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulPreferenceCreate",
        g_cublas_lt.preference_create);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulPreferenceDestroy",
        g_cublas_lt.preference_destroy);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulPreferenceSetAttribute",
        g_cublas_lt.preference_set);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmulAlgoGetHeuristic",
        g_cublas_lt.heuristic);
    ok &= load_symbol(
        g_cublas_lt.library, "cublasLtMatmul", g_cublas_lt.matmul);
    if (!ok || g_cublas_lt.create(&g_cublas_lt_handle) != 0) {
        g_cublas_lt_handle = nullptr;
        return false;
    }
    return true;
}

// Phase profiling under FLYWEIGHT_SEG_DEBUG: 0=start 1=mixer 2=route 3=copies
// 4=experts 5=writeback.
double g_phase_totals[6] = {};
std::chrono::steady_clock::time_point g_phase_last{};

void phase_mark(int phase) {
    static const bool enabled =
        std::getenv("FLYWEIGHT_SEG_DEBUG") != nullptr;
    if (!enabled) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (phase > 0) {
        g_phase_totals[phase] +=
            std::chrono::duration<double, std::milli>(now - g_phase_last).count();
    }
    g_phase_last = now;
}

int launch(
    CUfunction function,
    unsigned int grid_x,
    unsigned int grid_y,
    unsigned int block_x,
    void** args,
    unsigned int shared_bytes = 0,
    CUstream stream = nullptr
) {
    // Every wrapper in this file bottoms out here, so recognizing a CPU
    // sentinel is all it takes for the host backend to inherit the whole set --
    // including the hand-tuned grid geometry each wrapper computes.
    if (flyweight::is_cpu_function(function)) {
        const char* name = flyweight_cpu_kernel_name(
            flyweight::cpu_function_index(function));
        if (name == nullptr) return -1;
        return flyweight_cpu_launch_named(
            name, grid_x, grid_y, block_x, shared_bytes,
            reinterpret_cast<std::uint64_t>(stream), args);
    }
    if (!driver_ready()) return -1;
    // Above 48 KB a kernel must opt into its dynamic shared allocation, once
    // per function for the largest size it has been launched with.
    if (shared_bytes > 48u * 1024u) {
        static std::unordered_map<CUfunction, unsigned int> granted;
        auto& limit = granted[function];
        if (limit < shared_bytes) {
            constexpr int kMaxDynamicSharedSizeBytes = 8;  // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            if (g_api.cuFuncSetAttribute == nullptr
                || g_api.cuFuncSetAttribute(function, kMaxDynamicSharedSizeBytes,
                                            static_cast<int>(shared_bytes)) != 0)
                return -1;
            limit = shared_bytes;
        }
    }
    return g_api.cuLaunchKernel(
        function,
        grid_x, grid_y, 1,
        block_x, 1, 1,
        shared_bytes, stream, args, nullptr
    );
}

// Enqueue one DeltaNet layer's GPU chain (mixer through router logits) on
// the given stream. Every pointer is static per layer, which is what makes
// the sequence graph-capturable.
int enqueue_layer(
    const FlyweightDeltaParams* params,
    const FlyweightDeltaLayer& layer,
    CUstream stream
) {
    std::int32_t hidden_size = params->hidden_size;
    std::int32_t conv_dim = params->conv_dim;
    std::int32_t value_dim = params->value_dim;
    float eps = params->rms_norm_eps;
    int one = 1;
    int tokens = 1;
    float unit = 1.0f;
    std::uint64_t hidden = params->hidden;
    std::uint64_t normalized = params->normalized;
    std::uint64_t projected = params->projected;
    std::uint64_t gates = params->gates;
    std::uint64_t convolved = params->convolved;
    std::uint64_t cores = params->cores;
    std::uint64_t mixed = params->mixed;
    std::uint64_t moe_normalized = params->moe_normalized;
    std::uint64_t router_logits = params->router_logits;
    std::uint64_t input_norm = layer.input_norm;
    std::uint64_t qz_packed = layer.qz_packed;
    std::uint64_t qz_scales = layer.qz_scales;
    std::uint64_t ba_weights = layer.ba_weights;
    std::uint64_t out_packed = layer.out_proj_packed;
    std::uint64_t out_scales = layer.out_proj_scales;
    std::uint64_t conv_weights = layer.conv_weights;
    std::uint64_t conv_state = layer.conv_state;
    std::uint64_t recurrent_state = layer.recurrent_state;
    std::uint64_t a_log = layer.a_log;
    std::uint64_t dt_bias = layer.dt_bias;
    std::uint64_t delta_norm = layer.delta_norm;
    std::uint64_t post_norm = layer.post_attention_norm;
    std::uint64_t router_gate = layer.router_gate;
    std::int32_t qz_rows = params->qz_rows;
    std::int32_t ba_rows = params->ba_rows;
    std::int32_t conv_kernel = params->conv_kernel;
    std::int32_t key_heads = params->num_key_heads;
    std::int32_t value_heads = params->num_value_heads;
    std::int32_t key_head_dim = params->key_head_dim;
    std::int32_t value_head_dim = params->value_head_dim;
    std::int32_t router_rows = params->num_experts + 1;
    const std::int32_t add_blocks =
        (hidden_size + static_cast<std::int32_t>(kThreadsPerBlock) - 1)
        / static_cast<std::int32_t>(kThreadsPerBlock);
    {
        void* args[] = {
            &hidden, &input_norm, &normalized, &hidden_size, &eps, &one,
        };
        if (launch(
                g_kernels.rms_norm, 1, 1, kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &qz_packed, &qz_scales, &normalized, &projected,
            &qz_rows, &hidden_size,
        };
        if (launch(
                g_kernels.q4_matvec,
                static_cast<unsigned int>(qz_rows), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &ba_weights, &normalized, &gates, &ba_rows, &hidden_size,
        };
        if (launch(
                g_kernels.bf16_matvec,
                static_cast<unsigned int>(ba_rows), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &projected, &conv_weights, &conv_state, &convolved,
            &conv_dim, &conv_kernel,
        };
        const unsigned int conv_blocks =
            (static_cast<unsigned int>(conv_dim) + kThreadsPerBlock - 1)
            / kThreadsPerBlock;
        if (launch(
                g_kernels.delta_conv_step,
                conv_blocks, 1, kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        std::uint64_t z = projected
            + static_cast<std::uint64_t>(conv_dim) * sizeof(float);
        std::uint64_t beta = gates;
        std::uint64_t decay = gates
            + static_cast<std::uint64_t>(value_heads) * sizeof(float);
        void* args[] = {
            &convolved, &z, &beta, &decay, &a_log, &dt_bias, &delta_norm,
            &recurrent_state, &cores, &tokens, &key_heads, &value_heads,
            &key_head_dim, &value_head_dim, &eps,
        };
        if (launch(
                g_kernels.delta_recurrent,
                static_cast<unsigned int>(value_heads), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &out_packed, &out_scales, &cores, &mixed,
            &hidden_size, &value_dim,
        };
        if (launch(
                g_kernels.q4_matvec,
                static_cast<unsigned int>(hidden_size), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {&mixed, &hidden, &unit, &hidden_size};
        if (launch(
                g_kernels.scaled_add,
                static_cast<unsigned int>(add_blocks), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &mixed, &post_norm, &moe_normalized, &hidden_size, &eps, &one,
        };
        if (launch(
                g_kernels.rms_norm, 1, 1, kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    {
        void* args[] = {
            &router_gate, &moe_normalized, &router_logits,
            &router_rows, &hidden_size,
        };
        if (launch(
                g_kernels.bf16_matvec,
                static_cast<unsigned int>(router_rows), 1,
                kThreadsPerBlock, args, 0, stream
            ) != 0) {
            return -3;
        }
    }
    return 0;
}

}  // namespace

extern "C" int flyweight_gpu_available() {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_backend_available();
    if (!load_apis()) return 0;
    if (g_api.cuInit == nullptr || g_api.cuInit(0) != 0) return 0;
    if (g_api.cuDeviceGetCount != nullptr) {
        int count = 0;
        if (g_api.cuDeviceGetCount(&count) != 0 || count <= 0) return 0;
    }
    // A wave64 part (CDNA) is a GPU the corpus cannot run on; reporting it
    // unavailable lets auto mode fall back to the CPU instead of failing init.
    if (platform_is_hip()) {
        int warp = 0;
        if (g_hip.hipDeviceGetAttribute(&warp, kHipAttributeWarpSize, 0) != 0 || warp != 32)
            return 0;
    }
    return 1;
}

extern "C" int flyweight_gpu_hip_probe(
    std::int32_t device, char* arch, std::int32_t arch_capacity,
    std::int32_t* warp_size, std::uint64_t* free_memory, std::uint64_t* total_memory
) {
    if (flyweight_backend_active() != kFlyweightBackendRocm || !load_apis()
        || g_api.cuInit(0) != 0)
        return -1;
    if (g_hip.hipSetDevice(device) != 0) return -2;
    int warp = 0;
    if (g_hip.hipDeviceGetAttribute(&warp, kHipAttributeWarpSize, device) != 0) return -3;
    if (warp_size) *warp_size = warp;
    if (arch && arch_capacity > 0)
        std::snprintf(arch, static_cast<size_t>(arch_capacity), "%s",
                      hip_arch_name(device).c_str());
    size_t free_bytes = 0, total_bytes = 0;
    if (g_hip.hipMemGetInfo && g_hip.hipMemGetInfo(&free_bytes, &total_bytes) == 0) {
        if (free_memory) *free_memory = free_bytes;
        if (total_memory) *total_memory = total_bytes;
    }
    return 0;
}

extern "C" int flyweight_gpu_init(std::int32_t device) {
    // No driver to load and no context to retain; the host backend is ready as
    // soon as it is selected.
    if (flyweight_backend_is_cpu()) return 0;
    if (!load_apis()) {
        return -1;
    }
    if (g_api.cuInit(0) != 0) {
        return -2;
    }
    if (g_context == nullptr) {
        // Retain exactly once per process. Every runtime prepare comes through
        // here, and an unbalanced retain per open kept the primary context
        // refcount climbing with nothing ever releasing it.
        if (g_api.cuDevicePrimaryCtxRetain(&g_context, device) != 0) {
            return -3;
        }
        g_device = device;
    } else if (device != g_device) {
        // One primary context per process: a second device would silently
        // run on the first one's context while compiling for its own arch.
        return -5;
    }
    if (g_api.cuCtxSetCurrent(g_context) != 0) {
        return -4;
    }
    if (!platform_is_hip()) {
        load_cublas();
        load_cublas_lt();
    }
    if (platform_is_hip()) {
        // The corpus assumes a 32-lane warp throughout; CDNA (and RDNA forced
        // into wave64) would run every reduction over half its lanes.
        int warp = 0;
        if (g_hip.hipDeviceGetAttribute(&warp, kHipAttributeWarpSize, device) != 0
            || warp != 32) {
            std::fprintf(stderr,
                "[flyweight] ROCm device %d runs %d-lane wavefronts; only "
                "wave32 GPUs (RDNA) are supported\n", device, warp);
            return -6;
        }
    }
#if defined(_WIN32)
    if (g_api.cuDeviceGetAttribute != nullptr) {
        int tcc = 0;
        if (g_api.cuDeviceGetAttribute(&tcc, kAttributeTccDriver, device) == 0)
            g_wddm = tcc == 0 ? 1 : 0;
    }
#endif
    return 0;
}

extern "C" int flyweight_gpu_is_hip() {
    if (flyweight_backend_is_cpu()) return 0;
    return platform_is_hip() ? 1 : 0;
}

extern "C" int flyweight_gpu_wddm() {
    if (flyweight_backend_is_cpu()) return 0;
    return g_wddm;
}

extern "C" int flyweight_gpu_cublas_available() {
    if (flyweight_backend_is_cpu() || platform_is_hip()) return 0;
    return load_cublas() ? 1 : 0;
}

struct Entry {
    const char* name;
    CUfunction* slot;
};
// Kernels the driver holds direct handles to, shared by both backends so the
// CUDA and CPU paths can never disagree about which names are required.
const Entry kNamedKernels[] = {
    {"rms_norm", &g_kernels.rms_norm},
    {"q4_matvec", &g_kernels.q4_matvec},
    {"bf16_matvec", &g_kernels.bf16_matvec},
    {"delta_conv_sequence", &g_kernels.delta_conv},
    {"delta_conv_step", &g_kernels.delta_conv_step},
    {"delta_recurrent_sequence", &g_kernels.delta_recurrent},
    {"scaled_add", &g_kernels.scaled_add},
    {"q4_batched_matvec", &g_kernels.q4_batched},
    {"q4_silu_batched", &g_kernels.q4_silu},
    {"q4_batched_weighted_matvec", &g_kernels.q4_weighted},
    {"kv_attention", &g_kernels.attention},
    {"kv_append", &g_kernels.kv_append},
    {"q8_matvec_transposed_warp", &g_kernels.q8_matvec_transposed},
    {"route_topk", &g_kernels.route_topk},
    {"sampling_block_topk_logits", &g_kernels.sampling_block_topk_logits},
    {"sampling_block_topk_pairs", &g_kernels.sampling_block_topk_pairs},
    {"q5k_grouped_swiglu", &g_kernels.q5_grouped_swiglu},
    {"q4k_grouped_swiglu", &g_kernels.q4k_grouped_swiglu},
    {"q4k_grouped_accumulate", &g_kernels.q4k_grouped_accumulate},
    {"q5k_grouped_accumulate", &g_kernels.q5k_grouped_accumulate},
    {"q6k_grouped_accumulate", &g_kernels.q6_grouped_accumulate},
    {"q8_grouped_accumulate", &g_kernels.q8_grouped_accumulate},
    {"nvfp4_grouped_swiglu", &g_kernels.nvfp4_grouped_swiglu},
    {"nvfp4_grouped_accumulate", &g_kernels.nvfp4_grouped_accumulate},
    {"nvfp4_grouped_swiglu_tiled", &g_kernels.nvfp4_grouped_swiglu_tiled},
    {"nvfp4_grouped_accumulate_tiled", &g_kernels.nvfp4_grouped_accumulate_tiled},
};

extern "C" int flyweight_gpu_compile(
    const char* source,
    const char* const* options,
    std::int32_t option_count,
    std::int32_t device,
    char* log_buffer,
    std::int32_t log_capacity
) {
    // CPU mode has no source to compile: the host kernels were compiled into
    // this library. Publishing sentinel handles under the same names is what
    // makes every wrapper below work unchanged.
    if (flyweight_backend_is_cpu()) {
        g_functions.clear();
        g_functions_hold_cpu = true;
        const int total = flyweight_cpu_backend_kernel_count();
        for (int index = 0; index < total; ++index) {
            const char* name = flyweight_cpu_kernel_name(
                static_cast<std::uint64_t>(index));
            if (name == nullptr) continue;
            g_functions[name] = reinterpret_cast<CUfunction>(
                flyweight::make_cpu_function(static_cast<std::uint64_t>(index)));
        }
        for (const Entry& entry : kNamedKernels) {
            const auto found = g_functions.find(entry.name);
            if (found == g_functions.end()) {
                // A name the driver dereferences directly but the corpus does
                // not define would fault at launch; fail here instead.
                if (log_buffer != nullptr && log_capacity > 0) {
                    std::snprintf(log_buffer, log_capacity,
                                  "CPU backend is missing kernel: %s", entry.name);
                }
                return -5;
            }
            *entry.slot = found->second;
        }
        return 0;
    }
    if (!g_api.loaded || g_context == nullptr) {
        return -1;
    }
    static std::mutex compile_mutex;
    std::lock_guard<std::mutex> compile_lock(compile_mutex);
    if (g_functions_hold_cpu) {
        g_functions.clear();
        g_functions_hold_cpu = false;
    }
    bool want_cubin = false;
    std::string arch_note;
    char arch[320];
    std::vector<const char*> all_options;
    std::vector<std::string> include_flags;
    // hipRTC compiles the prelude and the corpus as one translation unit.
    std::string hip_source;
    if (platform_is_hip()) {
        const std::string name = hip_arch_name(device);
        if (name.empty()) {
            if (log_buffer != nullptr && log_capacity > 0)
                std::snprintf(log_buffer, log_capacity,
                              "cannot query the GCN architecture of device %d", device);
            return -1;
        }
        std::snprintf(arch, sizeof(arch), "--offload-arch=%s", name.c_str());
        all_options.push_back(arch);
        all_options.push_back("-O3");
        hip_source = std::string(flyweight::v2::hip_prelude_source) + source;
        source = hip_source.c_str();
        // The whole translation unit, so hipRTC's line numbers match the dump.
        if (const char* dump = std::getenv("FLYWEIGHT_NVRTC_DUMP")) {
            if (FILE* file = std::fopen(dump, "wb")) {
                std::fwrite(source, 1, std::strlen(source), file);
                std::fclose(file);
            }
        }
        // Callers name the CUDA toolkit's include directories; hipRTC has its
        // own headers built in, and cuda_fp16.h on the path would shadow them.
        for (std::int32_t index = 0; index < option_count; ++index)
            if (std::strncmp(options[index], "-I", 2) != 0)
                all_options.push_back(options[index]);
    } else {
        int major = 0;
        int minor = 0;
        if (g_api.cuDeviceGetAttribute(&major, kAttributeComputeMajor, device) != 0
            || g_api.cuDeviceGetAttribute(&minor, kAttributeComputeMinor, device) != 0
            || major <= 0) {
            // An unchecked failure here used to compile for "compute_00".
            if (log_buffer != nullptr && log_capacity > 0)
                std::snprintf(log_buffer, log_capacity,
                              "cannot query the compute capability of device %d",
                              device);
            return -1;
        }
        // compute_XY yields PTX that the driver's own JIT must accept, which
        // fails with CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222) whenever the
        // toolkit's NVRTC is newer than the driver -- a fresh toolkit on a laptop
        // with a stock driver is the everyday case. sm_XY asks NVRTC for SASS (a
        // cubin) for this exact device instead, which only needs the same CUDA
        // major. PTX stays the default wherever the driver can take it: the
        // driver caches its JIT output on disk, so a model reopens in a couple of
        // seconds, whereas NVRTC assembles a cubin from scratch on every open
        // (about 12 s more on a 5070 Ti). FLYWEIGHT_NVRTC_CUBIN=1 forces the
        // cubin and FLYWEIGHT_NVRTC_PTX=1 forces PTX, for comparison.
        //
        // When NVRTC predates the GPU it cannot target the device at all. PTX is
        // forward compatible, so the newest architecture NVRTC does know is
        // compiled as PTX and the (newer) driver JITs it for the real device; a
        // cubin for another architecture would not run there.
        const int device_arch = major * 10 + minor;
        int target_arch = device_arch;
        if (g_api.nvrtcGetNumSupportedArchs != nullptr && g_api.nvrtcGetSupportedArchs != nullptr) {
            int count = 0;
            if (g_api.nvrtcGetNumSupportedArchs(&count) == 0 && count > 0) {
                std::vector<int> supported(static_cast<size_t>(count), 0);
                if (g_api.nvrtcGetSupportedArchs(supported.data()) == 0) {
                    bool exact = false;
                    int best = 0;
                    for (const int candidate : supported) {
                        if (candidate == device_arch) exact = true;
                        if (candidate <= device_arch && candidate > best) best = candidate;
                    }
                    if (!exact && best > 0) {
                        target_arch = best;
                        int nvrtc_major = 0;
                        int nvrtc_minor = 0;
                        if (g_api.nvrtcVersion) g_api.nvrtcVersion(&nvrtc_major, &nvrtc_minor);
                        arch_note = "NVRTC " + std::to_string(nvrtc_major) + "."
                            + std::to_string(nvrtc_minor) + " does not know sm_"
                            + std::to_string(device_arch) + "; compiling PTX for compute_"
                            + std::to_string(best) + " for the driver to JIT";
                    }
                }
            }
        }
        bool driver_older_than_nvrtc = false;
        {
            int driver_version = 0;
            int nvrtc_major = 0;
            int nvrtc_minor = 0;
            if (g_api.cuDriverGetVersion && g_api.nvrtcVersion
                && g_api.cuDriverGetVersion(&driver_version) == 0
                && g_api.nvrtcVersion(&nvrtc_major, &nvrtc_minor) == 0) {
                driver_older_than_nvrtc =
                    driver_version < nvrtc_major * 1000 + nvrtc_minor * 10;
            }
        }
        want_cubin = target_arch == device_arch
            && g_api.nvrtcGetCUBINSize != nullptr
            && g_api.nvrtcGetCUBIN != nullptr
            && std::getenv("FLYWEIGHT_NVRTC_PTX") == nullptr
            && (driver_older_than_nvrtc
                || std::getenv("FLYWEIGHT_NVRTC_CUBIN") != nullptr);
        // The consumer Blackwell parts (12.0, 12.1) compile for their
        // arch-specific target, sm_120a / compute_120a, which is what admits
        // the block-scaled FP4 MMA (mma ... kind::mxf4nvf4) the routed NVFP4
        // experts run on; every other kernel compiles as it did. The code runs
        // only on that exact architecture, which a compile for this device
        // already is. NVRTC 12.8 is the first to know the suffix.
        // FLYWEIGHT_NVRTC_ARCH_SPECIFIC=0 compiles the plain target, and the
        // kernels that need the suffix are then absent (their callers fall
        // back).
        bool arch_specific = false;
        if (target_arch == device_arch && (device_arch == 120 || device_arch == 121)) {
            int nvrtc_major = 0;
            int nvrtc_minor = 0;
            const char* setting = std::getenv("FLYWEIGHT_NVRTC_ARCH_SPECIFIC");
            arch_specific = !(setting && setting[0] == '0')
                && g_api.nvrtcVersion
                && g_api.nvrtcVersion(&nvrtc_major, &nvrtc_minor) == 0
                && (nvrtc_major > 12 || (nvrtc_major == 12 && nvrtc_minor >= 8));
        }
        std::snprintf(
            arch, sizeof(arch), "--gpu-architecture=%s_%d%s",
            want_cubin ? "sm" : "compute", target_arch, arch_specific ? "a" : ""
        );
        all_options.push_back(arch);
        // FLYWEIGHT_NVRTC_LINEINFO=1 compiles with -lineinfo so Nsight Compute can
        // attribute stalls to corpus lines; FLYWEIGHT_NVRTC_DUMP=PATH writes the
        // corpus text those line numbers refer to. Profiling aids, off by default.
        if (std::getenv("FLYWEIGHT_NVRTC_LINEINFO") != nullptr) all_options.push_back("-lineinfo");
        if (const char* dump = std::getenv("FLYWEIGHT_NVRTC_DUMP")) {
            if (FILE* file = std::fopen(dump, "wb")) {
                std::fwrite(source, 1, std::strlen(source), file);
                std::fclose(file);
            }
        }
        // nvrtc has no default header search path for the CUDA toolkit headers
        // (cuda_fp16.h etc.). Point it at CUDA_PATH\include so the kernels compile.
    #if defined(_WIN32)
        {
            wchar_t base[4096];
            DWORD length = GetEnvironmentVariableW(L"CUDA_PATH", base, 4096);
            if (length > 0 && length < 4096) {
                std::wstring winclude = std::wstring(base) + L"\\include";
                int need = WideCharToMultiByte(
                    CP_UTF8, 0, winclude.c_str(), -1, nullptr, 0, nullptr, nullptr);
                if (need > 1) {
                    std::string include(static_cast<size_t>(need - 1), '\0');
                    WideCharToMultiByte(
                        CP_UTF8, 0, winclude.c_str(), -1, include.data(), need,
                        nullptr, nullptr);
                    include_flags.push_back("-I" + include);
                    include_flags.push_back("-I" + include + "/cccl");
                }
            }
        }
    #else
        if (const char* cuda_path = std::getenv("CUDA_PATH")) {
            const std::string include = std::string(cuda_path) + "/include";
            include_flags.push_back("-I" + include);
            include_flags.push_back("-I" + include + "/cccl");
        }
    #endif
        for (const auto& include_flag : include_flags) {
            all_options.push_back(include_flag.c_str());
        }
        for (std::int32_t index = 0; index < option_count; ++index) {
            all_options.push_back(options[index]);
        }
    }
    // One loaded module per distinct (options, source) pair, kept for the
    // life of the process. Reopening a model used to recompile and overwrite
    // g_module while the previous module stayed loaded in the context -- a
    // VRAM leak per reopen, and NVRTC time besides. Unloading old modules is
    // not an option: g_functions keeps entries resolved from earlier corpora
    // (another architecture's kernels), and those must stay launchable. The
    // cache makes the loaded set bounded by the number of distinct corpora.
    // Append a line to the caller's log buffer, keeping whatever NVRTC wrote.
    const auto append_log = [&](const std::string& line) {
        if (log_buffer == nullptr || log_capacity <= 0) return;
        const size_t used = std::strlen(log_buffer);
        const size_t capacity = static_cast<size_t>(log_capacity);
        if (used + 1 >= capacity) return;
        std::snprintf(log_buffer + used, capacity - used, "%s%s",
                      used ? "\n" : "", line.c_str());
    };
    const auto nvrtc_name = [&](nvrtcResult result) -> std::string {
        const char* text = g_api.nvrtcGetErrorString
            ? g_api.nvrtcGetErrorString(result) : nullptr;
        return std::string(text ? text : "nvrtc error") + " (code "
            + std::to_string(static_cast<int>(result)) + ")";
    };
    static std::unordered_map<std::string, CUmodule> module_cache;
    std::string cache_key;
    cache_key.reserve(std::strlen(source) + 256);
    for (const char* flag : all_options) {
        cache_key += flag;
        cache_key += '\x1f';
    }
    cache_key += source;
    const auto cached = module_cache.find(cache_key);
    if (cached != module_cache.end()) {
        g_module = cached->second;
    } else {
        nvrtcProgram program = nullptr;
        if (g_api.nvrtcCreateProgram(
                &program, source, "flyweight_kernels.cu", 0, nullptr, nullptr
            ) != 0) {
            append_log("nvrtcCreateProgram failed");
            return -2;
        }
        const nvrtcResult compiled = g_api.nvrtcCompileProgram(
            program, static_cast<int>(all_options.size()), all_options.data()
        );
        if (log_buffer != nullptr && log_capacity > 0) {
            size_t log_size = 0;
            log_buffer[0] = '\0';
            if (g_api.nvrtcGetProgramLogSize(program, &log_size) == 0
                && log_size > 0) {
                std::vector<char> log(log_size + 1, '\0');
                if (g_api.nvrtcGetProgramLog(program, log.data()) == 0) {
                    const size_t length = std::strlen(log.data());
                    const auto capacity = static_cast<size_t>(log_capacity);
                    if (length < capacity) {
                        std::memcpy(log_buffer, log.data(), length + 1);
                    } else {
                        // Keep the head and the tail: NVRTC lists diagnostics
                        // in source order, so a long run of warnings used to
                        // push the first `error:` line past a silent cut.
                        const char marker[] = "\n...[log truncated]...\n";
                        const size_t marker_length = sizeof(marker) - 1;
                        if (capacity > marker_length + 2) {
                            const size_t room = capacity - 1 - marker_length;
                            const size_t head = room / 2;
                            const size_t tail = room - head;
                            std::memcpy(log_buffer, log.data(), head);
                            std::memcpy(log_buffer + head, marker, marker_length);
                            std::memcpy(log_buffer + head + marker_length,
                                        log.data() + length - tail, tail);
                            log_buffer[capacity - 1] = '\0';
                        } else {
                            std::memcpy(log_buffer, log.data(), capacity - 1);
                            log_buffer[capacity - 1] = '\0';
                        }
                    }
                }
            }
        }
        if (!arch_note.empty()) append_log(arch_note);
        if (compiled != 0) {
            // A log of warnings alone is the common shape of this failure:
            // the front end ran, then NVRTC could not finish -- on Windows,
            // usually because nvrtc-builtins64_*.dll was not found beside
            // nvrtc64_*.dll. Name the result so the reader is not left
            // looking for an error line that was never written.
            append_log("nvrtcCompileProgram: " + nvrtc_name(compiled)
                       + " for " + std::string(arch)
                       + "; the warnings above are not the cause");
            g_api.nvrtcDestroyProgram(&program);
            return -3;
        }
        const char* image_kind =
            platform_is_hip() ? "code object" : want_cubin ? "CUBIN" : "PTX";
        auto get_size = want_cubin ? g_api.nvrtcGetCUBINSize : g_api.nvrtcGetPTXSize;
        auto get_image = want_cubin ? g_api.nvrtcGetCUBIN : g_api.nvrtcGetPTX;
        size_t image_size = 0;
        const nvrtcResult sized = get_size(program, &image_size);
        if (sized != 0 || image_size == 0) {
            append_log("nvrtcGet" + std::string(image_kind) + "Size: " + nvrtc_name(sized));
            g_api.nvrtcDestroyProgram(&program);
            return -3;
        }
        std::vector<char> image(image_size);
        const nvrtcResult fetched = get_image(program, image.data());
        if (fetched != 0) {
            append_log("nvrtcGet" + std::string(image_kind) + ": " + nvrtc_name(fetched));
            g_api.nvrtcDestroyProgram(&program);
            return -3;
        }
        g_api.nvrtcDestroyProgram(&program);
        const CUresult loaded = g_api.cuModuleLoadDataEx(
            &g_module, image.data(), 0, nullptr, nullptr);
        if (loaded != 0) {
            // NVRTC compiled fine (its warnings are what the log holds); the
            // DRIVER refused the image. For PTX, CUDA_ERROR_UNSUPPORTED_PTX_VERSION
            // (222) is the everyday case: a toolkit newer than the installed
            // driver. A cubin only fails that way across a CUDA major.
            const char* name = nullptr;
            if (g_api.cuGetErrorName) g_api.cuGetErrorName(loaded, &name);
            append_log("cuModuleLoadDataEx: " + std::string(name ? name : "CUDA error")
                       + " (code " + std::to_string(static_cast<int>(loaded))
                       + ") loading " + image_kind + " for " + std::string(arch)
                       + "; the compile succeeded and the warnings above are not "
                         "the cause. "
                       + (platform_is_hip()
                          ? "The HIP runtime rejected the code object hipRTC built "
                            "for this device."
                          : want_cubin
                          ? "The NVIDIA driver does not accept code from this CUDA "
                            "toolkit's major version: update the driver, or install "
                            "a toolkit the driver supports."
                          : "Code 222 means the NVIDIA driver is older than the CUDA "
                            "toolkit: update the driver, or install a toolkit the "
                            "driver supports."));
            return -4;
        }
        module_cache.emplace(std::move(cache_key), g_module);
    }
    for (const Entry& entry : kNamedKernels) {
        if (g_api.cuModuleGetFunction(entry.slot, g_module, entry.name) != 0) {
            append_log("cuModuleGetFunction: kernel " + std::string(entry.name)
                       + " is missing from the compiled module");
            return -5;
        }
        g_functions[entry.name] = *entry.slot;
    }
    for (const char* name : {
             "qwen_q8_embedding", "qwen_f32_matvec",
             "bf16_matvec_warp", "bf16_matvec_long_rows", "bf16_matvec_rows_warp", "bf16_matvec_rows_split", "bf16_matvec_rows_short",
             "route_topk_prior_rows", "expert_tables_from_routes",
             "sampling_rows_maxima", "sampling_rows_floor",
             "sampling_rows_collect", "sampling_rows_finish",
             "q80p_split", "q80p_screen_rows", "q80p_settle_rows",
             "qwen4_hc_down_inject", "qwen4_hc_up_mix",
             "qwen_f32_matvec_warp",
             "qwen_f16_matvec_warp", "qwen_f16_embedding",
             "qwen_f16_embedding_rows", "qwen_f16_matmul_rows",
             "q2k_matvec_transposed_warp", "q3k_matvec_transposed_warp",
             "q4k_matvec_transposed_warp", "q5k_matvec_transposed_warp",
             "q6k_matvec_transposed_warp",
             "iq2xxs_matvec_transposed_warp",
             "iq2xxs_q8_matvec_transposed_warp",
             "q4k_q8_matvec_transposed_warp",
             "q2k_q8_matvec_transposed_warp",
             "q3k_q8_matvec_transposed_warp",
             "q5k_q8_matvec_transposed_warp",
             "q6k_q8_matvec_transposed_warp",
             "q80_q8_matvec_transposed_warp", "q80p_q8_matvec_transposed_warp",
             "iq3xxs_q8_matvec_transposed_warp",
             "q2k_q8_lm_head_argmax_warp",
             "q3k_q8_lm_head_argmax_warp",
             "q4k_q8_lm_head_argmax_warp",
             "q5k_q8_lm_head_argmax_warp",
             "q6k_q8_lm_head_argmax_warp",
             "q80_q8_lm_head_argmax_warp", "q80p_q8_lm_head_argmax_warp",
             "iq2xxs_q8_lm_head_argmax_warp",
             "iq3xxs_q8_lm_head_argmax_warp",
             "iq1s_q8_lm_head_argmax_warp",
             "quantize_q8_blocks", "iq3xxs_matvec_transposed_warp",
             "iq2s_matvec_transposed_warp", "iq3s_matvec_transposed_warp",
             "iq2xs_matvec_transposed_warp", "iq4xs_matvec_transposed_warp",
             "iq4nl_matvec_transposed_warp",
             "iq1m_matvec_transposed_warp", "iq1s_matvec_transposed_warp",
             "q2k_matmul_rows", "q3k_matmul_rows", "q4k_matmul_rows",
             "q5k_matmul_rows", "q6k_matmul_rows",
             "iq2xxs_matmul_rows", "iq3xxs_matmul_rows",
             "iq2s_matmul_rows", "iq3s_matmul_rows",
             "iq2xs_matmul_rows", "iq4xs_matmul_rows",
             "iq1m_matmul_rows", "iq1s_matmul_rows",
             "iq4nl_matmul_rows",
             // Q4_0 dense: the hyper-connection up projections of a Q2_K
             // qwen4exp, whose 320-wide rows no K-quant can tile.
             "q40_matmul_rows", "q40_matvec_transposed_warp",
             // Q5_0 dense and embedding: Nemotron H packed as Q4_K_M.
             "q50_matmul_rows", "q50_matvec_transposed_warp",
             "qwen_q50_embedding", "qwen_q50_embedding_rows",
             // Fused block-major MoE (one launch per layer)
             "iq1s_block_swiglu", "iq4nl_block_swiglu", "iq2xxs_block_swiglu",
             "iq1s_block_accumulate", "iq4nl_block_accumulate",
             "iq2xxs_block_accumulate",
             // The same dispatch shape over the MMQ tensor-core core
             "iq1s_q8_mmq_routed", "iq2xxs_q8_mmq_routed",
             "iq2xs_q8_mmq_routed", "iq3xxs_q8_mmq_routed",
             "iq4xs_q8_mmq_routed", "iq4nl_q8_mmq_routed",
             "iq2s_q8_mmq_routed", "iq1m_q8_mmq_routed",
             "q20_q8_mmq_routed", "nvfp4_q8_mmq_routed",
             // NVFP4 activations against NVFP4 experts (W4A4): only in a
             // corpus compiled for sm_120a / sm_121a
             "nvfp4_quantize_rows", "nvfp4_fp4_routed", "nvfp4_fp4_routed_w",
             "nvfp4_fp4_routed_swiglu", "nvfp4_fp4_routed_swiglu_w",
             "q3k_q8_mmq_routed", "q6k_q8_mmq_routed", "q80_q8_mmq_routed",
             "q50_q8_mmq_routed", "q50_q8_mmq_routed_w",
             // The asymmetric K-quants, through the _MIN routed macro
             "q4k_q8_mmq_routed", "q5k_q8_mmq_routed",
             "q2k_q8_mmq_routed",
             "qwen_delta_recurrent", "qwen_delta_recurrent_split",
             // Vision tower (mmproj)
             "vision_layer_norm_rows", "vision_bf16_gemm_rows",
             "vision_f32_gemm_rows", "vision_add_rows", "vision_gelu_rows",
             "vision_rope_rows", "vision_attention_rows",
             // Diffusion tower (Z-Image DiT, Qwen3 encoder, KL decoder)
             "diff_add_bias_rows", "diff_scale_columns", "diff_gated_add_rows",
             "diff_silu_mul", "diff_silu_rows", "diff_modulation_prepare",
             "diff_fill_rows", "diff_layer_norm_rows", "diff_head_rms_norm",
             "diff_rope_axes_rows", "diff_rope_half_rows", "diff_attention_rows",
             "diff_softmax_rows", "diff_transpose", "diff_conv2d",
             "diff_group_norm_stats", "diff_group_norm_finalize", "diff_group_norm_apply",
             "diff_upsample_nearest_2x", "diff_pack_attention_bf16",
             "diff_flash_attention_bf16", "diff_conv2d_bf16", "diff_to_hwc_bf16",
             "diff_upsample_nearest_2x_hwc_bf16", "diff_q8_bf16_gemm", "diff_pack_rows_bf16",
             "diff_kv_cache_extract", "diff_kv_cache_restore", "diff_pack_target_attention_bf16",
             "diff_interleave_qkv", "diff_swiglu_gate_up",
             // Qwen-Image-2.1 (v2_qwenimage.inc)
             "qi_channel_rms_stats", "qi_channel_rms_apply", "qi_dup_up_add",
             "qi_rope_mrope_rows", "qi_conv2d_stride2", "qi_avg_down_add",
             "qwen_attention_query_mrope", "qwen_attention_key_mrope",
             "qwen_attention_query_mrope_rows", "qwen_attention_key_mrope_rows",
             "qwen_attention_query",
             "qwen_attention_key", "qwen_attention_gate",
             "laguna_head_norm_rope", "laguna_attention_gate",
             "laguna_attention_gate_rows",
             "muse_head_norm_rope", "muse_logit_softcap",
             "k2_half_split_rope", "k2_attention_gate",
             "iq2s_q8_matvec_transposed_warp",
             "iq2s_q8_matvec_transposed_rows",
             "iq2s_q8_matmul_tiled",
             "iq2s_q8_mmq",
             "iq2xxs_q8_mmq", "iq3xxs_q8_mmq",
             "iq2xs_q8_mmq", "iq4xs_q8_mmq", "iq4nl_q8_mmq",
             "iq2xxs_q8_matmul_tiled", "iq3xxs_q8_matmul_tiled",
             "iq2xs_q8_matmul_tiled", "iq4xs_q8_matmul_tiled",
             "iq4nl_q8_matmul_tiled",
             "iq2xs_q8_matvec_transposed_warp",
             "iq2xs_q8_matvec_transposed_rows",
             "iq2xxs_q8_matvec_transposed_rows",
             "iq3xxs_q8_matvec_transposed_rows",
             "iq4xs_q8_matvec_transposed_rows",
             "iq4nl_q8_matvec_transposed_warp",
             "iq4nl_q8_matvec_transposed_rows",
             "iq4nl_q8_lm_head_argmax_warp",
             // The symmetric K-quants take the same batched prompt path.
             "q3k_q8_matvec_transposed_rows", "q3k_q8_matmul_tiled", "q3k_q8_mmq",
             "q6k_q8_matvec_transposed_rows", "q6k_q8_matmul_tiled", "q6k_q8_mmq",
             "q80_q8_matvec_transposed_rows", "q80_q8_matmul_tiled", "q80_q8_mmq", "q80_q8_gemm", "q80_q8_skinny", "q80_q8_gemm_few",
             // And the asymmetric ones, which carry a per-sub-block minimum.
             "q2k_q8_matvec_transposed_rows", "q2k_q8_mmq",
             "q4k_q8_matvec_transposed_rows", "q4k_q8_mmq", "q4k_q8_mmq_one",
             "q5k_q8_matvec_transposed_rows", "q5k_q8_mmq", "q5k_q8_mmq_one",
             // The IQ1 pair, symmetric once the delta is folded into the
             // weights; IQ1_M's sub-scales use the half-block split.
             "iq1s_q8_matvec_transposed_warp",
             "iq1s_q8_matvec_transposed_rows", "iq1s_q8_matmul_tiled",
             "iq1s_q8_mmq",
             "iq1m_q8_matvec_transposed_warp",
             "iq1m_q8_matvec_transposed_rows", "iq1m_q8_matmul_tiled",
             "iq1m_q8_mmq",
             "iq4xs_q8_matvec_transposed_warp",
             // IQ3_S: the 27B hybrid's ssm_out projections. Its decode already
             // served the routed MMQ path; these are the dense consumers.
             "iq3s_q8_matvec_transposed_warp",
             "iq3s_q8_lm_head_argmax_warp",
             "iq3s_q8_matvec_transposed_rows",
             "iq3s_q8_matmul_tiled", "iq3s_q8_mmq",
             "quantize_q8_blocks_rows",
             "q4k_q8_grouped_swiglu", "q5k_q8_grouped_swiglu", "q6k_q8_grouped_swiglu",
             "q4k_q8_grouped_down", "q5k_q8_grouped_down", "q6k_q8_grouped_down",
             // Row-cap twins of every *_q8_matvec_transposed_rows (MTP verify).
             "q5k_q8_matvec_transposed_rows_r2", "q5k_q8_matvec_transposed_rows_r3", "q5k_q8_matvec_transposed_rows_r4",
             "iq2xxs_q8_matvec_transposed_rows_r2", "iq2xxs_q8_matvec_transposed_rows_r3", "iq2xxs_q8_matvec_transposed_rows_r4",
             "q4k_q8_matvec_transposed_rows_r2", "q4k_q8_matvec_transposed_rows_r3", "q4k_q8_matvec_transposed_rows_r4",
             "iq3xxs_q8_matvec_transposed_rows_r2", "iq3xxs_q8_matvec_transposed_rows_r3", "iq3xxs_q8_matvec_transposed_rows_r4",
             "iq2s_q8_matvec_transposed_rows_r2", "iq2s_q8_matvec_transposed_rows_r3", "iq2s_q8_matvec_transposed_rows_r4",
             "iq3s_q8_matvec_transposed_rows_r2", "iq3s_q8_matvec_transposed_rows_r3", "iq3s_q8_matvec_transposed_rows_r4",
             "iq4xs_q8_matvec_transposed_rows_r2", "iq4xs_q8_matvec_transposed_rows_r3", "iq4xs_q8_matvec_transposed_rows_r4",
             "iq4nl_q8_matvec_transposed_rows_r2", "iq4nl_q8_matvec_transposed_rows_r3", "iq4nl_q8_matvec_transposed_rows_r4",
             "iq1s_q8_matvec_transposed_rows_r2", "iq1s_q8_matvec_transposed_rows_r3", "iq1s_q8_matvec_transposed_rows_r4",
             "iq1m_q8_matvec_transposed_rows_r2", "iq1m_q8_matvec_transposed_rows_r3", "iq1m_q8_matvec_transposed_rows_r4",
             "iq2xs_q8_matvec_transposed_rows_r2", "iq2xs_q8_matvec_transposed_rows_r3", "iq2xs_q8_matvec_transposed_rows_r4",
             "q2k_q8_matvec_transposed_rows_r2", "q2k_q8_matvec_transposed_rows_r3", "q2k_q8_matvec_transposed_rows_r4",
             "q3k_q8_matvec_transposed_rows_r2", "q3k_q8_matvec_transposed_rows_r3", "q3k_q8_matvec_transposed_rows_r4",
             "q6k_q8_matvec_transposed_rows_r2", "q6k_q8_matvec_transposed_rows_r3", "q6k_q8_matvec_transposed_rows_r4",
             "q80_q8_matvec_transposed_rows_r2", "q80_q8_matvec_transposed_rows_r3", "q80_q8_matvec_transposed_rows_r4",
             "iq2xxs_q8_mmq_n", "iq1s_q8_mmq_n", "iq3xxs_q8_mmq_n",
             "iq2s_q8_mmq_n", "iq2xs_q8_mmq_n", "iq1m_q8_mmq_n",
             "route_topk_sigmoid_bias", "route_topk_sigmoid_bias_rows",
             // Grouped routed-expert kernels: the IQ codebook formats, plus
             // Q2_K gate/up and Q4_0 down for a Q2_K-packed MoE checkpoint.
             "f32_grouped_swiglu", "f32_grouped_swiglu_rows",
             "f32_grouped_relu2", "f32_grouped_relu2_rows",
             "f32_grouped_accumulate", "f32_grouped_accumulate_rows",
             "q2k_grouped_swiglu", "q2k_grouped_swiglu_rows",
             "q2k_grouped_relu2", "q2k_grouped_relu2_rows",
             "q2k_grouped_accumulate", "q2k_grouped_accumulate_rows",
             "q40_grouped_swiglu", "q40_grouped_swiglu_rows",
             "q40_grouped_relu2", "q40_grouped_relu2_rows",
             "q40_grouped_accumulate", "q40_grouped_accumulate_rows",
             "q50_grouped_swiglu", "q50_grouped_swiglu_rows",
             "q50_grouped_relu2", "q50_grouped_relu2_rows",
             "q50_grouped_accumulate", "q50_grouped_accumulate_rows",
             "iq2xs_grouped_swiglu", "iq2xs_grouped_swiglu_rows",
             "iq2xs_grouped_relu2", "iq2xs_grouped_relu2_rows",
             "iq2xs_grouped_accumulate", "iq2xs_grouped_accumulate_rows",
             "iq3xxs_grouped_swiglu", "iq3xxs_grouped_swiglu_rows",
             "iq3xxs_grouped_relu2", "iq3xxs_grouped_relu2_rows",
             "iq3xxs_grouped_accumulate", "iq3xxs_grouped_accumulate_rows",
             "iq3s_grouped_swiglu", "iq3s_grouped_swiglu_rows",
             "iq3s_grouped_relu2", "iq3s_grouped_relu2_rows",
             "iq3s_grouped_accumulate", "iq3s_grouped_accumulate_rows",
             "iq3s_q8_mmq_routed",
             "iq4xs_grouped_swiglu", "iq4xs_grouped_swiglu_rows",
             "iq4xs_grouped_relu2", "iq4xs_grouped_relu2_rows",
             "iq4xs_grouped_accumulate", "iq4xs_grouped_accumulate_rows",
             "iq1s_grouped_swiglu", "iq1s_grouped_swiglu_rows",
             "iq1s_grouped_relu2", "iq1s_grouped_relu2_rows",
             "iq1s_grouped_accumulate", "iq1s_grouped_accumulate_rows",
             "iq1m_grouped_swiglu", "iq1m_grouped_swiglu_rows",
             "iq1m_grouped_relu2", "iq1m_grouped_relu2_rows",
             "iq1m_grouped_accumulate", "iq1m_grouped_accumulate_rows",
             "iq4nl_grouped_swiglu", "iq4nl_grouped_swiglu_rows",
             "iq4nl_grouped_relu2", "iq4nl_grouped_relu2_rows",
             "iq4nl_grouped_accumulate", "iq4nl_grouped_accumulate_rows",
             "iq2xxs_grouped_swiglu", "iq2xxs_grouped_swiglu_rows",
             "iq2xxs_grouped_relu2", "iq2xxs_grouped_relu2_rows",
             "iq2xxs_grouped_accumulate", "iq2xxs_grouped_accumulate_rows",
             "iq2s_grouped_swiglu", "iq2s_grouped_swiglu_rows",
             "iq2s_grouped_relu2", "iq2s_grouped_relu2_rows",
             "iq2s_grouped_accumulate", "iq2s_grouped_accumulate_rows",
             "q20_grouped_swiglu", "q20_grouped_swiglu_rows",
             "q20_grouped_relu2", "q20_grouped_relu2_rows",
             "q20_grouped_accumulate", "q20_grouped_accumulate_rows",
             "iq2xxs_q8_grouped_swiglu", "iq2xxs_q8_grouped_down",
             "iq2xs_q8_grouped_swiglu", "iq2xs_q8_grouped_down",
             "iq2s_q8_grouped_swiglu", "iq2s_q8_grouped_down",
             "iq3xxs_q8_grouped_swiglu", "iq3xxs_q8_grouped_down",
             "iq3s_q8_grouped_swiglu", "iq3s_q8_grouped_down",
             "iq4xs_q8_grouped_swiglu", "iq4xs_q8_grouped_down",
             "iq4nl_q8_grouped_swiglu", "iq4nl_q8_grouped_down",
             "iq1s_q8_grouped_swiglu", "iq1s_q8_grouped_down",
             "iq1m_q8_grouped_swiglu", "iq1m_q8_grouped_down",
             "q20_q8_grouped_swiglu", "q20_q8_grouped_down",
             "nvfp4_q8_grouped_swiglu", "nvfp4_q8_grouped_down_tile",
             "nvfp4_q8_shared_swiglu",
             "q20_matmul_rows", "q20_matvec_transposed_warp",
             "qwen_attention_query_f16", "kv_attention_softmax_f16",
             "qwen_attention_query_bf16", "kv_attention_softmax_bf16",
             "qwen_attention_prefill_pack_f16",
             "qwen_attention_prefill_mma_gate_f16_256_s8",
             "qwen_attention_prefill_mma_f16_256_s8",
             "qwen_attention_prefill_mma_gate_bf16_256_s8",
             "qwen_attention_prefill_mma_bf16_256_s8",
             "qwen_attention_prefill_mma_gate_q8_256_s8",
             "qwen_attention_prefill_mma_q8_256_s8",
             "kv_attention_prefill_softmax_f16",
             "kv_attention_prefill_block_softmax_f16",
             "qwen_attention_prefill_pack_bf16",
             "kv_dequant_q8_f16",
             "kv_attention_prefill_block_softmax_bf16",
             "qwen_attention_prefill_rescale",
             "qwen_attention_prefill_unpack_gate", "qwen_attention_prefill_unpack",
             "qwen_attention_prefill_unpack_gate_norm",
             "qwen_attention_prefill_unpack_norm",
             "kv_attention_scores", "kv_attention_values",
             "qwen_shared_scale", "qwen_argmax", "qwen_concat_pair",
             "qwen_shared_scale_bf16", "qwen_copy_vector", "silu_mul",
             "qwen_gather_rows", "qwen_scatter_add_rows",
             "qwen_slot_accumulate_rows",
             "qwen_imatrix_accumulate",
             "q8_swiglu_transposed_warp", "q8_lm_head_argmax_warp",
             "qwen_q8_embedding_rows", "qwen_f32_matmul_rows", "f32_matmul_few",
             "qwen_q8_matmul_rows", "qwen_q8_swiglu_rows",
              "qwen_shared_scale_rows", "qwen_q8_lm_head_argmax_rows",
              "qwen_shared_scale_rows_bf16", "bf16_matmul_rows",
              "bf16_matmul_tiled64",
             "qwen_delta_recurrent_rows", "route_topk_rows", "rms_norm_rows",
              "q5k_grouped_swiglu_rows", "q5k_grouped_accumulate_rows", "q6k_grouped_swiglu",
              "q5k_grouped_relu2", "q5k_grouped_relu2_rows",
              "q4k_grouped_swiglu_rows", "q4k_grouped_accumulate_rows",
              "q4k_grouped_relu2", "q4k_grouped_relu2_rows",
             "q4k_value_experts", "q4k_value_experts_rows",
             "q5k_value_experts", "q5k_value_experts_rows",
             "q6k_value_experts", "q6k_value_experts_rows",
             "q8_value_experts", "q8_value_experts_rows",
              "q4k_matvec_transposed", "q4k_lm_head_argmax_warp",
              "q6k_lm_head_argmax_warp", "q6k_matvec_transposed",
             "q6k_grouped_swiglu_rows", "q6k_grouped_accumulate_rows",
             "q6k_grouped_relu2", "q6k_grouped_relu2_rows",
             "q8_grouped_swiglu", "q8_grouped_swiglu_rows",
             "q8_grouped_relu2", "q8_grouped_relu2_rows",
             "q8_grouped_accumulate_rows", "nvfp4_grouped_swiglu_rows",
             "nvfp4_grouped_accumulate_rows", "nvfp4_matvec_transposed",
             "nvfp4_swiglu_transposed", "kv_attention_prefill",
             "nvfp4_repack_cublaslt", "nvfp4_quantize_cublaslt",
             "nvfp4_repack_stacked_moe_cublaslt",
             "nvfp4_stacked_moe_swiglu",
             "nvfp4_persistent_moe_swiglu",
             "nvfp4_concat_native_gate_up_cublaslt",
             "nvfp4_concat_native_down_cublaslt",
             "nvfp4_quantize_broadcast16_cublaslt",
             "nvfp4_repack_concat_down_cublaslt",
             "nvfp4_quantize_weighted_moe_cublaslt",
             "nvfp4_moe_add_first_column",
             "mxfp4_repack_stacked_moe_cublaslt",
             "mxfp4_stacked_moe_swiglu",
             "mxfp4_repack_concat_down_cublaslt",
             "mxfp4_quantize_weighted_moe_cublaslt",
             "nvfp4_validate_stacked_projection",
             "nvfp4_validate_down_projection",
             "qwen_bf16_embedding", "qwen_bf16_embedding_rows",
             "qwen_f32_embedding", "qwen_f32_embedding_rows",
             "q2k_matvec_transposed", "q3k_matvec_transposed", "q5k_matvec_transposed",
             "f32_lm_head_argmax_warp", "q2k_lm_head_argmax_warp",
             "iq2xxs_matvec_transposed", "iq2xxs_lm_head_argmax_warp",
             "iq3xxs_matvec_transposed", "iq3xxs_lm_head_argmax_warp",
             "iq2s_matvec_transposed", "iq2s_lm_head_argmax_warp",
             "iq2xs_matvec_transposed", "iq2xs_lm_head_argmax_warp",
             "iq4xs_matvec_transposed", "iq4xs_lm_head_argmax_warp",
             "iq4nl_lm_head_argmax_warp",
             "iq1m_matvec_transposed", "iq1s_matvec_transposed",
             "iq1s_lm_head_argmax_warp",
             "qwen_iq2xs_embedding", "qwen_iq2xs_embedding_rows",
             "qwen_iq4xs_embedding", "qwen_iq4xs_embedding_rows",
             "qwen_iq4nl_embedding", "qwen_iq4nl_embedding_rows",
             "iq3s_matvec_transposed", "iq3s_lm_head_argmax_warp",
             "qwen_iq2s_embedding", "qwen_iq2s_embedding_rows",
             "qwen_iq3s_embedding", "qwen_iq3s_embedding_rows",
             "qwen_iq3xxs_embedding", "qwen_iq3xxs_embedding_rows",
             "qwen_iq2xxs_embedding", "qwen_iq2xxs_embedding_rows",
             "qwen_iq1s_embedding", "qwen_iq1s_embedding_rows",
             "qwen_iq1m_embedding", "qwen_iq1m_embedding_rows",
             "q3k_lm_head_argmax_warp", "q5k_lm_head_argmax_warp",
             "qwen_q2k_embedding", "qwen_q2k_embedding_rows",
             "qwen_q3k_embedding", "qwen_q3k_embedding_rows",
             "qwen_q4k_embedding", "qwen_q4k_embedding_rows",
             "qwen_q5k_embedding", "qwen_q5k_embedding_rows",
             "qwen_q6k_embedding", "qwen_q6k_embedding_rows",
             "bf16_lm_head_argmax_warp", "qwen_bf16_lm_head_argmax_rows",
             "nvfp4_matmul_rows", "nvfp4_matmul_tiled",
             "nvfp4_matvec_transposed_warp",
             "qwen_nvfp4_embedding", "qwen_nvfp4_embedding_rows",
             "q8_matmul_tiled", "q8_matvec_transposed_pair",
             "q8_matvec_transposed_triple", "delta_conv_chunk",
             "qwen_delta_recurrent_chunk", "qwen_delta_recurrent_chunk_pre",
             "qwen_delta_scan_prologue",
             "qwen_delta_wy_scores", "qwen_delta_wy_solve",
             "qwen_delta_state_pass", "qwen_delta_norm_gate",
             "kv_store_f32", "kv_store_f16", "kv_store_bf16", "kv_store_q8",
             "kv_attention_scores_f16", "kv_attention_scores_bf16", "kv_attention_scores_q8",
             "kv_attention_values_f16", "kv_attention_values_bf16", "kv_attention_values_q8",
             "kv_attention_scores_ring", "kv_attention_scores_f16_ring", "kv_attention_scores_bf16_ring", "kv_attention_scores_q8_ring",
             "kv_attention_values_ring", "kv_attention_values_f16_ring", "kv_attention_values_bf16_ring", "kv_attention_values_q8_ring",
             "kv_store_turbo3_k", "kv_store_turbo3_v", "kv_store_turbo4_k", "kv_store_turbo4_v",
             "kv_store_turbo3_k_rows", "kv_store_turbo3_v_rows", "kv_store_turbo4_k_rows", "kv_store_turbo4_v_rows",
             "kv_store_f32_rows", "kv_store_f16_rows", "kv_store_bf16_rows", "kv_store_q8_rows",
             "kv_attention_scores_turbo3", "kv_attention_scores_turbo4",
             "kv_attention_values_turbo3", "kv_attention_values_turbo4",
             "kv_attention_scores_turbo3_ring", "kv_attention_scores_turbo4_ring",
             "kv_attention_values_turbo3_ring", "kv_attention_values_turbo4_ring",
             "kv_dequant_turbo3_f16", "kv_dequant_turbo4_f16",
             "kv_dequant_turbo4_f16_append",
            "kv_ring_unwrap_16",
             "turbo_rotate_rows", "turbo_unrotate_rows",
             "kv_attention_fused_f16_tiles", "kv_attention_fused_bf16_tiles",
             "kv_attention_fused_q8_tiles", "kv_attention_fused_merge",
             // 256-dim twins, for heads the 128-wide instantiation cannot cover
             // (Qwen3.6 runs head_dim 256).
             "kv_attention_fused_f16_tiles256", "kv_attention_fused_bf16_tiles256",
             "kv_attention_fused_q8_tiles256", "kv_attention_fused_merge256",
             "kv_attention_fused_merge_gate_rows256",
             "kv_attention_fused_f16_tiles512", "kv_attention_fused_bf16_tiles512",
             "kv_attention_fused_q8_tiles512", "kv_attention_fused_merge512",
             // Turbo twins: dot in the rotated domain against the quantized
             // rows directly, paired with the merge that undoes the rotation.
             "kv_attention_fused_turbo3_tiles", "kv_attention_fused_turbo4_tiles",
             "kv_attention_fused_turbo3_tiles256", "kv_attention_fused_turbo4_tiles256",
             "kv_attention_fused_turbo3_tiles512", "kv_attention_fused_turbo4_tiles512",
             "kv_attention_fused_turbo_merge", "kv_attention_fused_turbo_merge256",
             "kv_attention_fused_turbo_merge512",
             // Grouped-query decode: one block per (KV head, tile), one warp
             // per token, the row decoded once into registers for the whole
             // group. Two tile widths; the runtime picks by record count.
             "kv_attention_gqa_rows_f16_256_s8_t256", "kv_attention_gqa_rows_f16_256_s8_t512",
             "kv_attention_gqa_rows_f16_256_s4_t256", "kv_attention_gqa_rows_f16_256_s4_t512",
             "kv_attention_gqa_rows_bf16_256_s8_t256", "kv_attention_gqa_rows_bf16_256_s8_t512",
             "kv_attention_gqa_rows_bf16_256_s4_t256", "kv_attention_gqa_rows_bf16_256_s4_t512",
             "kv_attention_gqa_rows_q8_256_s8_t256", "kv_attention_gqa_rows_q8_256_s8_t512",
             "kv_attention_gqa_rows_q8_256_s4_t256", "kv_attention_gqa_rows_q8_256_s4_t512",
             // Fused tensor-core decode: same sharing, mma products.
             "kv_attention_gqa_mma_f16_256_s8_t256", "kv_attention_gqa_mma_f16_256_s8_t512",
             "kv_attention_gqa_mma_bf16_256_s8_t256", "kv_attention_gqa_mma_bf16_256_s8_t512",
             "kv_attention_gqa_mma_q8_256_s8_t256", "kv_attention_gqa_mma_q8_256_s8_t512",
             "kv_attention_gqa_mma_f16_128_s4_t256", "kv_attention_gqa_mma_f16_128_s4_t512",
             "kv_attention_gqa_mma_f16_128_s16_t128", "kv_attention_gqa_mma_f16_128_s16_t256",
             "kv_attention_gqa_mma_bf16_128_s16_t128", "kv_attention_gqa_mma_bf16_128_s16_t256",
             "kv_attention_gqa_mma_q8_128_s16_t128", "kv_attention_gqa_mma_q8_128_s16_t256",
             "kv_attention_gqa_mma_bf16_128_s4_t256", "kv_attention_gqa_mma_bf16_128_s4_t512",
             "kv_attention_gqa_mma_q8_128_s4_t256", "kv_attention_gqa_mma_q8_128_s4_t512",
             // Qwen3.8-27B: 256-dim heads in groups of 6.
             "kv_attention_gqa_mma_f16_256_s6_t256", "kv_attention_gqa_mma_f16_256_s6_t512",
             "kv_attention_gqa_mma_bf16_256_s6_t256", "kv_attention_gqa_mma_bf16_256_s6_t512",
             "kv_attention_gqa_mma_q8_256_s6_t256", "kv_attention_gqa_mma_q8_256_s6_t512",
             // A turbo cache on the 8-, 6- and 4-way shapes.
             "kv_attention_gqa_mma_turbo3_256_s8_t256", "kv_attention_gqa_mma_turbo3_256_s8_t512",
             "kv_attention_gqa_mma_turbo4_256_s8_t256", "kv_attention_gqa_mma_turbo4_256_s8_t512",
             "kv_attention_gqa_mma_turbo3_256_s6_t256", "kv_attention_gqa_mma_turbo3_256_s6_t512",
             "kv_attention_gqa_mma_turbo4_256_s6_t256", "kv_attention_gqa_mma_turbo4_256_s6_t512",
             "kv_attention_gqa_mma_turbo3_128_s4_t256", "kv_attention_gqa_mma_turbo3_128_s4_t512",
             "kv_attention_gqa_mma_turbo4_128_s4_t256", "kv_attention_gqa_mma_turbo4_128_s4_t512",
             "kv_attention_gqa_q8x_256_s8", "kv_attention_gqa_q8x_rows_256_s8",
             // Flash-Next: 256-dim heads, 12 query heads per KV head. One full
             // mma tile of 8 plus a partial tile of 4, sharing one cache load.
             // Turbo variants decode the codebook in that load.
             "kv_attention_gqa_mma_f16_256_s12_t128", "kv_attention_gqa_mma_f16_256_s12_t256",
             "kv_attention_gqa_mma_f16_256_s12_t512",
             "kv_attention_gqa_mma_bf16_256_s12_t128", "kv_attention_gqa_mma_bf16_256_s12_t256",
             "kv_attention_gqa_mma_bf16_256_s12_t512",
             "kv_attention_gqa_mma_q8_256_s12_t128", "kv_attention_gqa_mma_q8_256_s12_t256",
             "kv_attention_gqa_mma_q8_256_s12_t512",
             "kv_attention_gqa_mma_turbo3_256_s12_t128", "kv_attention_gqa_mma_turbo3_256_s12_t256",
             "kv_attention_gqa_mma_turbo3_256_s12_t512",
             "kv_attention_gqa_mma_turbo4_256_s12_t128", "kv_attention_gqa_mma_turbo4_256_s12_t256",
             "kv_attention_gqa_mma_turbo4_256_s12_t512",
             "kv_attention_prefill_f16", "kv_attention_prefill_bf16", "kv_attention_prefill_q8",
             "gemma_q4_0_matvec", "gemma_q4_0_embedding", "gemma_q4_0_geglu",
             "gemma_q4_0_grouped_geglu", "gemma_q4_0_grouped_accumulate",
             "gemma_q4_0_pinned_geglu", "gemma_q4_0_pinned_accumulate",
             "gemma_rms_rows", "gemma_scaled_add_rows", "gemma_q4_0_matvec_rows",
             "gemma_q4_0_geglu_rows", "gemma_head_norm_rope_rows",
             "gemma_head_rms_rows", "gemma_router_input_rows",
             "gemma_f32_matvec_rows", "gemma_scale_vector_rows",
             "gemma_quantize_q8_rows", "gemma_q4_0_q8_mmq_rows",
             "gemma_geglu_combine_rows", "gemma_kv_prefill_wide_f16",
             "gemma_head_norm_rope", "gemma_head_rms", "gemma_router_input", "gemma_scale_vector",
             "gemma_q4_0_lm_argmax",
             // DeepSeek-V4. Resolved the same way and simply absent when the
             // source those kernels live in was not compiled in.
             "ds4_q8_matvec", "ds4_q8_grouped_matvec", "ds4_q6k_matvec",
             "ds4_iq1s_matvec", "ds4_iq1s_grouped_swiglu",
             "ds4_mxfp4_grouped_swiglu", "ds4_mxfp4_grouped_accumulate",
             "ds4_clamped_swiglu", "ds4_mla_attention", "ds4_indexer_scores_kernel",
             // BailingMoE3. Same treatment: resolved if present, absent
             // otherwise, so a build without them still loads.
             "bailing_kda_recurrent_chunk", "bailing_mla_attention",
             "bailing_mla_project", "bailing_mla_scores",
             "bailing_mla_scores_pair", "bailing_mla_scores_fused",
             "bailing_mla_project_fused", "bailing_mla_output_fused",
             "bailing_mla_softmax", "bailing_mla_accumulate",
             "bailing_mla_accumulate_split", "bailing_mla_accumulate_fused",
             "bailing_mla_accumulate_reduce",
             "bailing_mla_output",
             "bailing_mla_prepare_rows", "bailing_mla_project_rows",
             "bailing_mla_scores_rows", "bailing_mla_softmax_rows",
             "bailing_mla_accumulate_rows", "bailing_mla_output_rows",
             "bailing_mla_scores_rows_gemm",
             "bailing_mla_accumulate_rows_gemm",
             "bailing_short_conv_rows", "bailing_gated_head_norm_rows",
             "bailing_route_rows", "bailing_q6_expert_swiglu_rows",
             "bailing_q6_expert_accumulate_rows", "bailing_quantize_q8_rows",
             "bailing_q6_expert_swiglu_grouped_rows",
             "bailing_q6_expert_accumulate_grouped_rows",
             "bailing_q6_q8_expert_swiglu_grouped_rows",
             "bailing_q6_q8_expert_swiglu_mmq_rows",
             "bailing_q6_f32_expert_accumulate_mmq_rows",
             "bailing_q6_grouped_swiglu_warp",
             "bailing_q6_grouped_accumulate_warp",
             "bailing_q6_matmul_rows_16", "bailing_q6_q8_matmul_rows",
             "bailing_q6_q8_mmq_rows",
             "bailing_mla_fused_rows",
             "bailing_copy", "bailing_partial_rope", "bailing_split_query",
             "bailing_head_gate", "bailing_short_conv",
             "bailing_gated_head_norm", "bailing_swiglu",
             "bailing_q4k_matvec",
             // qwen4exp gated residual + PLE glue
             "qwen4_hc_init", "qwen4_group_rms", "qwen4_silu_scale",
             "qwen4_hc_mix", "qwen4_hc_inject", "qwen4_hc_inject_rms_q8", "route_topk_publish", "qwen_flag_wait_add", "qwen_doorbell_wait_add", "qwen4_ple_gate",
             "qwen4_ple_gv", "qwen4_ple_conv_step", "qwen4_ple_add",
             "qwen4_hc_init_rows", "qwen4_mtp_concat_rows",
             "qwen4_mtp_pair_rows_q8", "qwen_logits_top_blocks", "qwen_logits_top_merge",
             "qwen4_hc_inject_rms_q8_rows", "qwen4_hc_down_inject_q8_rows",
             "qwen4_hc_up_mix_q8_rows",
             "qwen4_group_rms_rows", "qwen4_group_rms_q8_rows",
             "qwen4_hc_mix_rows", "qwen4_hc_inject_rows",
             "qwen4_ple_gate_rows", "qwen4_ple_gv_rows",
             "qwen4_ple_conv_sequence",
             // LFM2 gated short convolution
             "lfm2_conv_step", "lfm2_conv_rows",
             // Nemotron H Mamba-2 / latent MoE
             "nemotron_ssm_conv_step", "nemotron_ssm_conv_rows",
             "nemotron_ssm_step", "nemotron_ssm_scan_rows",
             "nemotron_ssm_scan_rows_warp",
             "nemotron_ssm_norm", "nemotron_ssm_norm_rows",
             "nemotron_relu2_mul", "nemotron_relu2_rows",
             // qwen4exp QSA indexer (phase 3)
             "qsa_key_store", "qsa_block_scores",
             // ...and its batched prompt-chunk path
             "qsa_key_store_rows", "qsa_ring_rows", "qsa_query_rows",
             "qsa_block_scores_rows", "qsa_block_scores_one", "qsa_select_rows", "qsa_select_rows_at",
             "qsa_block_scores_few_2", "qsa_block_scores_few_4", "qsa_block_scores_few_8", "qsa_verify_prepare",
             "qwen_route_publish_rows", "q80_q8_swiglu_few_2", "q80_q8_swiglu_few_4", "q80_q8_swiglu_few_8", "qsa_attention_rows_q8_256",
             "qsa_attention_rows_gqa_q8_256", "qsa_attention_row_tiles_gqa_q8_256", "qsa_union_build",
             "qsa_union_attention_gate_q8_256", "qsa_union_attention_gate_f16_256",
             "kv_attention_scores_indexed", "kv_attention_scores_f16_indexed",
             "kv_attention_scores_bf16_indexed", "kv_attention_scores_q8_indexed",
             "kv_attention_values_indexed", "kv_attention_values_f16_indexed",
             "kv_attention_values_bf16_indexed", "kv_attention_values_q8_indexed",
             "kv_attention_scores_turbo3_indexed", "kv_attention_scores_turbo4_indexed",
             "kv_attention_values_turbo3_indexed", "kv_attention_values_turbo4_indexed",
             // Raon-1: resolved here so a first launch never inserts into the
             // table while another thread reads it.
             "raon_cache_store",
             "raon_combine_routes",
             "raon_gather_rows",
             "raon_head_gemm",
             "raon_head_gemv",
             "raon_long_rows_matvec",
             "raon_mhc_post",
             "raon_mhc_pre",
             "raon_mla_attention",
             "raon_mla_attention_mma",
             "raon_mla_attention_mma_f16",
             "raon_mla_combine",
             "raon_mla_decode_attention",
             "raon_mla_rope_queries",
             "raon_rda_conv",
             "raon_rda_recurrence",
             "raon_sigmoid_mul",
             "raon_situ_glu",
             "raon_widen_half"
         }) {
        CUfunction function = nullptr;
        if (g_api.cuModuleGetFunction(&function, g_module, name) == 0)
            g_functions[name] = function;
    }
    // MTP verification twins, named after their base kernel: the matvec rows
    // kernels' _r5.._r7 caps and the Q8 LM heads' rows variants. Generated so
    // the list cannot drift from the FLYWEIGHT_Q8_MATVEC_ROWS / FLYWEIGHT_Q8_LM_HEAD
    // macros that emit them. Also the RDNA3 MMQ twins (FLYWEIGHT_Q8_WMMA), which
    // only a gfx11 compile defines; elsewhere the lookup just misses.
    for (const char* format : {"q5k", "iq2xxs", "q4k", "iq3xxs", "iq2s", "iq3s",
                               "iq4xs", "iq4nl", "iq1s", "iq1m", "iq2xs", "q2k",
                               "q3k", "q6k", "q80"}) {
        std::vector<std::string> names;
        for (const char* cap : {"_r5", "_r6", "_r7"})
            names.push_back(std::string(format) + "_q8_matvec_transposed_rows" + cap);
        for (const char* variant : {"_rows", "_rows_r2", "_rows_r4"})
            names.push_back(std::string(format) + "_q8_lm_head_argmax_warp" + variant);
        names.push_back(std::string(format) + "_q8_mmq_wmma");
        for (const auto& name : names) {
            CUfunction function = nullptr;
            if (g_api.cuModuleGetFunction(&function, g_module, name.c_str()) == 0)
                g_functions[name] = function;
        }
    }
    return 0;
}

extern "C" int flyweight_gpu_rms_norm(
    std::uint64_t input,
    std::uint64_t weights,
    std::uint64_t output,
    std::int32_t size,
    float epsilon,
    std::int32_t one_centered
) {
    if (g_kernels.rms_norm == nullptr) {
        return -1;
    }
    void* args[] = {
        &input, &weights, &output, &size, &epsilon, &one_centered,
    };
    if (launch(g_kernels.rms_norm, 1, 1, kThreadsPerBlock, args) != 0) {
        return -2;
    }
    return 0;
}

extern "C" int flyweight_gpu_q4_matvec(
    std::uint64_t packed,
    std::uint64_t scales,
    std::uint64_t input,
    std::uint64_t output,
    std::uint64_t stream,
    std::int32_t rows,
    std::int32_t columns
) {
    if (g_kernels.q4_matvec == nullptr || g_context == nullptr
        || packed == 0 || scales == 0 || input == 0 || output == 0
        || rows <= 0 || columns <= 0
        || g_api.cuCtxSetCurrent(g_context) != 0) {
        return -1;
    }
    void* args[] = {
        &packed, &scales, &input, &output, &rows, &columns,
    };
    return launch(
        g_kernels.q4_matvec,
        static_cast<unsigned int>(rows), 1, kThreadsPerBlock, args,
        0, reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_scaled_add(
    std::uint64_t target,
    std::uint64_t source,
    float scale,
    std::int32_t elements
) {
    if (g_kernels.scaled_add == nullptr || target == 0 || source == 0
        || elements <= 0) {
        return -1;
    }
    void* args[] = {&target, &source, &scale, &elements};
    const auto blocks = static_cast<unsigned int>(
        (elements + static_cast<std::int32_t>(kThreadsPerBlock) - 1)
        / static_cast<std::int32_t>(kThreadsPerBlock)
    );
    return launch(g_kernels.scaled_add, blocks, 1, kThreadsPerBlock, args)
        == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_attention(
    std::uint64_t query,
    std::uint64_t keys,
    std::uint64_t values,
    std::uint64_t output,
    std::int32_t heads,
    std::int32_t kv_heads,
    std::int32_t head_dim,
    std::int32_t tokens,
    float scale
) {
    if (g_kernels.attention == nullptr || query == 0 || keys == 0
        || values == 0 || output == 0 || heads <= 0 || kv_heads <= 0
        || head_dim <= 0 || tokens <= 0 || heads % kv_heads != 0) {
        return -1;
    }
    std::int32_t capacity = tokens;
    void* args[] = {
        &query, &keys, &values, &output, &heads, &kv_heads,
        &head_dim, &tokens, &capacity, &scale,
    };
    return launch(
        g_kernels.attention,
        static_cast<unsigned int>(heads), 1, kThreadsPerBlock, args
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_attention_cache(
    std::uint64_t query, std::uint64_t keys, std::uint64_t values,
    std::uint64_t output, std::int32_t heads, std::int32_t kv_heads,
    std::int32_t head_dim, std::int32_t tokens, std::int32_t capacity,
    float scale
) {
    if (g_kernels.attention == nullptr || query == 0 || keys == 0
        || values == 0 || output == 0 || heads <= 0 || kv_heads <= 0
        || head_dim <= 0 || tokens <= 0 || capacity < tokens
        || heads % kv_heads != 0) return -1;
    void* args[] = {&query, &keys, &values, &output, &heads, &kv_heads,
                    &head_dim, &tokens, &capacity, &scale};
    return launch(g_kernels.attention, static_cast<unsigned int>(heads), 1,
                  kThreadsPerBlock, args) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_kv_append(
    std::uint64_t current_keys, std::uint64_t current_values,
    std::uint64_t cache_keys, std::uint64_t cache_values,
    std::int32_t kv_heads, std::int32_t head_dim,
    std::int32_t position, std::int32_t capacity
) {
    if (g_kernels.kv_append == nullptr || current_keys == 0
        || current_values == 0 || cache_keys == 0 || cache_values == 0
        || kv_heads <= 0 || head_dim <= 0 || position < 0
        || position >= capacity) return -1;
    void* args[] = {&current_keys, &current_values, &cache_keys,
                    &cache_values, &kv_heads, &head_dim, &position,
                    &capacity};
    return launch(g_kernels.kv_append,
                  static_cast<unsigned int>(kv_heads), 1,
                  kThreadsPerBlock, args) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_q4_moe(
    std::uint64_t gate_up_packed,
    std::uint64_t gate_up_scales,
    std::uint64_t down_packed,
    std::uint64_t down_scales,
    std::uint64_t weights,
    std::uint64_t input,
    std::uint64_t gate_output,
    std::uint64_t activated,
    std::uint64_t output,
    std::uint64_t stream,
    std::int32_t expert_count,
    std::int32_t hidden_size,
    std::int32_t intermediate_size
) {
    if (g_kernels.q4_silu == nullptr
        || g_kernels.q4_weighted == nullptr
        || gate_up_packed == 0 || gate_up_scales == 0 || down_packed == 0
        || down_scales == 0 || weights == 0 || input == 0
        || gate_output == 0 || activated == 0 || output == 0
        || expert_count <= 0 || hidden_size <= 0 || intermediate_size <= 0
        || g_context == nullptr || g_api.cuCtxSetCurrent(g_context) != 0) {
        return -1;
    }
    void* gate_args[] = {
        &gate_up_packed, &gate_up_scales, &input, &activated,
        &intermediate_size, &hidden_size, &expert_count,
    };
    if (launch(
            g_kernels.q4_silu,
            static_cast<unsigned int>(intermediate_size),
            static_cast<unsigned int>(expert_count), kThreadsPerBlock,
            gate_args, 0, reinterpret_cast<CUstream>(stream)
        ) != 0) {
        return -2;
    }
    void* down_args[] = {
        &down_packed, &down_scales, &activated, &weights, &output,
        &hidden_size, &intermediate_size, &expert_count,
    };
    if (launch(
            g_kernels.q4_weighted,
            static_cast<unsigned int>(hidden_size), 1, kThreadsPerBlock,
            down_args, 0, reinterpret_cast<CUstream>(stream)
        ) != 0) {
        return -3;
    }
    return 0;
}

extern "C" int flyweight_gpu_sync() {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_sync();

    if (!driver_ready()) {
        return -1;
    }
    return g_api.cuStreamSynchronize(nullptr) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_alloc(std::uint64_t bytes, std::uint64_t* pointer) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_alloc(bytes, pointer);

    if (pointer == nullptr || bytes == 0 || !driver_ready()) return -1;
    CUdeviceptr allocation = 0;
    if (g_api.cuMemAlloc(&allocation, static_cast<size_t>(bytes)) != 0) return -2;
    *pointer = static_cast<std::uint64_t>(allocation);
    return 0;
}

extern "C" int flyweight_gpu_free(std::uint64_t pointer) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_free(pointer);

    if (pointer == 0) return 0;
    if (!driver_ready()) return -1;
    return g_api.cuMemFree(static_cast<CUdeviceptr>(pointer)) == 0 ? 0 : -2;
}

namespace {
// CUmemLocation, CUmemAllocationProp and CUmemAccessDesc of the CUDA headers,
// for pinned memory on this device.
struct PageLocation {
    int type;  // CU_MEM_LOCATION_TYPE_DEVICE = 1
    int id;
};
struct PageProperties {
    int type;  // CU_MEM_ALLOCATION_TYPE_PINNED = 1
    int handle_types;
    PageLocation location;
    void* win32_metadata;
    unsigned char compression, rdma;
    unsigned short usage;
    unsigned char reserved[4];
};
struct PageAccess {
    PageLocation location;
    int flags;  // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
};
PageProperties page_properties() {
    PageProperties properties{};
    properties.type = 1;
    properties.location = {1, static_cast<int>(g_device)};
    return properties;
}
}  // namespace

extern "C" std::uint64_t flyweight_gpu_page_bytes(void) {
    if (flyweight_backend_is_cpu() || !driver_ready()) return 0;
    if (!g_api.cuMemGetAllocationGranularity || !g_api.cuMemAddressReserve ||
        !g_api.cuMemAddressFree || !g_api.cuMemCreate || !g_api.cuMemRelease ||
        !g_api.cuMemMap || !g_api.cuMemUnmap || !g_api.cuMemSetAccess)
        return 0;
    constexpr int kVirtualMemorySupported = 102;
    int supported = 0;
    if (g_api.cuDeviceGetAttribute(&supported, kVirtualMemorySupported, g_device) != 0 || !supported)
        return 0;
    const auto properties = page_properties();
    size_t bytes = 0;
    return g_api.cuMemGetAllocationGranularity(&bytes, &properties, 0) == 0 ? bytes : 0;
}

extern "C" int flyweight_gpu_range_reserve(std::uint64_t bytes, std::uint64_t* address) {
    if (address == nullptr || bytes == 0 || !flyweight_gpu_page_bytes()) return -1;
    CUdeviceptr base = 0;
    if (g_api.cuMemAddressReserve(&base, static_cast<size_t>(bytes), 0, 0, 0) != 0) return -2;
    *address = static_cast<std::uint64_t>(base);
    return 0;
}

extern "C" int flyweight_gpu_range_release(std::uint64_t address, std::uint64_t bytes) {
    if (address == 0) return 0;
    if (!flyweight_gpu_page_bytes()) return -1;
    return g_api.cuMemAddressFree(
        static_cast<CUdeviceptr>(address), static_cast<size_t>(bytes)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_page_create(std::uint64_t bytes, std::uint64_t* page) {
    if (page == nullptr || bytes == 0 || !flyweight_gpu_page_bytes()) return -1;
    const auto properties = page_properties();
    unsigned long long handle = 0;
    if (g_api.cuMemCreate(&handle, static_cast<size_t>(bytes), &properties, 0) != 0) return -2;
    *page = handle;
    return 0;
}

extern "C" int flyweight_gpu_page_destroy(std::uint64_t page) {
    if (page == 0) return 0;
    if (!driver_ready() || !g_api.cuMemRelease) return -1;
    return g_api.cuMemRelease(page) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_page_map(
        std::uint64_t address, std::uint64_t bytes, std::uint64_t page) {
    if (!address || !bytes || !page || !driver_ready() || !g_api.cuMemMap) return -1;
    const auto base = static_cast<CUdeviceptr>(address);
    if (g_api.cuMemMap(base, static_cast<size_t>(bytes), 0, page, 0) != 0) return -2;
    const PageAccess access{{1, static_cast<int>(g_device)}, 3};
    if (g_api.cuMemSetAccess(base, static_cast<size_t>(bytes), &access, 1) == 0) return 0;
    g_api.cuMemUnmap(base, static_cast<size_t>(bytes));
    return -3;
}

extern "C" int flyweight_gpu_page_unmap(std::uint64_t address, std::uint64_t bytes) {
    if (!address || !bytes || !driver_ready() || !g_api.cuMemUnmap) return -1;
    return g_api.cuMemUnmap(
        static_cast<CUdeviceptr>(address), static_cast<size_t>(bytes)) == 0 ? 0 : -2;
}

#if defined(_WIN32)
namespace {
// The adapter the CUDA device is, as DXGI sees it: by LUID, or the first
// NVIDIA adapter when the driver does not tell. dxgi.dll is loaded by hand so
// the library keeps no import the CPU-only machines would have to satisfy.
IDXGIAdapter3* budget_adapter() {
    static IDXGIAdapter3* adapter = nullptr;
    static int device = -2;
    if (device == g_device) return adapter;
    device = g_device;
    if (adapter != nullptr) adapter->Release();
    adapter = nullptr;
    HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    if (dxgi == nullptr) return nullptr;
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<Create>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return nullptr;
    LUID luid{};
    bool have_luid = false;
    if (HMODULE cuda = GetModuleHandleW(L"nvcuda.dll")) {
        using GetLuid = CUresult(*)(char*, unsigned int*, CUdevice);
        const auto get = reinterpret_cast<GetLuid>(GetProcAddress(cuda, "cuDeviceGetLuid"));
        unsigned int mask = 0;
        have_luid = get != nullptr && get(reinterpret_cast<char*>(&luid), &mask, g_device) == 0;
    }
    IDXGIAdapter1* candidate = nullptr;
    for (UINT index = 0; adapter == nullptr && factory->EnumAdapters1(index, &candidate) == S_OK; ++index) {
        DXGI_ADAPTER_DESC1 description{};
        if (SUCCEEDED(candidate->GetDesc1(&description)) &&
            (have_luid ? description.AdapterLuid.LowPart == luid.LowPart &&
                         description.AdapterLuid.HighPart == luid.HighPart
                       : description.VendorId == 0x10DE))
            candidate->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter));
        candidate->Release();
    }
    factory->Release();
    return adapter;
}
}  // namespace
#endif

// What Windows lets this process keep in dedicated video memory right now, and
// what it holds. WDDM lowers the budget when other programs (a browser on the
// monitor this GPU drives) ask for memory, and moves what is over it to system
// memory, which is many times slower to compute from; a process that frees
// down to its budget gets its speed back. Nonzero where there is no such
// budget: Linux, ROCm, the CPU backend.
namespace {
std::uint64_t g_pretend_budget = 0, g_pretend_usage = 0;
}
extern "C" int flyweight_gpu_memory_budget(std::uint64_t* budget, std::uint64_t* usage) {
    if (budget == nullptr || usage == nullptr) return -1;
    if (g_pretend_budget != 0) {
        *budget = g_pretend_budget;
        *usage = g_pretend_usage;
        return 0;
    }
#if defined(_WIN32)
    if (flyweight_backend_is_cpu() || platform_is_hip() || !driver_ready()) return -1;
    IDXGIAdapter3* adapter = budget_adapter();
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (adapter == nullptr ||
        FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
        return -2;
    *budget = info.Budget;
    *usage = info.CurrentUsage;
    return 0;
#else
    return -1;
#endif
}

// For tests: answer flyweight_gpu_memory_budget with these on any system and
// backend, until `budget` is 0 again.
extern "C" void flyweight_gpu_memory_budget_pretend(std::uint64_t budget, std::uint64_t usage) {
    g_pretend_budget = budget;
    g_pretend_usage = usage;
}

extern "C" int flyweight_gpu_host_alloc(std::uint64_t bytes, void** pointer) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_host_alloc(bytes, pointer);

    if (pointer == nullptr || bytes == 0 || !driver_ready()) return -1;
    return g_api.cuMemHostAlloc(pointer, static_cast<size_t>(bytes), 0) == 0
        ? 0 : -2;
}

// Pinned host memory the device can also address: kernels write it directly
// over the bus, with no copy-engine transfer, and the host reads it once an
// event recorded after the writing kernel has completed. `device` is the
// address a kernel uses. Not on the CPU backend, which has no separate device.
extern "C" int flyweight_gpu_host_alloc_mapped(
    std::uint64_t bytes, void** pointer, std::uint64_t* device
) {
    if (flyweight_backend_is_cpu()) return -1;
    if (pointer == nullptr || device == nullptr || bytes == 0 || !driver_ready()
        || g_api.cuMemHostGetDevicePointer == nullptr) return -1;
    void* host = nullptr;
    if (g_api.cuMemHostAlloc(&host, static_cast<size_t>(bytes),
                             0x01 /* portable */ | 0x02 /* device-mapped */) != 0
        || host == nullptr) return -2;
    CUdeviceptr address = 0;
    if (g_api.cuMemHostGetDevicePointer(&address, host, 0) != 0 || address == 0) {
        g_api.cuMemFreeHost(host);
        return -3;
    }
    *pointer = host;
    *device = static_cast<std::uint64_t>(address);
    return 0;
}

extern "C" int flyweight_gpu_host_free(void* pointer) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_host_free(pointer);

    if (pointer == nullptr) return 0;
    if (!driver_ready()) return -1;
    return g_api.cuMemFreeHost(pointer) == 0 ? 0 : -1;
}

// Page-lock an existing host range (e.g. the model mmap) so cuMemcpyHtoDAsync
// DMAs straight from it with no CPU staging copy. Read-only file mappings need
// the READ_ONLY flag; fall back to portable/plain for older drivers.
extern "C" int flyweight_gpu_host_register(const void* pointer, std::uint64_t bytes) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_host_register(pointer, bytes);

    if (pointer == nullptr || bytes == 0) return -1;
    if (g_api.cuMemHostRegister == nullptr) return -3;
    // Binds the primary context on this thread (driver_ready). Without that
    // the call worked only on the thread that ran flyweight_gpu_init, which
    // made background registration (a worker pinning expert tensors while the
    // main thread decodes) fail with INVALID_CONTEXT.
    if (!driver_ready()) return -1;
    void* host = const_cast<void*>(pointer);
    // READ_ONLY (0x08) is unsupported on many drivers (CUDA_ERROR_NOT_SUPPORTED);
    // PORTABLE (0x01) works once the mapping is writable copy-on-write.
    for (unsigned int flags : {0x08u, 0x01u, 0x00u}) {
        if (g_api.cuMemHostRegister(host, static_cast<size_t>(bytes), flags) == 0) return 0;
    }
    return -2;
}

extern "C" int flyweight_gpu_host_unregister(const void* pointer) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_host_unregister(pointer);

    if (pointer == nullptr) return 0;
    if (g_api.cuMemHostUnregister == nullptr) return -3;
    if (!driver_ready()) return -1;
    return g_api.cuMemHostUnregister(const_cast<void*>(pointer)) == 0 ? 0 : -1;
}

extern "C" int flyweight_gpu_upload(
    std::uint64_t destination, const void* source, std::uint64_t bytes,
    std::uint64_t stream
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_upload(destination, source, bytes, stream);

    if (destination == 0 || source == nullptr || bytes == 0 || !driver_ready())
        return -1;
    return g_api.cuMemcpyHtoDAsync(
        static_cast<CUdeviceptr>(destination), source, static_cast<size_t>(bytes),
        reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_upload_sync(
    std::uint64_t destination, const void* source, std::uint64_t bytes
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_upload_sync(destination, source, bytes);

    if (destination == 0 || source == nullptr || bytes == 0 || !driver_ready())
        return -1;
    // cuMemcpyHtoD returns once pageable memory is staged, with the copy to the
    // device still queued on the default stream. The runtimes' own streams are
    // non-blocking and do not wait for that one, so a first token could compute
    // from weights still on their way: 2% of small uploads read back stale on
    // an idle GPU, half of them on a busy one.
    const auto landed = [] {
        return g_api.cuStreamSynchronize(nullptr) == 0 ? 0 : -2;
    };
    const CUresult direct = g_api.cuMemcpyHtoD(
        static_cast<CUdeviceptr>(destination), source, static_cast<size_t>(bytes));
    if (direct == 0) return landed();
    // A source that straddles the edge of a page-locked range is refused
    // (CUDA_ERROR_INVALID_VALUE). That happens when another runtime on the
    // same model has registered its expert spans for direct paging: a static
    // tensor sharing a page with that span is half registered. The error is
    // not sticky, so bounce the copy through ordinary heap memory instead.
    if (direct != 1) return -2;
    constexpr std::uint64_t kBounceBytes = 16ull << 20;
    std::vector<std::uint8_t> bounce(static_cast<std::size_t>(std::min(bytes, kBounceBytes)));
    const auto* bytes_in = static_cast<const std::uint8_t*>(source);
    for (std::uint64_t offset = 0; offset < bytes; offset += kBounceBytes) {
        const auto chunk = std::min(kBounceBytes, bytes - offset);
        std::memcpy(bounce.data(), bytes_in + offset, static_cast<std::size_t>(chunk));
        if (g_api.cuMemcpyHtoD(static_cast<CUdeviceptr>(destination + offset),
                               bounce.data(), static_cast<size_t>(chunk)) != 0)
            return -2;
    }
    return landed();
}

extern "C" int flyweight_gpu_download(
    void* destination, std::uint64_t source, std::uint64_t bytes,
    std::uint64_t stream
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_download(destination, source, bytes, stream);

    if (destination == nullptr || source == 0 || bytes == 0 || !driver_ready())
        return -1;
    return g_api.cuMemcpyDtoHAsync(
        destination, static_cast<CUdeviceptr>(source), static_cast<size_t>(bytes),
        reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_copy_device(
    std::uint64_t destination, std::uint64_t source, std::uint64_t bytes,
    std::uint64_t stream
) {
    if (flyweight_backend_is_cpu())
        return flyweight_cpu_copy_device(destination, source, bytes, stream);

    if (destination == 0 || source == 0 || bytes == 0 || !driver_ready())
        return -1;
    return g_api.cuMemcpyDtoDAsync(
        static_cast<CUdeviceptr>(destination), static_cast<CUdeviceptr>(source),
        static_cast<size_t>(bytes), reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_memset(
    std::uint64_t destination, std::uint8_t value, std::uint64_t bytes,
    std::uint64_t stream
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_memset(destination, value, bytes, stream);

    if (destination == 0 || bytes == 0 || !driver_ready()) return -1;
    return g_api.cuMemsetD8Async(
        static_cast<CUdeviceptr>(destination), value, static_cast<size_t>(bytes),
        reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_stream_create(std::uint64_t* stream) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_stream_create(stream);

    if (stream == nullptr || !driver_ready()) return -1;
    CUstream created = nullptr;
    if (g_api.cuStreamCreate(&created, 1) != 0) return -2;
    *stream = reinterpret_cast<std::uint64_t>(created);
    return 0;
}

static void nvfp4_clear_cublas_plans();

extern "C" int flyweight_gpu_stream_destroy(std::uint64_t stream) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_stream_destroy(stream);

    if (stream == 0) return 0;
    if (!driver_ready()) return -1;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    {
        // NVFP4 scratch is process-global and remembers the stream that last
        // used it. Release it before that stream becomes invalid; otherwise
        // model reloads retain VRAM and later try to synchronize a stale handle.
        std::lock_guard<std::mutex> lock(g_cublas_mutex);
        if (g_nvfp4_scratch.stream == cuda_stream) {
            // Free only after a successful drain: a failed synchronize means
            // work may still be reading these buffers, and freeing them then
            // trades a bounded leak for a use-after-free. The handles are
            // forgotten either way -- they must not outlive the stream.
            const bool drained =
                g_api.cuStreamSynchronize(cuda_stream) == 0;
            if (drained) {
                const auto release = [](CUdeviceptr pointer) {
                    if (pointer) g_api.cuMemFree(pointer);
                };
                release(g_nvfp4_scratch.weight_values);
                release(g_nvfp4_scratch.weight_scales);
                release(g_nvfp4_scratch.input_values);
                release(g_nvfp4_scratch.input_scales);
                release(g_nvfp4_scratch.projected);
                release(g_nvfp4_scratch.expert_pointers);
                release(g_nvfp4_scratch.activated);
                // The dense repack cache is keyed by arena addresses that die
                // with the runtime this stream served; a reload would other-
                // wise hit stale entries at recycled addresses.
                for (const auto& entry : g_nvfp4_dense_repacks) {
                    release(entry.second.values);
                    release(entry.second.scales);
                }
                g_nvfp4_dense_repacks.clear();
                g_nvfp4_dense_refused.clear();
                // The cuBLASLt plans are host objects keyed by shape and
                // only ever dropped when the scratch grows; a reload that
                // never regrows it would keep them for the process lifetime.
                nvfp4_clear_cublas_plans();
            }
            const CUevent handoff = g_nvfp4_scratch.handoff;
            g_nvfp4_scratch = Nvfp4Scratch{};
            // The handoff event belongs to the context, not the stream; it
            // stays usable for the next scratch owner.
            g_nvfp4_scratch.handoff = handoff;
        }
    }
    return g_api.cuStreamDestroy(cuda_stream) == 0
        ? 0 : -1;
}

extern "C" int flyweight_gpu_stream_sync(std::uint64_t stream) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_stream_sync(stream);

    if (!driver_ready()) return -1;
    return g_api.cuStreamSynchronize(reinterpret_cast<CUstream>(stream)) == 0
        ? 0 : -1;
}

extern "C" int flyweight_gpu_stream_query(std::uint64_t stream) {
    if (flyweight_backend_is_cpu()) return 0;

    if (g_api.cuStreamQuery == nullptr || !driver_ready()) return -1;
    // Queried purely for its side effect on WDDM: submission of the batched
    // command buffer. 0 = idle, 1 = work still pending, -1 = error.
    const CUresult result =
        g_api.cuStreamQuery(reinterpret_cast<CUstream>(stream));
    if (result == 0) return 0;
    return result == 600 /* CUDA_ERROR_NOT_READY */ ? 1 : -1;
}

extern "C" int flyweight_gpu_graph_begin(std::uint64_t stream) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_graph_begin(stream);

    if (stream == 0 || g_api.cuStreamBeginCapture == nullptr || !driver_ready())
        return -1;
    return g_api.cuStreamBeginCapture(
        reinterpret_cast<CUstream>(stream), 2 /* relaxed */
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_graph_end(
    std::uint64_t stream, std::uint64_t* handle
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_graph_end(stream, handle);

    if (stream == 0 || handle == nullptr || g_api.cuStreamEndCapture == nullptr
        || !driver_ready())
        return -1;
    *handle = 0;
    void* graph = nullptr;
    if (g_api.cuStreamEndCapture(reinterpret_cast<CUstream>(stream), &graph) != 0
        || graph == nullptr)
        return -2;
    void* executable = nullptr;
    const int status = g_api.cuGraphInstantiateWithFlags(&executable, graph, 0);
    g_api.cuGraphDestroy(graph);
    if (status != 0 || executable == nullptr) return -3;
    *handle = reinterpret_cast<std::uint64_t>(executable);
    return 0;
}

extern "C" int flyweight_gpu_graph_launch(
    std::uint64_t graph, std::uint64_t stream
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_graph_launch(graph, stream);

    if (graph == 0 || stream == 0 || g_api.cuGraphLaunch == nullptr
        || !driver_ready()) return -1;
    return g_api.cuGraphLaunch(
        reinterpret_cast<void*>(graph), reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_graph_destroy(std::uint64_t graph) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_graph_destroy(graph);

    if (graph == 0) return 0;
    if (g_api.cuGraphExecDestroy == nullptr || !driver_ready()) return -1;
    return g_api.cuGraphExecDestroy(reinterpret_cast<void*>(graph)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_event_create(std::uint64_t* event) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_event_create(event);

    if (event == nullptr || !driver_ready()) return -1;
    CUevent created = nullptr;
    if (g_api.cuEventCreate(&created, 2 /* disable timing */) != 0) return -2;
    *event = reinterpret_cast<std::uint64_t>(created);
    return 0;
}

extern "C" int flyweight_gpu_timed_event_create(std::uint64_t* event) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_timed_event_create(event);

    if (event == nullptr || !driver_ready()) return -1;
    CUevent created = nullptr;
    if (g_api.cuEventCreate(&created, 0) != 0) return -2;
    *event = reinterpret_cast<std::uint64_t>(created);
    return 0;
}

extern "C" int flyweight_gpu_event_record(
    std::uint64_t event, std::uint64_t stream
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_event_record(event, stream);

    if (event == 0 || !driver_ready()) return -1;
    return g_api.cuEventRecord(
        reinterpret_cast<CUevent>(event), reinterpret_cast<CUstream>(stream)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_event_sync(std::uint64_t event) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_event_sync(event);

    if (event == 0 || !driver_ready()) return -1;
    return g_api.cuEventSynchronize(reinterpret_cast<CUevent>(event)) == 0
        ? 0 : -2;
}

// Non-blocking: 1 when every piece of work the event covers has finished,
// 0 while it is still pending, negative on error.
extern "C" int flyweight_gpu_event_query(std::uint64_t event) {
    if (flyweight_backend_is_cpu()) return 1;
    if (event == 0 || !driver_ready() || g_api.cuEventQuery == nullptr) return -1;
    const CUresult status = g_api.cuEventQuery(reinterpret_cast<CUevent>(event));
    if (status == 0) return 1;
    return status == 600 ? 0 : -2;  // CUDA_ERROR_NOT_READY / hipErrorNotReady
}

extern "C" int flyweight_gpu_stream_wait_event(
    std::uint64_t stream, std::uint64_t event
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_stream_wait_event(stream, event);

    if (event == 0 || !driver_ready()) return -1;
    return g_api.cuStreamWaitEvent(
        reinterpret_cast<CUstream>(stream), reinterpret_cast<CUevent>(event), 0
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_event_destroy(std::uint64_t event) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_event_destroy(event);

    if (event == 0) return 0;
    if (!driver_ready()) return -1;
    return g_api.cuEventDestroy(reinterpret_cast<CUevent>(event)) == 0
        ? 0 : -1;
}

extern "C" int flyweight_gpu_event_elapsed(
    std::uint64_t start, std::uint64_t end, float* milliseconds
) {
    if (flyweight_backend_is_cpu()) return flyweight_cpu_event_elapsed(start, end, milliseconds);

    if (start == 0 || end == 0 || milliseconds == nullptr || !driver_ready())
        return -1;
    return g_api.cuEventElapsedTime(
        milliseconds, reinterpret_cast<CUevent>(start),
        reinterpret_cast<CUevent>(end)
    ) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_q8_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!g_kernels.q8_matvec_transposed || !packed || !input || !output
        || input_size <= 0 || output_size <= 0) return -1;
    void* args[] = {&packed, &input, &output, &input_size, &output_size};
    const auto blocks = static_cast<unsigned int>((output_size + 7) / 8);
    return launch(g_kernels.q8_matvec_transposed, blocks, 1, 256, args, 0,
                  reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

// Q4_K, with the sub-block scale unpack amortized across a warp.
//
// The generic `q4k_matvec_transposed_warp` below calls `q4k_value` per element,
// which re-derives the block offsets and reloads both f16 scales to produce
// four bits -- instruction-bound, not bandwidth-bound, and measured at 58-131
// GB/s on a card that does ~670. `bailing_q4k_matvec` was written to fix that
// and has been compiled and resolved into the function table all along with
// nothing to launch it; this is that launcher.
//
// Block per row, one warp per 32-element sub-block, block-reduced at the end,
// so the launch geometry differs from the warp-per-row kernels. Returns -1 when
// the kernel is absent, which is what lets the caller fall back.
extern "C" int flyweight_gpu_q4k_matvec_subblock(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!packed || !input || !output || input_size <= 0 || output_size <= 0)
        return -1;
    // The kernel walks whole 32-element sub-blocks; a ragged row would read
    // past the last one.
    if (input_size % 32 != 0) return -1;
    auto it = g_functions.find("bailing_q4k_matvec");
    if (it == g_functions.end()) return -1;
    void* args[] = {&packed, &input, &output, &input_size, &output_size};
    return launch(it->second, static_cast<unsigned int>(output_size), 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_q4k_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!packed || !input || !output || input_size <= 0 || output_size <= 0)
        return -1;
    CUfunction function = nullptr;
    bool warp_mapped = false;
    auto it = g_functions.find("q4k_matvec_transposed_warp");
    if (it == g_functions.end()) it = g_functions.find("q4k_matvec_transposed");
    else warp_mapped = true;
    if (it != g_functions.end()) function = it->second;
    if (!function) return -1;
    void* args[] = {&packed, &input, &output, &input_size, &output_size};
    const auto blocks = warp_mapped
        ? static_cast<unsigned int>((output_size + 7) / 8)
        : static_cast<unsigned int>(output_size);
    return launch(function, blocks, 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

namespace {

// Prefer the warp-per-row implementation while retaining the original
// block-per-row entry point as a compatibility fallback.
int launch_kquant_matvec(
    const char* warp_name, const char* fallback_name,
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!packed || !input || !output || input_size <= 0 || output_size <= 0)
        return -1;
    bool warp_mapped = std::strcmp(warp_name, fallback_name) != 0;
    auto it = g_functions.find(warp_mapped ? warp_name : fallback_name);
    if (it == g_functions.end() && warp_mapped) {
        warp_mapped = false;
        it = g_functions.find(fallback_name);
    }
    if (it == g_functions.end() || !it->second) return -1;
    void* args[] = {&packed, &input, &output, &input_size, &output_size};
    const auto blocks = warp_mapped
        ? static_cast<unsigned int>((output_size + 7) / 8)
        : static_cast<unsigned int>(output_size);
    return launch(it->second, blocks, 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

} // namespace

extern "C" int flyweight_gpu_q2k_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "q2k_matvec_transposed_warp", "q2k_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_q3k_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "q3k_matvec_transposed_warp", "q3k_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_q5k_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "q5k_matvec_transposed_warp", "q5k_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq2xxs_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq2xxs_matvec_transposed_warp", "iq2xxs_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq1m_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq1m_matvec_transposed_warp", "iq1m_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq1s_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq1s_matvec_transposed_warp", "iq1s_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq3xxs_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq3xxs_matvec_transposed_warp", "iq3xxs_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq2s_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq2s_matvec_transposed_warp", "iq2s_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq3s_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq3s_matvec_transposed_warp", "iq3s_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq2xs_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq2xs_matvec_transposed_warp", "iq2xs_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_iq4xs_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    return launch_kquant_matvec(
        "iq4xs_matvec_transposed_warp", "iq4xs_matvec_transposed",
        packed, input, output, input_size, output_size, stream);
}

extern "C" int flyweight_gpu_q6k_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!packed || !input || !output || input_size <= 0 || output_size <= 0)
        return -1;
    CUfunction function = nullptr;
    bool warp_mapped = false;
    auto it = g_functions.find("q6k_matvec_transposed_warp");
    if (it == g_functions.end()) it = g_functions.find("q6k_matvec_transposed");
    else warp_mapped = true;
    if (it != g_functions.end()) function = it->second;
    if (!function) return -1;
    void* args[] = {&packed, &input, &output, &input_size, &output_size};
    const auto blocks = warp_mapped
        ? static_cast<unsigned int>((output_size + 7) / 8)
        : static_cast<unsigned int>(output_size);
    return launch(function, blocks, 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_bf16_matvec_transposed(
    std::uint64_t packed, std::uint64_t input, std::uint64_t output,
    std::int32_t input_size, std::int32_t output_size, std::uint64_t stream
) {
    if (!g_kernels.bf16_matvec || !packed || !input || !output
        || input_size <= 0 || output_size <= 0) return -1;
    // bf16_matvec takes (rows, columns), i.e. the output/input sizes in the
    // opposite order from the quantized transposed matvecs.
    void* args[] = {&packed, &input, &output, &output_size, &input_size};
    return launch(g_kernels.bf16_matvec, static_cast<unsigned int>(output_size),
                  1, 256, args, 0,
                  reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_route_topk(
    std::uint64_t logits, std::uint64_t selected, std::uint64_t weights,
    std::int32_t experts, std::int32_t top_k, std::uint64_t stream
) {
    if (!g_kernels.route_topk || !logits || !selected || !weights
        || experts <= 0 || top_k <= 0 || top_k > experts) return -1;
    void* args[] = {&logits, &selected, &weights, &experts, &top_k};
    return launch(g_kernels.route_topk, 1, 1, 256, args,
                  static_cast<unsigned int>(experts * sizeof(float)),
                  reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_sampling_topk(
    std::uint64_t logits, std::uint64_t selected,
    std::uint64_t selected_logits, std::uint64_t sort_indices_a,
    std::uint64_t sort_values_a, std::uint64_t sort_indices_b,
    std::uint64_t sort_values_b, std::int32_t vocabulary,
    std::int32_t top_k, std::uint64_t stream
) {
    if (!g_kernels.sampling_block_topk_logits
        || !g_kernels.sampling_block_topk_pairs || !logits || !selected
        || !selected_logits || !sort_indices_a || !sort_values_a
        || !sort_indices_b || !sort_values_b
        || vocabulary <= 0 || top_k <= 0 || top_k > 256
        || top_k > vocabulary) return -1;
    // 256 must track workspace::kSamplingTopKCapacity: the sort buffers hold
    // blocks * top_k pairs, and the merge loop below only makes progress
    // while top_k is comfortably under items_per_block.
    constexpr std::int32_t items_per_block = 1024;
    std::int32_t blocks = (vocabulary + items_per_block - 1) / items_per_block;
    if (blocks > 256) return -1;
    auto cuda_stream = reinterpret_cast<CUstream>(stream);
    void* first_args[] = {
        &logits, &sort_indices_a, &sort_values_a, &vocabulary, &top_k
    };
    if (launch(g_kernels.sampling_block_topk_logits,
               static_cast<unsigned int>(blocks), 1, 256,
               first_args, 0, cuda_stream) != 0) return -2;
    std::int32_t count = blocks * top_k;
    std::uint64_t input_indices = sort_indices_a;
    std::uint64_t input_values = sort_values_a;
    std::uint64_t output_indices = sort_indices_b;
    std::uint64_t output_values = sort_values_b;
    while (count > items_per_block) {
        blocks = (count + items_per_block - 1) / items_per_block;
        void* merge_args[] = {
            &input_indices, &input_values, &output_indices, &output_values,
            &count, &top_k
        };
        if (launch(g_kernels.sampling_block_topk_pairs,
                   static_cast<unsigned int>(blocks), 1, 256,
                   merge_args, 0, cuda_stream) != 0) return -2;
        count = blocks * top_k;
        std::swap(input_indices, output_indices);
        std::swap(input_values, output_values);
    }
    void* final_args[] = {
        &input_indices, &input_values, &selected, &selected_logits,
        &count, &top_k
    };
    if (launch(g_kernels.sampling_block_topk_pairs, 1, 1, 256,
               final_args, 0, cuda_stream) != 0) return -2;
    return 0;
}

extern "C" int flyweight_gpu_q5_grouped_swiglu(
    std::uint64_t gate_pointers, std::uint64_t up_pointers,
    std::uint64_t input, std::uint64_t activated,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) {
    if (!g_kernels.q5_grouped_swiglu || !gate_pointers || !up_pointers
        || !input || !activated || input_size <= 0 || output_size <= 0
        || experts <= 0) return -1;
    void* args[] = {&gate_pointers, &up_pointers, &input, &activated,
                    &input_size, &output_size, &experts};
    return launch(g_kernels.q5_grouped_swiglu,
                  static_cast<unsigned int>(output_size),
                  static_cast<unsigned int>(experts), 256, args, 0,
                  reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

int grouped_accumulate(
    CUfunction kernel, std::uint64_t down_pointers,
    std::uint64_t activated, std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) {
    if (!kernel || !down_pointers || !activated || !output || !weights
        || input_size <= 0 || output_size <= 0 || experts <= 0) return -1;
    void* args[] = {&down_pointers, &activated, &output, &weights,
                    &input_size, &output_size, &experts};
    return launch(kernel, static_cast<unsigned int>(output_size), 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_q6_grouped_accumulate(
    std::uint64_t down_pointers, std::uint64_t activated,
    std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) { return grouped_accumulate(g_kernels.q6_grouped_accumulate, down_pointers,
    activated, output, weights, input_size, output_size, experts, stream); }

extern "C" int flyweight_gpu_q4k_grouped_accumulate(
    std::uint64_t down_pointers, std::uint64_t activated,
    std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) { return grouped_accumulate(g_kernels.q4k_grouped_accumulate, down_pointers,
    activated, output, weights, input_size, output_size, experts, stream); }

extern "C" int flyweight_gpu_q5k_grouped_accumulate(
    std::uint64_t down_pointers, std::uint64_t activated,
    std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) { return grouped_accumulate(g_kernels.q5k_grouped_accumulate, down_pointers,
    activated, output, weights, input_size, output_size, experts, stream); }

extern "C" int flyweight_gpu_q8_grouped_accumulate(
    std::uint64_t down_pointers, std::uint64_t activated,
    std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) { return grouped_accumulate(g_kernels.q8_grouped_accumulate, down_pointers,
    activated, output, weights, input_size, output_size, experts, stream); }

extern "C" int flyweight_gpu_nvfp4_grouped_swiglu(
    std::uint64_t gate_pointers, std::uint64_t up_pointers,
    std::uint64_t input, std::uint64_t activated,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) {
    const char* tiled_env = std::getenv("FLYWEIGHT_NVFP4_TILED");
    const bool tiled = tiled_env && tiled_env[0] == '1';
    const auto kernel = tiled ? g_kernels.nvfp4_grouped_swiglu_tiled
                              : g_kernels.nvfp4_grouped_swiglu;
    if (!kernel || !gate_pointers || !up_pointers
        || !input || !activated || input_size <= 0 || output_size <= 0
        || experts <= 0) return -1;
    void* args[] = {&gate_pointers, &up_pointers, &input, &activated,
                    &input_size, &output_size, &experts};
    return launch(kernel,
                  static_cast<unsigned int>(
                      tiled ? (output_size + 7) / 8 : output_size),
                  static_cast<unsigned int>(experts), 256, args, 0,
                  reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

extern "C" int flyweight_gpu_nvfp4_grouped_accumulate(
    std::uint64_t down_pointers, std::uint64_t activated,
    std::uint64_t output, std::uint64_t weights,
    std::int32_t input_size, std::int32_t output_size,
    std::int32_t experts, std::uint64_t stream
) {
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    const char* tiled_env = std::getenv("FLYWEIGHT_NVFP4_TILED");
    const bool tiled = tiled_env && tiled_env[0] == '1';
    const auto kernel = tiled ? g_kernels.nvfp4_grouped_accumulate_tiled
                              : g_kernels.nvfp4_grouped_accumulate;
    if (!kernel || !down_pointers || !activated
        || !output || !weights || input_size <= 0 || output_size <= 0
        || experts <= 0) return -1;
    void* args[] = {&down_pointers, &activated, &output, &weights,
                    &input_size, &output_size, &experts};
    return launch(kernel,
                  static_cast<unsigned int>(
                      tiled ? (output_size + 7) / 8 : output_size), 1, 256,
                  args, 0, reinterpret_cast<CUstream>(stream)) == 0 ? 0 : -2;
}

static size_t nvfp4_cublas_scale_bytes(int outer, int inner) {
    const size_t outer_tiles = (static_cast<size_t>(outer) + 127) / 128;
    const size_t inner_tiles =
        ((static_cast<size_t>(inner) + 15) / 16 + 3) / 4;
    return outer_tiles * inner_tiles * 512;
}

static void nvfp4_clear_cublas_plans() {
    for (auto& entry : g_nvfp4_plans) {
        auto& plan = entry.second;
        if (plan.d_layout) g_cublas_lt.layout_destroy(plan.d_layout);
        if (plan.c_layout) g_cublas_lt.layout_destroy(plan.c_layout);
        if (plan.b_layout) g_cublas_lt.layout_destroy(plan.b_layout);
        if (plan.a_layout) g_cublas_lt.layout_destroy(plan.a_layout);
        if (plan.operation) g_cublas_lt.matmul_desc_destroy(plan.operation);
    }
    g_nvfp4_plans.clear();
}

// The scratch is single-buffered across streams. This used to be a full
// cuStreamSynchronize whenever prefill and decode alternated streams -- a
// host stall per alternation. Recording an event on the old stream and
// making the new one wait keeps the ordering entirely on-device. Callers
// that free the scratch (the grow path) still host-sync first.
static int nvfp4_scratch_switch_stream(CUstream cuda_stream) {
    if (g_nvfp4_scratch.stream == nullptr
        || g_nvfp4_scratch.stream == cuda_stream)
        return 0;
    if (g_nvfp4_scratch.handoff == nullptr
        && g_api.cuEventCreate(
               &g_nvfp4_scratch.handoff, 2 /* disable timing */) != 0)
        return -1;
    if (g_api.cuEventRecord(
            g_nvfp4_scratch.handoff, g_nvfp4_scratch.stream) != 0)
        return -1;
    return g_api.cuStreamWaitEvent(cuda_stream, g_nvfp4_scratch.handoff, 0)
               == 0 ? 0 : -1;
}

static int nvfp4_run_quantized_gemm(
    int input_size, int output_size, int rows, float alpha, float beta,
    std::uint64_t output, CUstream cuda_stream,
    std::uint64_t weight_values = 0, std::uint64_t weight_scales = 0,
    std::uint64_t input_values = 0, std::uint64_t input_scales = 0,
    int scale_mode = 1
) {
    constexpr int kCudaR32F = 0;
    constexpr int kCudaR4E2M1 = 33;
    constexpr int kCompute32F = 68;
    constexpr int kOpN = 0, kOpT = 1;
    constexpr int kDescTransA = 3, kDescTransB = 4;
    constexpr int kDescAScalePointer = 17, kDescBScalePointer = 18;
    constexpr int kDescAScaleMode = 31, kDescBScaleMode = 32;
    constexpr int kPreferenceMaxWorkspace = 1;
    // scale_mode 2 is VEC32_UE8M0. It occupies bit 63, which the packed key
    // below leaves free while K stays under 2^22.
    if (scale_mode == 2 && input_size >= (1 << 22)) return -1;
    const std::uint64_t key =
        (scale_mode == 2 ? (2ull << 62) : 0ull) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(input_size))
         << 40) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(output_size))
         << 16) |
        static_cast<std::uint16_t>(rows);
    auto found = g_nvfp4_plans.find(key);
    if (found == g_nvfp4_plans.end()) {
        Nvfp4LtPlan plan;
        cublasLtMatmulPreference_t preference = nullptr;
        auto cleanup = [&]() {
            if (preference) g_cublas_lt.preference_destroy(preference);
            if (plan.d_layout) g_cublas_lt.layout_destroy(plan.d_layout);
            if (plan.c_layout) g_cublas_lt.layout_destroy(plan.c_layout);
            if (plan.b_layout) g_cublas_lt.layout_destroy(plan.b_layout);
            if (plan.a_layout) g_cublas_lt.layout_destroy(plan.a_layout);
            if (plan.operation)
                g_cublas_lt.matmul_desc_destroy(plan.operation);
        };
        if (g_cublas_lt.matmul_desc_create(
                &plan.operation, kCompute32F, kCudaR32F) != 0 ||
            g_cublas_lt.layout_create(
                &plan.a_layout, kCudaR4E2M1, input_size, output_size,
                input_size) != 0 ||
            g_cublas_lt.layout_create(
                &plan.b_layout, kCudaR4E2M1, input_size, rows,
                input_size) != 0 ||
            g_cublas_lt.layout_create(
                &plan.c_layout, kCudaR32F, output_size, rows,
                output_size) != 0 ||
            g_cublas_lt.layout_create(
                &plan.d_layout, kCudaR32F, output_size, rows,
                output_size) != 0 ||
            g_cublas_lt.preference_create(&preference) != 0) {
            cleanup();
            return -1;
        }
        const void* a_scale_pointer = reinterpret_cast<const void*>(
            static_cast<std::uintptr_t>(weight_scales
                ? weight_scales : g_nvfp4_scratch.weight_scales));
        const void* b_scale_pointer = reinterpret_cast<const void*>(
            static_cast<std::uintptr_t>(input_scales
                ? input_scales : g_nvfp4_scratch.input_scales));
        size_t no_workspace = 0;
        if (g_cublas_lt.matmul_desc_set(
                plan.operation, kDescTransA, &kOpT, sizeof(kOpT)) != 0 ||
            g_cublas_lt.matmul_desc_set(
                plan.operation, kDescTransB, &kOpN, sizeof(kOpN)) != 0 ||
            g_cublas_lt.matmul_desc_set(
                plan.operation, kDescAScaleMode, &scale_mode,
                sizeof(scale_mode)) != 0 ||
            g_cublas_lt.matmul_desc_set(
                plan.operation, kDescBScaleMode, &scale_mode,
                sizeof(scale_mode)) != 0 ||
            g_cublas_lt.matmul_desc_set(
                plan.operation, kDescAScalePointer, &a_scale_pointer,
                sizeof(a_scale_pointer)) != 0 ||
            g_cublas_lt.matmul_desc_set(
                plan.operation, kDescBScalePointer, &b_scale_pointer,
                sizeof(b_scale_pointer)) != 0 ||
            g_cublas_lt.preference_set(
                preference, kPreferenceMaxWorkspace, &no_workspace,
                sizeof(no_workspace)) != 0) {
            cleanup();
            return -2;
        }
        CublasLtHeuristicResult result{};
        int result_count = 0;
        if (g_cublas_lt.heuristic(
                g_cublas_lt_handle, plan.operation, plan.a_layout,
                plan.b_layout, plan.c_layout, plan.d_layout, preference, 1,
                &result, &result_count) != 0 ||
            result_count != 1 || result.state != 0) {
            cleanup();
            return -3;
        }
        plan.algo = result.algo;
        g_cublas_lt.preference_destroy(preference);
        preference = nullptr;
        found = g_nvfp4_plans.emplace(key, plan).first;
    }
    const auto& plan = found->second;
    if (!weight_values) weight_values = g_nvfp4_scratch.weight_values;
    if (!weight_scales) weight_scales = g_nvfp4_scratch.weight_scales;
    if (!input_values) input_values = g_nvfp4_scratch.input_values;
    if (!input_scales) input_scales = g_nvfp4_scratch.input_scales;
    const void* a_scale_pointer = reinterpret_cast<const void*>(
        static_cast<std::uintptr_t>(weight_scales));
    const void* b_scale_pointer = reinterpret_cast<const void*>(
        static_cast<std::uintptr_t>(input_scales));
    if (g_cublas_lt.matmul_desc_set(
            plan.operation, kDescAScalePointer, &a_scale_pointer,
            sizeof(a_scale_pointer)) != 0 ||
        g_cublas_lt.matmul_desc_set(
            plan.operation, kDescBScalePointer, &b_scale_pointer,
            sizeof(b_scale_pointer)) != 0)
        return -5;
    const void* a = reinterpret_cast<const void*>(
        static_cast<std::uintptr_t>(weight_values));
    const void* b = reinterpret_cast<const void*>(
        static_cast<std::uintptr_t>(input_values));
    void* d = reinterpret_cast<void*>(static_cast<std::uintptr_t>(output));
    const int status = g_cublas_lt.matmul(
        g_cublas_lt_handle, plan.operation, &alpha, a, plan.a_layout, b,
        plan.b_layout, &beta, d, plan.c_layout, d, plan.d_layout, &plan.algo,
        nullptr, 0, cuda_stream);
    return status == 0 ? 0 : -4;
}

extern "C" int flyweight_gpu_nvfp4_matmul_cublas(
    std::uint64_t weights, std::uint64_t input, std::uint64_t output,
    std::uint64_t stream, std::int32_t input_size,
    std::int32_t output_size, std::int32_t rows, float scale
) {
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!weights || !input || !output || input_size <= 0 || output_size <= 0
        || rows <= 0 || (input_size & 63) || (output_size & 15)
        || !load_cublas_lt()) return -1;
    const auto repack = g_functions.find("nvfp4_repack_cublaslt");
    const auto quantize = g_functions.find("nvfp4_quantize_cublaslt");
    if (repack == g_functions.end() || quantize == g_functions.end()) return -2;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (nvfp4_scratch_switch_stream(cuda_stream) != 0) return -3;

    const auto scale_bytes = [](std::int32_t outer, std::int32_t inner) {
        const size_t outer_tiles = (static_cast<size_t>(outer) + 127) / 128;
        const size_t inner_tiles =
            ((static_cast<size_t>(inner) + 15) / 16 + 3) / 4;
        return outer_tiles * inner_tiles * 512;
    };
    const size_t weight_value_bytes =
        static_cast<size_t>(output_size) * input_size / 2;
    const size_t weight_scale_bytes = scale_bytes(output_size, input_size);
    const size_t input_value_bytes =
        static_cast<size_t>(rows) * input_size / 2;
    const size_t input_scale_bytes = scale_bytes(rows, input_size);
    bool grow =
        weight_value_bytes > g_nvfp4_scratch.weight_values_bytes ||
        weight_scale_bytes > g_nvfp4_scratch.weight_scales_bytes ||
        input_value_bytes > g_nvfp4_scratch.input_values_bytes ||
        input_scale_bytes > g_nvfp4_scratch.input_scales_bytes;
    if (grow && g_nvfp4_scratch.stream != nullptr
        && g_api.cuStreamSynchronize(g_nvfp4_scratch.stream) != 0) return -4;
    if (grow) nvfp4_clear_cublas_plans();
    auto reserve = [&](CUdeviceptr& pointer, size_t& capacity, size_t bytes) {
        if (bytes <= capacity) return true;
        if (pointer && g_api.cuMemFree(pointer) != 0) return false;
        pointer = 0;
        capacity = 0;
        if (g_api.cuMemAlloc(&pointer, bytes) != 0) return false;
        capacity = bytes;
        return true;
    };
    if (!reserve(g_nvfp4_scratch.weight_values,
                 g_nvfp4_scratch.weight_values_bytes, weight_value_bytes) ||
        !reserve(g_nvfp4_scratch.weight_scales,
                 g_nvfp4_scratch.weight_scales_bytes, weight_scale_bytes) ||
        !reserve(g_nvfp4_scratch.input_values,
                 g_nvfp4_scratch.input_values_bytes, input_value_bytes) ||
        !reserve(g_nvfp4_scratch.input_scales,
                 g_nvfp4_scratch.input_scales_bytes, input_scale_bytes))
        return -5;
    g_nvfp4_scratch.stream = cuda_stream;

    std::uint64_t weight_values = g_nvfp4_scratch.weight_values;
    std::uint64_t weight_scales = g_nvfp4_scratch.weight_scales;
    void* repack_args[] = {
        &weights, &weight_values, &weight_scales, &output_size, &input_size};
    const unsigned int weight_blocks =
        static_cast<unsigned int>(
            (static_cast<std::uint64_t>(output_size) * input_size / 64 + 255)
            / 256);
    if (launch(repack->second, weight_blocks, 1, 256, repack_args, 0,
               cuda_stream) != 0) return -6;

    std::uint64_t input_values = g_nvfp4_scratch.input_values;
    std::uint64_t input_scales = g_nvfp4_scratch.input_scales;
    void* quantize_args[] = {
        &input, &input_values, &input_scales, &rows, &input_size};
    const unsigned int input_blocks =
        static_cast<unsigned int>(
            static_cast<std::uint64_t>(rows) * input_size / 16);
    if (launch(quantize->second, input_blocks, 1, 32, quantize_args, 0,
               cuda_stream) != 0) return -7;

    // Column-major view:
    //   A = W as KxM, op(A)=T; B = X as KxN; D = MxN.
    // D's column-major bytes are the runtime's row-major [N,M] output.
    // The descriptors, layouts, preference and heuristic query used to be
    // rebuilt and torn down on every call; nvfp4_run_quantized_gemm keeps a
    // plan per (K, M, N) -- the same cache the MoE path already uses, cleared
    // together with it when the scratch grows.
    const int status = nvfp4_run_quantized_gemm(
        input_size, output_size, rows, scale, 0.0f, output, cuda_stream,
        weight_values, weight_scales, input_values, input_scales);
    return status == 0 ? 0 : -8;
}

// The dense-projection sibling of flyweight_gpu_nvfp4_matmul_cublas. The
// uncached function repacks the weight matrix into cuBLASLt's layout on every
// call, which is inherent for the streamed experts (the scratch holds a
// different expert each time) but pathological for dense tensors: the same
// ~190 matrices live at fixed arena addresses for the life of the runtime,
// and repacking them per 64-row prefill chunk moved more bytes than the GEMMs
// computed -- measured prefill HALVED against the CUDA-core tile kernel.
// Repack each matrix once, keyed by its device address, and serve every later
// chunk from the cached copy (~1.06x the packed bytes, values + tiled
// scales). An allocation or repack failure falls back to the tile kernel via
// the error return, exactly like the uncached path.
//
// The copies are outside the memory plan, so each is made only while it fits:
// under WDDM an allocation past the end of video memory succeeds and Windows
// pages the card instead, which took a 159-token prompt of a 16.7 GB model on
// a 12 GB card from 4 to 68 seconds.
namespace {
bool nvfp4_dense_repack_fits(std::uint64_t bytes) {
    std::uint64_t room = 0, budget = 0, usage = 0;
    size_t free_bytes = 0, total_bytes = 0;
    if (!g_api.cuMemGetInfo ||
        g_api.cuMemGetInfo(&free_bytes, &total_bytes) != 0) return false;
    room = free_bytes;
    if (flyweight_gpu_memory_budget(&budget, &usage) == 0)
        room = std::min<std::uint64_t>(room, budget > usage ? budget - usage : 0);
    return room >= bytes + kNvfp4DenseRepackMargin;
}
}  // namespace

extern "C" int flyweight_gpu_nvfp4_matmul_cublas_cached(
    std::uint64_t weights, std::uint64_t input, std::uint64_t output,
    std::uint64_t stream, std::int32_t input_size,
    std::int32_t output_size, std::int32_t rows, float scale
) {
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!weights || !input || !output || input_size <= 0 || output_size <= 0
        || rows <= 0 || (input_size & 63) || (output_size & 15)
        || !load_cublas_lt()) return -1;
    const auto repack = g_functions.find("nvfp4_repack_cublaslt");
    const auto quantize = g_functions.find("nvfp4_quantize_cublaslt");
    if (repack == g_functions.end() || quantize == g_functions.end()) return -2;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (nvfp4_scratch_switch_stream(cuda_stream) != 0) return -3;

    const auto scale_bytes = [](std::int32_t outer, std::int32_t inner) {
        const size_t outer_tiles = (static_cast<size_t>(outer) + 127) / 128;
        const size_t inner_tiles =
            ((static_cast<size_t>(inner) + 15) / 16 + 3) / 4;
        return outer_tiles * inner_tiles * 512;
    };
    auto found = g_nvfp4_dense_repacks.find(weights);
    if (found == g_nvfp4_dense_repacks.end()) {
        Nvfp4DenseRepack entry;
        const size_t value_bytes =
            static_cast<size_t>(output_size) * input_size / 2;
        if (g_nvfp4_dense_refused.count(weights)) return -5;
        if (!nvfp4_dense_repack_fits(
                value_bytes + scale_bytes(output_size, input_size))) {
            if (g_nvfp4_dense_refused.empty())
                std::fprintf(stderr,
                             "[flyweight] NVFP4 prompts: %zu matrices copied for the tensor "
                             "cores, no video memory for more; the rest take the slower kernel\n",
                             g_nvfp4_dense_repacks.size());
            g_nvfp4_dense_refused.insert(weights);
            return -5;
        }
        if (g_api.cuMemAlloc(&entry.values, value_bytes) != 0) return -5;
        if (g_api.cuMemAlloc(&entry.scales,
                             scale_bytes(output_size, input_size)) != 0) {
            g_api.cuMemFree(entry.values);
            return -5;
        }
        std::uint64_t values = entry.values, scales = entry.scales;
        void* repack_args[] = {
            &weights, &values, &scales, &output_size, &input_size};
        const unsigned int blocks = static_cast<unsigned int>(
            (static_cast<std::uint64_t>(output_size) * input_size / 64 + 255)
            / 256);
        if (launch(repack->second, blocks, 1, 256, repack_args, 0,
                   cuda_stream) != 0) {
            g_api.cuMemFree(entry.values);
            g_api.cuMemFree(entry.scales);
            return -6;
        }
        found = g_nvfp4_dense_repacks.emplace(weights, entry).first;
    }

    // Only the activation side of the scratch is needed; the weight side
    // stays whatever the expert stream last left there.
    const size_t input_value_bytes =
        static_cast<size_t>(rows) * input_size / 2;
    const size_t input_scale_bytes = scale_bytes(rows, input_size);
    bool grow =
        input_value_bytes > g_nvfp4_scratch.input_values_bytes ||
        input_scale_bytes > g_nvfp4_scratch.input_scales_bytes;
    if (grow && g_nvfp4_scratch.stream != nullptr
        && g_api.cuStreamSynchronize(g_nvfp4_scratch.stream) != 0) return -4;
    if (grow) nvfp4_clear_cublas_plans();
    auto reserve = [&](CUdeviceptr& pointer, size_t& capacity, size_t bytes) {
        if (bytes <= capacity) return true;
        if (pointer && g_api.cuMemFree(pointer) != 0) return false;
        pointer = 0;
        capacity = 0;
        if (g_api.cuMemAlloc(&pointer, bytes) != 0) return false;
        capacity = bytes;
        return true;
    };
    if (!reserve(g_nvfp4_scratch.input_values,
                 g_nvfp4_scratch.input_values_bytes, input_value_bytes) ||
        !reserve(g_nvfp4_scratch.input_scales,
                 g_nvfp4_scratch.input_scales_bytes, input_scale_bytes))
        return -5;
    g_nvfp4_scratch.stream = cuda_stream;

    std::uint64_t input_values = g_nvfp4_scratch.input_values;
    std::uint64_t input_scales = g_nvfp4_scratch.input_scales;
    void* quantize_args[] = {
        &input, &input_values, &input_scales, &rows, &input_size};
    const unsigned int input_blocks =
        static_cast<unsigned int>(
            static_cast<std::uint64_t>(rows) * input_size / 16);
    if (launch(quantize->second, input_blocks, 1, 32, quantize_args, 0,
               cuda_stream) != 0) return -7;

    const int status = nvfp4_run_quantized_gemm(
        input_size, output_size, rows, scale, 0.0f, output, cuda_stream,
        found->second.values, found->second.scales,
        input_values, input_scales);
    return status == 0 ? 0 : -8;
}

extern "C" int flyweight_gpu_nvfp4_moe_cublas(
    std::uint64_t gate_pointers, std::uint64_t up_pointers,
    std::uint64_t down_pointers, std::uint64_t input,
    std::uint64_t activated, std::uint64_t output,
    std::uint64_t route_weights, std::uint64_t gate_scales,
    std::uint64_t up_scales, std::uint64_t down_scales,
    std::uint64_t stream,
    std::int32_t hidden_size, std::int32_t intermediate_size,
    std::int32_t experts
) {
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!gate_pointers || !up_pointers || !down_pointers || !input
        || !activated || !output || !route_weights || hidden_size <= 0
        || intermediate_size <= 0 || experts <= 0 || (hidden_size & 63)
        || (intermediate_size & 63) || !load_cublas_lt()) return -1;
    const bool profile =
        std::getenv("FLYWEIGHT_NVFP4_TENSOR_CORE_PROFILE") != nullptr;
    if (profile && !g_nvfp4_moe_profile.initialized) {
        bool initialized = true;
        for (auto& event : g_nvfp4_moe_profile.events) {
            if (g_api.cuEventCreate(&event, 0) != 0) {
                initialized = false;
                break;
            }
        }
        g_nvfp4_moe_profile.initialized = initialized;
    }
    auto profile_record = [&](int index) {
        if (profile && g_nvfp4_moe_profile.initialized)
            g_api.cuEventRecord(g_nvfp4_moe_profile.events[index],
                                reinterpret_cast<CUstream>(stream));
    };
    const auto stacked_repack =
        g_functions.find("nvfp4_repack_stacked_moe_cublaslt");
    const auto swiglu = g_functions.find("nvfp4_stacked_moe_swiglu");
    const auto down_repack =
        g_functions.find("nvfp4_repack_concat_down_cublaslt");
    const auto input_quantize =
        g_functions.find("nvfp4_quantize_broadcast16_cublaslt");
    const auto down_quantize =
        g_functions.find("nvfp4_quantize_weighted_moe_cublaslt");
    const auto add_first = g_functions.find("nvfp4_moe_add_first_column");
    const auto validate_gate =
        g_functions.find("nvfp4_validate_stacked_projection");
    const auto validate_down =
        g_functions.find("nvfp4_validate_down_projection");
    if (stacked_repack == g_functions.end() || swiglu == g_functions.end()
        || down_repack == g_functions.end()
        || input_quantize == g_functions.end()
        || down_quantize == g_functions.end()
        || add_first == g_functions.end()) return -2;
    const bool validate =
        std::getenv("FLYWEIGHT_NVFP4_TENSOR_CORE_VALIDATE")
        && !g_nvfp4_validation_done
        && validate_gate != g_functions.end()
        && validate_down != g_functions.end();
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (nvfp4_scratch_switch_stream(cuda_stream) != 0) return -3;

    const int gate_rows = 2 * experts * intermediate_size;
    const int down_input = experts * intermediate_size;
    const size_t weight_value_bytes = std::max(
        static_cast<size_t>(gate_rows) * hidden_size / 2,
        static_cast<size_t>(hidden_size) * down_input / 2);
    const size_t weight_scale_bytes = std::max(
        nvfp4_cublas_scale_bytes(gate_rows, hidden_size),
        nvfp4_cublas_scale_bytes(hidden_size, down_input));
    const size_t input_value_bytes = std::max(
        static_cast<size_t>(16) * hidden_size / 2,
        static_cast<size_t>(16) * down_input / 2);
    const size_t input_scale_bytes = std::max(
        nvfp4_cublas_scale_bytes(16, hidden_size),
        nvfp4_cublas_scale_bytes(16, down_input));
    const size_t projected_bytes =
        static_cast<size_t>(gate_rows) * 16 * sizeof(float);
    const bool grow =
        weight_value_bytes > g_nvfp4_scratch.weight_values_bytes ||
        weight_scale_bytes > g_nvfp4_scratch.weight_scales_bytes ||
        input_value_bytes > g_nvfp4_scratch.input_values_bytes ||
        input_scale_bytes > g_nvfp4_scratch.input_scales_bytes ||
        projected_bytes > g_nvfp4_scratch.projected_bytes;
    if (grow && g_nvfp4_scratch.stream != nullptr
        && g_api.cuStreamSynchronize(g_nvfp4_scratch.stream) != 0) return -4;
    if (grow) nvfp4_clear_cublas_plans();
    auto reserve = [&](CUdeviceptr& pointer, size_t& capacity, size_t bytes) {
        if (bytes <= capacity) return true;
        if (pointer && g_api.cuMemFree(pointer) != 0) return false;
        pointer = 0;
        capacity = 0;
        if (g_api.cuMemAlloc(&pointer, bytes) != 0) return false;
        capacity = bytes;
        return true;
    };
    if (!reserve(g_nvfp4_scratch.weight_values,
                 g_nvfp4_scratch.weight_values_bytes, weight_value_bytes) ||
        !reserve(g_nvfp4_scratch.weight_scales,
                 g_nvfp4_scratch.weight_scales_bytes, weight_scale_bytes) ||
        !reserve(g_nvfp4_scratch.input_values,
                 g_nvfp4_scratch.input_values_bytes, input_value_bytes) ||
        !reserve(g_nvfp4_scratch.input_scales,
                 g_nvfp4_scratch.input_scales_bytes, input_scale_bytes) ||
        !reserve(g_nvfp4_scratch.projected,
                 g_nvfp4_scratch.projected_bytes, projected_bytes))
        return -5;
    g_nvfp4_scratch.stream = cuda_stream;
    profile_record(0);

    std::uint64_t weight_values = g_nvfp4_scratch.weight_values;
    std::uint64_t weight_scales = g_nvfp4_scratch.weight_scales;
    void* stacked_args[] = {
        &gate_pointers, &up_pointers, &weight_values, &weight_scales,
        &hidden_size, &intermediate_size, &experts};
    const unsigned int gate_blocks = static_cast<unsigned int>(
        (static_cast<std::uint64_t>(gate_rows) * hidden_size / 64 + 255) / 256);
    if (launch(stacked_repack->second, gate_blocks, 1, 256, stacked_args, 0,
               cuda_stream) != 0) return -6;
    profile_record(1);

    std::uint64_t input_values = g_nvfp4_scratch.input_values;
    std::uint64_t input_scales = g_nvfp4_scratch.input_scales;
    void* input_args[] = {
        &input, &input_values, &input_scales, &hidden_size};
    if (launch(input_quantize->second, hidden_size, 1, 32, input_args, 0,
               cuda_stream) != 0) return -7;
    profile_record(2);
    const std::uint64_t projected = g_nvfp4_scratch.projected;
    const int gate_gemm_status = nvfp4_run_quantized_gemm(
        hidden_size, gate_rows, 16, 1.0f, 0.0f, projected, cuda_stream);
    if (gate_gemm_status != 0) return -80 + gate_gemm_status;
    profile_record(3);
    if (validate) {
        std::uint64_t stats =
            projected + static_cast<std::uint64_t>(gate_rows) * sizeof(float);
        if (g_api.cuMemsetD8Async(stats, 0, 5 * sizeof(float), cuda_stream) == 0) {
            void* validate_args[] = {
                &gate_pointers, &up_pointers, &input,
                const_cast<std::uint64_t*>(&projected), &stats,
                &hidden_size, &intermediate_size, &experts};
            float host[5]{};
            if (launch(validate_gate->second, gate_rows, 1, 256,
                       validate_args, 0, cuda_stream) == 0
                && g_api.cuMemcpyDtoHAsync(
                       host, stats, sizeof(host), cuda_stream) == 0
                && g_api.cuStreamSynchronize(cuda_stream) == 0) {
                std::fprintf(
                    stderr,
                    "[nvfp4-validate] gate/up ref_max=%g tc_max=%g "
                    "max_abs_error=%g first_ref=%g first_tc=%g\n",
                    host[0], host[1], host[2], host[3], host[4]);
            }
        }
    }
    void* swiglu_args[] = {
        const_cast<std::uint64_t*>(&projected), &activated,
        &intermediate_size, &experts, &gate_scales, &up_scales,
        &down_scales};
    if (launch(swiglu->second,
               static_cast<unsigned int>(
                   (static_cast<std::uint64_t>(experts) * intermediate_size
                    + 255) / 256),
               1, 256, swiglu_args, 0, cuda_stream) != 0) return -9;
    profile_record(4);

    void* down_repack_args[] = {
        &down_pointers, &weight_values, &weight_scales, &intermediate_size,
        &hidden_size, &experts};
    const unsigned int down_blocks = static_cast<unsigned int>(
        (static_cast<std::uint64_t>(hidden_size) * down_input / 64 + 255)
        / 256);
    if (launch(down_repack->second, down_blocks, 1, 256, down_repack_args, 0,
               cuda_stream) != 0) return -10;
    profile_record(5);
    void* down_quantize_args[] = {
        &activated, &route_weights, &down_scales, &input_values, &input_scales,
        &intermediate_size, &experts};
    if (launch(down_quantize->second, down_input, 1, 32,
               down_quantize_args, 0, cuda_stream) != 0) return -11;
    profile_record(6);
    const int down_gemm_status = nvfp4_run_quantized_gemm(
        down_input, hidden_size, 16, 1.0f / 32768.0f, 0.0f, projected,
        cuda_stream);
    if (down_gemm_status != 0) return -120 + down_gemm_status;
    profile_record(7);
    if (validate) {
        std::uint64_t stats =
            projected + static_cast<std::uint64_t>(hidden_size) * sizeof(float);
        if (g_api.cuMemsetD8Async(stats, 0, 5 * sizeof(float), cuda_stream) == 0) {
            void* validate_args[] = {
                &down_pointers, &activated, &route_weights, &down_scales,
                const_cast<std::uint64_t*>(&projected), &stats,
                &intermediate_size, &hidden_size, &experts};
            float host[5]{};
            if (launch(validate_down->second, hidden_size, 1, 256,
                       validate_args, 0, cuda_stream) == 0
                && g_api.cuMemcpyDtoHAsync(
                       host, stats, sizeof(host), cuda_stream) == 0
                && g_api.cuStreamSynchronize(cuda_stream) == 0) {
                std::fprintf(
                    stderr,
                    "[nvfp4-validate] down ref_max=%g tc_max=%g "
                    "max_abs_error=%g first_ref=%g first_tc=%g\n",
                    host[0], host[1], host[2], host[3], host[4]);
            }
        }
        g_nvfp4_validation_done = true;
    }
    void* add_args[] = {
        const_cast<std::uint64_t*>(&projected), &output, &hidden_size};
    const int add_status = launch(
        add_first->second, static_cast<unsigned int>((hidden_size + 255) / 256),
        1, 256, add_args, 0, cuda_stream);
    if (add_status != 0) return -13;
    profile_record(8);
    if (profile && g_nvfp4_moe_profile.initialized
        && g_api.cuEventSynchronize(g_nvfp4_moe_profile.events[8]) == 0) {
        for (int phase = 0; phase < 8; ++phase) {
            float elapsed = 0.0f;
            if (g_api.cuEventElapsedTime(
                    &elapsed, g_nvfp4_moe_profile.events[phase],
                    g_nvfp4_moe_profile.events[phase + 1]) == 0)
                g_nvfp4_moe_profile.milliseconds[phase] += elapsed;
        }
        ++g_nvfp4_moe_profile.calls;
        if ((g_nvfp4_moe_profile.calls % 40) == 0) {
            static const char* names[8] = {
                "gate_repack", "input_quant", "gate_gemm", "swiglu",
                "down_repack", "down_quant", "down_gemm", "add"};
            std::fprintf(stderr, "[nvfp4-tc-profile] calls=%llu",
                         static_cast<unsigned long long>(
                             g_nvfp4_moe_profile.calls));
            for (int phase = 0; phase < 8; ++phase) {
                std::fprintf(
                    stderr, " %s_ms=%.4f", names[phase],
                    g_nvfp4_moe_profile.milliseconds[phase] / 40.0);
                g_nvfp4_moe_profile.milliseconds[phase] = 0.0;
            }
            std::fprintf(stderr, "\n");
        }
    }
    return 0;
}

extern "C" int flyweight_gpu_mxfp4_moe_cublas(
    std::uint64_t gate_pointers, std::uint64_t up_pointers,
    std::uint64_t down_pointers, std::uint64_t input,
    std::uint64_t output, std::uint64_t route_weights,
    std::uint64_t stream, float limit,
    std::int32_t hidden_size, std::int32_t intermediate_size,
    std::int32_t experts
) {
    if (flyweight_backend_is_cpu()) return -1;
    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!gate_pointers || !up_pointers || !down_pointers || !input
        || !output || !route_weights || hidden_size <= 0
        || intermediate_size <= 0 || experts <= 0
        || (hidden_size & 31) || (intermediate_size & 31)
        || !load_cublas_lt()) return -1;
    const auto stacked_repack =
        g_functions.find("mxfp4_repack_stacked_moe_cublaslt");
    const auto input_quantize =
        g_functions.find("nvfp4_quantize_broadcast16_cublaslt");
    const auto swiglu = g_functions.find("mxfp4_stacked_moe_swiglu");
    const auto down_repack =
        g_functions.find("mxfp4_repack_concat_down_cublaslt");
    const auto down_quantize =
        g_functions.find("mxfp4_quantize_weighted_moe_cublaslt");
    const auto add_first = g_functions.find("nvfp4_moe_add_first_column");
    if (stacked_repack == g_functions.end() || input_quantize == g_functions.end()
        || swiglu == g_functions.end() || down_repack == g_functions.end()
        || down_quantize == g_functions.end() || add_first == g_functions.end())
        return -2;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (nvfp4_scratch_switch_stream(cuda_stream) != 0) return -3;

    const int gate_rows = 2 * experts * intermediate_size;
    const int down_input = experts * intermediate_size;
    const size_t weight_value_bytes = std::max(
        static_cast<size_t>(gate_rows) * hidden_size / 2,
        static_cast<size_t>(hidden_size) * down_input / 2);
    const size_t weight_scale_bytes = std::max(
        nvfp4_cublas_scale_bytes(gate_rows, hidden_size),
        nvfp4_cublas_scale_bytes(hidden_size, down_input));
    const size_t input_value_bytes = std::max(
        static_cast<size_t>(16) * hidden_size / 2,
        static_cast<size_t>(16) * down_input / 2);
    const size_t input_scale_bytes = std::max(
        nvfp4_cublas_scale_bytes(16, hidden_size),
        nvfp4_cublas_scale_bytes(16, down_input));
    const size_t projected_bytes =
        static_cast<size_t>(gate_rows) * 16 * sizeof(float);
    const size_t activated_bytes =
        static_cast<size_t>(down_input) * sizeof(float);
    const bool grow =
        weight_value_bytes > g_nvfp4_scratch.weight_values_bytes ||
        weight_scale_bytes > g_nvfp4_scratch.weight_scales_bytes ||
        input_value_bytes > g_nvfp4_scratch.input_values_bytes ||
        input_scale_bytes > g_nvfp4_scratch.input_scales_bytes ||
        projected_bytes > g_nvfp4_scratch.projected_bytes ||
        activated_bytes > g_nvfp4_scratch.activated_bytes;
    if (grow && g_nvfp4_scratch.stream != nullptr
        && g_api.cuStreamSynchronize(g_nvfp4_scratch.stream) != 0) return -4;
    if (grow) nvfp4_clear_cublas_plans();
    auto reserve = [&](CUdeviceptr& pointer, size_t& capacity, size_t bytes) {
        if (bytes <= capacity) return true;
        if (pointer && g_api.cuMemFree(pointer) != 0) return false;
        pointer = 0;
        capacity = 0;
        if (g_api.cuMemAlloc(&pointer, bytes) != 0) return false;
        capacity = bytes;
        return true;
    };
    if (!reserve(g_nvfp4_scratch.weight_values,
                 g_nvfp4_scratch.weight_values_bytes, weight_value_bytes) ||
        !reserve(g_nvfp4_scratch.weight_scales,
                 g_nvfp4_scratch.weight_scales_bytes, weight_scale_bytes) ||
        !reserve(g_nvfp4_scratch.input_values,
                 g_nvfp4_scratch.input_values_bytes, input_value_bytes) ||
        !reserve(g_nvfp4_scratch.input_scales,
                 g_nvfp4_scratch.input_scales_bytes, input_scale_bytes) ||
        !reserve(g_nvfp4_scratch.projected,
                 g_nvfp4_scratch.projected_bytes, projected_bytes) ||
        !reserve(g_nvfp4_scratch.activated,
                 g_nvfp4_scratch.activated_bytes, activated_bytes))
        return -5;
    g_nvfp4_scratch.stream = cuda_stream;

    std::uint64_t weight_values = g_nvfp4_scratch.weight_values;
    std::uint64_t weight_scales = g_nvfp4_scratch.weight_scales;
    if (g_api.cuMemsetD8Async(
            weight_scales, 0, weight_scale_bytes, cuda_stream) != 0)
        return -6;
    void* stacked_args[] = {
        &gate_pointers, &up_pointers, &weight_values, &weight_scales,
        &hidden_size, &intermediate_size, &experts};
    const unsigned int gate_blocks = static_cast<unsigned int>(
        (static_cast<std::uint64_t>(gate_rows) * hidden_size / 32 + 255) / 256);
    if (launch(stacked_repack->second, gate_blocks, 1, 256, stacked_args, 0,
               cuda_stream) != 0) return -6;

    std::uint64_t input_values = g_nvfp4_scratch.input_values;
    std::uint64_t input_scales = g_nvfp4_scratch.input_scales;
    if (g_api.cuMemsetD8Async(
            input_scales, 0, input_scale_bytes, cuda_stream) != 0)
        return -7;
    void* input_args[] = {
        &input, &input_values, &input_scales, &hidden_size};
    if (launch(input_quantize->second,
               static_cast<unsigned int>(hidden_size), 1, 32,
               input_args, 0, cuda_stream) != 0) return -7;
    const std::uint64_t projected = g_nvfp4_scratch.projected;
    const int gate_gemm_status = nvfp4_run_quantized_gemm(
        hidden_size, gate_rows, 16, 1.0f, 0.0f, projected, cuda_stream,
        weight_values, weight_scales, input_values, input_scales);
    if (gate_gemm_status != 0) return -80 + gate_gemm_status;

    std::uint64_t activated = g_nvfp4_scratch.activated;
    void* swiglu_args[] = {
        const_cast<std::uint64_t*>(&projected), &activated,
        &intermediate_size, &experts, &limit};
    if (launch(swiglu->second,
               static_cast<unsigned int>(
                   (static_cast<std::uint64_t>(experts) * intermediate_size
                    + 255) / 256),
               1, 256, swiglu_args, 0, cuda_stream) != 0) return -9;

    if (g_api.cuMemsetD8Async(
            weight_scales, 0, weight_scale_bytes, cuda_stream) != 0)
        return -10;
    void* down_repack_args[] = {
        &down_pointers, &weight_values, &weight_scales, &intermediate_size,
        &hidden_size, &experts};
    const unsigned int down_blocks = static_cast<unsigned int>(
        (static_cast<std::uint64_t>(hidden_size) * down_input / 32 + 255) / 256);
    if (launch(down_repack->second, down_blocks, 1, 256, down_repack_args, 0,
               cuda_stream) != 0) return -10;
    if (g_api.cuMemsetD8Async(
            input_scales, 0, input_scale_bytes, cuda_stream) != 0)
        return -11;
    void* down_quantize_args[] = {
        &activated, &route_weights, &input_values, &input_scales,
        &intermediate_size, &experts};
    if (launch(down_quantize->second,
               static_cast<unsigned int>(down_input), 1, 32,
               down_quantize_args, 0, cuda_stream) != 0) return -11;
    const int down_gemm_status = nvfp4_run_quantized_gemm(
        down_input, hidden_size, 16, 1.0f, 0.0f, projected, cuda_stream,
        weight_values, weight_scales, input_values, input_scales);
    if (down_gemm_status != 0) return -120 + down_gemm_status;
    void* add_args[] = {
        const_cast<std::uint64_t*>(&projected), &output, &hidden_size};
    if (launch(add_first->second,
               static_cast<unsigned int>((hidden_size + 255) / 256),
               1, 256, add_args, 0, cuda_stream) != 0) return -13;
    return 0;
}

static size_t nvfp4_native_expert_bytes(
    int hidden_size, int intermediate_size
) {
    const size_t gate_up_values =
        static_cast<size_t>(intermediate_size) * hidden_size;
    const size_t gate_up_scales =
        nvfp4_cublas_scale_bytes(2 * intermediate_size, hidden_size);
    const size_t down_values =
        static_cast<size_t>(hidden_size) * intermediate_size / 2;
    const size_t down_scales =
        nvfp4_cublas_scale_bytes(hidden_size, intermediate_size);
    return gate_up_values + gate_up_scales + down_values + down_scales;
}

extern "C" int flyweight_gpu_nvfp4_prepare_expert(
    std::uint64_t gate, std::uint64_t up, std::uint64_t down,
    std::uint64_t native, std::uint64_t stream,
    std::int32_t hidden_size, std::int32_t intermediate_size
) {
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    if (!gate || !up || !down || !native || hidden_size <= 0
        || intermediate_size <= 0 || (hidden_size & 63)
        || (intermediate_size & 127)) return -1;
    const auto repack = g_functions.find("nvfp4_repack_cublaslt");
    if (repack == g_functions.end()) return -2;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    const size_t one_values =
        static_cast<size_t>(intermediate_size) * hidden_size / 2;
    const size_t one_scales =
        nvfp4_cublas_scale_bytes(intermediate_size, hidden_size);
    const size_t gate_up_values = 2 * one_values;
    const size_t gate_up_scales = 2 * one_scales;
    const size_t down_values =
        static_cast<size_t>(hidden_size) * intermediate_size / 2;
    const std::uint64_t gate_values = native;
    const std::uint64_t up_values = native + one_values;
    const std::uint64_t gate_scales = native + gate_up_values;
    const std::uint64_t up_scales = gate_scales + one_scales;
    const std::uint64_t down_values_ptr =
        native + gate_up_values + gate_up_scales;
    const std::uint64_t down_scales =
        down_values_ptr + down_values;
    auto run = [&](std::uint64_t source, std::uint64_t values,
                   std::uint64_t scales, int rows, int columns) {
        void* args[] = {
            &source, &values, &scales, &rows, &columns};
        const unsigned int blocks = static_cast<unsigned int>(
            (static_cast<std::uint64_t>(rows) * columns / 64 + 255) / 256);
        return launch(
            repack->second, blocks, 1, 256, args, 0, cuda_stream);
    };
    if (run(gate, gate_values, gate_scales,
            intermediate_size, hidden_size) != 0) return -3;
    if (run(up, up_values, up_scales,
            intermediate_size, hidden_size) != 0) return -4;
    if (run(down, down_values_ptr, down_scales,
            hidden_size, intermediate_size) != 0) return -5;
    return nvfp4_native_expert_bytes(hidden_size, intermediate_size) > 0
        ? 0 : -6;
}

extern "C" int flyweight_gpu_nvfp4_moe_persistent(
    const std::uint64_t* native_experts, std::uint64_t route_weights,
    std::uint64_t gate_scales, std::uint64_t up_scales,
    std::uint64_t down_scales, std::uint64_t input,
    std::uint64_t activated, std::uint64_t output, std::uint64_t stream,
    std::int32_t hidden_size, std::int32_t intermediate_size,
    std::int32_t experts
) {
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!native_experts || !route_weights || !input || !activated || !output
        || hidden_size <= 0 || intermediate_size <= 0 || experts <= 0
        || (hidden_size & 63) || (intermediate_size & 127)
        || !load_cublas_lt()) return -1;
    const auto quantize =
        g_functions.find("nvfp4_quantize_broadcast16_cublaslt");
    const auto weighted_quantize =
        g_functions.find("nvfp4_quantize_weighted_moe_cublaslt");
    const auto swiglu =
        g_functions.find("nvfp4_persistent_moe_swiglu");
    const auto concat_gate =
        g_functions.find("nvfp4_concat_native_gate_up_cublaslt");
    const auto concat_down =
        g_functions.find("nvfp4_concat_native_down_cublaslt");
    const auto add_first =
        g_functions.find("nvfp4_moe_add_first_column");
    if (quantize == g_functions.end() ||
        weighted_quantize == g_functions.end() ||
        swiglu == g_functions.end() || add_first == g_functions.end())
        return -2;
    const char* grouped_env =
        std::getenv("FLYWEIGHT_NVFP4_PERSISTENT_GROUPED");
    const bool grouped = grouped_env && grouped_env[0] == '1';
    if (grouped && (concat_gate == g_functions.end() ||
                    concat_down == g_functions.end())) return -2;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    const int max_input =
        std::max(hidden_size, experts * intermediate_size);
    const size_t input_value_bytes =
        static_cast<size_t>(16) * max_input / 2;
    const size_t input_scale_bytes =
        nvfp4_cublas_scale_bytes(16, max_input);
    const size_t gate_projected_bytes =
        static_cast<size_t>(experts) * 2 * intermediate_size * 16
        * sizeof(float);
    const size_t down_projected_bytes =
        static_cast<size_t>(hidden_size) * 16 * sizeof(float);
    const size_t projected_bytes =
        std::max(gate_projected_bytes, down_projected_bytes);
    const size_t one_values =
        static_cast<size_t>(intermediate_size) * hidden_size / 2;
    const size_t gate_up_values = 2 * one_values;
    const size_t gate_up_scales =
        nvfp4_cublas_scale_bytes(2 * intermediate_size, hidden_size);
    const size_t down_values =
        static_cast<size_t>(hidden_size) * intermediate_size / 2;
    const size_t gate_weight_values =
        static_cast<size_t>(experts) * gate_up_values;
    const size_t down_weight_values =
        static_cast<size_t>(hidden_size) * experts * intermediate_size / 2;
    const size_t weight_value_bytes =
        std::max(gate_weight_values, down_weight_values);
    const size_t gate_weight_scales =
        nvfp4_cublas_scale_bytes(
            experts * 2 * intermediate_size, hidden_size);
    const size_t down_weight_scales =
        nvfp4_cublas_scale_bytes(
            hidden_size, experts * intermediate_size);
    const size_t weight_scale_bytes =
        std::max(gate_weight_scales, down_weight_scales);
    const size_t expert_pointer_bytes =
        static_cast<size_t>(experts) * sizeof(std::uint64_t);
    const bool grow =
        weight_value_bytes > g_nvfp4_scratch.weight_values_bytes ||
        weight_scale_bytes > g_nvfp4_scratch.weight_scales_bytes ||
        input_value_bytes > g_nvfp4_scratch.input_values_bytes ||
        input_scale_bytes > g_nvfp4_scratch.input_scales_bytes ||
        projected_bytes > g_nvfp4_scratch.projected_bytes ||
        expert_pointer_bytes > g_nvfp4_scratch.expert_pointers_bytes;
    if (grow && g_nvfp4_scratch.stream != nullptr
        && g_api.cuStreamSynchronize(g_nvfp4_scratch.stream) != 0) return -3;
    if (grow) nvfp4_clear_cublas_plans();
    auto reserve = [&](CUdeviceptr& pointer, size_t& capacity, size_t bytes) {
        if (bytes <= capacity) return true;
        if (pointer && g_api.cuMemFree(pointer) != 0) return false;
        pointer = 0;
        capacity = 0;
        if (g_api.cuMemAlloc(&pointer, bytes) != 0) return false;
        capacity = bytes;
        return true;
    };
    if (!reserve(g_nvfp4_scratch.weight_values,
                 g_nvfp4_scratch.weight_values_bytes, weight_value_bytes) ||
        !reserve(g_nvfp4_scratch.weight_scales,
                 g_nvfp4_scratch.weight_scales_bytes, weight_scale_bytes) ||
        !reserve(g_nvfp4_scratch.input_values,
                 g_nvfp4_scratch.input_values_bytes, input_value_bytes) ||
        !reserve(g_nvfp4_scratch.input_scales,
                 g_nvfp4_scratch.input_scales_bytes, input_scale_bytes) ||
        !reserve(g_nvfp4_scratch.projected,
                 g_nvfp4_scratch.projected_bytes, projected_bytes) ||
        !reserve(g_nvfp4_scratch.expert_pointers,
                 g_nvfp4_scratch.expert_pointers_bytes,
                 expert_pointer_bytes))
        return -4;
    g_nvfp4_scratch.stream = cuda_stream;

    std::uint64_t weight_values = g_nvfp4_scratch.weight_values;
    std::uint64_t weight_scales = g_nvfp4_scratch.weight_scales;
    std::uint64_t input_values = g_nvfp4_scratch.input_values;
    std::uint64_t input_scales = g_nvfp4_scratch.input_scales;
    std::uint64_t projected = g_nvfp4_scratch.projected;
    std::uint64_t expert_pointers = g_nvfp4_scratch.expert_pointers;
    if (grouped) {
        if (g_api.cuMemcpyHtoDAsync(
                g_nvfp4_scratch.expert_pointers, native_experts,
                expert_pointer_bytes, cuda_stream) != 0) return -5;
        std::uint64_t gate_value_bytes_arg = gate_up_values;
        std::uint64_t gate_scale_bytes_arg = gate_up_scales;
        void* concat_gate_args[] = {
            &expert_pointers, &weight_values, &weight_scales,
            &gate_value_bytes_arg, &gate_scale_bytes_arg, &experts};
        const size_t gate_copy_bytes =
            std::max(gate_weight_values,
                     static_cast<size_t>(experts) * gate_up_scales);
        if (launch(
                concat_gate->second,
                static_cast<unsigned int>((gate_copy_bytes + 255) / 256),
                1, 256, concat_gate_args, 0, cuda_stream) != 0) return -6;
    }
    void* input_args[] = {
        &input, &input_values, &input_scales, &hidden_size};
    if (launch(quantize->second, hidden_size, 1, 32, input_args, 0,
               cuda_stream) != 0) return -7;
    if (grouped) {
        const int gate_status = nvfp4_run_quantized_gemm(
            hidden_size, experts * 2 * intermediate_size, 16, 1.0f, 0.0f,
            projected, cuda_stream, weight_values, weight_scales,
            input_values, input_scales);
        if (gate_status != 0) return -20 + gate_status;
    } else {
        for (int expert = 0; expert < experts; ++expert) {
            const std::uint64_t expert_values = native_experts[expert];
            const std::uint64_t expert_scales =
                expert_values + gate_up_values;
            const std::uint64_t expert_output = projected
                + static_cast<std::uint64_t>(expert) *
                  2 * intermediate_size * 16 * sizeof(float);
            const int status = nvfp4_run_quantized_gemm(
                hidden_size, 2 * intermediate_size, 16, 1.0f, 0.0f,
                expert_output, cuda_stream, expert_values, expert_scales,
                input_values, input_scales);
            if (status != 0) return -20 + status;
        }
    }
    int grouped_layout = grouped ? 1 : 0;
    void* swiglu_args[] = {
        &projected, &activated, &intermediate_size, &experts,
        &gate_scales, &up_scales, &down_scales, &grouped_layout};
    if (launch(
            swiglu->second,
            static_cast<unsigned int>(
                (static_cast<std::uint64_t>(experts) * intermediate_size
                 + 255) / 256),
            1, 256, swiglu_args, 0, cuda_stream) != 0) return -8;

    const float alpha = 1.0f / 32768.0f;
    if (grouped) {
        void* down_input_args[] = {
            &activated, &route_weights, &down_scales, &input_values,
            &input_scales, &intermediate_size, &experts};
        const unsigned int down_input_blocks =
            static_cast<unsigned int>(
                static_cast<std::uint64_t>(experts) * intermediate_size);
        if (launch(weighted_quantize->second, down_input_blocks, 1, 32,
                   down_input_args, 0, cuda_stream) != 0) return -9;
        std::uint64_t down_offset = gate_up_values + gate_up_scales;
        std::uint64_t down_scale_offset = down_offset + down_values;
        void* concat_down_args[] = {
            &expert_pointers, &weight_values, &weight_scales,
            &intermediate_size, &hidden_size, &experts,
            &down_offset, &down_scale_offset};
        const size_t down_scale_items =
            static_cast<size_t>(hidden_size) * experts *
            (intermediate_size / 16);
        const size_t down_copy_items =
            std::max(down_weight_values, down_scale_items);
        if (launch(
                concat_down->second,
                static_cast<unsigned int>((down_copy_items + 255) / 256),
                1, 256, concat_down_args, 0, cuda_stream) != 0) return -10;
        const int down_status = nvfp4_run_quantized_gemm(
            experts * intermediate_size, hidden_size, 16, alpha, 0.0f,
            projected, cuda_stream, weight_values, weight_scales,
            input_values, input_scales);
        if (down_status != 0) return -40 + down_status;
    } else {
        for (int expert = 0; expert < experts; ++expert) {
            std::uint64_t expert_input = activated
                + static_cast<std::uint64_t>(expert) * intermediate_size *
                  sizeof(float);
            std::uint64_t expert_weight =
                route_weights +
                static_cast<std::uint64_t>(expert) * sizeof(float);
            std::uint64_t expert_down_scale = down_scales
                ? down_scales +
                    static_cast<std::uint64_t>(expert) * sizeof(float) : 0;
            int one_expert = 1;
            void* down_input_args[] = {
                &expert_input, &expert_weight, &expert_down_scale,
                &input_values, &input_scales, &intermediate_size,
                &one_expert};
            if (launch(weighted_quantize->second, intermediate_size, 1, 32,
                       down_input_args, 0, cuda_stream) != 0) return -9;
            const std::uint64_t expert_values = native_experts[expert]
                + gate_up_values + gate_up_scales;
            const std::uint64_t expert_scales =
                expert_values + down_values;
            const float beta = expert == 0 ? 0.0f : 1.0f;
            const int status = nvfp4_run_quantized_gemm(
                intermediate_size, hidden_size, 16, alpha, beta,
                projected, cuda_stream, expert_values, expert_scales,
                input_values, input_scales);
            if (status != 0) return -40 + status;
        }
    }
    void* add_args[] = {&projected, &output, &hidden_size};
    return launch(
        add_first->second, static_cast<unsigned int>((hidden_size + 255) / 256),
        1, 256, add_args, 0, cuda_stream) == 0 ? 0 : -11;
}

extern "C" int flyweight_gpu_launch_named(
    const char* name, std::uint32_t grid_x, std::uint32_t grid_y,
    std::uint32_t block_x, std::uint32_t shared_bytes,
    std::uint64_t stream, void** arguments
) {
    if (name == nullptr || arguments == nullptr || grid_x == 0 || grid_y == 0
        || block_x == 0) return -1;
    CUfunction function = nullptr;
    {
        const auto found = g_functions.find(name);
        if (found != g_functions.end()) {
            function = found->second;
        } else if (!g_functions_hold_cpu && g_module != nullptr && g_api.cuModuleGetFunction != nullptr) {
            static std::mutex lookup_mutex;
            std::lock_guard<std::mutex> lock(lookup_mutex);
            const auto retry = g_functions.find(name);
            if (retry != g_functions.end()) {
                function = retry->second;
            } else if (g_api.cuModuleGetFunction(&function, g_module, name) == 0 && function != nullptr) {
                g_functions[name] = function;
            }
        }
    }
    if (function == nullptr) return -2;
    return launch(function, grid_x, grid_y, block_x, arguments,
                  shared_bytes, reinterpret_cast<CUstream>(stream)) == 0
        ? 0 : -3;
}

// Whether the compiled module actually defines a kernel. The corpus guards its
// tensor-core kernels on __CUDA_ARCH__, so on a device below the floor they are
// simply absent -- asking the module is exact, where a compute-capability test
// on this side would be a second copy of the same rule, free to drift from it.
// The current and maximum PCIe link speed of the active device, in tenths of
// a GT/s (80 = Gen3, 320 = Gen5). Linux only, from sysfs; -1 elsewhere or when
// the device cannot be placed on the bus. A laptop GPU drops its link to a
// slower generation when it looks idle, and copies alone do not wake it, so
// a transfer probe taken then reads the power-saving rate, not the link's.
// Streaming multiprocessors on the current device (0 when unknown), for
// kernels that size their grid to whole waves.
extern "C" int flyweight_gpu_multiprocessor_count() {
    if (g_device < 0 || g_api.cuDeviceGetAttribute == nullptr) return 0;
    constexpr int kAttributeMultiprocessorCount = 16;
    int count = 0;
    if (g_api.cuDeviceGetAttribute(&count, kAttributeMultiprocessorCount, g_device) != 0)
        return 0;
    return count;
}
extern "C" int flyweight_gpu_pcie_link_speed(int* current_tenths, int* maximum_tenths) {
    if (current_tenths) *current_tenths = 0;
    if (maximum_tenths) *maximum_tenths = 0;
#if defined(__linux__)
    if (g_device < 0 || platform_is_hip() || g_api.cuDeviceGetAttribute == nullptr)
        return -1;
    constexpr int kAttributePciBusId = 33;
    constexpr int kAttributePciDeviceId = 34;
    constexpr int kAttributePciDomainId = 50;
    int bus = 0, slot = 0, domain = 0;
    if (g_api.cuDeviceGetAttribute(&bus, kAttributePciBusId, g_device) != 0
        || g_api.cuDeviceGetAttribute(&slot, kAttributePciDeviceId, g_device) != 0
        || g_api.cuDeviceGetAttribute(&domain, kAttributePciDomainId, g_device) != 0)
        return -1;
    auto read_speed = [&](const char* file) -> int {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.0/%s",
                      domain, bus, slot, file);
        std::FILE* handle = std::fopen(path, "r");
        if (handle == nullptr) return 0;
        double rate = 0.0;
        const int read = std::fscanf(handle, "%lf", &rate);
        std::fclose(handle);
        return read == 1 ? static_cast<int>(rate * 10.0 + 0.5) : 0;
    };
    const int current = read_speed("current_link_speed");
    const int maximum = read_speed("max_link_speed");
    if (current <= 0 || maximum <= 0) return -1;
    if (current_tenths) *current_tenths = current;
    if (maximum_tenths) *maximum_tenths = maximum;
    return 0;
#else
    return -1;
#endif
}

extern "C" int flyweight_gpu_kernel_available(const char* name) {
    if (name == nullptr) return 0;
    const auto found = g_functions.find(name);
    if (found != g_functions.end()) return 1;
    // On the CPU backend g_module may still be an earlier GPU runtime's, and
    // its kernels must not answer for the host corpus.
    if (!g_functions_hold_cpu && g_module != nullptr && g_api.cuModuleGetFunction != nullptr) {
        static std::mutex lookup_mutex;
        std::lock_guard<std::mutex> lock(lookup_mutex);
        const auto retry = g_functions.find(name);
        if (retry != g_functions.end()) return 1;
        CUfunction function = nullptr;
        if (g_api.cuModuleGetFunction(&function, g_module, name) == 0 && function != nullptr) {
            g_functions[name] = function;
            return 1;
        }
    }
    return 0;
}

extern "C" int flyweight_gpu_attention_16bit_cublas(
    std::int32_t kv_type,
    std::uint64_t query, std::uint64_t query_f16,
    std::uint64_t keys, std::uint64_t values,
    std::uint64_t scores_f16, std::uint64_t output,
    std::uint64_t stream, std::int32_t heads, std::int32_t kv_heads,
    std::int32_t head_dim, std::int32_t tokens, std::int32_t capacity,
    std::int32_t first, float scale
) {
    // The GEMM reads the KV cache in place, so its element type is the cache's,
    // and the staged query and the score matrix must match it. Both types are
    // 16 bit, so every stride and offset below is unchanged -- only the type
    // code and the two kernels that write those buffers differ. Same shape as
    // flyweight_gpu_attention_prefill_cublas, which has taken a cache type
    // since bf16 reached the tensor-core prefill path.
    constexpr int kCudaR16BF = 14;
    const bool bf16 = kv_type == 2;
    if (kv_type != 1 && kv_type != 2) return -1;
    const int element_type = bf16 ? kCudaR16BF : 2 /* kCudaR16F */;
    const char* conversion_name = bf16 ? "qwen_attention_query_bf16"
                                       : "qwen_attention_query_f16";
    const char* softmax_name = bf16 ? "kv_attention_softmax_bf16"
                                    : "kv_attention_softmax_f16";
    // The scores are the second GEMM's B operand and the values are its A, so
    // the score matrix has to carry the cache's type -- which on bf16 means an
    // 8-bit mantissa for the probabilities where f16 has 11. Against a float64
    // reference that is 4.5e-4 of error rather than 9e-5, enough to flip a
    // greedy token at a near-tie. The accumulator stays f32 either way, and
    // this is the same trade the tensor-core prefill path already makes for a
    // bf16 cache.
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!query || !query_f16 || !keys || !values || !scores_f16 || !output
        || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0
        || head_dim <= 0 || tokens <= 0 || capacity < tokens || first < 0
        || first + tokens > capacity || !load_cublas())
        return -1;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (g_cublas.set_stream(g_cublas_handle, cuda_stream) != 0) return -2;
    const int group = heads / kv_heads;
    const int query_elements = heads * head_dim;
    auto conversion = g_functions.find(conversion_name);
    auto softmax = g_functions.find(softmax_name);
    if (conversion == g_functions.end() || softmax == g_functions.end())
        return -3;
    void* conversion_args[] = {&query, &query_f16,
                               const_cast<int*>(&query_elements)};
    if (launch(conversion->second, (query_elements + 255) / 256, 1, 256,
               conversion_args, 0, cuda_stream) != 0)
        return -4;

    constexpr int kCudaR32F = 0;
    constexpr int kCublasOpN = 0;
    constexpr int kCublasOpT = 1;
    constexpr int kCompute32F = 68;
    constexpr int kTensorOp = 99;
    const float zero = 0.0f;
    const auto key_base = reinterpret_cast<const void*>(
        keys + static_cast<std::uint64_t>(first) * head_dim * sizeof(std::uint16_t)
    );
    const long long cache_stride =
        static_cast<long long>(capacity) * head_dim;
    const long long query_stride = static_cast<long long>(group) * head_dim;
    const long long score_stride = static_cast<long long>(tokens) * group;
    if (g_cublas.gemm_strided_batched_ex(
            g_cublas_handle, kCublasOpT, kCublasOpN,
            tokens, group, head_dim, &scale,
            key_base, element_type, head_dim, cache_stride,
            reinterpret_cast<const void*>(query_f16), element_type, head_dim,
            query_stride, &zero, reinterpret_cast<void*>(scores_f16),
            element_type, tokens, score_stride, kv_heads,
            kCompute32F, kTensorOp) != 0)
        return -5;
    void* softmax_args[] = {&scores_f16, &heads, &tokens};
    if (launch(softmax->second, heads, 1, 256, softmax_args, 0,
               cuda_stream) != 0)
        return -6;

    const float one = 1.0f;
    const auto value_base = reinterpret_cast<const void*>(
        values + static_cast<std::uint64_t>(first) * head_dim * sizeof(std::uint16_t)
    );
    if (g_cublas.gemm_strided_batched_ex(
            g_cublas_handle, kCublasOpN, kCublasOpN,
            head_dim, group, tokens, &one,
            value_base, element_type, head_dim, cache_stride,
            reinterpret_cast<const void*>(scores_f16), element_type, tokens,
            score_stride, &zero, reinterpret_cast<void*>(output),
            kCudaR32F, head_dim, query_stride, kv_heads,
            kCompute32F, kTensorOp) != 0)
        return -7;
    return 0;
}


// The name the f16-only path had, kept so callers that cannot be quantized
// still read plainly.
extern "C" int flyweight_gpu_attention_f16_cublas(
    std::uint64_t query, std::uint64_t query_f16,
    std::uint64_t keys, std::uint64_t values,
    std::uint64_t scores_f16, std::uint64_t output,
    std::uint64_t stream, std::int32_t heads, std::int32_t kv_heads,
    std::int32_t head_dim, std::int32_t tokens, std::int32_t capacity,
    std::int32_t first, float scale
) {
    return flyweight_gpu_attention_16bit_cublas(
        1, query, query_f16, keys, values, scores_f16, output, stream, heads,
        kv_heads, head_dim, tokens, capacity, first, scale);
}

extern "C" int flyweight_gpu_attention_prefill_cublas(
    std::int32_t kv_type,
    std::uint64_t queries, std::uint64_t gates,
    std::uint64_t keys, std::uint64_t values,
    std::uint64_t packed_queries, std::uint64_t scores_f32,
    std::uint64_t probabilities_f16,
    std::uint64_t packed_output, std::uint64_t flash_state,
    std::uint64_t output,
    std::uint64_t stream, std::int32_t heads, std::int32_t kv_heads,
    std::int32_t head_dim, std::int32_t rows, std::int32_t capacity,
    std::int32_t base_position, std::int32_t attention_window,
    std::int32_t tile_rows_limit,
    std::int32_t block_tokens, float scale,
    std::int32_t apply_gate
) {
    // The GEMM reads the KV cache in place, so its element type is the cache's
    // and the packed queries and probabilities must match it. Both are 16 bit,
    // so every stride and offset below is unchanged -- only the type code and
    // the two kernels that write those buffers differ.
    constexpr int kCudaR16BF = 14;
    const bool bf16 = kv_type == 2;
    if (kv_type != 1 && kv_type != 2) return -1;
    const int element_type = bf16 ? kCudaR16BF : 2 /* kCudaR16F */;
    const char* pack_name = bf16 ? "qwen_attention_prefill_pack_bf16"
                                 : "qwen_attention_prefill_pack_f16";
    const char* softmax_name = bf16
        ? "kv_attention_prefill_block_softmax_bf16"
        : "kv_attention_prefill_block_softmax_f16";
    // Not reachable through launch(), so the CPU backend cannot substitute a
    // host kernel for it: this bottoms out in cuBLAS directly. Report failure
    // so the runtime falls back to the kernel path it already has. Returning
    // success here silently skipped attention entirely for sequences of 128+
    // tokens, which is where cuBLAS attention becomes eligible.
    if (flyweight_backend_is_cpu()) return -1;

    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (!queries || !gates || !keys || !values || !packed_queries
        || !scores_f32 || !probabilities_f16 || !packed_output || !output
        || !flash_state || heads <= 0
        || kv_heads <= 0 || heads % kv_heads != 0 || head_dim <= 0
        || rows <= 0 || capacity <= 0 || base_position < 0
        || attention_window < 0
        || base_position + rows > capacity || tile_rows_limit <= 0
        || block_tokens <= 0 || !load_cublas())
        return -1;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    if (g_cublas.set_stream(g_cublas_handle, cuda_stream) != 0) return -2;
    auto pack = g_functions.find(pack_name);
    auto softmax = g_functions.find(softmax_name);
    auto rescale_fn = g_functions.find("qwen_attention_prefill_rescale");
    // Turbo values arrive rotated, so that caller takes the ungated variant and
    // applies the gate itself after the inverse rotation.
    auto unpack = g_functions.find(
        apply_gate ? "qwen_attention_prefill_unpack_gate_norm"
                   : "qwen_attention_prefill_unpack_norm");
    if (pack == g_functions.end() || softmax == g_functions.end()
        || rescale_fn == g_functions.end() || unpack == g_functions.end())
        return -3;

    constexpr int kCudaR16F = 2;
    constexpr int kCudaR32F = 0;
    constexpr int kCublasOpN = 0;
    constexpr int kCublasOpT = 1;
    constexpr int kCompute32F = 68;
    constexpr int kTensorOp = 99;
    const int group = heads / kv_heads;
    const long long cache_stride =
        static_cast<long long>(capacity) * head_dim;
    const float zero = 0.0f;
    const float one = 1.0f;
    // The host sizes the packed query/output and flash-state buffers for
    // tile_rows_limit rows (v2_mtp_verifier.inc, cublas_tile_rows_setting);
    // the routine is otherwise generic in the tile height.
    const int tile_limit = tile_rows_limit;
    // FLYWEIGHT_ATTN_PROFILE=1: event-bracket each piece of the routine and
    // print the split every 256 calls. Serializes the stream, so only the
    // relative split is meaningful.
    static const bool attn_profile = std::getenv("FLYWEIGHT_ATTN_PROFILE") != nullptr;
    static double attn_ms[6] = {0, 0, 0, 0, 0, 0};
    static int attn_calls = 0;
    static CUevent attn_ev[2] = {nullptr, nullptr};
    auto attn_mark = [&](int piece, bool begin) {
        if (!attn_profile) return;
        if (!attn_ev[0]) { g_api.cuEventCreate(&attn_ev[0], 0); g_api.cuEventCreate(&attn_ev[1], 0); }
        if (begin) { g_api.cuEventRecord(attn_ev[0], cuda_stream); return; }
        g_api.cuEventRecord(attn_ev[1], cuda_stream);
        g_api.cuEventSynchronize(attn_ev[1]);
        float ms = 0.0f; g_api.cuEventElapsedTime(&ms, attn_ev[0], attn_ev[1]);
        attn_ms[piece] += ms;
    };
    // The rescale factors live behind the (M, S) pairs in the state buffer.
    const std::uint64_t rescale_buffer =
        flash_state + static_cast<std::uint64_t>(tile_limit) * heads * 2
            * sizeof(float);
    for (int tile_start = 0; tile_start < rows; tile_start += tile_limit) {
        int tile_rows = std::min(tile_limit, rows - tile_start);
        const int columns = tile_rows * group;
        const int query_elements = tile_rows * heads * head_dim;
        void* pack_args[] = {
            &queries, &packed_queries, &tile_start, &tile_rows,
            &heads, &kv_heads, &head_dim
        };
        attn_mark(0, true);
        if (launch(pack->second, (query_elements + 255) / 256, 1, 256,
                   pack_args, 0, cuda_stream) != 0)
            return -4;
        attn_mark(0, false);
        // The visible prefix is walked in position blocks so the materialized
        // score tile is bounded by `block_tokens` rather than the context.
        // The un-blocked form shrank the query tile to fit `tokens` in the
        // score workspace, which at 70k context meant streaming the whole KV
        // cache once per 3 query rows; here the tile stays at 16 and the
        // running max/denominator carries the softmax across blocks.
        const int tokens = base_position + tile_start + tile_rows;
        const long long query_stride =
            static_cast<long long>(columns) * head_dim;
        const long long output_stride =
            static_cast<long long>(head_dim) * columns;
        for (int block_start = 0; block_start < tokens;
             block_start += block_tokens) {
            const int block = std::min(block_tokens, tokens - block_start);
            const long long score_stride =
                static_cast<long long>(block) * columns;
            const std::uint64_t block_keys = keys
                + static_cast<std::uint64_t>(block_start) * head_dim
                    * sizeof(std::uint16_t);
            const std::uint64_t block_values = values
                + static_cast<std::uint64_t>(block_start) * head_dim
                    * sizeof(std::uint16_t);
            attn_mark(1, true);
            if (g_cublas.gemm_strided_batched_ex(
                    g_cublas_handle, kCublasOpT, kCublasOpN,
                    block, columns, head_dim, &scale,
                    reinterpret_cast<const void*>(block_keys), element_type,
                    head_dim, cache_stride,
                    reinterpret_cast<const void*>(packed_queries), element_type,
                    head_dim, query_stride, &zero,
                    reinterpret_cast<void*>(scores_f32), kCudaR32F, block,
                    score_stride, kv_heads, kCompute32F, kTensorOp) != 0)
                return -5;
            attn_mark(1, false);
            attn_mark(2, true);
            void* softmax_args[] = {
                &scores_f32, &probabilities_f16,
                const_cast<std::uint64_t*>(&flash_state),
                const_cast<std::uint64_t*>(&rescale_buffer),
                &tile_start, &tile_rows, &heads, &kv_heads,
                const_cast<int*>(&block_start), const_cast<int*>(&block),
            &base_position, &attention_window
            };
            if (launch(softmax->second, heads, tile_rows, 256, softmax_args, 0,
                       cuda_stream) != 0)
                return -6;
            attn_mark(2, false);
            const bool first = block_start == 0;
            if (!first) {
                void* rescale_args[] = {
                    const_cast<std::uint64_t*>(&packed_output),
                    const_cast<std::uint64_t*>(&rescale_buffer),
                    &tile_rows, &heads, &kv_heads, &head_dim
                };
                if (launch(rescale_fn->second, (query_elements + 255) / 256, 1,
                           256, rescale_args, 0, cuda_stream) != 0)
                    return -7;
            }
            attn_mark(4, true);
            if (g_cublas.gemm_strided_batched_ex(
                    g_cublas_handle, kCublasOpN, kCublasOpN,
                    head_dim, columns, block, &one,
                    reinterpret_cast<const void*>(block_values), element_type,
                    head_dim, cache_stride,
                    reinterpret_cast<const void*>(probabilities_f16), element_type,
                    block,
                    score_stride, first ? &zero : &one,
                    reinterpret_cast<void*>(packed_output), kCudaR32F, head_dim,
                    output_stride, kv_heads, kCompute32F, kTensorOp) != 0)
                return -8;
            attn_mark(4, false);
        }
        void* unpack_args[] = {
            &packed_output, &gates, const_cast<std::uint64_t*>(&flash_state),
            &output, &tile_start, &tile_rows,
            &heads, &kv_heads, &head_dim
        };
        attn_mark(5, true);
        if (launch(unpack->second, (query_elements + 255) / 256, 1, 256,
                   unpack_args, 0, cuda_stream) != 0)
            return -9;
        attn_mark(5, false);
    }
    if (attn_profile && ++attn_calls % 32 == 0) {
        std::fprintf(stderr, "[attn-profile] %d calls: pack %.1f  qk-gemm %.1f  softmax %.1f  rescale %.1f  pv-gemm %.1f  unpack %.1f ms\n",
                     attn_calls, attn_ms[0], attn_ms[1], attn_ms[2], attn_ms[3], attn_ms[4], attn_ms[5]);
    }
    return 0;
}

extern "C" int flyweight_delta_moe_segment(
    const FlyweightDeltaParams* params,
    const FlyweightDeltaLayer* layers,
    std::int32_t count
) {
    if (params == nullptr || layers == nullptr || count <= 0) {
        return -1;
    }
    if (g_kernels.rms_norm == nullptr || g_kernels.q4_matvec == nullptr
        || g_kernels.bf16_matvec == nullptr || g_kernels.delta_conv == nullptr
        || g_kernels.delta_recurrent == nullptr
        || g_kernels.scaled_add == nullptr) {
        return -2;
    }
    const std::int32_t hidden_size = params->hidden_size;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(hidden_size) * sizeof(float);
    const std::int32_t router_rows = params->num_experts + 1;
    std::vector<float> logits(params->num_experts);
    std::vector<std::int32_t> selected(params->top_k);
    std::vector<float> weights(params->top_k + 1);
    std::vector<const std::uint8_t*> gate_packed(params->top_k + 1);
    std::vector<const std::uint16_t*> gate_scales(params->top_k + 1);
    std::vector<const std::uint8_t*> down_packed(params->top_k + 1);
    std::vector<const std::uint16_t*> down_scales(params->top_k + 1);

    // The incoming hidden state is written by the caller on the legacy null
    // stream; drain it once so graph replays on the capture stream see it.
    if (g_api.cuStreamSynchronize(nullptr) != 0) {
        return -3;
    }
    for (std::int32_t index = 0; index < count; ++index) {
        phase_mark(0);
        const FlyweightDeltaLayer& layer = layers[index];
        if (layer.graph != 0) {
            if (g_api.cuGraphLaunch(
                    reinterpret_cast<void*>(layer.graph), nullptr
                ) != 0) {
                return -3;
            }
        } else {
            const int enqueued = enqueue_layer(params, layer, nullptr);
            if (enqueued != 0) {
                return enqueued;
            }
        }
        phase_mark(1);
        if (params->bundle_floats > 0) {
            if (g_api.cuMemcpyDtoH(
                    params->hidden_host, params->mixed,
                    static_cast<std::size_t>(params->bundle_floats)
                        * sizeof(float)
                ) != 0) {
                return -4;
            }
        } else if (
            g_api.cuMemcpyDtoH(params->hidden_host, params->mixed, hidden_bytes)
                != 0
            || g_api.cuMemcpyDtoH(
                   params->normalized_host, params->moe_normalized,
                   hidden_bytes
               ) != 0
            || g_api.cuMemcpyDtoH(
                   params->logits_host, params->router_logits,
                   static_cast<std::size_t>(router_rows) * sizeof(float)
               ) != 0) {
            return -4;
        }
        phase_mark(2);

        // Host: top-k over the router logits, fused Q4 experts, residual.
        for (std::int32_t expert = 0; expert < params->num_experts; ++expert) {
            logits[expert] = params->logits_host[expert];
        }
        float max_logit = -1e30f;
        for (std::int32_t expert = 0; expert < params->num_experts; ++expert) {
            if (logits[expert] > max_logit) {
                max_logit = logits[expert];
            }
        }
        for (std::int32_t expert = 0; expert < params->num_experts; ++expert) {
            logits[expert] = std::exp(logits[expert] - max_logit);
        }
        float selected_total = 0.0f;
        for (std::int32_t rank = 0; rank < params->top_k; ++rank) {
            std::int32_t best = -1;
            float best_value = -1.0f;
            for (std::int32_t expert = 0; expert < params->num_experts;
                 ++expert) {
                bool taken = false;
                for (std::int32_t previous = 0; previous < rank; ++previous) {
                    if (selected[previous] == expert) {
                        taken = true;
                        break;
                    }
                }
                if (!taken && logits[expert] > best_value) {
                    best_value = logits[expert];
                    best = expert;
                }
            }
            if (best < 0) {
                return -7;
            }
            selected[rank] = best;
            weights[rank] = best_value;
            selected_total += best_value;
        }
        for (std::int32_t rank = 0; rank < params->top_k; ++rank) {
            weights[rank] /= selected_total;
            gate_packed[rank] = layer.expert_gate_packed[selected[rank]];
            gate_scales[rank] = layer.expert_gate_scales[selected[rank]];
            down_packed[rank] = layer.expert_down_packed[selected[rank]];
            down_scales[rank] = layer.expert_down_scales[selected[rank]];
        }
        const float shared_logit = params->logits_host[params->num_experts];
        weights[params->top_k] = 1.0f / (1.0f + std::exp(-shared_logit));
        gate_packed[params->top_k] = layer.shared_gate_up_packed;
        gate_scales[params->top_k] = layer.shared_gate_up_scales;
        down_packed[params->top_k] = layer.shared_down_packed;
        down_scales[params->top_k] = layer.shared_down_scales;
        phase_mark(3);
        const int moe_status = flyweight_q4_moe(
            gate_packed.data(),
            gate_scales.data(),
            down_packed.data(),
            down_scales.data(),
            weights.data(),
            params->normalized_host,
            params->moe_host,
            params->top_k + 1,
            hidden_size,
            params->moe_intermediate
        );
        if (moe_status != 0) {
            return -5;
        }
        phase_mark(4);
        for (std::int32_t column = 0; column < hidden_size; ++column) {
            params->moe_host[column] += params->hidden_host[column];
        }
        if (g_api.cuMemcpyHtoD(params->hidden, params->moe_host, hidden_bytes)
            != 0) {
            return -6;
        }
        phase_mark(5);
    }
    if (std::getenv("FLYWEIGHT_SEG_DEBUG") != nullptr) {
        std::fprintf(
            stderr,
            "[phases ms] gpu=%.3f copy=%.3f topk=%.3f experts=%.3f wb=%.3f\n",
            g_phase_totals[1], g_phase_totals[2], g_phase_totals[3],
            g_phase_totals[4], g_phase_totals[5]
        );
        for (int i = 0; i < 6; ++i) g_phase_totals[i] = 0.0;
    }
    return 0;
}

extern "C" int flyweight_delta_graph_build(
    const FlyweightDeltaParams* params,
    const FlyweightDeltaLayer* layer,
    std::uint64_t* handle
) {
    if (params == nullptr || layer == nullptr || handle == nullptr) {
        return -1;
    }
    if (g_api.cuStreamBeginCapture == nullptr) {
        return -2;
    }
    if (g_stream == nullptr
        && g_api.cuStreamCreate(&g_stream, 1 /* non-blocking */) != 0) {
        return -2;
    }
    if (g_api.cuStreamBeginCapture(g_stream, 0 /* global */) != 0) {
        return -3;
    }
    const int enqueued = enqueue_layer(params, *layer, g_stream);
    void* graph = nullptr;
    if (g_api.cuStreamEndCapture(g_stream, &graph) != 0 || enqueued != 0) {
        if (graph != nullptr) {
            g_api.cuGraphDestroy(graph);
        }
        return enqueued != 0 ? enqueued : -4;
    }
    void* executable = nullptr;
    const int instantiated =
        g_api.cuGraphInstantiateWithFlags(&executable, graph, 0);
    g_api.cuGraphDestroy(graph);
    if (instantiated != 0) {
        return -5;
    }
    *handle = reinterpret_cast<std::uint64_t>(executable);
    return 0;
}

extern "C" int flyweight_delta_graph_destroy(std::uint64_t handle) {
    if (handle == 0 || g_api.cuGraphExecDestroy == nullptr) {
        return -1;
    }
    return g_api.cuGraphExecDestroy(reinterpret_cast<void*>(handle)) == 0
        ? 0
        : -2;
}
