#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

#include "Common.h"
#include "ValidationKernels.h"

namespace
{

// The kernels' input data stay on the host for the whole run: about 11 GB for --validate all,heldout,heldout2. Without swap
// the system kills a program that asks for more than there is, without a message (RTX 4060 Ti server, 16 GB, 2026-12-13).
void RequireHostMemory(const size_t bytes)
{
    constexpr size_t Reserve = 512 * MiB;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line))
    {
        if (line.rfind("MemAvailable:", 0) != 0)
        {
            continue;
        }
        const size_t available = static_cast<size_t>(std::stoull(line.substr(13))) * KiB;
        if (bytes + Reserve > available)
        {
            throw std::runtime_error("the kernels' input data need " + Fixed(static_cast<double>(bytes) / 1e9, 1)
                + " GB more host memory, but only " + Fixed(static_cast<double>(available) / 1e9, 1) + " GB are free: run the "
                "kernel sets in separate processes (all, heldout, heldout2, ...), or free memory");
        }
        return;
    }
}

// One host copy of a kernel argument's data: KTT reads it from here for every upload instead of keeping a second copy.
template <typename T>
ktt::ArgumentId AddHostVector(ktt::Tuner& tuner, const std::shared_ptr<std::vector<T>>& data, const ktt::ArgumentAccessType access)
{
    static std::vector<std::shared_ptr<std::vector<T>>> kept;
    kept.push_back(data);
    return tuner.AddArgumentVector(*data, access, ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
}

// Zero-filled data, one array per size: KTT only reads it, so arguments share it.
std::shared_ptr<std::vector<float>> ZeroFloats(const size_t count)
{
    static std::map<size_t, std::shared_ptr<std::vector<float>>> arrays;
    std::shared_ptr<std::vector<float>>& array = arrays[count];
    if (array == nullptr)
    {
        RequireHostMemory(count * sizeof(float));
        array = std::make_shared<std::vector<float>>(count, 0.0f);
    }
    return array;
}

std::vector<float> RandomFloats(const size_t count, const float low, const float high, const uint32_t seed)
{
    RequireHostMemory(count * sizeof(float));
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> distribution(low, high);
    std::vector<float> values(count);
    std::generate(values.begin(), values.end(), [&]() { return distribution(engine); });
    return values;
}

std::string& DataMode()
{
    static std::string mode = "example";
    return mode;
}

std::vector<float> InputFloats(std::vector<float> example, const uint32_t seed)
{
    if (DataMode() == "zeros")
    {
        std::fill(example.begin(), example.end(), 0.0f);
    }
    else if (DataMode() == "random")
    {
        example = RandomFloats(example.size(), 0.0f, 1.0f, seed);
    }
    return example;
}

std::vector<uint32_t> RandomKeys(const size_t count, const uint32_t seed)
{
    RequireHostMemory(count * sizeof(uint32_t));
    std::vector<uint32_t> values(count, 0);
    if (DataMode() != "zeros")
    {
        std::mt19937 engine(seed);
        std::generate(values.begin(), values.end(), [&]() { return static_cast<uint32_t>(engine()); });
    }
    return values;
}

std::vector<float> PackFloat4(const std::vector<float>& x, const std::vector<float>& y, const std::vector<float>& z,
    const std::vector<float>& w = {})
{
    std::vector<float> packed(4 * x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i)
    {
        packed[4 * i] = x[i];
        packed[4 * i + 1] = y[i];
        packed[4 * i + 2] = z[i];
        packed[4 * i + 3] = w.empty() ? 0.0f : w[i];
    }
    return packed;
}

std::pair<std::vector<float>, std::vector<float>> GaussianConvolutionInput(const uint32_t sizeX, const uint32_t sizeY, const int hfs)
{
    const int fs = 2 * hfs + 1;
    const size_t pixels = static_cast<size_t>(sizeX + 2 * hfs) * (sizeY + 2 * hfs);
    RequireHostMemory(pixels * sizeof(float));
    std::vector<float> image(pixels, 0.0f);
    std::mt19937 engine(12);
    std::uniform_real_distribution<float> distribution(-2.0f, 2.0f);
    for (size_t y = 0; y < sizeY; ++y)
    {
        std::generate_n(image.begin() + static_cast<std::ptrdiff_t>((y + hfs) * (sizeX + 2 * hfs) + hfs), sizeX,
            [&]() { return distribution(engine); });
    }

    std::vector<float> coeff(static_cast<size_t>(fs * fs));
    float sum = 0.0f;
    for (int x = 0; x < fs; ++x)
    {
        for (int y = 0; y < fs; ++y)
        {
            const float mean = fs / 2.0f;
            coeff[static_cast<size_t>(y * fs + x)] = std::exp(-0.5f * ((x - mean) * (x - mean) + (y - mean) * (y - mean)));
            sum += coeff[static_cast<size_t>(y * fs + x)];
        }
    }
    for (float& value : coeff)
    {
        value /= sum;
    }
    return {std::move(image), std::move(coeff)};
}

bool IsMultiple(const uint64_t a, const uint64_t b)
{
    return b != 0 && a % b == 0;
}

std::vector<uint64_t> Divisors(const uint64_t n)
{
    std::vector<uint64_t> values;
    for (uint64_t i = 1; i <= n; ++i)
    {
        if (n % i == 0)
        {
            values.push_back(i);
        }
    }
    return values;
}

// Concise fluent builder for KTT kernel definitions, arguments, parameters, thread modifiers, and constraints.
struct KernelBuilder
{
    ktt::Tuner& tuner;
    ktt::KernelDefinitionId definition;
    ktt::KernelId kernel;

    KernelBuilder(ktt::Tuner& t, const std::string& fn, const std::string& file, const std::string& kttName,
        const ktt::DimensionVector& grid, const ktt::DimensionVector& block = ktt::DimensionVector(1, 1)) :
        tuner(t),
        definition(t.AddKernelDefinitionFromFile(fn, file, grid, block)),
        kernel(t.CreateSimpleKernel(kttName, definition))
    {}

    template <typename T>
    ktt::ArgumentId Scalar(const T value) { return tuner.AddArgumentScalar(value); }

    template <typename T>
    ktt::ArgumentId In(std::vector<T> data) { return Vector(std::move(data), ktt::ArgumentAccessType::ReadOnly); }

    template <typename T>
    ktt::ArgumentId InOut(std::vector<T> data) { return Vector(std::move(data), ktt::ArgumentAccessType::ReadWrite); }

    template <typename T>
    ktt::ArgumentId Out(std::vector<T> data) { return Vector(std::move(data), ktt::ArgumentAccessType::WriteOnly); }

    ktt::ArgumentId OutFloats(const size_t count)
    {
        return AddHostVector(tuner, ZeroFloats(count), ktt::ArgumentAccessType::WriteOnly);
    }

    template <typename T>
    ktt::ArgumentId Vector(std::vector<T> data, const ktt::ArgumentAccessType access)
    {
        return AddHostVector(tuner, std::make_shared<std::vector<T>>(std::move(data)), access);
    }

    void Args(const std::vector<ktt::ArgumentId>& ids) { tuner.SetArguments(definition, ids); }

    void Params(const std::vector<std::pair<std::string, std::vector<uint64_t>>>& params)
    {
        for (const auto& [name, values] : params)
        {
            tuner.AddParameter(kernel, name, values);
        }
    }

    void Local(const ktt::ModifierDimension dim, const std::string& param)
    {
        tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, dim, param, ktt::ModifierAction::Multiply);
    }

    void GlobalAction(const ktt::ModifierDimension dim, const std::string& param, const ktt::ModifierAction action)
    {
        tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, dim, param, action);
    }

    void Modifier(const ktt::ModifierType type, const ktt::ModifierDimension dim, const std::vector<std::string>& params,
        std::function<uint64_t(uint64_t, const std::vector<uint64_t>&)> fn)
    {
        tuner.AddThreadModifier(kernel, {definition}, type, dim, params, std::move(fn));
    }

    void Constraint(const std::vector<std::string>& params, std::function<bool(const std::vector<uint64_t>&)> fn)
    {
        tuner.AddConstraint(kernel, params, std::move(fn));
    }

    void BlockThreads(const std::string& x, const std::string& y, const uint64_t minThreads, const uint64_t maxThreads = 1024)
    {
        Constraint({x, y}, [=](const std::vector<uint64_t>& v)
            { return v[0] * v[1] >= minThreads && v[0] * v[1] <= maxThreads; });
    }

    ValidationKernel Build(const std::string& name, const std::string& options = "") const
    {
        return {name, kernel, definition, options};
    }
};

ValidationKernel AddTranspose(ktt::Tuner& tuner, const std::string& directory)
{
    const int width = 16384;
    const int height = 16384;
    KernelBuilder b(tuner, "mtran", directory + "Transpose/Transpose.cu", "Transpose", ktt::DimensionVector(width, height));
    const size_t elements = static_cast<size_t>(width) * height;
    b.Args({b.OutFloats(elements), b.In(InputFloats(RandomFloats(elements, 0.0f, 10.0f, 1), 1001)), b.Scalar(width),
        b.Scalar(height)});

    const std::vector<uint64_t> sizes{1, 2, 4, 8, 16, 32, 64};
    b.Params({{"VECTOR_TYPE", {1, 2, 4}}, {"CR", {0, 1}}, {"LOCAL_MEM", {0, 1}}, {"PADD_LOCAL", {0, 1}},
        {"WORK_GROUP_SIZE_X", sizes}, {"WORK_GROUP_SIZE_Y", sizes}, {"TILE_SIZE_X", sizes}, {"TILE_SIZE_Y", sizes},
        {"DIAGONAL_MAP", {0, 1}}});

    b.Constraint({"TILE_SIZE_X", "WORK_GROUP_SIZE_X"}, [](const auto& v) { return v[0] == v[1]; });
    b.Constraint({"TILE_SIZE_Y", "WORK_GROUP_SIZE_Y"}, [](const auto& v) { return v[1] <= v[0] && v[0] % v[1] == 0; });
    b.Constraint({"LOCAL_MEM", "TILE_SIZE_Y", "WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y"},
        [](const auto& v) { return !v[0] || v[1] <= v[2] * v[3]; });
    b.Constraint({"LOCAL_MEM", "PADD_LOCAL"}, [](const auto& v) { return v[0] || !v[1]; });
    b.Constraint({"LOCAL_MEM", "VECTOR_TYPE"}, [](const auto& v) { return !v[0] || v[1] == 1; });
    b.Constraint({"TILE_SIZE_X", "VECTOR_TYPE"}, [](const auto& v) { return v[0] * v[1] <= 64; });
    // CUDA 13.3's compiler breaks the 16-step float2 copy loop for compute capability 12.0: it reads past the tile, and the GPU
    // faults (RTX 5050, 2026-12-13; 24 of 1784 configurations; its PTX is right, -O0 and other step counts work).
    const ktt::DeviceInfo device = tuner.GetCurrentDeviceInfo();
    if (device.GetCudaComputeCapabilityMajor() == 12 && device.GetCudaComputeCapabilityMinor() == 0)
    {
        b.Constraint({"VECTOR_TYPE", "LOCAL_MEM", "TILE_SIZE_Y", "WORK_GROUP_SIZE_Y"},
            [](const auto& v) { return v[0] != 2 || v[1] != 0 || v[2] != 16 * v[3]; });
    }
    b.BlockThreads("WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y", 32, 1024);

    b.Local(ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X");
    b.Local(ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y");
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"TILE_SIZE_X", "VECTOR_TYPE"},
        [](const uint64_t size, const auto& v) { return size / v[0] / v[1]; });
    b.GlobalAction(ktt::ModifierDimension::Y, "TILE_SIZE_Y", ktt::ModifierAction::Divide);
    return b.Build("transpose");
}

ValidationKernel AddGemm(ktt::Tuner& tuner, const std::string& directory)
{
    const uint32_t m = 4096, n = 4096, k = 4096;
    KernelBuilder b(tuner, "gemm_fast", directory + "ClTuneGemm/ClTuneGemm.cu", "Gemm", ktt::DimensionVector(m, n));
    b.Args({b.Scalar(m), b.Scalar(n), b.Scalar(k),
        b.In(RandomFloats(static_cast<size_t>(m) * k, -2.0f, 2.0f, 2)),
        b.In(RandomFloats(static_cast<size_t>(n) * k, -2.0f, 2.0f, 3)),
        b.OutFloats(static_cast<size_t>(m) * n)});

    b.Params({{"MWG", {16, 32, 64}}, {"NWG", {16, 32, 64}}, {"KWG", {32}}, {"MDIMC", {8, 16, 32}}, {"NDIMC", {8, 16, 32}},
        {"MDIMA", {8, 16, 32}}, {"NDIMB", {8, 16, 32}}, {"KWI", {2}}, {"VWM", {1, 2, 4}}, {"VWN", {1, 2, 4}},
        {"STRM", {0}}, {"STRN", {0}}, {"SA", {0, 1}}, {"SB", {0, 1}}, {"PRECISION", {32}}});

    b.GlobalAction(ktt::ModifierDimension::X, "MWG", ktt::ModifierAction::Divide);
    b.GlobalAction(ktt::ModifierDimension::Y, "NWG", ktt::ModifierAction::Divide);
    b.Local(ktt::ModifierDimension::X, "MDIMC");
    b.Local(ktt::ModifierDimension::Y, "NDIMC");

    const auto mulXY = [](const std::vector<uint64_t>& v) { return IsMultiple(v[0], v[1] * v[2]); };
    const auto mulXYDivZ = [](const std::vector<uint64_t>& v) { return IsMultiple(v[0], v[1] * v[2] / v[3]); };
    b.Constraint({"KWG", "KWI"}, [](const auto& v) { return IsMultiple(v[0], v[1]); });
    b.Constraint({"MWG", "MDIMC", "VWM"}, mulXY);
    b.Constraint({"NWG", "NDIMC", "VWN"}, mulXY);
    b.Constraint({"MWG", "MDIMA", "VWM"}, mulXY);
    b.Constraint({"NWG", "NDIMB", "VWN"}, mulXY);
    b.Constraint({"KWG", "MDIMC", "NDIMC", "MDIMA"}, mulXYDivZ);
    b.Constraint({"KWG", "MDIMC", "NDIMC", "NDIMB"}, mulXYDivZ);
    return b.Build("gemm");
}

ValidationKernel AddNbody(ktt::Tuner& tuner, const std::string& directory)
{
    const int bodies = 128 * 1024;
    KernelBuilder b(tuner, "nbody_kernel", directory + "Nbody/Nbody.cu", "Nbody", ktt::DimensionVector(bodies, 1));

    const auto posX = RandomFloats(bodies, 0.0f, 20.0f, 4);
    const auto posY = RandomFloats(bodies, 0.0f, 20.0f, 5);
    const auto posZ = RandomFloats(bodies, 0.0f, 20.0f, 6);
    const auto mass = RandomFloats(bodies, 0.0f, 20.0f, 7);
    const auto velX = RandomFloats(bodies, 0.0f, 20.0f, 8);
    const auto velY = RandomFloats(bodies, 0.0f, 20.0f, 9);
    const auto velZ = RandomFloats(bodies, 0.0f, 20.0f, 10);
    const std::vector<float> zeros(4 * bodies, 0.0f);

    b.Args({b.Scalar(0.001f), b.In(PackFloat4(posX, posY, posZ, mass)), b.In(posX), b.In(posY), b.In(posZ), b.In(mass),
        b.Out(zeros), b.In(PackFloat4(velX, velY, velZ)), b.In(velX), b.In(velY), b.In(velZ), b.Out(zeros),
        b.Scalar(0.5f), b.Scalar(0.1f * 0.1f), b.Scalar(bodies)});

    b.Params({{"WORK_GROUP_SIZE_X", {16, 32, 64, 128, 256, 512}}, {"WORK_GROUP_SIZE_Y", {1, 2, 4, 8, 16}},
        {"OUTER_UNROLL_FACTOR", {1, 2, 4, 8}}, {"INNER_UNROLL_FACTOR1", {0, 1, 2, 4, 8}},
        {"INNER_UNROLL_FACTOR2", {0, 1, 2, 4, 8}}, {"USE_SOA", {0, 1}}, {"LOCAL_MEM", {0, 1}},
        {"USE_CONSTANT_MEMORY", {0}}, {"VECTOR_TYPE", {1, 2, 4}}});

    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"OUTER_UNROLL_FACTOR", "WORK_GROUP_SIZE_X"},
        [](const uint64_t size, const auto& v) { return size / v[0] / v[1]; });
    b.Local(ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X");
    b.Local(ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y");

    b.Constraint({"INNER_UNROLL_FACTOR2", "OUTER_UNROLL_FACTOR"}, [](const auto& v) { return v[0] <= v[1]; });
    b.Constraint({"INNER_UNROLL_FACTOR1", "INNER_UNROLL_FACTOR2"}, [](const auto& v) { return v[0] * v[1] <= 256; });
    b.Constraint({"VECTOR_TYPE", "USE_SOA"}, [](const auto& v) { return (v[0] == 1 && v[1] == 0) || v[1] == 1; });
    b.BlockThreads("WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y", 64, 1024);
    return b.Build("nbody", "-use_fast_math");
}

ValidationKernel AddCoulomb(ktt::Tuner& tuner, const std::string& directory)
{
    const int gridSize = 256;
    const int atoms = 2048;
    KernelBuilder b(tuner, "directCoulombSum", directory + "CoulombSum3d/CoulombSum3d.cu", "CoulombSum",
        ktt::DimensionVector(gridSize, gridSize, gridSize), ktt::DimensionVector(1, 1, 1));

    const auto atomX = RandomFloats(atoms, 0.0f, 20.0f, 11);
    const auto atomY = RandomFloats(atoms, 0.0f, 20.0f, 12);
    const auto atomZ = RandomFloats(atoms, 0.0f, 20.0f, 13);
    const auto atomW = RandomFloats(atoms, 0.0f, 0.5f, 14);
    b.Args({b.In(PackFloat4(atomX, atomY, atomZ, atomW)), b.In(atomX), b.In(atomY), b.In(atomZ), b.In(atomW),
        b.Scalar(atoms), b.Scalar(0.5f), b.Scalar(gridSize),
        b.OutFloats(static_cast<size_t>(gridSize) * gridSize * gridSize)});

    b.Params({{"WORK_GROUP_SIZE_X", {16, 32}}, {"WORK_GROUP_SIZE_Y", {1, 2, 4, 8}}, {"WORK_GROUP_SIZE_Z", {1}},
        {"Z_ITERATIONS", {1, 2, 4, 8, 16, 32}}, {"INNER_UNROLL_FACTOR", {0, 1, 2, 4, 8, 16, 32}},
        {"USE_CONSTANT_MEMORY", {0}}, {"USE_SOA", {0, 1}}, {"VECTOR_SIZE", {1}}});

    b.Local(ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X");
    b.GlobalAction(ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X", ktt::ModifierAction::DivideCeil);
    b.Local(ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y");
    b.GlobalAction(ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y", ktt::ModifierAction::DivideCeil);
    b.GlobalAction(ktt::ModifierDimension::Z, "Z_ITERATIONS", ktt::ModifierAction::DivideCeil);

    b.Constraint({"INNER_UNROLL_FACTOR", "Z_ITERATIONS"}, [](const auto& v) { return v[0] < v[1]; });
    b.Constraint({"WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y"}, [](const auto& v) { return v[0] * v[1] >= 64; });
    return b.Build("coulomb", "-use_fast_math");
}

ValidationKernel AddReduction(ktt::Tuner& tuner, const std::string& directory)
{
    const uint32_t n = 1024u * 1024 * 1024;
    KernelBuilder b(tuner, "reduce", directory + "Reduction/Reduction.cu", "Reduction", ktt::DimensionVector(n),
        ktt::DimensionVector(1));
    b.Args({b.In(InputFloats(RandomFloats(n, -500.0f, 500.0f, 11), 1011)), b.InOut(std::vector<float>(16, 0.0f)),
        b.Scalar(n), b.Scalar(0u), b.Scalar(0u)});

    const uint64_t cus = tuner.GetCurrentDeviceInfo().GetMaxComputeUnits();
    b.Params({{"WORK_GROUP_SIZE_X", {32, 64, 128, 256, 512}}, {"UNBOUNDED_WG", {0, 1}},
        {"WG_NUM", {0, cus, cus * 2, cus * 4, cus * 8, cus * 16}}, {"VECTOR_SIZE", {1, 2, 4}}, {"USE_ATOMICS", {1}}});
    b.Constraint({"UNBOUNDED_WG", "WG_NUM"}, [](const auto& v) { return (v[0] == 1 && v[1] == 0) || (v[0] == 0 && v[1] > 0); });
    b.Local(ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X");
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X,
        {"UNBOUNDED_WG", "WG_NUM", "WORK_GROUP_SIZE_X", "VECTOR_SIZE"},
        [](const uint64_t size, const auto& v) { return v[0] == 1 ? (size / v[3] + v[2] - 1) / v[2] : v[1]; });
    return b.Build("reduction");
}

ValidationKernel AddConvolution(ktt::Tuner& tuner, const std::string& directory)
{
    const int hfs = 3;
    const int fs = 2 * hfs + 1;
    const uint32_t sizeX = 16384, sizeY = 16384;
    KernelBuilder b(tuner, "conv", directory + "ClTuneConvolution/ClTuneConvolution.cu", "Convolution",
        ktt::DimensionVector(sizeX, sizeY));
    auto [src, coeff] = GaussianConvolutionInput(sizeX, sizeY, hfs);
    b.Args({b.Scalar(static_cast<int>(sizeX)), b.Scalar(static_cast<int>(sizeY)), b.In(std::move(src)), b.In(std::move(coeff)),
        b.OutFloats(static_cast<size_t>(sizeX) * sizeY)});

    const std::vector<uint64_t> blocks{8, 16, 32, 64};
    const std::vector<uint64_t> wpt{1, 2, 4, 8, 16};
    const std::vector<uint64_t> threads{8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 32, 33, 34,
        35, 36, 37, 38, 39, 40, 41, 42, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74};
    b.Params({{"TBX", blocks}, {"TBY", blocks}, {"LOCAL", {0, 1, 2}}, {"WPTX", wpt}, {"WPTY", wpt}, {"VECTOR", {1, 2, 4}},
        {"UNROLL_FACTOR1", {0, 1, static_cast<uint64_t>(fs)}}, {"UNROLL_FACTOR2", {0, 1, static_cast<uint64_t>(fs)}},
        {"PADDING", {0, 1}}, {"TBX_XL", threads}, {"TBY_XL", threads}});

    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"TBX", "WPTX"},
        [](const uint64_t size, const auto& v) { return size / (v[0] * v[1]); });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"TBY", "WPTY"},
        [](const uint64_t size, const auto& v) { return size / (v[0] * v[1]); });
    b.Local(ktt::ModifierDimension::X, "TBX_XL");
    b.Local(ktt::ModifierDimension::Y, "TBY_XL");

    const auto halo = [hfs](const std::vector<uint64_t>& v)
        { return v[0] == 2 ? v[1] == v[2] + (2 * hfs + v[3] - 1) / v[3] : v[1] == v[2]; };
    b.Constraint({"LOCAL", "TBX_XL", "TBX", "WPTX"}, halo);
    b.Constraint({"LOCAL", "TBY_XL", "TBY", "WPTY"}, halo);
    b.Constraint({"LOCAL", "VECTOR", "WPTX"}, [hfs](const auto& v)
        { return v[0] == 2 ? IsMultiple(v[2], v[1]) && IsMultiple(2 * hfs, v[1]) : IsMultiple(v[2], v[1]); });
    b.Constraint({"LOCAL", "PADDING"}, [](const auto& v) { return v[1] == 0 || v[0] != 0; });
    b.Constraint({"TBX", "WPTX"}, [](const auto& v) { return v[0] % v[1] == 0; });
    b.Constraint({"TBY", "WPTY"}, [](const auto& v) { return v[0] % v[1] == 0; });
    b.Constraint({"TBX_XL", "TBY_XL"}, [](const auto& v) { return v[0] * v[1] <= 1024; });
    b.Constraint({"LOCAL", "TBX", "WPTX", "TBY", "WPTY", "PADDING"}, [hfs](const auto& v)
        { return v[0] == 0 || (v[3] * v[4] + 2 * hfs) * (v[1] * v[2] + 2 * hfs + v[5]) * sizeof(float) <= 48 * 1024; });
    return b.Build("convolution");
}

ValidationKernel AddPnpoly(ktt::Tuner& tuner, const std::string& directory)
{
    constexpr size_t vertices = 600;
    const int points = 20000000;
    KernelBuilder b(tuner, "Pnpoly", directory + "KernelTunerPnpoly/KernelTunerPnpoly.cu", "Pnpoly",
        ktt::DimensionVector(points), ktt::DimensionVector(1));

    auto pointData = RandomFloats(2 * static_cast<size_t>(points), 0.0f, 1.0f, 13);
    const auto vertexData = RandomFloats(2 * vertices, 0.0f, 1.0f, 14);
    std::array<float, 2 * vertices> vertexSymbol{};
    std::copy(vertexData.cbegin(), vertexData.cend(), vertexSymbol.begin());
    b.Args({b.Out(std::vector<int>(points, 0)), b.In(std::move(pointData)), b.In(vertexData), b.Scalar(points),
        tuner.AddArgumentSymbol(vertexSymbol, "", "d_vertices")});

    std::vector<uint64_t> blockSizes;
    for (uint64_t size = 32; size <= 992; size += 32)
    {
        blockSizes.push_back(size);
    }
    b.Params({{"VERTICES", {vertices}}, {"BLOCK_SIZE_X", blockSizes},
        {"TILE_SIZE", {1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20}}, {"BETWEEN_METHOD", {0, 1, 2, 3}}, {"USE_METHOD", {0, 1, 2}}});
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"BLOCK_SIZE_X", "TILE_SIZE"},
        [](const uint64_t size, const auto& v) { return ((size + v[0] - 1) / v[0] + v[1] - 1) / v[1]; });
    b.Local(ktt::ModifierDimension::X, "BLOCK_SIZE_X");
    return b.Build("pnpoly");
}

ValidationKernel AddBicg(ktt::Tuner& tuner, const std::string& directory)
{
    const int m = 16384, n = 32768;
    KernelBuilder b(tuner, "bicgFused", directory + "Bicg/Bicg.cu", "Bicg", ktt::DimensionVector(1, 1));
    b.Args({b.In(RandomFloats(static_cast<size_t>(m) * n, -50.0f, 50.0f, 21)),
        b.In(RandomFloats(static_cast<size_t>(m), -50.0f, 50.0f, 22)), b.InOut(std::vector<float>(static_cast<size_t>(n), 0.0f)),
        b.In(RandomFloats(static_cast<size_t>(n), -50.0f, 50.0f, 23)), b.InOut(std::vector<float>(static_cast<size_t>(m), 0.0f)),
        b.Scalar(m), b.Scalar(n)});

    b.Params({{"FUSED", {2}}, {"BICG_BATCH", {1, 2, 4, 8, 16, 32, 64}}, {"USE_SHARED_MATRIX", {0, 1}},
        {"USE_SHARED_VECTOR_1", {0, 1}}, {"USE_SHARED_VECTOR_2", {0, 1}}, {"USE_SHARED_REDUCTION_1", {0, 1}},
        {"USE_SHARED_REDUCTION_2", {0, 1}}, {"ATOMICS", {1}}, {"UNROLL_BICG_STEP", {0, 1}},
        {"ROWS_PROCESSED", {128, 256, 512, 1024}}, {"TILE", {16, 32, 64}}});

    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"TILE"},
        [m](const uint64_t, const auto& v) { return static_cast<uint64_t>(m) / v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"ROWS_PROCESSED"},
        [n](const uint64_t, const auto& v) { return static_cast<uint64_t>(n) / v[0]; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::X, {"TILE"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::Y, {"TILE", "BICG_BATCH"},
        [](const uint64_t, const auto& v) { return v[0] / v[1]; });
    b.Constraint({"TILE", "BICG_BATCH"}, [](const auto& v) { return v[0] * v[0] / v[1] <= 1024 && v[1] <= v[0]; });
    return b.Build("bicg");
}

ValidationKernel AddKtConvolution(ktt::Tuner& tuner, const std::string& directory)
{
    constexpr int hfs = 3;
    const uint32_t sizeX = 16384, sizeY = 16384;
    KernelBuilder b(tuner, "Convolution", directory + "KernelTunerConvolution/KernelTunerConvolution.cu", "KtConvolution",
        ktt::DimensionVector(sizeX, sizeY));

    auto [input, coeff] = GaussianConvolutionInput(sizeX, sizeY, hfs);
    std::array<float, 33 * 33> filter{};
    std::copy(coeff.cbegin(), coeff.cend(), filter.begin());
    b.Args({b.OutFloats(static_cast<size_t>(sizeX) * sizeY), b.In(std::move(input)),
        b.In(std::vector<float>(filter.cbegin(), filter.cend())), tuner.AddArgumentSymbol(filter, "", "d_filter")});

    b.Params({{"IMAGE_WIDTH", {sizeX}}, {"IMAGE_HEIGHT", {sizeY}}, {"HFS", {hfs}},
        {"BLOCK_SIZE_X", {1, 2, 4, 8, 16, 32, 48, 64, 96, 112, 128}}, {"BLOCK_SIZE_Y", {1, 2, 4, 8, 16, 32}},
        {"TILE_SIZE_X", {1, 2, 3, 4, 5, 6, 7, 8}}, {"TILE_SIZE_Y", {1, 2, 3, 4, 5, 6, 7, 8}},
        {"use_padding", {0, 1}}, {"READ_ONLY", {0, 1}}});

    const auto blocks = [](const uint64_t size, const std::vector<uint64_t>& v)
        { return ((size + v[0] - 1) / v[0] + v[1] - 1) / v[1]; };
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"BLOCK_SIZE_X", "TILE_SIZE_X"}, blocks);
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"BLOCK_SIZE_Y", "TILE_SIZE_Y"}, blocks);
    b.Local(ktt::ModifierDimension::X, "BLOCK_SIZE_X");
    b.Local(ktt::ModifierDimension::Y, "BLOCK_SIZE_Y");
    b.BlockThreads("BLOCK_SIZE_X", "BLOCK_SIZE_Y", 64, 1024);
    b.Constraint({"TILE_SIZE_X", "TILE_SIZE_Y"}, [](const auto& v) { return v[0] * v[1] < 30; });
    b.Constraint({"BLOCK_SIZE_X", "TILE_SIZE_X", "BLOCK_SIZE_Y", "TILE_SIZE_Y"}, [](const auto& v)
        { return (v[2] * v[3] + 2 * hfs) * (v[0] * v[1] + 2 * hfs + 31) * sizeof(float) <= 48 * 1024; });
    return b.Build("ktconvolution");
}

// Unified PolyBench builder covering all 10 kernels of HeldOut3.cu and HeldOut4.cu.
ValidationKernel AddPolyBenchKernel(ktt::Tuner& tuner, const std::string& name, const std::string& examplesDirectory)
{
    const bool set3 = name == "gesummv" || name == "syrk" || name == "syr2k" || name == "conv2d" || name == "conv3d";
    const std::string file = examplesDirectory + "EnergyProbes/kernels/" + (set3 ? "HeldOut3.cu" : "HeldOut4.cu");
    const bool twoD = set3 ? (name != "gesummv") : (name == "jacobi2d" || name == "fdtd2d");
    KernelBuilder b(tuner, name, file, "PolyBench_" + name,
        twoD ? ktt::DimensionVector(1, 1) : ktt::DimensionVector(1),
        twoD ? ktt::DimensionVector(1, 1) : ktt::DimensionVector(1));

    uint64_t sizeX = 0;
    uint64_t sizeY = 1;
    std::vector<uint64_t> blockX, blockY, unroll, accReg, itemsY{1};

    if (name == "gesummv")
    {
        const int n = 4096;
        const size_t sq = static_cast<size_t>(n) * n;
        b.Args({b.Scalar(n), b.Scalar(1.5f), b.Scalar(1.2f), b.In(RandomFloats(sq, 0.0f, 1.0f, 41)),
            b.In(RandomFloats(sq, 0.0f, 1.0f, 42)), b.InOut(std::vector<float>(n, 0.0f)),
            b.In(RandomFloats(n, 0.0f, 1.0f, 43)), b.InOut(std::vector<float>(n, 0.0f))});
        sizeX = n;
        blockX = {32, 64, 128, 256, 512, 1024};
        blockY = {1};
        unroll = {1, 2, 4, 8};
        accReg = {0, 1};
    }
    else if (name == "syrk" || name == "syr2k")
    {
        const int ni = 1024, nj = 1024;
        const size_t el = static_cast<size_t>(ni) * nj;
        std::vector<ktt::ArgumentId> args = {b.Scalar(ni), b.Scalar(nj), b.Scalar(1.5f), b.Scalar(0.5f),
            b.In(RandomFloats(el, -0.25f, 0.25f, 44))};
        if (name == "syr2k")
        {
            args.push_back(b.In(RandomFloats(el, -0.25f, 0.25f, 45)));
        }
        args.push_back(b.InOut(RandomFloats(static_cast<size_t>(ni) * ni, -0.25f, 0.25f, 46)));
        b.Args(args);
        sizeX = ni;
        sizeY = ni;
        blockX = {8, 16, 32, 64};
        blockY = {1, 2, 4, 8, 16, 32};
        unroll = {1, 4};
        accReg = {0, 1};
    }
    else if (name == "conv2d")
    {
        const int ni = 8192, nj = 8192;
        const size_t el = static_cast<size_t>(ni) * nj;
        b.Args({b.Scalar(ni), b.Scalar(nj), b.In(RandomFloats(el, 0.0f, 1.0f, 47)), b.InOut(std::vector<float>(el, 0.0f))});
        sizeX = nj;
        sizeY = ni;
        blockX = {16, 32, 64, 128, 256};
        blockY = {1, 2, 4, 8, 16, 32};
        unroll = {1, 4};
        accReg = {0};
        itemsY = {1, 2, 4};
    }
    else if (name == "conv3d")
    {
        const int n = 256;
        const size_t el = static_cast<size_t>(n) * n * n;
        b.Args({b.Scalar(n), b.Scalar(n), b.Scalar(n), b.In(RandomFloats(el, 0.0f, 1.0f, 48)),
            b.InOut(std::vector<float>(el, 0.0f))});
        sizeX = n;
        sizeY = n;
        blockX = {16, 32, 64, 128, 256};
        blockY = {1, 2, 4, 8};
        unroll = {1, 4};
        accReg = {0};
    }
    else
    {
        const int n = 8192;
        const size_t sq = static_cast<size_t>(n) * n;
        sizeX = n;
        if (name == "atax1")
        {
            b.Args({b.Scalar(n), b.Scalar(n), b.In(RandomFloats(sq, 0.0f, 1.0f, 51)),
                b.In(RandomFloats(n, 0.0f, 1.0f, 52)), b.InOut(std::vector<float>(n, 0.0f))});
        }
        else if (name == "mvt2")
        {
            b.Args({b.Scalar(n), b.In(RandomFloats(sq, 0.0f, 1.0f, 53)), b.InOut(RandomFloats(n, 0.0f, 1.0f, 54)),
                b.In(RandomFloats(n, 0.0f, 1.0f, 55))});
        }
        else if (name == "jacobi2d")
        {
            b.Args({b.Scalar(n), b.In(RandomFloats(sq, 0.0f, 1.0f, 56)), b.InOut(std::vector<float>(sq, 0.0f))});
            sizeY = n;
        }
        else if (name == "fdtd2d")
        {
            b.Args({b.Scalar(n), b.Scalar(n), b.In(RandomFloats(static_cast<size_t>(n) * (n + 1), 0.0f, 1.0f, 57)),
                b.In(RandomFloats(static_cast<size_t>(n + 1) * n, 0.0f, 1.0f, 58)), b.InOut(RandomFloats(sq, 0.0f, 1.0f, 59))});
            sizeY = n;
        }
        else
        {
            const int rows = 2048;
            b.Args({b.Scalar(n), b.Scalar(rows), b.Scalar(static_cast<float>(rows)), b.Scalar(0.005f),
                b.In(RandomFloats(n, 0.0f, 1.0f, 60)), b.InOut(std::vector<float>(n, 0.0f)),
                b.In(RandomFloats(static_cast<size_t>(rows) * n, 0.0f, 1.0f, 61))});
        }

        const bool accumulates = name == "atax1" || name == "mvt2" || name == "corrstd";
        blockX = name == "atax1" ? std::vector<uint64_t>{32, 64, 128, 256, 512}
            : accumulates ? std::vector<uint64_t>{32, 64, 128, 256, 512, 1024} : std::vector<uint64_t>{16, 32, 64, 128, 256};
        blockY = twoD ? std::vector<uint64_t>{1, 2, 4, 8, 16} : std::vector<uint64_t>{1};
        unroll = accumulates ? std::vector<uint64_t>{1, 2, 4, 8} : std::vector<uint64_t>{1};
        accReg = accumulates ? std::vector<uint64_t>{0, 1} : std::vector<uint64_t>{0};
        if (name == "jacobi2d")
        {
            itemsY = {1, 2, 4};
        }
    }

    b.Params({{"BLOCK_X", blockX}, {"BLOCK_Y", blockY}, {"UNROLL", unroll}, {"ACC_REGISTER", accReg}, {"ITEMS_Y", itemsY}});
    b.BlockThreads("BLOCK_X", "BLOCK_Y", 32, 1024);
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::X, {"BLOCK_X"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"BLOCK_X"},
        [sizeX](const uint64_t, const auto& v) { return (sizeX + v[0] - 1) / v[0]; });

    if (twoD)
    {
        b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::Y, {"BLOCK_Y"},
            [](const uint64_t, const auto& v) { return v[0]; });
        b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"BLOCK_Y", "ITEMS_Y"},
            [sizeY](const uint64_t, const auto& v) { return (sizeY + v[0] * v[1] - 1) / (v[0] * v[1]); });
    }
    return b.Build(name);
}

ValidationKernel AddLaunchGap(ktt::Tuner& tuner, const std::string& examplesDirectory)
{
    KernelBuilder b(tuner, "launchGap", examplesDirectory + "EnergyProbes/kernels/LaunchGap.cu", "LaunchGap",
        ktt::DimensionVector(1), ktt::DimensionVector(32));
    b.Args({b.Scalar(0)});
    b.Params({{"GAP", {1}}});
    return b.Build(LaunchGapKernel);
}

ValidationKernel AddAtfConvolution(ktt::Tuner& tuner, const std::string& directory)
{
    const uint64_t size = 8192;
    const size_t inputs = static_cast<size_t>(size + 4) * (size + 4);
    const size_t outputs = static_cast<size_t>(size) * size;
    KernelBuilder b(tuner, "gaussian_1", directory + "AtfSamples/GaussianStatic1.cu", "AtfConvolution", ktt::DimensionVector(1, 1));

    std::vector<float> in(inputs);
    for (size_t i = 0; i < in.size(); ++i)
    {
        in[i] = static_cast<float>((i % 100) + 1);
    }
    b.Args({b.In(InputFloats(std::move(in), 1081)), b.InOut(std::vector<float>(outputs, 0.0f)),
        b.InOut(std::vector<float>(outputs, 0.0f))});

    const std::vector<uint64_t> divisors = Divisors(size);
    b.Params({{"CACHE_L_CB", {0, 1}}, {"CACHE_P_CB", {0, 1}}, {"G_CB_RES_DEST_LEVEL", {2}}, {"L_CB_RES_DEST_LEVEL", {2, 1, 0}},
        {"P_CB_RES_DEST_LEVEL", {2, 1, 0}}, {"OCL_DIM_L_1", {0, 1}}, {"OCL_DIM_L_2", {0, 1}}});
    for (const std::string d : {"1", "2"})
    {
        b.Params({{"INPUT_SIZE_L_" + d, {size}}, {"L_CB_SIZE_L_" + d, divisors}, {"P_CB_SIZE_L_" + d, divisors},
            {"NUM_WG_L_" + d, divisors}, {"NUM_WI_L_" + d, divisors}});
    }
    b.Params({{"L_REDUCTION", {1}}, {"P_WRITE_BACK", {0}}, {"L_WRITE_BACK", {2}}});

    b.Constraint({"G_CB_RES_DEST_LEVEL", "L_CB_RES_DEST_LEVEL", "P_CB_RES_DEST_LEVEL"},
        [](const auto& v) { return v[0] >= v[1] && v[1] >= v[2]; });
    b.Constraint({"OCL_DIM_L_1", "OCL_DIM_L_2"}, [](const auto& v) { return v[0] != v[1]; });
    for (const std::string d : {"1", "2"})
    {
        b.Constraint({"P_CB_SIZE_L_" + d, "L_CB_SIZE_L_" + d}, [](const auto& v) { return v[1] % v[0] == 0; });
        b.Constraint({"NUM_WG_L_" + d, "INPUT_SIZE_L_" + d, "L_CB_SIZE_L_" + d},
            [](const auto& v) { return (v[1] / v[2]) % v[0] == 0; });
        b.Constraint({"NUM_WI_L_" + d, "L_CB_SIZE_L_" + d, "P_CB_SIZE_L_" + d},
            [](const auto& v) { return (v[1] / v[2]) % v[0] == 0; });
        b.Constraint({"NUM_WI_L_" + d, "INPUT_SIZE_L_" + d, "NUM_WG_L_" + d},
            [](const auto& v) { return v[0] <= (v[1] + v[2] - 1) / v[2]; });
    }

    b.BlockThreads("NUM_WI_L_1", "NUM_WI_L_2", 32, 1024);
    const uint64_t computeUnits = tuner.GetCurrentDeviceInfo().GetMaxComputeUnits();
    b.Constraint({"NUM_WG_L_1", "NUM_WI_L_1", "NUM_WG_L_2", "NUM_WI_L_2"},
        [computeUnits](const auto& v) { return v[0] * v[1] * v[2] * v[3] >= computeUnits * 256; });
    b.Constraint({"CACHE_L_CB", "L_CB_RES_DEST_LEVEL", "P_CB_RES_DEST_LEVEL", "L_CB_SIZE_L_1", "NUM_WI_L_1",
        "L_CB_SIZE_L_2", "NUM_WI_L_2"}, [](const auto& v)
    {
        const uint64_t cached = v[0] ? (v[3] + 4 * v[3] / v[4]) * (v[5] + 4 * v[5] / v[6]) : 0;
        const uint64_t results = (v[1] == 1 || v[2] == 1) ? v[3] * v[5] : 0;
        return 4 * (cached + results) <= 48 * 1024;
    });
    b.Constraint({"CACHE_P_CB", "L_CB_RES_DEST_LEVEL", "P_CB_RES_DEST_LEVEL", "P_CB_SIZE_L_1", "P_CB_SIZE_L_2"},
        [](const auto& v)
    {
        const uint64_t cached = v[0] ? 25 * v[3] * v[4] : 0;
        const uint64_t results = (v[1] == 0 || v[2] == 0) ? v[3] * v[4] : 0;
        return cached + results <= 512;
    });

    for (const auto& [dim, target] : {std::pair{ktt::ModifierDimension::X, uint64_t{0}}, {ktt::ModifierDimension::Y, uint64_t{1}}})
    {
        b.Modifier(ktt::ModifierType::Global, dim, {"OCL_DIM_L_1", "NUM_WG_L_1", "OCL_DIM_L_2", "NUM_WG_L_2"},
            [target](const uint64_t, const auto& v) { return (v[0] == target) * v[1] + (v[2] == target) * v[3]; });
        b.Modifier(ktt::ModifierType::Local, dim, {"OCL_DIM_L_1", "NUM_WI_L_1", "OCL_DIM_L_2", "NUM_WI_L_2"},
            [target](const uint64_t, const auto& v) { return (v[0] == target) * v[1] + (v[2] == target) * v[3]; });
    }
    return b.Build("atfconv");
}

// The final frozen test (heldout6, 2026-12-04): kernels no model, probe or tuning rule has seen. ATF's GEMM generator
// (AtfSamples/Gemm1.cu) as one kernel: no second reduction kernel (NUM_WG_R_1 = 1), one tile per block, rows on y,
// columns on x and the reduction on z (the sample's space has every order and tiling, far too many to generate).
ValidationKernel AddAtfGemm(ktt::Tuner& tuner, const std::string& directory)
{
    const uint64_t size = 1024;
    const size_t elements = static_cast<size_t>(size) * size;
    KernelBuilder b(tuner, "gemm_1", directory + "AtfSamples/Gemm1.cu", "AtfGemm", ktt::DimensionVector(1, 1, 1),
        ktt::DimensionVector(1, 1, 1));
    std::vector<float> a(elements);
    std::vector<float> c(elements);
    for (size_t i = 0; i < elements; ++i)
    {
        a[i] = static_cast<float>((i % 100) + 1);
        c[i] = static_cast<float>(((i * 7) % 100) + 1);
    }
    b.Args({b.In(InputFloats(std::move(a), 1601)), b.In(InputFloats(std::move(c), 1602)),
        b.InOut(std::vector<float>(elements, 0.0f)), b.InOut(std::vector<float>(elements, 0.0f))});

    b.Params({{"CACHE_L_CB", {0, 1}}, {"CACHE_P_CB", {0, 1}}, {"G_CB_RES_DEST_LEVEL", {2}}, {"L_CB_RES_DEST_LEVEL", {2, 1, 0}},
        {"P_CB_RES_DEST_LEVEL", {2, 1, 0}}, {"OCL_DIM_L_1", {1}}, {"OCL_DIM_L_2", {0}}, {"OCL_DIM_R_1", {2}}});
    for (const std::string d : {"L_1", "L_2"})
    {
        b.Params({{"INPUT_SIZE_" + d, {size}}, {"L_CB_SIZE_" + d, {16, 32, 64, 128}}, {"P_CB_SIZE_" + d, {1, 2, 4, 8}},
            {"NUM_WG_" + d, {8, 16, 32, 64}}, {"NUM_WI_" + d, {1, 2, 4, 8, 16, 32}}});
    }
    b.Params({{"INPUT_SIZE_R_1", {size}}, {"L_CB_SIZE_R_1", {8, 16, 32, 64}}, {"P_CB_SIZE_R_1", {1, 2, 4, 8}},
        {"NUM_WG_R_1", {1}}, {"NUM_WI_R_1", {1, 2, 4, 8}}});
    b.Params({{"L_REDUCTION", {1}}, {"P_WRITE_BACK", {0}}, {"L_WRITE_BACK", {2}}});

    b.Constraint({"G_CB_RES_DEST_LEVEL", "L_CB_RES_DEST_LEVEL", "P_CB_RES_DEST_LEVEL"},
        [](const auto& v) { return v[0] >= v[1] && v[1] >= v[2]; });
    for (const std::string d : {"L_1", "L_2", "R_1"})
    {
        b.Constraint({"P_CB_SIZE_" + d, "L_CB_SIZE_" + d}, [](const auto& v) { return v[1] % v[0] == 0; });
        b.Constraint({"NUM_WI_" + d, "L_CB_SIZE_" + d, "P_CB_SIZE_" + d}, [](const auto& v) { return (v[1] / v[2]) % v[0] == 0; });
    }
    for (const std::string d : {"L_1", "L_2"})
    {
        // one tile per block
        b.Constraint({"NUM_WG_" + d, "INPUT_SIZE_" + d, "L_CB_SIZE_" + d}, [](const auto& v) { return v[0] * v[2] == v[1]; });
    }
    // the results stay in global memory per work-item only without a split reduction (the buffer is one matrix)
    b.Constraint({"L_CB_RES_DEST_LEVEL", "NUM_WI_R_1"}, [](const auto& v) { return v[0] != 2 || v[1] == 1; });
    b.Constraint({"NUM_WI_L_1", "NUM_WI_L_2", "NUM_WI_R_1"},
        [](const auto& v) { return v[0] * v[1] * v[2] >= 32 && v[0] * v[1] * v[2] <= 1024; });
    b.Constraint({"CACHE_L_CB", "L_CB_RES_DEST_LEVEL", "P_CB_RES_DEST_LEVEL", "L_CB_SIZE_L_1", "L_CB_SIZE_L_2",
        "L_CB_SIZE_R_1", "NUM_WI_R_1"}, [](const auto& v)
    {
        const uint64_t cached = v[0] ? v[3] * v[5] + v[5] * v[4] : 0;
        const uint64_t results = (v[1] == 1 || v[2] == 1) ? v[3] * v[4] * v[6] : 0;
        return 4 * (cached + results) <= 48 * 1024;
    });
    b.Constraint({"CACHE_P_CB", "P_CB_RES_DEST_LEVEL", "P_CB_SIZE_L_1", "P_CB_SIZE_L_2", "P_CB_SIZE_R_1"}, [](const auto& v)
    {
        const uint64_t cached = v[0] ? v[2] * v[4] + v[4] * v[3] : 0;
        const uint64_t results = v[1] == 0 ? v[2] * v[3] : 0;
        return cached + results <= 128;
    });

    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"NUM_WG_L_2"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"NUM_WG_L_1"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::Z, {"NUM_WG_R_1"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::X, {"NUM_WI_L_2"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::Y, {"NUM_WI_L_1"}, [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::Z, {"NUM_WI_R_1"}, [](const uint64_t, const auto& v) { return v[0]; });
    return b.Build("atfgemm");
}

// KTT's memory stress microbenchmark (Microbenchmarks/Microbenchmarks.cu, its space: the block size), on a 256 MiB
// footprint (DRAM) with 4 Mi threads reading 256 words each.
ValidationKernel AddStressMem(ktt::Tuner& tuner, const std::string& directory)
{
    const int threads = 4 * 1024 * 1024;
    const int words = 64 * 1024 * 1024;
    KernelBuilder b(tuner, "stressMem", directory + "Microbenchmarks/Microbenchmarks.cu", "StressMem",
        ktt::DimensionVector(threads), ktt::DimensionVector(1));
    std::vector<int32_t> input(static_cast<size_t>(words));
    for (size_t i = 0; i < input.size(); ++i)
    {
        input[i] = static_cast<int32_t>((i * 2654435761u) >> 8);
    }
    b.Args({b.In(std::move(input)), b.InOut(std::vector<int32_t>(static_cast<size_t>(threads), 0)), b.Scalar(words), b.Scalar(256)});
    b.Params({{"BLOCK", {64, 128, 256, 512, 1024}}});
    b.Local(ktt::ModifierDimension::X, "BLOCK");
    b.GlobalAction(ktt::ModifierDimension::X, "BLOCK", ktt::ModifierAction::Divide);
    return b.Build("stressmem");
}

// The advice test (2026-12-04, kernels/Advice.cu): gesummv and syrk rewritten as tools/energy_diagnose.py advises, with
// the data of HeldOut3's versions.
ValidationKernel AddGesummvWarp(ktt::Tuner& tuner, const std::string& directory)
{
    const int n = 4096;
    const size_t sq = static_cast<size_t>(n) * n;
    KernelBuilder b(tuner, "gesummv_warp", directory + "EnergyProbes/kernels/Advice.cu", "GesummvWarp",
        ktt::DimensionVector(static_cast<size_t>(n) * 32), ktt::DimensionVector(1));
    b.Args({b.Scalar(n), b.Scalar(1.5f), b.Scalar(1.2f), b.In(RandomFloats(sq, 0.0f, 1.0f, 41)),
        b.In(RandomFloats(sq, 0.0f, 1.0f, 42)), b.InOut(std::vector<float>(n, 0.0f)),
        b.In(RandomFloats(n, 0.0f, 1.0f, 43)), b.InOut(std::vector<float>(n, 0.0f))});
    b.Params({{"BLOCK_X", {32, 64, 128, 256, 512, 1024}}, {"UNROLL", {1, 2, 4, 8}}});
    b.Local(ktt::ModifierDimension::X, "BLOCK_X");
    b.GlobalAction(ktt::ModifierDimension::X, "BLOCK_X", ktt::ModifierAction::Divide);
    return b.Build("gesummvwarp");
}

ValidationKernel AddSyrkTiled(ktt::Tuner& tuner, const std::string& directory)
{
    const int ni = 1024, nj = 1024;
    const size_t el = static_cast<size_t>(ni) * nj;
    KernelBuilder b(tuner, "syrk_tiled", directory + "EnergyProbes/kernels/Advice.cu", "SyrkTiled",
        ktt::DimensionVector(ni, ni), ktt::DimensionVector(1, 1));
    b.Args({b.Scalar(ni), b.Scalar(nj), b.Scalar(1.5f), b.Scalar(0.5f), b.In(RandomFloats(el, -0.25f, 0.25f, 44)),
        b.InOut(RandomFloats(static_cast<size_t>(ni) * ni, -0.25f, 0.25f, 46))});
    b.Params({{"TILE", {8, 16, 32}}, {"PAD", {0, 1}}, {"UNROLL", {1, 4}}});
    b.Local(ktt::ModifierDimension::X, "TILE");
    b.Local(ktt::ModifierDimension::Y, "TILE");
    b.GlobalAction(ktt::ModifierDimension::X, "TILE", ktt::ModifierAction::Divide);
    b.GlobalAction(ktt::ModifierDimension::Y, "TILE", ktt::ModifierAction::Divide);
    return b.Build("syrktiled");
}

ValidationKernel AddSortReduce(ktt::Tuner& tuner, const std::string& directory)
{
    const int n = 256 * 1024 * 1024;
    KernelBuilder b(tuner, "reduce", directory + "Sort/Sort.cu", "SortReduce", ktt::DimensionVector(1), ktt::DimensionVector(1));
    b.Args({b.In(RandomKeys(n, 71)), b.InOut(std::vector<uint32_t>(16 * 32768 / 128, 0)), b.Scalar(n), b.Scalar(0)});
    b.Params({{"FPVECTNUM", {4}}, {"LOCAL_SIZE", {128, 256, 512}},
        {"GLOBAL_SIZE", {512, 1024, 2048, 4096, 8192, 16384, 32768}}});
    b.Constraint({"LOCAL_SIZE", "GLOBAL_SIZE"}, [](const auto& v) { return v[0] != 128 || v[1] != 32768; });
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::X, {"LOCAL_SIZE"},
        [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {"LOCAL_SIZE", "GLOBAL_SIZE"},
        [](const uint64_t, const auto& v) { return v[1] / v[0]; });
    return b.Build("sortreduce");
}

ValidationKernel AddRadixSort(ktt::Tuner& tuner, const std::string& name, const std::string& directory)
{
    const uint32_t n = 128u * 1024 * 1024;
    const bool blocks = name == "radixblocks";
    const std::string prefix = blocks ? "SORT" : "SCAN";
    KernelBuilder b(tuner, blocks ? "radixSortBlocks" : "findRadixOffsets", directory + "Sort2/Sort2.cu",
        blocks ? "RadixSortBlocks" : "FindRadixOffsets", ktt::DimensionVector(1), ktt::DimensionVector(1));

    if (blocks)
    {
        b.Args({b.Scalar(4u), b.Scalar(0u), b.InOut(std::vector<uint32_t>(n, 0)), b.InOut(std::vector<uint32_t>(n, 0)),
            b.In(RandomKeys(n, 72)), b.In(RandomKeys(n, 73))});
    }
    else
    {
        std::vector<uint32_t> keys = RandomKeys(n, 74);
        for (size_t i = 0; i < keys.size(); ++i)
        {
            keys[i] = DataMode() == "zeros" ? 0u : (keys[i] & ~0xFu) | static_cast<uint32_t>((i % 8192) * 16 / 8192);
        }
        const uint32_t mostBlocks = n / (2 * 32);
        b.Args({b.In(std::move(keys)), b.InOut(std::vector<uint32_t>(16 * static_cast<size_t>(mostBlocks), 0)),
            b.InOut(std::vector<uint32_t>(16 * static_cast<size_t>(mostBlocks), 0)),
            b.Scalar(0u), b.Scalar(n), b.Scalar(mostBlocks)});
    }

    b.Params({{prefix + "_BLOCK_SIZE", {32, 64, 128, 256, 512, 1024}}, {prefix + "_VECTOR", {2, 4, 8}}});
    b.Modifier(ktt::ModifierType::Local, ktt::ModifierDimension::X, {prefix + "_BLOCK_SIZE"},
        [](const uint64_t, const auto& v) { return v[0]; });
    b.Modifier(ktt::ModifierType::Global, ktt::ModifierDimension::X, {prefix + "_BLOCK_SIZE", prefix + "_VECTOR"},
        [n](const uint64_t, const auto& v) { return n / (v[0] * v[1]); });
    const std::string other = blocks ? "SCAN" : "SORT";
    return b.Build(name, "-D" + other + "_BLOCK_SIZE=256 -D" + other + "_VECTOR=4");
}

ValidationKernel AddLudInternal(ktt::Tuner& tuner, const std::string& directory)
{
    const int n = 16384;
    KernelBuilder b(tuner, "ludInternal", directory + "EnergyProbes/kernels/LudParts.cu", "LudInternal",
        ktt::DimensionVector(1, 1));
    b.Args({b.InOut(RandomFloats(static_cast<size_t>(n) * n, 0.0f, 1.0f, 71)), b.Scalar(n)});
    b.Params({{"LUD_PART", {0, 1, 2}}, {"LUD_OFFSET", {0, 12288, 15360, 16000, 16256}}});

    for (const auto dim : {ktt::ModifierDimension::X, ktt::ModifierDimension::Y})
    {
        b.Modifier(ktt::ModifierType::Local, dim, {"LUD_OFFSET"}, [](const uint64_t, const auto&) { return uint64_t{16}; });
        b.Modifier(ktt::ModifierType::Global, dim, {"LUD_OFFSET"}, [n](const uint64_t, const auto& v) { return (n - v[0]) / 16 - 1; });
    }
    return b.Build("ludinternal");
}

// --- Computations (--tune only): KTT composite kernels whose launcher runs several kernel definitions ---

// The Bicg example's whole computation: the fused kernel with atomics (1 launch), the fused kernel with partial sums and
// two reduction kernels (FUSED=2 ATOMICS=0, 3 launches), or PolyBench's two kernels (FUSED=0, 2 launches).
ValidationKernel AddBicgComputation(ktt::Tuner& tuner, const std::string& directory)
{
    const int m = 16384, n = 16384;
    const std::string file = directory + "Bicg/Bicg.cu", reference = directory + "Bicg/BicgReference.cu";
    const ktt::DimensionVector one(1, 1), block(256);
    const auto fused = tuner.AddKernelDefinitionFromFile("bicgFused", file, one, one);
    const auto reduction1 = tuner.AddKernelDefinitionFromFile("bicgReduction1", file, ktt::DimensionVector(n / 256), block);
    const auto reduction2 = tuner.AddKernelDefinitionFromFile("bicgReduction2", file, ktt::DimensionVector(m / 256), block);
    const auto kernel1 = tuner.AddKernelDefinitionFromFile("bicgKernel1", reference, ktt::DimensionVector(n / 256), block);
    const auto kernel2 = tuner.AddKernelDefinitionFromFile("bicgKernel2", reference, ktt::DimensionVector(m / 256), block);
    const std::vector<ktt::KernelDefinitionId> definitions{fused, reduction1, reduction2, kernel1, kernel2};

    const ktt::KernelLauncher launcher = [=](ktt::ComputeInterface& interface)
    {
        const auto& pairs = interface.GetCurrentConfiguration().GetPairs();
        if (ktt::ParameterPair::GetParameterValue<uint64_t>(pairs, "FUSED") == 2)
        {
            interface.RunKernel(fused);
            if (ktt::ParameterPair::GetParameterValue<uint64_t>(pairs, "ATOMICS") == 0)
            {
                interface.RunKernel(reduction1);
                interface.RunKernel(reduction2);
            }
            return;
        }
        interface.RunKernel(kernel1);
        interface.RunKernel(kernel2);
    };
    const ktt::KernelId kernel = tuner.CreateCompositeKernel("BicgComputation", definitions, launcher);

    const auto a = AddHostVector(tuner, std::make_shared<std::vector<float>>(RandomFloats(static_cast<size_t>(m) * n, -50.0f,
        50.0f, 21)), ktt::ArgumentAccessType::ReadOnly);
    const auto x1 = tuner.AddArgumentVector(RandomFloats(static_cast<size_t>(m), -50.0f, 50.0f, 22), ktt::ArgumentAccessType::ReadOnly);
    const auto x2 = tuner.AddArgumentVector(RandomFloats(static_cast<size_t>(n), -50.0f, 50.0f, 23), ktt::ArgumentAccessType::ReadOnly);
    // partial sums for ATOMICS=0: one row per tile column (TILE >= 32) and per row block (ROWS_PROCESSED >= 256)
    const auto y1 = tuner.AddArgumentVector(std::vector<float>(static_cast<size_t>(n) * m / 32, 0.0f), ktt::ArgumentAccessType::ReadWrite);
    const auto y2 = tuner.AddArgumentVector(std::vector<float>(static_cast<size_t>(m) * n / 256, 0.0f), ktt::ArgumentAccessType::ReadWrite);
    const auto mId = tuner.AddArgumentScalar(m);
    const auto nId = tuner.AddArgumentScalar(n);
    tuner.SetArguments(fused, {a, x1, y1, x2, y2, mId, nId});
    tuner.SetArguments(reduction1, {mId, nId, y1});
    tuner.SetArguments(reduction2, {mId, nId, y2});
    tuner.SetArguments(kernel1, {a, x1, y1, mId, nId});
    tuner.SetArguments(kernel2, {a, x2, y2, mId, nId});

    // a space small enough to measure whole: 64 fused configurations with atomics, 64 with partial sums, PolyBench's pair
    const std::vector<std::pair<std::string, std::vector<uint64_t>>> params{{"FUSED", {0, 2}}, {"ATOMICS", {0, 1}},
        {"BICG_BATCH", {1, 2, 4, 8}}, {"USE_SHARED_MATRIX", {0, 1}}, {"USE_SHARED_VECTOR_1", {1}}, {"USE_SHARED_VECTOR_2", {1}},
        {"USE_SHARED_REDUCTION_1", {1}}, {"USE_SHARED_REDUCTION_2", {1}}, {"UNROLL_BICG_STEP", {0, 1}},
        {"ROWS_PROCESSED", {256, 512}}, {"TILE", {32, 64}}};
    for (const auto& [name, values] : params)
    {
        tuner.AddParameter(kernel, name, values);
    }
    tuner.AddConstraint(kernel, {"FUSED", "ATOMICS", "BICG_BATCH", "USE_SHARED_MATRIX", "UNROLL_BICG_STEP", "ROWS_PROCESSED", "TILE"},
        [](const auto& v) { return v[0] == 2 || (v[1] == 1 && v[2] == 1 && v[3] == 1 && v[4] == 1 && v[5] == 512 && v[6] == 32); });
    tuner.AddConstraint(kernel, {"TILE", "BICG_BATCH"}, [](const auto& v) { return v[0] * v[0] / v[1] <= 1024 && v[1] <= v[0]; });

    tuner.AddThreadModifier(kernel, {fused}, ktt::ModifierType::Global, ktt::ModifierDimension::X, {"TILE"},
        [m](const uint64_t, const auto& v) { return static_cast<uint64_t>(m) / v[0]; });
    tuner.AddThreadModifier(kernel, {fused}, ktt::ModifierType::Global, ktt::ModifierDimension::Y, {"ROWS_PROCESSED"},
        [n](const uint64_t, const auto& v) { return static_cast<uint64_t>(n) / v[0]; });
    tuner.AddThreadModifier(kernel, {fused}, ktt::ModifierType::Local, ktt::ModifierDimension::X, {"TILE"},
        [](const uint64_t, const auto& v) { return v[0]; });
    tuner.AddThreadModifier(kernel, {fused}, ktt::ModifierType::Local, ktt::ModifierDimension::Y, {"TILE", "BICG_BATCH"},
        [](const uint64_t, const auto& v) { return v[0] / v[1]; });
    return {"bicgcomp", kernel, fused, "", definitions, launcher};
}

// The Sort example's whole computation: upload 32 Mi random keys (128 MB from host memory), then radix sort them: 8 passes
// of reduce, top_scan and bottom_scan (24 launches, the same sizes in every pass), with arguments changed between launches
// and a device copy at the end. Uploading first makes every computation sort the same random keys.
ValidationKernel AddSortComputation(ktt::Tuner& tuner, const std::string& directory)
{
    const int n = 32 * 1024 * 1024;
    const std::string file = directory + "Sort/Sort.cu";
    const ktt::DimensionVector one(1);
    const auto reduce = tuner.AddKernelDefinitionFromFile("reduce", file, one, one);
    const auto topScan = tuner.AddKernelDefinitionFromFile("top_scan", file, one, one);
    const auto bottomScan = tuner.AddKernelDefinitionFromFile("bottom_scan", file, one, one);
    const std::vector<ktt::KernelDefinitionId> definitions{reduce, topScan, bottomScan};

    const auto keys = std::make_shared<std::vector<uint32_t>>(RandomKeys(n, 75));
    const auto in = AddHostVector(tuner, keys, ktt::ArgumentAccessType::ReadWrite);
    const auto out = tuner.AddArgumentVector(std::vector<uint32_t>(n, 0), ktt::ArgumentAccessType::ReadWrite);
    const auto size = tuner.AddArgumentScalar(n);
    const auto groups = tuner.AddArgumentScalar(1);
    const auto shift = tuner.AddArgumentScalar(0);
    const auto isums = tuner.AddArgumentVector(std::vector<uint32_t>(16 * 32768 / 128, 0), ktt::ArgumentAccessType::ReadWrite);

    const ktt::KernelLauncher launcher = [=](ktt::ComputeInterface& interface)
    {
        const auto& pairs = interface.GetCurrentConfiguration().GetPairs();
        int count = static_cast<int>(ktt::ParameterPair::GetParameterValue<uint64_t>(pairs, "GLOBAL_SIZE")
            / ktt::ParameterPair::GetParameterValue<uint64_t>(pairs, "LOCAL_SIZE"));
        interface.UpdateScalarArgument(groups, &count);
        interface.UpdateBuffer(in, keys->data(), keys->size() * sizeof(uint32_t));
        interface.ChangeArguments(bottomScan, {in, isums, out, size, shift});
        bool swapped = false;

        for (int bits = 0; bits < 32; bits += 4)
        {
            interface.UpdateScalarArgument(shift, &bits);
            interface.ChangeArguments(reduce, {(bits / 4) % 2 == 0 ? in : out, isums, size, shift});
            interface.RunKernel(reduce);
            interface.RunKernel(topScan);
            interface.RunKernel(bottomScan);
            interface.SwapArguments(bottomScan, in, out);
            swapped = bits + 4 < 32 ? !swapped : swapped;
        }
        if (swapped)
        {
            interface.CopyBuffer(out, in);
        }
    };
    const ktt::KernelId kernel = tuner.CreateCompositeKernel("SortComputation", definitions, launcher);
    tuner.SetArguments(reduce, {in, isums, size, shift});
    tuner.SetArguments(topScan, {isums, groups});
    tuner.SetArguments(bottomScan, {in, isums, out, size, shift});

    tuner.AddParameter(kernel, "FPVECTNUM", std::vector<uint64_t>{4});
    tuner.AddParameter(kernel, "LOCAL_SIZE", std::vector<uint64_t>{128, 256, 512});
    tuner.AddParameter(kernel, "GLOBAL_SIZE", std::vector<uint64_t>{512, 1024, 2048, 4096, 8192, 16384, 32768});
    tuner.AddConstraint(kernel, {"LOCAL_SIZE", "GLOBAL_SIZE"}, [](const auto& v) { return v[0] != 128 || v[1] != 32768; });
    tuner.AddThreadModifier(kernel, definitions, ktt::ModifierType::Local, ktt::ModifierDimension::X, {"LOCAL_SIZE"},
        [](const uint64_t, const auto& v) { return v[0]; });
    tuner.AddThreadModifier(kernel, {reduce, bottomScan}, ktt::ModifierType::Global, ktt::ModifierDimension::X,
        {"LOCAL_SIZE", "GLOBAL_SIZE"}, [](const uint64_t, const auto& v) { return v[1] / v[0]; });
    return {"sortcomp", kernel, reduce, "", definitions, launcher};
}

struct RegistryEntry
{
    const char* set;
    const char* name;
    bool supportsDataMode;
    std::function<ValidationKernel(ktt::Tuner&, const std::string&)> add;
};

const std::vector<RegistryEntry>& Registry()
{
    const auto poly = [](const char* n)
    {
        return [n](ktt::Tuner& t, const std::string& d) { return AddPolyBenchKernel(t, n, d); };
    };
    const auto radix = [](const char* n)
    {
        return [n](ktt::Tuner& t, const std::string& d) { return AddRadixSort(t, n, d); };
    };

    static const std::vector<RegistryEntry> entries = {
        {"all", "transpose", true, AddTranspose},
        {"all", "gemm", false, AddGemm},
        {"all", "nbody", false, AddNbody},
        {"all", "coulomb", false, AddCoulomb},
        {"heldout", "reduction", true, AddReduction},
        {"heldout", "convolution", false, AddConvolution},
        {"heldout", "pnpoly", false, AddPnpoly},
        {"heldout2", "bicg", false, AddBicg},
        {"heldout2", "ktconvolution", false, AddKtConvolution},
        {"heldout3", "gesummv", false, poly("gesummv")},
        {"heldout3", "syrk", false, poly("syrk")},
        {"heldout3", "syr2k", false, poly("syr2k")},
        {"heldout3", "conv2d", false, poly("conv2d")},
        {"heldout3", "conv3d", false, poly("conv3d")},
        {"heldout4", "atax1", false, poly("atax1")},
        {"heldout4", "mvt2", false, poly("mvt2")},
        {"heldout4", "jacobi2d", false, poly("jacobi2d")},
        {"heldout4", "fdtd2d", false, poly("fdtd2d")},
        {"heldout4", "corrstd", false, poly("corrstd")},
        {"heldout5", "atfconv", true, AddAtfConvolution},
        {"heldout5", "sortreduce", true, AddSortReduce},
        {"heldout5", "radixblocks", true, radix("radixblocks")},
        {"heldout5", "radixoffsets", true, radix("radixoffsets")},
        {"heldout6", "atfgemm", false, AddAtfGemm},
        {"heldout6", "stressmem", false, AddStressMem},
        {"advice", "gesummvwarp", false, AddGesummvWarp},
        {"advice", "syrktiled", false, AddSyrkTiled},
        {"diagnose", "ludinternal", false, AddLudInternal},
        {"computations", "bicgcomp", false, AddBicgComputation},
        {"computations", "sortcomp", false, AddSortComputation},
        {"", "launchgap", false, AddLaunchGap},
    };
    return entries;
}

} // namespace

const std::vector<std::pair<std::string, std::vector<std::string>>>& ValidationKernelSets()
{
    static const std::vector<std::pair<std::string, std::vector<std::string>>> sets = []()
    {
        std::vector<std::pair<std::string, std::vector<std::string>>> result;
        for (const auto& entry : Registry())
        {
            if (std::string(entry.set).empty())
            {
                continue;
            }
            auto found = std::find_if(result.begin(), result.end(), [&](const auto& s) { return s.first == entry.set; });
            if (found == result.end())
            {
                result.push_back({entry.set, {entry.name}});
            }
            else
            {
                found->second.push_back(entry.name);
            }
        }
        return result;
    }();
    return sets;
}

void SetValidationData(const std::string& mode)
{
    if (mode != "example" && mode != "zeros" && mode != "random")
    {
        throw std::runtime_error("unknown validation data " + mode);
    }
    DataMode() = mode;
}

bool SupportsDataMode(const std::string& name)
{
    const auto found = std::find_if(Registry().cbegin(), Registry().cend(), [&](const auto& e) { return name == e.name; });
    return found != Registry().cend() && found->supportsDataMode;
}

bool IsComputation(const std::string& name)
{
    const auto found = std::find_if(Registry().cbegin(), Registry().cend(), [&](const auto& e) { return name == e.name; });
    return found != Registry().cend() && std::string(found->set) == "computations";
}

ValidationKernel AddValidationKernel(ktt::Tuner& tuner, const std::string& name, const std::string& examplesDirectory)
{
    const auto found = std::find_if(Registry().cbegin(), Registry().cend(), [&](const auto& e) { return name == e.name; });
    if (found == Registry().cend())
    {
        throw std::runtime_error("unknown validation kernel " + name);
    }
    return found->add(tuner, examplesDirectory);
}
