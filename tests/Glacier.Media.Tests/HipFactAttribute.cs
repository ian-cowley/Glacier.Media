namespace Glacier.Media.Tests;

using Glacier.Inference.Gpu;
using Xunit;

/// <summary>
/// Custom xUnit fact attribute that automatically skips AMD ROCm/HIP hardware tests
/// when <c>amdhip64*.dll</c> / <c>libamdhip64.so</c> or a supported AMD GPU is unavailable.
/// </summary>
public sealed class HipFactAttribute : FactAttribute
{
    public HipFactAttribute()
    {
        if (!NativeGpuDriver.IsHipSupported)
        {
            Skip = "AMD ROCm/HIP runtime or compatible AMD GPU hardware is not available in the current environment.";
        }
    }
}
