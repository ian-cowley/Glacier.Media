namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Inference.Gpu;
using Xunit;

/// <summary>
/// Custom xUnit <see cref="FactAttribute"/> that skips local-weight integration tests with an explicit
/// reason when required model or fixture files are absent, eliminating silent false-green early returns.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class LocalModelFactAttribute : FactAttribute
{
    private bool _requireCuda;
    private bool _requireHip;

    /// <summary>
    /// Gets or sets whether NVIDIA CUDA hardware/driver support is also required for this test.
    /// </summary>
    public bool RequireCuda
    {
        get => _requireCuda;
        set
        {
            _requireCuda = value;
            if (value && string.IsNullOrEmpty(Skip))
            {
                if (!CuDriver.IsAvailable())
                    Skip = "NVIDIA CUDA driver library is not available in the current environment.";
                else if (!GpuContext.IsSupported)
                    Skip = "No CUDA-capable GPU hardware device detected.";
            }
        }
    }

    /// <summary>
    /// Gets or sets whether AMD ROCm/HIP runtime/hardware support is also required for this test.
    /// </summary>
    public bool RequireHip
    {
        get => _requireHip;
        set
        {
            _requireHip = value;
            if (value && string.IsNullOrEmpty(Skip) && !NativeGpuDriver.IsHipSupported)
            {
                Skip = "AMD ROCm/HIP runtime or compatible AMD GPU hardware is not available in the current environment.";
            }
        }
    }

    /// <summary>
    /// Verifies that every specified model or fixture file exists in the standard Glacier search paths.
    /// Sets <see cref="FactAttribute.Skip"/> listing missing files when any required asset is absent.
    /// </summary>
    public LocalModelFactAttribute(params string[] requiredFiles)
    {
        if (requiredFiles is null || requiredFiles.Length == 0)
            return;

        List<string>? missing = null;
        foreach (string file in requiredFiles)
        {
            if (string.IsNullOrWhiteSpace(file))
                continue;

            if (!TryResolve(file, out _))
            {
                missing ??= new List<string>();
                missing.Add(file);
            }
        }

        if (missing is { Count: > 0 })
        {
            Skip = $"Local model weights not present: {string.Join(", ", missing)}";
        }
    }

    /// <summary>
    /// Resolves a required local model or fixture file across standard Glacier search paths,
    /// throwing <see cref="FileNotFoundException"/> if not found.
    /// </summary>
    public static string ResolveRequired(string relativeOrFileName)
    {
        if (TryResolve(relativeOrFileName, out string fullPath))
            return fullPath;

        throw new FileNotFoundException(
            $"Required local model file '{relativeOrFileName}' could not be located in Glacier model search paths.",
            relativeOrFileName);
    }

    /// <summary>
    /// Searches standard Glacier repository, environment, and user-cache model directories for
    /// <paramref name="relativeOrFileName"/>.
    /// </summary>
    public static bool TryResolve(string relativeOrFileName, out string fullPath)
    {
        fullPath = string.Empty;
        if (string.IsNullOrWhiteSpace(relativeOrFileName))
            return false;

        string normalized = relativeOrFileName
            .Replace('/', Path.DirectorySeparatorChar)
            .Replace('\\', Path.DirectorySeparatorChar);

        if (Path.IsPathRooted(normalized))
        {
            if (File.Exists(normalized))
            {
                fullPath = normalized;
                return true;
            }
            return false;
        }

        // 1. Explicit environment override
        string? envDir = Environment.GetEnvironmentVariable("GLACIER_MODELS_DIR");
        if (!string.IsNullOrWhiteSpace(envDir))
        {
            string envCandidate = Path.Combine(envDir, normalized);
            if (File.Exists(envCandidate))
            {
                fullPath = Path.GetFullPath(envCandidate);
                return true;
            }
        }

        // 2. Walk upward from AppContext.BaseDirectory and CurrentDirectory
        string[] roots = [AppContext.BaseDirectory, Directory.GetCurrentDirectory()];
        foreach (string root in roots)
        {
            if (string.IsNullOrWhiteSpace(root))
                continue;

            DirectoryInfo? dir = new DirectoryInfo(root);
            for (int depth = 0; depth < 8 && dir != null; depth++, dir = dir.Parent)
            {
                string[] candidates =
                [
                    Path.Combine(dir.FullName, "Glacier.Inference", "models", normalized),
                    Path.Combine(dir.FullName, "Glacier.Inference", normalized),
                    Path.Combine(dir.FullName, "models", normalized),
                    Path.Combine(dir.FullName, normalized)
                ];

                foreach (string candidate in candidates)
                {
                    if (File.Exists(candidate))
                    {
                        fullPath = Path.GetFullPath(candidate);
                        return true;
                    }
                }
            }
        }

        // 3. Standard user-local Glacier model cache folders
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            string[] appDataCandidates =
            [
                Path.Combine(localAppData, "glacier", "test-models", normalized),
                Path.Combine(localAppData, "glacier", "models", normalized)
            ];
            foreach (string candidate in appDataCandidates)
            {
                if (File.Exists(candidate))
                {
                    fullPath = Path.GetFullPath(candidate);
                    return true;
                }
            }
        }

        return false;
    }
}
