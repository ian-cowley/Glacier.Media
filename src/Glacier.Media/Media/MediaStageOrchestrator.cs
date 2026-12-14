namespace Glacier.Media;

using System;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;

/// <summary>
/// High-level hardware placement topology selected by <see cref="MediaStageOrchestrator"/>.
/// </summary>
public enum MediaExecutionTopology
{
    /// <summary>
    /// Dedicated NVIDIA CUDA dGPU runs compute-bound DiT blocks while AMD ROCm/HIP iGPU (UMA)
    /// runs VAE / encoder stages concurrently with zero VRAM eviction ping-pong.
    /// </summary>
    DualGpuDisaggregated = 0,

    /// <summary>
    /// Single GPU (CUDA or HIP) executes stages sequentially with WDDM-safe DiT weight eviction
    /// and/or async block streaming when combined working set exceeds safe headroom.
    /// </summary>
    SingleGpuWddmManaged = 1,

    /// <summary>
    /// CPU AVX-512 / AVX2 SIMD execution when no GPU runtime is available.
    /// </summary>
    CpuOnly = 2
}

/// <summary>
/// Point-in-time hardware capability and safe VRAM headroom snapshot for one GPU backend.
/// </summary>
public sealed record MediaDeviceProbe(
    MediaDevicePreference Backend,
    string DeviceName,
    string ArchString,
    ulong TotalVramBytes,
    ulong SafeAvailableBytes,
    bool IsIntegratedApu,
    bool IsWmmaAvailable,
    bool IsMmaQ8Available,
    int WarpSize);

/// <summary>
/// Deterministic multi-stage execution plan pairing DiT, VAE, and encoder workloads to hardware devices.
/// </summary>
public sealed record MediaPlacementPlan(
    MediaExecutionTopology Topology,
    MediaDevicePreference DitDevice,
    MediaDevicePreference VaeDevice,
    MediaDevicePreference TextEncoderDevice,
    bool RequiresDitEvictionBeforeVae,
    bool RecommendAsyncBlockStreaming,
    bool SupportsConcurrentStageOverlap,
    MediaDeviceProbe? PrimaryGpu,
    MediaDeviceProbe? SecondaryGpu,
    string Rationale);

/// <summary>
/// Heterogeneous dual-GPU (NVIDIA CUDA dGPU + AMD ROCm/HIP iGPU UMA) and WDDM-safe single-GPU
/// stage orchestrator for <c>Glacier.Media</c> pipelines.
/// </summary>
public static class MediaStageOrchestrator
{
    private const ulong DefaultDitWeightBytes = 4_500_000_000UL;
    private const ulong DefaultVaeWorkingBytes = 1_200_000_000UL;
    private const ulong ActivationOverheadBytes = 512UL * 1024 * 1024;

    /// <summary>
    /// Probes NVIDIA CUDA and AMD ROCm/HIP devices via <see cref="MediaGpuRuntime"/> and
    /// <see cref="Glacier.Inference.Memory.WddmVramGuard"/>, returning an optimal <see cref="MediaPlacementPlan"/>.
    /// </summary>
    public static MediaPlacementPlan PlanForHardware(
        ulong estimatedDitWeightBytes = DefaultDitWeightBytes,
        ulong estimatedVaeWorkingBytes = DefaultVaeWorkingBytes)
    {
        MediaDeviceProbe? cudaProbe = ProbeBackend(MediaDevicePreference.Cuda);
        MediaDeviceProbe? hipProbe = ProbeBackend(MediaDevicePreference.Hip);
        return BuildPlacementPlan(cudaProbe, hipProbe, estimatedDitWeightBytes, estimatedVaeWorkingBytes);
    }

    /// <summary>
    /// Pure deterministic placement planner operating on explicit device probes (useful for testing and policy overrides).
    /// </summary>
    public static MediaPlacementPlan BuildPlacementPlan(
        MediaDeviceProbe? cudaProbe,
        MediaDeviceProbe? hipProbe,
        ulong estimatedDitWeightBytes = DefaultDitWeightBytes,
        ulong estimatedVaeWorkingBytes = DefaultVaeWorkingBytes)
    {
        // Case 1: Dual-GPU Disaggregated (e.g., RTX 4060 CUDA dGPU + Radeon 890M HIP UMA iGPU)
        if (cudaProbe != null && hipProbe != null)
        {
            bool streamDit = estimatedDitWeightBytes + ActivationOverheadBytes > cudaProbe.SafeAvailableBytes;
            string rationale =
                $"Dual-GPU disaggregated placement: DiT on {cudaProbe.DeviceName} (CUDA {cudaProbe.ArchString}, {ToMiB(cudaProbe.SafeAvailableBytes)} MiB safe) " +
                $"+ VAE/Encoders on {hipProbe.DeviceName} (HIP {hipProbe.ArchString}, {ToMiB(hipProbe.SafeAvailableBytes)} MiB safe); " +
                $"concurrent stage overlap enabled, asyncBlockStreaming={streamDit}.";

            return new MediaPlacementPlan(
                Topology: MediaExecutionTopology.DualGpuDisaggregated,
                DitDevice: MediaDevicePreference.Cuda,
                VaeDevice: MediaDevicePreference.Hip,
                TextEncoderDevice: MediaDevicePreference.Hip,
                RequiresDitEvictionBeforeVae: false,
                RecommendAsyncBlockStreaming: streamDit,
                SupportsConcurrentStageOverlap: true,
                PrimaryGpu: cudaProbe,
                SecondaryGpu: hipProbe,
                Rationale: rationale);
        }

        // Case 2: Single GPU (CUDA or HIP) with WDDM-safe VRAM eviction & async block streaming policy
        MediaDeviceProbe? single = cudaProbe ?? hipProbe;
        if (single != null)
        {
            ulong combined = estimatedDitWeightBytes + estimatedVaeWorkingBytes + ActivationOverheadBytes;
            bool evictBeforeVae = combined > single.SafeAvailableBytes;
            bool streamDit = estimatedDitWeightBytes + ActivationOverheadBytes > single.SafeAvailableBytes;
            string rationale =
                $"Single-GPU WDDM-managed placement on {single.DeviceName} ({single.Backend} {single.ArchString}, {ToMiB(single.SafeAvailableBytes)} MiB safe): " +
                $"evictBeforeVae={evictBeforeVae}, asyncBlockStreaming={streamDit}.";

            return new MediaPlacementPlan(
                Topology: MediaExecutionTopology.SingleGpuWddmManaged,
                DitDevice: single.Backend,
                VaeDevice: single.Backend,
                TextEncoderDevice: single.Backend,
                RequiresDitEvictionBeforeVae: evictBeforeVae,
                RecommendAsyncBlockStreaming: streamDit,
                SupportsConcurrentStageOverlap: false,
                PrimaryGpu: single,
                SecondaryGpu: null,
                Rationale: rationale);
        }

        // Case 3: Pure CPU SIMD fallback
        return new MediaPlacementPlan(
            Topology: MediaExecutionTopology.CpuOnly,
            DitDevice: MediaDevicePreference.Cpu,
            VaeDevice: MediaDevicePreference.Cpu,
            TextEncoderDevice: MediaDevicePreference.Cpu,
            RequiresDitEvictionBeforeVae: false,
            RecommendAsyncBlockStreaming: false,
            SupportsConcurrentStageOverlap: false,
            PrimaryGpu: null,
            SecondaryGpu: null,
            Rationale: "No CUDA or AMD ROCm/HIP GPU available; executing all stages on CPU SIMD.");
    }

    /// <summary>
    /// Executes two pipeline stages according to <paramref name="plan"/>:
    /// concurrently across dGPU (CUDA) and iGPU (HIP) when <see cref="MediaPlacementPlan.SupportsConcurrentStageOverlap"/>
    /// is true, or sequentially with optional VRAM eviction on single-GPU / CPU topologies.
    /// </summary>
    public static Task<(TPrimary PrimaryResult, TSecondary SecondaryResult)> RunDisaggregatedAsync<TPrimary, TSecondary>(
        Func<MediaDevicePreference, TPrimary> primaryStage,
        Func<MediaDevicePreference, TSecondary> secondaryStage,
        MediaPlacementPlan? plan = null,
        CancellationToken ct = default)
        => RunDisaggregatedAsync(primaryStage, evictPrimaryBeforeSecondary: null, secondaryStage, plan, ct);

    /// <summary>
    /// Executes primary (DiT) and secondary (VAE/Encoder) stages with automatic dual-GPU concurrency
    /// or WDDM-safe single-GPU eviction handoff.
    /// </summary>
    public static async Task<(TPrimary PrimaryResult, TSecondary SecondaryResult)> RunDisaggregatedAsync<TPrimary, TSecondary>(
        Func<MediaDevicePreference, TPrimary> primaryStage,
        Action? evictPrimaryBeforeSecondary,
        Func<MediaDevicePreference, TSecondary> secondaryStage,
        MediaPlacementPlan? plan = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(primaryStage);
        ArgumentNullException.ThrowIfNull(secondaryStage);
        ct.ThrowIfCancellationRequested();

        MediaPlacementPlan activePlan = plan ?? PlanForHardware();

        if (activePlan.SupportsConcurrentStageOverlap && activePlan.DitDevice != activePlan.VaeDevice)
        {
            Task<TPrimary> primaryTask = Task.Run(() =>
            {
                ct.ThrowIfCancellationRequested();
                return primaryStage(activePlan.DitDevice);
            }, ct);

            Task<TSecondary> secondaryTask = Task.Run(() =>
            {
                ct.ThrowIfCancellationRequested();
                return secondaryStage(activePlan.VaeDevice);
            }, ct);

            await Task.WhenAll(primaryTask, secondaryTask).ConfigureAwait(false);
            return (await primaryTask.ConfigureAwait(false), await secondaryTask.ConfigureAwait(false));
        }

        TPrimary primaryResult = await Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            return primaryStage(activePlan.DitDevice);
        }, ct).ConfigureAwait(false);

        if (activePlan.RequiresDitEvictionBeforeVae && evictPrimaryBeforeSecondary != null)
        {
            evictPrimaryBeforeSecondary();
        }

        TSecondary secondaryResult = await Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            return secondaryStage(activePlan.VaeDevice);
        }, ct).ConfigureAwait(false);

        return (primaryResult, secondaryResult);
    }

    private static MediaDeviceProbe? ProbeBackend(MediaDevicePreference backend)
    {
        try
        {
            using MediaGpuRuntime? rt = MediaGpuRuntime.TryAcquire(backend, shared: true);
            if (rt == null)
                return null;

            var headroom = rt.QueryVramHeadroom();
            return new MediaDeviceProbe(
                Backend: backend,
                DeviceName: rt.DeviceName,
                ArchString: rt.ArchString,
                TotalVramBytes: rt.TotalVramBytes,
                SafeAvailableBytes: headroom.SafeAvailableBytes,
                IsIntegratedApu: rt.IsIntegratedApu,
                IsWmmaAvailable: rt.IsWmmaAvailable,
                IsMmaQ8Available: rt.IsMmaQ8Available,
                WarpSize: rt.WarpSize);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[MediaStageOrchestrator] Probe skipped for {backend}: {ex.Message}", ex);
            return null;
        }
    }

    private static ulong ToMiB(ulong bytes) => bytes / (1024UL * 1024UL);
}
