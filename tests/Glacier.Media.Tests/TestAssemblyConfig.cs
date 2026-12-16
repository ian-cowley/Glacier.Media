using Xunit;

// Glacier.Media kernels parallelize internally via Parallel.For across all CPU cores,
// and several unit tests assert SIMD / sparse-attention speedup ratios. Running xUnit
// test collections sequentially avoids ThreadPool oversubscription and cross-test
// GC/scheduler contention on shared CI runners.
[assembly: CollectionBehavior(DisableTestParallelization = true)]
