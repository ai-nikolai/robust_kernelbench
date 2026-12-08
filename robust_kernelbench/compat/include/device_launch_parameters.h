/* Compatibility shim for CUDA source that includes <device_launch_parameters.h>.
 *
 * CUDA ships this header (it declares blockIdx/threadIdx/gridDim etc. for the
 * host compiler). ROCm does not, because HIP exposes those through
 * hip/hip_runtime.h, and hipify leaves the include untouched. An empty header on
 * CPATH keeps NVIDIA-targeted kernels compiling on AMD without editing the
 * generated source.
 */
#pragma once
