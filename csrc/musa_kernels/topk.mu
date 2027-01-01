#include <ATen/ATen.h>
#include <c10/core/ScalarType.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <torch/extension.h>
#include <torch_musa/csrc/aten/musa/MUSAContextLight.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace deepselect {

constexpr int kMaxTopK = 16384;
constexpr int kSortOutputSmallCap = 4096;
constexpr int kSortOutputLargeCap = 8192;
constexpr int kBitsetMinTopK = 2048;

struct BitsetTier32k {
  static constexpr const char* kSuffix = "32k";
  static constexpr int kMaxWidth = 32768;
  static constexpr int kThreads = 1024;
  static constexpr int kBitWords = 1024;
  static constexpr int kFusedCap = 4096;
};

struct BitsetTier64k {
  static constexpr const char* kSuffix = "64k";
  static constexpr int kMaxWidth = 65536;
  static constexpr int kThreads = 1024;
  static constexpr int kBitWords = 2048;
  static constexpr int kFusedCap = 4096;
};

struct BitsetTier128k {
  static constexpr const char* kSuffix = "128k";
  static constexpr int kMaxWidth = 131072;
  static constexpr int kThreads = 1024;
  static constexpr int kBitWords = 4096;
  // 48 KB SMEM cannot hold candidate_indices[4096] alongside hist+s_bits; use standalone bitset.
  static constexpr int kFusedCap = 0;
};

struct BitsetTier256k {
  static constexpr const char* kSuffix = "256k";
  static constexpr int kMaxWidth = 262144;
  static constexpr int kThreads = 1024;
  static constexpr int kBitWords = 8192;
  static constexpr int kFusedCap = 0;
};

template <typename... Tiers>
struct BitsetTierList {};

template <typename List>
struct BitsetTierCheck;

template <typename Only>
struct BitsetTierCheck<BitsetTierList<Only>> {
  static constexpr bool kValid = (Only::kMaxWidth == Only::kBitWords * 32);
  static constexpr int kMaxWidth = Only::kMaxWidth;
  static constexpr int kFusedMaxWidth = Only::kFusedCap > 0 ? Only::kMaxWidth : 0;
};

template <typename First, typename Second, typename... Rest>
struct BitsetTierCheck<BitsetTierList<First, Second, Rest...>> {
  using Tail = BitsetTierCheck<BitsetTierList<Second, Rest...>>;
  static constexpr bool kValid =
      (First::kMaxWidth == First::kBitWords * 32) &&
      (First::kMaxWidth < Second::kMaxWidth) && Tail::kValid;
  static constexpr int kMaxWidth =
      First::kMaxWidth > Tail::kMaxWidth ? First::kMaxWidth : Tail::kMaxWidth;
  static constexpr int kFusedMaxWidth =
      (First::kFusedCap > 0 && First::kMaxWidth > Tail::kFusedMaxWidth)
          ? First::kMaxWidth
          : Tail::kFusedMaxWidth;
};

using BitsetTiers = BitsetTierList<
    BitsetTier32k, BitsetTier64k, BitsetTier128k, BitsetTier256k>;
using BitsetTierMeta = BitsetTierCheck<BitsetTiers>;
static_assert(BitsetTierMeta::kValid,
              "BitsetTiers must be ascending and satisfy kMaxWidth == kBitWords * 32");

constexpr int kBitsetMaxWidth = BitsetTierMeta::kMaxWidth;
constexpr int kFusedBitsetMaxWidth = BitsetTierMeta::kFusedMaxWidth;
constexpr int kRadix = 256;
constexpr int kNanSentinel = 0x3F3F3F3F;
constexpr int kSampleFallbackSentinel = -1;

enum KernelSortOrder : int {
  kKernelSortNone = 0,
  kKernelSortByValue = 1,
  kKernelSortByIndex = 2,
};

struct CachedDeviceProps {
  std::atomic<int> major{0};
  std::atomic<int> minor{0};
  std::atomic<int> multi_processor_count{0};
  std::atomic<int> max_threads_per_sm{0};
};

inline void get_cached_device_props(int device, int* major, int* minor,
                                    int* num_sms, int* max_threads_per_sm) {
  constexpr int kMaxCachedDevices = 32;
  static CachedDeviceProps cache[kMaxCachedDevices];
  if (device >= 0 && device < kMaxCachedDevices) {
    const int maj = cache[device].major.load(std::memory_order_acquire);
    if (maj > 0) {
      if (major) *major = maj;
      if (minor) *minor = cache[device].minor.load(std::memory_order_relaxed);
      if (num_sms) {
        *num_sms = cache[device].multi_processor_count.load(
            std::memory_order_relaxed);
      }
      if (max_threads_per_sm) {
        *max_threads_per_sm =
            cache[device].max_threads_per_sm.load(std::memory_order_relaxed);
      }
      return;
    }
  }
  const auto* props = at::musa::getDeviceProperties(device);
  if (major) *major = props->major;
  if (minor) *minor = props->minor;
  if (num_sms) *num_sms = props->multiProcessorCount;
  if (max_threads_per_sm) {
    *max_threads_per_sm = props->maxThreadsPerMultiProcessor;
  }
  if (device >= 0 && device < kMaxCachedDevices && props->major > 0) {
    cache[device].minor.store(props->minor, std::memory_order_relaxed);
    cache[device].multi_processor_count.store(props->multiProcessorCount,
                                              std::memory_order_relaxed);
    cache[device].max_threads_per_sm.store(props->maxThreadsPerMultiProcessor,
                                           std::memory_order_relaxed);
    cache[device].major.store(props->major, std::memory_order_release);
  }
}

inline bool is_mp31_or_newer_device(int device) {
  int major = 0;
  int minor = 0;
  get_cached_device_props(device, &major, &minor, nullptr, nullptr);
  return major > 3 || (major == 3 && minor >= 1);
}

// SMEM bitset index sorters require MP31+ (>= (3, 1)); topk > 8192 has no alternate native sorter.
// Skip r=1, 256K-tier, k in (4096, 8192]: standalone 8192-word bitset trails radix sort.
inline bool should_use_bitset_sort(int topk, int64_t width, int rows,
                                   bool return_value, bool sort_by_value,
                                   bool supports_bitset) {
  if (!supports_bitset || return_value || sort_by_value ||
      width > kBitsetMaxWidth)
    return false;
  if (topk > kSortOutputLargeCap) return true;
  if (topk <= kBitsetMinTopK) return false;
  return !(rows == 1 && width > BitsetTier128k::kMaxWidth &&
           topk > kSortOutputSmallCap);
}

inline bool should_use_fused_bitset(int topk, int64_t width, int rows,
                                    bool return_value, bool sort_by_value,
                                    bool sort_by_index, bool supports_bitset) {
  return sort_by_index && width <= kFusedBitsetMaxWidth &&
         should_use_bitset_sort(topk, width, rows, return_value, sort_by_value,
                                supports_bitset);
}

inline bool topk_native_supported(int64_t topk, int64_t width,
                                  bool return_value, bool sorted_value,
                                  bool sorted_index, bool supports_bitset) {
  if (topk <= 0 || topk > kMaxTopK) return false;
  if (topk <= kSortOutputLargeCap) return true;
  return !sorted_value &&
         (!sorted_index ||
          (supports_bitset && !return_value && width <= kBitsetMaxWidth));
}

__device__ __forceinline__ void abort_for_nan() {
  __assert_fail("DeepSelect NaN found in valid input range", __FILE__,
                __LINE__, __func__);
}

template <typename OutIndexT>
__global__ void nan_guard_kernel(
    const OutIndexT* __restrict__ output, int rows, int64_t output_stride) {
  const int row_index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row_index < rows &&
      output[static_cast<int64_t>(row_index) * output_stride] ==
          static_cast<OutIndexT>(kNanSentinel))
    abort_for_nan();
}

template <typename OutIndexT>
void launch_nan_guard(
    const OutIndexT* output, int rows, int64_t output_stride,
    musaStream_t stream) {
  constexpr int kGuardThreads = 128;
  nan_guard_kernel<OutIndexT>
      <<<(rows + kGuardThreads - 1) / kGuardThreads,
         kGuardThreads, 0, stream>>>(output, rows, output_stride);
}

union Bf16Bits {
  __mt_bfloat16 value;
  uint16_t bits;
};

struct __align__(16) Bf16x8 {
  union {
    uint4 storage;
    __mt_bfloat16 values[8];
  };
};

struct __align__(16) Floatx4 {
  union {
    float4 storage;
    float values[4];
  };
};

__device__ __forceinline__ Bf16x8 load_bf16x8(
    const __mt_bfloat16* address) {
  return *reinterpret_cast<const Bf16x8*>(address);
}

__device__ __forceinline__ Floatx4 load_floatx4(const float* address) {
  return *reinterpret_cast<const Floatx4*>(address);
}

__device__ __forceinline__ uint16_t raw_bits(__mt_bfloat16 value) {
  Bf16Bits converted;
  converted.value = value;
  return converted.bits;
}

__device__ __forceinline__ uint16_t ordered_key_from_bits(uint16_t bits) {
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits | 0x8000u);
}

__device__ __forceinline__ uint16_t ordered_key(__mt_bfloat16 value) {
  return ordered_key_from_bits(raw_bits(value));
}

__device__ __forceinline__ __mt_bfloat16 bf16_from_ordered_key(uint16_t key) {
  Bf16Bits converted;
  converted.bits = (key & 0x8000u) ? static_cast<uint16_t>(key ^ 0x8000u)
                                   : static_cast<uint16_t>(~key);
  return converted.value;
}

__device__ __forceinline__ void resolve_row_range(
    int row_index, int64_t width, const int* __restrict__ begin_ptr,
    const int* __restrict__ end_ptr, int64_t* out_begin, int64_t* out_len) {
  int64_t b = begin_ptr ? static_cast<int64_t>(begin_ptr[row_index]) : 0;
  int64_t e = end_ptr ? static_cast<int64_t>(end_ptr[row_index]) : width;
  if (b < 0) b = 0;
  if (b > width) b = width;
  if (e < b) e = b;
  if (e > width) e = width;
  *out_begin = b;
  *out_len = e - b;
}

__device__ __forceinline__ int resolve_clamped_len(
    int row_index, int full_length, const int* __restrict__ begin_ptr,
    const int* __restrict__ end_ptr) {
  int b = begin_ptr ? begin_ptr[row_index] : 0;
  int e = end_ptr ? end_ptr[row_index] : full_length;
  if (b < 0) b = 0;
  if (b > full_length) b = full_length;
  if (e < b) e = b;
  if (e > full_length) e = full_length;
  return e - b;
}

__device__ __forceinline__ int resolve_valid_count(
    int row_index, int full_length, int topk,
    const int* __restrict__ begin_ptr, const int* __restrict__ end_ptr) {
  const int len = resolve_clamped_len(row_index, full_length, begin_ptr, end_ptr);
  return len < topk ? len : topk;
}

template <int kVecElems, typename T>
__device__ __forceinline__ int64_t align_head_elems(const T* row,
                                                    int64_t row_len) {
  const uintptr_t mis_bytes = reinterpret_cast<uintptr_t>(row) & uintptr_t{15};
  if (mis_bytes == 0) return 0;
  const int64_t mis_elems = static_cast<int64_t>(mis_bytes / sizeof(T));
  const int64_t head = kVecElems - mis_elems;
  return head < row_len ? head : row_len;
}

__device__ __forceinline__ uint32_t u32_max(uint32_t a, uint32_t b) {
  return a > b ? a : b;
}

__device__ __forceinline__ int warp_lane0_atomic_add(int* ptr, int delta) {
  int base = 0;
  if ((threadIdx.x & 31) == 0) base = atomicAdd(ptr, delta);
  return __shfl_sync(0xffffffffu, base, 0);
}

__device__ __forceinline__ int warp_reserve(int* count, uint32_t mask,
                                            uint32_t lanes_before) {
  return warp_lane0_atomic_add(count, __popc(mask)) +
         __popc(mask & lanes_before);
}

__device__ __forceinline__ bool is_nan_key(uint16_t raw_bits) {
  return (raw_bits & 0x7F80u) == 0x7F80u && (raw_bits & 0x007Fu) != 0;
}

template <typename OutIndexT, typename ValueT>
__device__ __forceinline__ void store_topk_result(
    OutIndexT* indices, ValueT* values, bool return_value, int position,
    int64_t index, ValueT value) {
  indices[position] = static_cast<OutIndexT>(index);
  if (return_value)
    values[static_cast<int64_t>(position)] = value;
}

__device__ __host__ __forceinline__ constexpr bool compact12_topk_ok(int topk) {
  return topk > 0 && topk <= kMaxTopK;
}

__device__ __forceinline__ void warp_select(
    int* histogram, int wanted, int* threshold, int* remain) {
  if ((static_cast<int>(threadIdx.x) >> 5) != 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  int bins[8];
  int lane_sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int index = lane * 8 + j;
    bins[j] = histogram[index];
    histogram[index] = 0;
    lane_sum += bins[j];
  }

  int prefix = lane_sum;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int other = __shfl_up_sync(0xFFFFFFFFu, prefix, offset);
    if (lane >= offset) prefix += other;
  }
  const int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);
  const int target = total - wanted;
  if (target <= 0) {
    if (lane == 0) {
      *threshold = 0;
      // All bins are selected; only bin zero ties at the threshold.
      *remain = bins[0];
    }
    return;
  }

  const int base = prefix - lane_sum;
  if (target > base && target <= prefix) {
    int running = base;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      running += bins[j];
      if (running >= target) {
        *threshold = lane * 8 + j;
        *remain = running - target;
        break;
      }
    }
  }
}

template <int kHistCopies>
__device__ __forceinline__ void collapse_hist_copies(
    int* histogram, int tid) {
  int bin_sum = 0;
  if (tid < kRadix) {
#pragma unroll
    for (int c = 0; c < kHistCopies; ++c)
      bin_sum += histogram[tid * kHistCopies + c];
  }
  __syncthreads();
  if (tid < kRadix) histogram[tid] = bin_sum;
  __syncthreads();
}

template <typename OutIndexT>
__global__ void topk_bf16_short_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ output,
    int width, int64_t input_stride, int64_t output_stride, int topk,
    bool abort_when_nan_found) {
  __shared__ uint16_t keys[4096];
  __shared__ int histogram[kRadix];
  __shared__ int threshold_hi;
  __shared__ int remain_hi;
  __shared__ int threshold_lo;
  __shared__ int remain_lo;
  __shared__ int output_count;
  __shared__ int nan_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const __mt_bfloat16* row_input = input + static_cast<int64_t>(row) * input_stride;
  OutIndexT* row_output = output + static_cast<int64_t>(row) * output_stride;

  if (tid < kRadix) histogram[tid] = 0;
  if (tid == 0) {
    output_count = 0;
    nan_count = 0;
  }
  __syncthreads();

  for (int index = tid; index < width; index += blockDim.x) {
    const uint16_t bits = raw_bits(row_input[index]);
    if (is_nan_key(bits)) {
      atomicAdd(&nan_count, 1);
      keys[index] = 0;
    } else {
      const uint16_t key = ordered_key_from_bits(bits);
      keys[index] = key;
      atomicAdd(&histogram[key >> 8], 1);
    }
  }
  __syncthreads();

  if (nan_count != 0) {
    if (tid == 0) row_output[0] = static_cast<OutIndexT>(kNanSentinel);
    if (abort_when_nan_found) __syncthreads();
    return;
  }

  if (width <= topk) {
    for (int index = tid; index < width; index += blockDim.x)
      row_output[index] = static_cast<OutIndexT>(index);
    return;
  }

  warp_select(histogram, topk, &threshold_hi, &remain_hi);
  __syncthreads();

  if (tid < kRadix) histogram[tid] = 0;
  __syncthreads();
  for (int index = tid; index < width; index += blockDim.x) {
    const uint16_t key = keys[index];
    if ((key >> 8) == threshold_hi)
      atomicAdd(&histogram[key & 0xFFu], 1);
  }
  __syncthreads();
  warp_select(histogram, remain_hi, &threshold_lo, &remain_lo);
  __syncthreads();

  if (tid == 0) output_count = 0;
  __syncthreads();
  for (int index = tid; index < width; index += blockDim.x) {
    const uint16_t key = keys[index];
    const int hi = key >> 8;
    const int lo = key & 0xFFu;
    const bool selected = hi > threshold_hi ||
        (hi == threshold_hi && lo > threshold_lo);
    if (hi == threshold_hi && lo == threshold_lo) {
      const int previous = atomicAdd(&remain_lo, -1);
      if (previous > 0)
        row_output[topk - previous] = static_cast<OutIndexT>(index);
    } else if (selected) {
      const int slot = atomicAdd(&output_count, 1);
      if (slot < topk) row_output[slot] = static_cast<OutIndexT>(index);
    }
  }
}

__device__ __forceinline__ void block_select_4096(
    int* histogram, int wanted, int* threshold, int* remain,
    int* group_sums, int* group_threshold, int* group_remain) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 256) {
    int sum = 0;
#pragma unroll
    for (int item = 0; item < 16; ++item)
      sum += histogram[tid * 16 + item];
    group_sums[tid] = sum;
  }
  __syncthreads();
  warp_select(group_sums, wanted, group_threshold, group_remain);
  __syncthreads();
  if (tid == *group_threshold) {
    int needed = *group_remain;
#pragma unroll
    for (int item = 15; item >= 0; --item) {
      const int count = histogram[tid * 16 + item];
      if (needed > count) {
        needed -= count;
      } else {
        *threshold = tid * 16 + item;
        *remain = needed;
        break;
      }
    }
  }
  __syncthreads();
}

template <int kThreads, typename OutIndexT>
__global__ __launch_bounds__(
    kThreads,
    kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : (kThreads >= 256 ? 8 : 12)))
void topk_bf16_kernel(const __mt_bfloat16* __restrict__ input,
                      OutIndexT* __restrict__ output, int64_t width,
                      int64_t input_stride, int64_t output_stride,
                      __mt_bfloat16* __restrict__ values,
                      int64_t value_stride, const int* __restrict__ end_ptr,
                      OutIndexT idx_fill, __mt_bfloat16 value_fill, int topk,
                      bool return_value,
                      const int* __restrict__ begin_ptr = nullptr) {
  __shared__ int histogram[kRadix];
  __shared__ int output_count;
  __shared__ int threshold_hi;
  __shared__ int threshold_lo;
  __shared__ int remain_hi;
  __shared__ int remain_lo;
  __shared__ int nan_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const __mt_bfloat16* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  if (row_width <= topk) {
    for (int position = tid; position < topk; position += kThreads) {
      if (position < row_width)
        store_topk_result(indices, row_values, return_value, position,
                          position, row[position]);
      else {
        indices[position] = idx_fill;
        if (return_value) row_values[position] = value_fill;
      }
    }
    return;
  }

  for (int index = tid; index < kRadix; index += kThreads) histogram[index] = 0;
  if (tid == 0) {
    output_count = 0;
    threshold_hi = 0;
    threshold_lo = 0;
    remain_hi = topk;
    remain_lo = topk;
    nan_count = 0;
  }
  __syncthreads();

  const int64_t head = align_head_elems<8>(row, row_width);
  const __mt_bfloat16* arow = row + head;
  const int64_t nvec = (row_width - head) >> 3;
  const int64_t aligned_width = nvec << 3;
  const int64_t tail_start = head + aligned_width;

  for (int64_t index = tid; index < head; index += kThreads) {
    const __mt_bfloat16 value = row[index];
    const uint16_t raw = raw_bits(value);
    if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
    atomicAdd(&histogram[ordered_key(value) >> 8], 1);
  }
  for (int64_t index = static_cast<int64_t>(tid) * 8;
       index < aligned_width; index += static_cast<int64_t>(kThreads) * 8) {
    const Bf16x8 values = load_bf16x8(arow + index);
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const __mt_bfloat16 value = values.values[element];
      const uint16_t raw = raw_bits(value);
      if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
      atomicAdd(&histogram[ordered_key(value) >> 8], 1);
    }
  }
  for (int64_t index = tail_start + tid; index < row_width;
       index += kThreads) {
    const __mt_bfloat16 value = row[index];
    const uint16_t raw = raw_bits(value);
    if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
    atomicAdd(&histogram[ordered_key(value) >> 8], 1);
  }
  __syncthreads();
  warp_select(histogram, topk, &threshold_hi, &remain_hi);
  __syncthreads();

  const int hi = threshold_hi;
  for (int64_t index = tid; index < head; index += kThreads) {
    const uint16_t key = ordered_key(row[index]);
    const int key_hi = key >> 8;
    if (key_hi > hi) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_hi == hi) {
      atomicAdd(&histogram[key & 0xFF], 1);
    }
  }
  for (int64_t index = static_cast<int64_t>(tid) * 8;
       index < aligned_width; index += static_cast<int64_t>(kThreads) * 8) {
    const Bf16x8 values = load_bf16x8(arow + index);
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const int64_t element_index = head + index + element;
      const uint16_t key = ordered_key(values.values[element]);
      const int key_hi = key >> 8;
      if (key_hi > hi) {
        const int position = atomicAdd(&output_count, 1);
        if (position < topk)
          store_topk_result(indices, row_values, return_value, position,
                            element_index, values.values[element]);
      } else if (key_hi == hi) {
        atomicAdd(&histogram[key & 0xFF], 1);
      }
    }
  }
  for (int64_t index = tail_start + tid; index < row_width;
       index += kThreads) {
    const uint16_t key = ordered_key(row[index]);
    const int key_hi = key >> 8;
    if (key_hi > hi) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_hi == hi) {
      atomicAdd(&histogram[key & 0xFF], 1);
    }
  }
  __syncthreads();
  warp_select(histogram, remain_hi, &threshold_lo, &remain_lo);
  __syncthreads();

  const int lo = threshold_lo;
  for (int64_t index = tid; index < head; index += kThreads) {
    const uint16_t key = ordered_key(row[index]);
    if ((key >> 8) != hi) continue;
    const int key_lo = key & 0xFF;
    if (key_lo > lo) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_lo == lo) {
      const int previous = atomicAdd(&remain_lo, -1);
      if (previous > 0)
        store_topk_result(indices, row_values, return_value, topk - previous,
                          index, row[index]);
    }
  }
  for (int64_t index = static_cast<int64_t>(tid) * 8;
       index < aligned_width; index += static_cast<int64_t>(kThreads) * 8) {
    const Bf16x8 values = load_bf16x8(arow + index);
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const int64_t element_index = head + index + element;
      const uint16_t key = ordered_key(values.values[element]);
      if ((key >> 8) != hi) continue;
      const int key_lo = key & 0xFF;
      if (key_lo > lo) {
        const int position = atomicAdd(&output_count, 1);
        if (position < topk)
          store_topk_result(indices, row_values, return_value, position,
                            element_index, values.values[element]);
      } else if (key_lo == lo) {
        const int previous = atomicAdd(&remain_lo, -1);
        if (previous > 0)
          store_topk_result(indices, row_values, return_value,
                            topk - previous, element_index,
                            values.values[element]);
      }
    }
  }
  for (int64_t index = tail_start + tid; index < row_width;
       index += kThreads) {
    const uint16_t key = ordered_key(row[index]);
    if ((key >> 8) != hi) continue;
    const int key_lo = key & 0xFF;
    if (key_lo > lo) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_lo == lo) {
      const int previous = atomicAdd(&remain_lo, -1);
      if (previous > 0)
        store_topk_result(indices, row_values, return_value, topk - previous,
                          index, row[index]);
    }
  }
  __syncthreads();
  if (tid == 0 && nan_count > 0)
    indices[0] = static_cast<OutIndexT>(kNanSentinel);
}

template <typename OutIndexT>
__device__ __forceinline__ void compact_bf16_top12(
    __mt_bfloat16 value, int index, OutIndexT* indices,
    __mt_bfloat16* row_values, bool return_value, int topk,
    uint16_t pivot12, int* histogram, int* output_count,
    int* candidate_count, int* candidate_indices, int candidate_capacity) {
  const uint16_t key = ordered_key(value);
  const uint16_t prefix12 = key >> 4;
  if (prefix12 > pivot12) {
    const int position = atomicAdd(output_count, 1);
    if (position < topk)
      store_topk_result(indices, row_values, return_value, position, index,
                        value);
  } else if (prefix12 == pivot12) {
    atomicAdd(&histogram[key & 0xFu], 1);
    const int position = atomicAdd(candidate_count, 1);
    if (position < candidate_capacity) candidate_indices[position] = index;
  }
}

template <int kThreads, int kCandidateCapacity, typename OutIndexT,
          bool kSampleFallbackOnly = false>
__global__ __launch_bounds__(
    kThreads, kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : 4))
void topk_bf16_compact12_kernel(
    const __mt_bfloat16* __restrict__ input,
    OutIndexT* __restrict__ output, int64_t width, int64_t input_stride,
    int64_t output_stride, __mt_bfloat16* __restrict__ values,
    int64_t value_stride, const int* __restrict__ end_ptr,
    OutIndexT idx_fill, __mt_bfloat16 value_fill, int topk,
    bool return_value, const int* __restrict__ begin_ptr = nullptr) {
  constexpr int kRadix12 = 4096;
  __shared__ int histogram[kRadix12];
  __shared__ int candidate_indices[kCandidateCapacity];
  __shared__ int group_sums[256];
  __shared__ int output_count;
  __shared__ int candidate_count;
  __shared__ int threshold12;
  __shared__ int threshold16;
  __shared__ int remain;
  __shared__ int nan_count;
  __shared__ int group_threshold;
  __shared__ int group_remain;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const __mt_bfloat16* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  if constexpr (kSampleFallbackOnly) {
    if (indices[0] !=
        static_cast<OutIndexT>(kSampleFallbackSentinel))
      return;
  }
  if (row_width <= topk) {
    for (int position = tid; position < topk; position += kThreads) {
      if (position < row_width)
        store_topk_result(indices, row_values, return_value, position,
                          position, row[position]);
      else {
        indices[position] = idx_fill;
        if (return_value) row_values[position] = value_fill;
      }
    }
    return;
  }

  for (int bin = tid; bin < kRadix12; bin += kThreads)
    histogram[bin] = 0;
  if (tid == 0) {
    output_count = 0;
    candidate_count = 0;
    threshold12 = threshold16 = 0;
    remain = topk;
    nan_count = 0;
  }
  __syncthreads();

  const int64_t head = align_head_elems<8>(row, row_width);
  const int head_i = static_cast<int>(head);
  const __mt_bfloat16* arow = row + head;
  const int64_t nvec = (row_width - head) >> 3;
  const int64_t tail_start = head + (nvec << 3);
  uint32_t max_abs = 0u;
  for (int64_t index = tid; index < head; index += kThreads) {
    const uint16_t raw = raw_bits(row[index]);
    max_abs = u32_max(max_abs, raw & 0x7FFFu);
    atomicAdd(&histogram[ordered_key_from_bits(raw) >> 4], 1);
  }
  {
    const Bf16x8* vp = reinterpret_cast<const Bf16x8*>(arow);
    int64_t v = tid;
    for (; v + kThreads < nvec; v += 2 * kThreads) {
      const Bf16x8 a = vp[v];
      const Bf16x8 b = vp[v + kThreads];
#pragma unroll
      for (int item = 0; item < 8; ++item) {
        const uint16_t ra = raw_bits(a.values[item]);
        const uint16_t rb = raw_bits(b.values[item]);
        max_abs = u32_max(max_abs, u32_max(ra & 0x7FFFu, rb & 0x7FFFu));
        atomicAdd(&histogram[ordered_key_from_bits(ra) >> 4], 1);
        atomicAdd(&histogram[ordered_key_from_bits(rb) >> 4], 1);
      }
    }
    for (; v < nvec; v += kThreads) {
      const Bf16x8 values8 = vp[v];
#pragma unroll
      for (int item = 0; item < 8; ++item) {
        const uint16_t raw = raw_bits(values8.values[item]);
        max_abs = u32_max(max_abs, raw & 0x7FFFu);
        atomicAdd(&histogram[ordered_key_from_bits(raw) >> 4], 1);
      }
    }
  }
  for (int64_t index = tail_start + tid; index < row_width;
       index += kThreads) {
    const uint16_t raw = raw_bits(row[index]);
    max_abs = u32_max(max_abs, raw & 0x7FFFu);
    atomicAdd(&histogram[ordered_key_from_bits(raw) >> 4], 1);
  }
  if (max_abs > 0x7F80u) atomicAdd(&nan_count, 1);
  __syncthreads();
  if (nan_count > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }
  block_select_4096(histogram, topk, &threshold12, &remain, group_sums,
                    &group_threshold, &group_remain);
  for (int bin = tid; bin < kRadix12; bin += kThreads)
    histogram[bin] = 0;
  __syncthreads();

  {
    const uint16_t p12 = static_cast<uint16_t>(threshold12);
    for (int64_t index = tid; index < head; index += kThreads)
      compact_bf16_top12(
          row[index], static_cast<int>(index), indices, row_values,
          return_value, topk, p12, histogram,
          &output_count, &candidate_count, candidate_indices,
          kCandidateCapacity);
    const Bf16x8* vp = reinterpret_cast<const Bf16x8*>(arow);
    const int64_t full_iters = (nvec / kThreads) * kThreads;
    for (int64_t base_v = 0; base_v < full_iters; base_v += kThreads) {
      const int64_t v = base_v + tid;
      const Bf16x8 values8 = vp[v];
      bool any_hit = false;
      uint16_t keys[8];
#pragma unroll
      for (int item = 0; item < 8; ++item) {
        keys[item] = ordered_key(values8.values[item]);
        any_hit = any_hit || ((keys[item] >> 4) >= p12);
      }
      if (__ballot_sync(0xFFFFFFFFu, any_hit) == 0u) continue;
      const int base_col = head_i + static_cast<int>(v << 3);
#pragma unroll
      for (int item = 0; item < 8; ++item) {
        const uint16_t prefix12 = keys[item] >> 4;
        if (prefix12 > p12) {
          const int position = atomicAdd(&output_count, 1);
          if (position < topk)
            store_topk_result(indices, row_values, return_value, position,
                              base_col + item, values8.values[item]);
        } else if (prefix12 == p12) {
          atomicAdd(&histogram[keys[item] & 0xFu], 1);
          const int position = atomicAdd(&candidate_count, 1);
          if (position < kCandidateCapacity)
            candidate_indices[position] = base_col + item;
        }
      }
    }
    for (int64_t v = full_iters + tid; v < nvec; v += kThreads) {
      const Bf16x8 values8 = vp[v];
      const int base_col = head_i + static_cast<int>(v << 3);
#pragma unroll
      for (int item = 0; item < 8; ++item)
        compact_bf16_top12(
            values8.values[item], base_col + item, indices,
            row_values, return_value, topk, p12, histogram, &output_count,
            &candidate_count, candidate_indices, kCandidateCapacity);
    }
    for (int64_t index = tail_start + tid; index < row_width;
         index += kThreads)
      compact_bf16_top12(
          row[index], static_cast<int>(index), indices, row_values,
          return_value, topk, p12, histogram,
          &output_count, &candidate_count, candidate_indices,
          kCandidateCapacity);
  }
  __syncthreads();
  warp_select(histogram, remain, &threshold16, &remain);
  __syncthreads();

  if (candidate_count <= kCandidateCapacity) {
    for (int position = tid; position < candidate_count;
         position += kThreads) {
      const int index = candidate_indices[position];
      const __mt_bfloat16 value = row[index];
      const uint16_t low4 = ordered_key(value) & 0xFu;
      if (low4 > static_cast<uint16_t>(threshold16)) {
        const int output_position = atomicAdd(&output_count, 1);
        if (output_position < topk)
          store_topk_result(indices, row_values, return_value,
                            output_position, index, value);
      } else if (low4 == static_cast<uint16_t>(threshold16)) {
        const int previous = atomicAdd(&remain, -1);
        if (previous > 0)
          store_topk_result(indices, row_values, return_value,
                            topk - previous, index, value);
      }
    }
  } else {
    for (int64_t index = tid; index < row_width; index += kThreads) {
      const __mt_bfloat16 value = row[index];
      const uint16_t key = ordered_key(value);
      if ((key >> 4) != static_cast<uint16_t>(threshold12)) continue;
      const uint16_t low4 = key & 0xFu;
      if (low4 > static_cast<uint16_t>(threshold16)) {
        const int output_position = atomicAdd(&output_count, 1);
        if (output_position < topk)
          store_topk_result(indices, row_values, return_value,
                            output_position, index, value);
      } else if (low4 == static_cast<uint16_t>(threshold16)) {
        const int previous = atomicAdd(&remain, -1);
        if (previous > 0)
          store_topk_result(indices, row_values, return_value,
                            topk - previous, index, value);
      }
    }
  }
  __syncthreads();
  if (tid == 0 && nan_count > 0)
    indices[0] = static_cast<OutIndexT>(kNanSentinel);
}

__device__ __forceinline__ void compact_bf16_survivor_high8(
    __mt_bfloat16 value, int index, uint16_t pivot_hi,
    __mt_bfloat16* next_values, int* next_indices, int* histogram,
    int* output_count) {
  const uint16_t key = ordered_key(value);
  const uint16_t hi = key >> 8;
  if (hi > pivot_hi) {
    const int position = atomicAdd(output_count, 1);
    if (position < 512) {
      next_values[position] = value;
      next_indices[position] = index;
    }
  } else if (hi == pivot_hi) {
    atomicAdd(&histogram[key & 0xFFu], 1);
  }
}

__device__ __forceinline__ void finish_bf16_survivor_high8(
    __mt_bfloat16 value, int index, uint16_t pivot_hi, uint16_t pivot_lo,
    __mt_bfloat16* next_values, int* next_indices, int* output_count,
    int* remain) {
  const uint16_t key = ordered_key(value);
  if ((key >> 8) != pivot_hi) return;
  const uint16_t lo = key & 0xFFu;
  if (lo > pivot_lo) {
    const int position = atomicAdd(output_count, 1);
    if (position < 512) {
      next_values[position] = value;
      next_indices[position] = index;
    }
  } else if (lo == pivot_lo) {
    const int previous = atomicAdd(remain, -1);
    if (previous > 0) {
      const int position = atomicAdd(output_count, 1);
      if (position < 512) {
        next_values[position] = value;
        next_indices[position] = index;
      }
    }
  }
}

template <bool kCheckTileNan>
__device__ __forceinline__ uint16_t select_bf16_survivor_high8(
    int survivor_count, const __mt_bfloat16* previous_values,
    const int* previous_indices, int incoming_count,
    const __mt_bfloat16* incoming_values, const int* incoming_indices,
    const __mt_bfloat16* tile, int tile_count, int tile_index_base,
    uint16_t tile_min_key,
    __mt_bfloat16* next_values, int* next_indices, int* histogram,
    int* output_count, int* threshold_hi, int* threshold_lo, int* remain,
    int* nan_count) {
  constexpr int kTopK = 512;
  constexpr int kRadix = 256;
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  for (int position = tid; position < kTopK; position += threads)
    next_indices[position] = -1;
  for (int bin = tid; bin < kRadix; bin += threads) histogram[bin] = 0;
  if (tid == 0) {
    *output_count = 0;
    *threshold_hi = *threshold_lo = 0;
    *remain = kTopK;
  }
  __syncthreads();

  for (int position = tid; position < survivor_count;
       position += threads)
    atomicAdd(&histogram[ordered_key(previous_values[position]) >> 8], 1);
  for (int position = tid; position < incoming_count;
       position += threads)
    atomicAdd(&histogram[ordered_key(incoming_values[position]) >> 8], 1);
  for (int position = tid; position < tile_count; position += threads) {
    const uint16_t bits = raw_bits(tile[position]);
    if constexpr (kCheckTileNan) {
      if (is_nan_key(bits)) atomicAdd(nan_count, 1);
    }
    const uint16_t key = ordered_key_from_bits(bits);
    if (key >= tile_min_key) atomicAdd(&histogram[key >> 8], 1);
  }
  __syncthreads();
  warp_select(histogram, kTopK, threshold_hi, remain);
  __syncthreads();

  const uint16_t pivot_hi = static_cast<uint16_t>(*threshold_hi);
  for (int position = tid; position < survivor_count;
       position += threads)
    compact_bf16_survivor_high8(
        previous_values[position], previous_indices[position], pivot_hi,
        next_values, next_indices, histogram, output_count);
  for (int position = tid; position < incoming_count;
       position += threads)
    compact_bf16_survivor_high8(
        incoming_values[position], incoming_indices[position], pivot_hi,
        next_values, next_indices, histogram, output_count);
  for (int position = tid; position < tile_count; position += threads) {
    const __mt_bfloat16 value = tile[position];
    if (ordered_key(value) >= tile_min_key)
      compact_bf16_survivor_high8(
          value, tile_index_base + position, pivot_hi, next_values,
          next_indices, histogram, output_count);
  }
  __syncthreads();
  warp_select(histogram, *remain, threshold_lo, remain);
  __syncthreads();

  const uint16_t pivot_lo = static_cast<uint16_t>(*threshold_lo);
  for (int position = tid; position < survivor_count;
       position += threads)
    finish_bf16_survivor_high8(
        previous_values[position], previous_indices[position], pivot_hi,
        pivot_lo, next_values, next_indices, output_count, remain);
  for (int position = tid; position < incoming_count;
       position += threads)
    finish_bf16_survivor_high8(
        incoming_values[position], incoming_indices[position], pivot_hi,
        pivot_lo, next_values, next_indices, output_count, remain);
  for (int position = tid; position < tile_count; position += threads) {
    const __mt_bfloat16 value = tile[position];
    if (ordered_key(value) >= tile_min_key)
      finish_bf16_survivor_high8(
          value, tile_index_base + position, pivot_hi, pivot_lo, next_values,
          next_indices, output_count, remain);
  }
  __syncthreads();
  return static_cast<uint16_t>((pivot_hi << 8) | pivot_lo);
}

template <bool kPositivePivot>
__device__ __forceinline__ void collect_bf16_sample_candidate(
    __mt_bfloat16 value, int index, uint16_t sample_pivot,
    __mt_bfloat16* candidate_values, int* candidate_indices,
    int* candidate_count, int candidate_capacity, int* nan_count) {
  const uint16_t bits = raw_bits(value);
  if ((bits & 0x7FFFu) > 0x7F80u) atomicAdd(nan_count, 1);
  bool selected;
  if constexpr (kPositivePivot)
    selected = (bits & 0x8000u) == 0 && bits >= sample_pivot;
  else
    selected = ordered_key_from_bits(bits) >= sample_pivot;
  if (selected) {
    const int position = atomicAdd(candidate_count, 1);
    if (position < candidate_capacity) {
      candidate_values[position] = value;
      candidate_indices[position] = index;
    }
  }
}

template <bool kPositivePivot, int kThreads, int kScanVectors = 1>
__device__ __forceinline__ void scan_bf16_sample_candidates(
    const __mt_bfloat16* row, int64_t width, uint16_t sample_pivot,
    __mt_bfloat16* candidate_values, int* candidate_indices,
    int* candidate_count, int candidate_capacity, int* nan_count) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kVectorElements = 8;
  constexpr int64_t kIterationElements =
      static_cast<int64_t>(kThreads) * kVectorElements * kScanVectors;
  const int64_t aligned_width = width / kIterationElements * kIterationElements;
  const bool row_is_aligned =
      (reinterpret_cast<uintptr_t>(row) & uintptr_t{15}) == 0;
  if (row_is_aligned) {
    for (int64_t tile_base = 0; tile_base < aligned_width;
         tile_base += kIterationElements) {
      const int64_t index =
          tile_base + static_cast<int64_t>(tid) * kVectorElements;
      Bf16x8 vectors[kScanVectors];
#pragma unroll
      for (int vector = 0; vector < kScanVectors; ++vector)
        vectors[vector] = load_bf16x8(
            row + index + static_cast<int64_t>(vector) * kThreads *
                              kVectorElements);
#pragma unroll
      for (int item = 0; item < 8; ++item)
#pragma unroll
        for (int vector = 0; vector < kScanVectors; ++vector) {
          const int64_t vector_index =
              index + static_cast<int64_t>(vector) * kThreads *
                          kVectorElements;
          collect_bf16_sample_candidate<kPositivePivot>(
              vectors[vector].values[item],
              static_cast<int>(vector_index) + item, sample_pivot,
              candidate_values, candidate_indices, candidate_count,
              candidate_capacity, nan_count);
        }
    }
    for (int64_t index = aligned_width + tid; index < width;
         index += kThreads)
      collect_bf16_sample_candidate<kPositivePivot>(
          row[index], static_cast<int>(index), sample_pivot,
          candidate_values, candidate_indices, candidate_count,
          candidate_capacity, nan_count);
  } else {
    for (int64_t index = tid; index < width; index += kThreads)
      collect_bf16_sample_candidate<kPositivePivot>(
          row[index], static_cast<int>(index), sample_pivot,
          candidate_values, candidate_indices, candidate_count,
          candidate_capacity, nan_count);
  }
}

template <int kThreads, typename OutIndexT, int kScanVectors = 1>
__global__ __launch_bounds__(
    kThreads, kThreads >= 1024 ? 2 : (kThreads >= 512 ? 4 : 4))
void topk_bf16_sample_survivor_kernel(
    const __mt_bfloat16* __restrict__ input,
    OutIndexT* __restrict__ output, int64_t width, int64_t input_stride,
    int64_t output_stride, __mt_bfloat16* __restrict__ values,
    int64_t value_stride, bool return_value, int sample_elements,
    int candidate_target, bool use_positive_key_scan) {
  constexpr int kCandidateCapacity = 4096;
  constexpr int kTopK = 512;
  constexpr int kHistCopies = 4;

  __shared__ __mt_bfloat16 candidate_values[kCandidateCapacity];
  __shared__ int candidate_indices[kCandidateCapacity];
  __shared__ __mt_bfloat16 selected_values[kTopK];
  __shared__ int selected_indices[kTopK];
  __shared__ int histogram[256 * kHistCopies];
  __shared__ int candidate_count;
  __shared__ int output_count;
  __shared__ int sample_threshold_hi;
  __shared__ int sample_threshold_lo;
  __shared__ int sample_remain;
  __shared__ int threshold_hi;
  __shared__ int threshold_lo;
  __shared__ int remain;
  __shared__ int nan_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  const __mt_bfloat16* row =
      input + static_cast<int64_t>(row_index) * input_stride;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  const int sample_count = static_cast<int>(
      width < sample_elements ? width : sample_elements);
  for (int bin = tid; bin < 256 * kHistCopies; bin += kThreads)
    histogram[bin] = 0;
  if (tid == 0) {
    sample_remain = static_cast<int>(
        (static_cast<int64_t>(candidate_target) * sample_count + width - 1) /
        width);
    if (sample_remain < 1) sample_remain = 1;
    if (sample_remain > sample_count) sample_remain = sample_count;
    sample_threshold_hi = sample_threshold_lo = 0;
    nan_count = 0;
  }
  __syncthreads();
  const int sample_wanted = sample_remain;
  const int copy = tid & (kHistCopies - 1);
  const int aligned_sample = sample_count & ~7;
  const bool row_is_aligned =
      (reinterpret_cast<uintptr_t>(row) & uintptr_t{15}) == 0;
  if (row_is_aligned) {
    for (int position = tid * 8; position < aligned_sample;
         position += kThreads * 8) {
      const Bf16x8 v = load_bf16x8(row + position);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned bin = ordered_key(v.values[j]) >> 8;
        atomicAdd(&histogram[bin * kHistCopies + copy], 1);
      }
    }
    for (int position = aligned_sample + tid; position < sample_count;
         position += kThreads) {
      const unsigned bin = ordered_key(row[position]) >> 8;
      atomicAdd(&histogram[bin * kHistCopies + copy], 1);
    }
  } else {
    for (int position = tid; position < sample_count; position += kThreads) {
      const unsigned bin = ordered_key(row[position]) >> 8;
      atomicAdd(&histogram[bin * kHistCopies + copy], 1);
    }
  }
  __syncthreads();
  collapse_hist_copies<kHistCopies>(histogram, tid);
  warp_select(
      histogram, sample_wanted, &sample_threshold_hi, &sample_remain);
  __syncthreads();
  for (int bin = tid; bin < 256 * kHistCopies; bin += kThreads)
    histogram[bin] = 0;
  __syncthreads();
  const uint16_t sample_hi = static_cast<uint16_t>(sample_threshold_hi);
  if (row_is_aligned) {
    for (int position = tid * 8; position < aligned_sample;
         position += kThreads * 8) {
      const Bf16x8 v = load_bf16x8(row + position);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t key = ordered_key(v.values[j]);
        if ((key >> 8) == sample_hi)
          atomicAdd(&histogram[(key & 0xFFu) * kHistCopies + copy], 1);
      }
    }
    for (int position = aligned_sample + tid; position < sample_count;
         position += kThreads) {
      const uint16_t key = ordered_key(row[position]);
      if ((key >> 8) == sample_hi)
        atomicAdd(&histogram[(key & 0xFFu) * kHistCopies + copy], 1);
    }
  } else {
    for (int position = tid; position < sample_count; position += kThreads) {
      const uint16_t key = ordered_key(row[position]);
      if ((key >> 8) == sample_hi)
        atomicAdd(&histogram[(key & 0xFFu) * kHistCopies + copy], 1);
    }
  }
  __syncthreads();
  collapse_hist_copies<kHistCopies>(histogram, tid);
  warp_select(
      histogram, sample_remain, &sample_threshold_lo, &sample_remain);
  __syncthreads();
  const uint16_t sample_pivot = static_cast<uint16_t>(
      (sample_hi << 8) | static_cast<uint16_t>(sample_threshold_lo));

  if (tid == 0) candidate_count = 0;
  __syncthreads();
  if (use_positive_key_scan && (sample_pivot & 0x8000u) != 0)
    scan_bf16_sample_candidates<true, kThreads, kScanVectors>(
        row, width, static_cast<uint16_t>(sample_pivot & 0x7FFFu),
        candidate_values, candidate_indices, &candidate_count,
        kCandidateCapacity, &nan_count);
  else
    scan_bf16_sample_candidates<false, kThreads, kScanVectors>(
        row, width, sample_pivot, candidate_values, candidate_indices,
        &candidate_count, kCandidateCapacity, &nan_count);
  __syncthreads();

  if (candidate_count < kTopK || candidate_count > kCandidateCapacity) {
    if (tid == 0)
      indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  select_bf16_survivor_high8<false>(
      0, selected_values, selected_indices, candidate_count,
      candidate_values, candidate_indices, nullptr, 0, 0, 0,
      selected_values, selected_indices, histogram, &output_count,
      &threshold_hi, &threshold_lo, &remain, &nan_count);
  for (int position = tid; position < kTopK; position += kThreads)
    store_topk_result(
        indices, row_values, return_value, position,
        selected_indices[position], selected_values[position]);
  __syncthreads();
  if (tid == 0 && nan_count > 0)
    indices[0] = static_cast<OutIndexT>(kNanSentinel);
}

struct MultiScratch {
  int* high_hist;
  int* low_hist;
  int* partial_nan;
  int* candidate_counts;
  int* threshold_hi;
  int* remain_hi;
  int* threshold_lo;
  int* remain_lo;
  int* output_count;
  int* has_nan;
  int* candidate_indices;
};

MultiScratch split_scratch(int* scratch, int rows, int parts, int64_t width) {
  const int hist_size = rows * parts * kRadix;
  const int partial_size = rows * parts;
  MultiScratch result;
  result.high_hist = scratch;
  result.low_hist = result.high_hist + hist_size;
  result.partial_nan = result.low_hist + hist_size;
  result.candidate_counts = result.partial_nan + partial_size;
  result.threshold_hi = result.candidate_counts + partial_size;
  result.remain_hi = result.threshold_hi + rows;
  result.threshold_lo = result.remain_hi + rows;
  result.remain_lo = result.threshold_lo + rows;
  result.output_count = result.remain_lo + rows;
  result.has_nan = result.output_count + rows;
  result.candidate_indices = result.has_nan + rows;
  return result;
}

__global__ void partial_high_histogram_kernel(
    const __mt_bfloat16* __restrict__ input, int* __restrict__ partial_hist,
    int* __restrict__ partial_nan, int64_t width, int parts) {
  __shared__ int histogram[kRadix];
  __shared__ int nan_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const int row_index = task / parts;
  const int part = task - row_index * parts;
  const int64_t begin = width * part / parts;
  const int64_t end = width * (part + 1) / parts;
  const __mt_bfloat16* row = input + static_cast<int64_t>(row_index) * width;
  for (int bin = tid; bin < kRadix; bin += blockDim.x) histogram[bin] = 0;
  if (tid == 0) nan_count = 0;
  __syncthreads();
  const int64_t aligned_begin = (begin + 7) & ~int64_t{7};
  const int64_t aligned_end = end & ~int64_t{7};
  for (int64_t index = begin + tid; index < min(end, aligned_begin);
       index += blockDim.x) {
    const __mt_bfloat16 value = row[index];
    const uint16_t raw = raw_bits(value);
    if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
    atomicAdd(&histogram[ordered_key(value) >> 8], 1);
  }
  for (int64_t index = aligned_begin + static_cast<int64_t>(tid) * 8;
       index < aligned_end; index += static_cast<int64_t>(blockDim.x) * 8) {
    const Bf16x8 values = load_bf16x8(row + index);
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const __mt_bfloat16 value = values.values[element];
      const uint16_t raw = raw_bits(value);
      if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
      atomicAdd(&histogram[ordered_key(value) >> 8], 1);
    }
  }
  for (int64_t index = aligned_end + tid; index < end; index += blockDim.x) {
    const __mt_bfloat16 value = row[index];
    const uint16_t raw = raw_bits(value);
    if (is_nan_key(raw)) atomicAdd(&nan_count, 1);
    atomicAdd(&histogram[ordered_key(value) >> 8], 1);
  }
  __syncthreads();
  int* destination = partial_hist + static_cast<int64_t>(task) * kRadix;
  for (int bin = tid; bin < kRadix; bin += blockDim.x)
    destination[bin] = histogram[bin];
  if (tid == 0) partial_nan[task] = nan_count;
}

template <typename OutIndexT>
__global__ void reduce_high_histogram_kernel(
    const int* __restrict__ partial_hist,
    const int* __restrict__ partial_nan, OutIndexT* __restrict__ output,
    int* __restrict__ threshold_hi, int* __restrict__ remain_hi,
    int* __restrict__ output_count, int* __restrict__ has_nan,
    int64_t output_stride, int parts, int topk) {
  __shared__ int histogram[kRadix];
  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int count = 0;
  if (tid < kRadix) {
    for (int part = 0; part < parts; ++part)
      count += partial_hist[(static_cast<int64_t>(row_index) * parts + part) *
                            kRadix + tid];
    histogram[tid] = count;
  }
  if (tid == 0) {
    int nan_count = 0;
    for (int part = 0; part < parts; ++part)
      nan_count += partial_nan[row_index * parts + part];
    has_nan[row_index] = nan_count != 0;
    output_count[row_index] = 0;
    if (nan_count != 0)
      output[static_cast<int64_t>(row_index) * output_stride] =
          static_cast<OutIndexT>(kNanSentinel);
  }
  __syncthreads();
  warp_select(histogram, topk, threshold_hi + row_index,
              remain_hi + row_index);
}

template <typename OutIndexT>
__global__ void partial_low_histogram_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ output,
    int* __restrict__ partial_hist, const int* __restrict__ threshold_hi,
    int* __restrict__ output_count, const int* __restrict__ has_nan,
    int* __restrict__ candidate_counts,
    int* __restrict__ candidate_indices, int64_t width,
    int64_t output_stride, __mt_bfloat16* __restrict__ values,
    int64_t value_stride, int parts, int topk, bool return_value) {
  __shared__ int histogram[kRadix];
  __shared__ int local_candidate_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const int row_index = task / parts;
  if (has_nan[row_index]) return;
  const int part = task - row_index * parts;
  const int64_t begin = width * part / parts;
  const int64_t end = width * (part + 1) / parts;
  const int hi = threshold_hi[row_index];
  const __mt_bfloat16* row = input + static_cast<int64_t>(row_index) * width;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  for (int bin = tid; bin < kRadix; bin += blockDim.x) histogram[bin] = 0;
  if (tid == 0) local_candidate_count = 0;
  __syncthreads();
  const int64_t aligned_begin = (begin + 7) & ~int64_t{7};
  const int64_t aligned_end = end & ~int64_t{7};
  for (int64_t index = begin + tid; index < min(end, aligned_begin);
       index += blockDim.x) {
    const uint16_t key = ordered_key(row[index]);
    const int key_hi = key >> 8;
    if (key_hi > hi) {
      const int position = atomicAdd(output_count + row_index, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_hi == hi) {
      atomicAdd(&histogram[key & 0xFF], 1);
      const int position = atomicAdd(&local_candidate_count, 1);
      candidate_indices[static_cast<int64_t>(row_index) * width + begin +
                        position] = static_cast<int32_t>(index);
    }
  }
  for (int64_t index = aligned_begin + static_cast<int64_t>(tid) * 8;
       index < aligned_end; index += static_cast<int64_t>(blockDim.x) * 8) {
    const Bf16x8 values = load_bf16x8(row + index);
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const int64_t element_index = index + element;
      const uint16_t key = ordered_key(values.values[element]);
      const int key_hi = key >> 8;
      if (key_hi > hi) {
        const int output_position = atomicAdd(output_count + row_index, 1);
        if (output_position < topk)
          store_topk_result(indices, row_values, return_value, output_position,
                            element_index, values.values[element]);
      } else if (key_hi == hi) {
        atomicAdd(&histogram[key & 0xFF], 1);
        const int candidate_position = atomicAdd(&local_candidate_count, 1);
        candidate_indices[static_cast<int64_t>(row_index) * width + begin +
                          candidate_position] =
            static_cast<int32_t>(element_index);
      }
    }
  }
  for (int64_t index = aligned_end + tid; index < end; index += blockDim.x) {
    const uint16_t key = ordered_key(row[index]);
    const int key_hi = key >> 8;
    if (key_hi > hi) {
      const int position = atomicAdd(output_count + row_index, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_hi == hi) {
      atomicAdd(&histogram[key & 0xFF], 1);
      const int position = atomicAdd(&local_candidate_count, 1);
      candidate_indices[static_cast<int64_t>(row_index) * width + begin +
                        position] = static_cast<int32_t>(index);
    }
  }
  __syncthreads();
  int* destination = partial_hist + static_cast<int64_t>(task) * kRadix;
  for (int bin = tid; bin < kRadix; bin += blockDim.x)
    destination[bin] = histogram[bin];
  if (tid == 0) candidate_counts[task] = local_candidate_count;
}

__global__ void reduce_low_histogram_kernel(
    const int* __restrict__ partial_hist, int* __restrict__ threshold_lo,
    int* __restrict__ remain_lo, const int* __restrict__ remain_hi,
    const int* __restrict__ has_nan, int parts) {
  __shared__ int histogram[kRadix];
  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  if (has_nan[row_index]) return;
  if (tid < kRadix) {
    int count = 0;
    for (int part = 0; part < parts; ++part)
      count += partial_hist[(static_cast<int64_t>(row_index) * parts + part) *
                            kRadix + tid];
    histogram[tid] = count;
  }
  __syncthreads();
  warp_select(histogram, remain_hi[row_index], threshold_lo + row_index,
              remain_lo + row_index);
}

template <typename OutIndexT>
__global__ void finish_topk_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ output,
    const int* __restrict__ threshold_hi,
    const int* __restrict__ threshold_lo, int* __restrict__ remain_lo,
    int* __restrict__ output_count, const int* __restrict__ has_nan,
    const int* __restrict__ candidate_counts,
    const int* __restrict__ candidate_indices, int64_t width,
    int64_t output_stride, __mt_bfloat16* __restrict__ values,
    int64_t value_stride, int parts, int topk, bool return_value) {
  const int tid = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const int row_index = task / parts;
  if (has_nan[row_index]) return;
  const int part = task - row_index * parts;
  const int64_t begin = width * part / parts;
  const int count = candidate_counts[task];
  const int hi = threshold_hi[row_index];
  const int lo = threshold_lo[row_index];
  const __mt_bfloat16* row = input + static_cast<int64_t>(row_index) * width;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  for (int position = tid; position < count; position += blockDim.x) {
    const int64_t index = candidate_indices[
        static_cast<int64_t>(row_index) * width + begin + position];
    const uint16_t key = ordered_key(row[index]);
    if ((key >> 8) != hi) continue;
    const int key_lo = key & 0xFF;
    if (key_lo > lo) {
      const int position = atomicAdd(output_count + row_index, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          row[index]);
    } else if (key_lo == lo) {
      const int previous = atomicAdd(remain_lo + row_index, -1);
      if (previous > 0)
        store_topk_result(indices, row_values, return_value, topk - previous,
                          index, row[index]);
    }
  }
}

int select_threads(int64_t rows, int64_t width, int num_sms,
                   int max_threads_per_sm, bool is_mp32_plus) {
  if (!is_mp32_plus) {
    if (rows <= 96 && width >= 8192) return 1024;
    if (rows <= 192) return 512;
    if (rows <= 512 && width >= 131072) return 1024;
    if (rows <= 1024 && width >= 65536) return 512;
    if (rows > 320 && width <= 16384) return 128;
    return 256;
  }
  const int safe_sms = num_sms > 0 ? num_sms : 1;
  const int ctas_1024 =
      safe_sms * (max_threads_per_sm >= 2048 ? max_threads_per_sm / 1024 : 1);
  const int ctas_512 =
      safe_sms * (max_threads_per_sm >= 1024 ? max_threads_per_sm / 512 : 1);
  const int wave_1024 = ctas_1024 < 2 * safe_sms ? ctas_1024 : 2 * safe_sms;
  const int wave_512 =
      (ctas_512 * 4) / 7 > safe_sms ? (ctas_512 * 4) / 7 : safe_sms;
  if (rows <= wave_1024 && width >= 8192) return 1024;
  if (rows <= wave_512) return 512;
  if (rows <= 10 * safe_sms && width >= 131072) return 1024;
  if (rows <= 19 * safe_sms && width >= 65536) return 512;
  if (rows > 6 * safe_sms && width <= 16384) return 128;
  return 256;
}

template <typename OutIndexT>
void launch_topk_bf16_compact12_typed(
    const __mt_bfloat16* input_ptr, OutIndexT* output_ptr, int rows,
    int threads, int64_t width, int64_t input_stride, int64_t output_stride,
    __mt_bfloat16* values, int64_t value_stride, const int* end_ptr,
    OutIndexT idx_fill, __mt_bfloat16 value_fill, int topk,
    bool return_value, musaStream_t stream,
    const int* begin_ptr = nullptr) {
  if (rows <= 1024) {
    if (threads == 1024)
      topk_bf16_compact12_kernel<1024, 4096, OutIndexT>
          <<<rows, 1024, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride,
              values, value_stride, end_ptr, idx_fill, value_fill, topk,
              return_value, begin_ptr);
    else
      topk_bf16_compact12_kernel<512, 4096, OutIndexT>
          <<<rows, 512, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride,
              values, value_stride, end_ptr, idx_fill, value_fill, topk,
              return_value, begin_ptr);
  } else {
    topk_bf16_compact12_kernel<256, 1024, OutIndexT>
        <<<rows, 256, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
  }
}

template <int kThreads, int kBins>
__device__ __forceinline__ void sample_scan_bins(const int* s_hist, int wanted,
                                                 int* s_piv, int* s_rem,
                                                 int* s_warp) {
  static_assert(kBins % kThreads == 0 || kThreads % kBins == 0,
                "kBins and kThreads must be power-of-two compatible");
  constexpr int kWarps = kThreads >> 5;
  const int t = static_cast<int>(threadIdx.x);
  if constexpr (kBins >= kThreads) {
    constexpr int kItems = kBins / kThreads;
    int bins[kItems];
    int lane_sum = 0;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      bins[j] = s_hist[t * kItems + j];
      lane_sum += bins[j];
    }
    int x = lane_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
      if ((t & 31) >= off) x += y;
    }
    if ((t & 31) == 31) s_warp[t >> 5] = x;
    __syncthreads();
    if (t < 32) {
      int y = (t < kWarps) ? s_warp[t] : 0;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int z = __shfl_up_sync(0xFFFFFFFFu, y, off);
        if (t >= off) y += z;
      }
      if (t < kWarps) s_warp[t] = y;
    }
    __syncthreads();
    const int prefix = ((t >> 5) ? s_warp[(t >> 5) - 1] : 0) + x;
    const int total = s_warp[kWarps - 1];
    const int target = total - wanted;
    if (target <= 0) {
      if (t == 0) {
        *s_piv = 0;
        *s_rem = wanted - (total - bins[0]);
      }
    } else {
      const int base = prefix - lane_sum;
      if (target > base && target <= prefix) {
        int running = base;
#pragma unroll
        for (int j = 0; j < kItems; ++j) {
          running += bins[j];
          if (running >= target) {
            *s_piv = t * kItems + j;
            *s_rem = running - target;
            break;
          }
        }
      }
    }
  } else {
    const int lane_sum = (t < kBins) ? s_hist[t] : 0;
    int x = lane_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
      if ((t & 31) >= off) x += y;
    }
    if ((t & 31) == 31) s_warp[t >> 5] = x;
    __syncthreads();
    if (t < 32) {
      int y = (t < kWarps) ? s_warp[t] : 0;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int z = __shfl_up_sync(0xFFFFFFFFu, y, off);
        if (t >= off) y += z;
      }
      if (t < kWarps) s_warp[t] = y;
    }
    __syncthreads();
    const int prefix = ((t >> 5) ? s_warp[(t >> 5) - 1] : 0) + x;
    const int total = s_warp[kWarps - 1];
    const int target = total - wanted;
    if (target <= 0) {
      if (t == 0) {
        *s_piv = 0;
        *s_rem = wanted - (total - lane_sum);
      }
    } else {
      const int base = prefix - lane_sum;
      if (t < kBins && target > base && target <= prefix) {
        *s_piv = t;
        *s_rem = prefix - target;
      }
    }
  }
  __syncthreads();
}

template <bool kNormalPosPivot, int kThreads, int kPrivSlots, int kOverflowCap>
__device__ __forceinline__ int scan_bf16_survivors_v6(
    const __mt_bfloat16* __restrict__ row, int64_t row_width,
    uint16_t sample_pivot, uint2* __restrict__ cand,
    int* overflow_count, int* nan_count) {
  constexpr int kPrivTotal = kPrivSlots * kThreads;
  constexpr int kLimitSlots = kPrivSlots - 4;
  constexpr int kLimitIdx = kLimitSlots * kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const __mt_bfloat16 bf_thresh = bf16_from_ordered_key(sample_pivot);
  int my_idx = tid;

  auto store_slow = [&](int col, uint16_t raw_u16) {
    if (my_idx < kPrivTotal) {
      cand[my_idx] = make_uint2(static_cast<uint32_t>(col), raw_u16);
      my_idx += kThreads;
    } else {
      const int slot = atomicAdd(overflow_count, 1);
      if (slot < kOverflowCap) {
        cand[kPrivTotal + slot] =
            make_uint2(static_cast<uint32_t>(col), raw_u16);
      }
    }
  };

  auto drain_if_needed = [&]() {
    if (__builtin_expect(my_idx > kLimitIdx + tid, 0)) {
      const int excess = (my_idx - kLimitIdx - tid) / kThreads;
      const int base = atomicAdd(overflow_count, excess);
      for (int e = 0; e < excess; ++e) {
        my_idx -= kThreads;
        if (base + e < kOverflowCap) cand[kPrivTotal + base + e] = cand[my_idx];
      }
    }
  };

  const int head_i = static_cast<int>(align_head_elems<8>(row, row_width));
  const int row_w = static_cast<int>(row_width);
  uint32_t scalar_max_abs = 0u;
  for (int i = tid; i < head_i; i += kThreads) {
    const uint16_t raw = raw_bits(row[i]);
    scalar_max_abs = u32_max(scalar_max_abs, raw & 0x7FFFu);
    const uint16_t key = ordered_key_from_bits(raw);
    if (key >= sample_pivot) store_slow(i, raw);
  }
  drain_if_needed();

  const __mt_bfloat16* arow = row + head_i;
  const int nvec = (row_w - head_i) >> 3;
  const int tail_start = head_i + (nvec << 3);
  const uint4* vp = reinterpret_cast<const uint4*>(arow);

  if constexpr (kNormalPosPivot) {
    __mt_bfloat162 acc0 = __bfloat162bfloat162(__float2bfloat16(0.0f));
    __mt_bfloat162 acc1 = acc0;

    for (int v = tid; v < nvec; v += kThreads) {
      const uint4 w = __ldg(vp + v);
      const __mt_bfloat162 a = *reinterpret_cast<const __mt_bfloat162*>(&w.x);
      const __mt_bfloat162 b = *reinterpret_cast<const __mt_bfloat162*>(&w.y);
      const __mt_bfloat162 c = *reinterpret_cast<const __mt_bfloat162*>(&w.z);
      const __mt_bfloat162 d = *reinterpret_cast<const __mt_bfloat162*>(&w.w);
      acc0 = __hfma2(a, b, acc0);
      acc1 = __hfma2(c, d, acc1);
      const __mt_bfloat162 mab = __hmax2(a, b);
      const __mt_bfloat162 mcd = __hmax2(c, d);
      const __mt_bfloat162 m = __hmax2(mab, mcd);
      if (__hge(__hmax(m.x, m.y), bf_thresh)) {
        const uint32_t base_col = static_cast<uint32_t>(head_i + (v << 3));
        if (__hge(__hmax(mab.x, mab.y), bf_thresh)) {
          if (__hge(a.x, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 0, w.x);
            my_idx += kThreads;
          }
          if (__hge(a.y, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 1, w.x >> 16);
            my_idx += kThreads;
          }
          if (__hge(b.x, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 2, w.y);
            my_idx += kThreads;
          }
          if (__hge(b.y, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 3, w.y >> 16);
            my_idx += kThreads;
          }
          drain_if_needed();
        }
        if (__hge(__hmax(mcd.x, mcd.y), bf_thresh)) {
          if (__hge(c.x, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 4, w.z);
            my_idx += kThreads;
          }
          if (__hge(c.y, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 5, w.z >> 16);
            my_idx += kThreads;
          }
          if (__hge(d.x, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 6, w.w);
            my_idx += kThreads;
          }
          if (__hge(d.y, bf_thresh)) {
            cand[my_idx] = make_uint2(base_col + 7, w.w >> 16);
            my_idx += kThreads;
          }
          drain_if_needed();
        }
      }
    }
    const __mt_bfloat162 acc_s = __hadd2(acc0, acc1);
    if (is_nan_key(raw_bits(acc_s.x)) || is_nan_key(raw_bits(acc_s.y))) {
      uint32_t exact_max_abs = 0u;
      for (int v = tid; v < nvec; v += kThreads) {
        const uint4 w = __ldg(vp + v);
        exact_max_abs = u32_max(exact_max_abs, w.x & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, (w.x >> 16) & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, w.y & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, (w.y >> 16) & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, w.z & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, (w.z >> 16) & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, w.w & 0x7FFFu);
        exact_max_abs = u32_max(exact_max_abs, (w.w >> 16) & 0x7FFFu);
      }
      if (exact_max_abs > 0x7F80u) atomicAdd(nan_count, 1);
    }
  } else {
    auto process_half_gen = [&](uint32_t raw32, int col) {
      const uint16_t raw = static_cast<uint16_t>(raw32);
      scalar_max_abs = u32_max(scalar_max_abs, raw32 & 0x7FFFu);
      const uint16_t key = ordered_key_from_bits(raw);
      if (key >= sample_pivot) store_slow(col, raw);
    };
    for (int v = tid; v < nvec; v += kThreads) {
      const uint4 w = __ldg(vp + v);
      const int base_col = head_i + (v << 3);
      process_half_gen(w.x & 0xFFFFu, base_col + 0);
      process_half_gen(w.x >> 16, base_col + 1);
      process_half_gen(w.y & 0xFFFFu, base_col + 2);
      process_half_gen(w.y >> 16, base_col + 3);
      process_half_gen(w.z & 0xFFFFu, base_col + 4);
      process_half_gen(w.z >> 16, base_col + 5);
      process_half_gen(w.w & 0xFFFFu, base_col + 6);
      process_half_gen(w.w >> 16, base_col + 7);
    }
  }

  for (int i = tail_start + tid; i < row_w; i += kThreads) {
    const uint16_t raw = raw_bits(row[i]);
    scalar_max_abs = u32_max(scalar_max_abs, raw & 0x7FFFu);
    const uint16_t key = ordered_key_from_bits(raw);
    if (key >= sample_pivot) store_slow(i, raw);
  }
  if (scalar_max_abs > 0x7F80u) atomicAdd(nan_count, 1);
  return (my_idx - tid) / kThreads;
}

template <int kThreads, int kPrivSlots, int kOverflowCap, typename OutIndexT>
__global__ __launch_bounds__(
    kThreads,
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
    kThreads >= 1024 ? 2 : (kThreads >= 512 ? 4 : 8)
#else
    kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : 4)
#endif
)
void topk_bf16_sample_survivor_gen_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    __mt_bfloat16* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill,
    __mt_bfloat16 value_fill, int topk, bool return_value,
    const int* __restrict__ begin_ptr = nullptr) {
#if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ < 320
  if (threadIdx.x == 0) {
    output[static_cast<int64_t>(blockIdx.x) * output_stride] =
        static_cast<OutIndexT>(kSampleFallbackSentinel);
  }
  return;
#else
  constexpr int kHistCopies = 4;
  constexpr int kDeltaBins = 512;
  constexpr int kStep3Copies = 2;
  constexpr int kPrivTotal = kPrivSlots * kThreads;
  constexpr int kCandCap = kPrivTotal + kOverflowCap;
  static_assert(kPrivSlots >= 6, "invalid private/overflow SMEM partition");
  __shared__ uint2 cand[kCandCap];
  __shared__ int hist[kDeltaBins * kStep3Copies];
  __shared__ int warp_sums[32];
  __shared__ int s_piv_hi;
  __shared__ int s_piv_lo;
  __shared__ int s_rem;
  __shared__ int s_cand_count;
  __shared__ int s_overflow_count;
  __shared__ int s_output_count;
  __shared__ int s_nan_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const uint32_t lanes_before = (1u << lane) - 1u;
  const int copy = tid & (kHistCopies - 1);
  const int step3_copy = tid & (kStep3Copies - 1);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const __mt_bfloat16* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  __mt_bfloat16* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;

  if (row_width <= topk) {
    for (int pos = tid; pos < topk; pos += kThreads) {
      if (pos < row_width) {
        store_topk_result(indices, row_values, return_value, pos, pos,
                          row[pos]);
      } else {
        indices[pos] = idx_fill;
        if (return_value) row_values[pos] = value_fill;
      }
    }
    return;
  }

  if (row_width < static_cast<int64_t>(topk) * 4 || row_width < 8192) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  // Alias sample_keys over cand SMEM (disjoint lifetimes).
  constexpr int kBlockElems = 256;
  const int num_blocks =
      (topk > 512)
          ? ((row_width <= 32768) ? 6 : ((row_width <= 65536) ? 10 : 16))
          : ((row_width <= 32768) ? 4 : ((row_width <= 65536) ? 8 : 12));
  const int S = num_blocks * kBlockElems;
  const int target_full =
      (topk <= 512)
          ? (topk + 768 > topk * 2 ? topk + 768 : topk * 2)
          : ((row_width <= 32768) ? (topk + 1024) : (topk + 1408));
  int sample_wanted = static_cast<int>(
      (static_cast<int64_t>(target_full) * S + row_width - 1) / row_width);
  if (sample_wanted < 1) sample_wanted = 1;
  if (sample_wanted > S) sample_wanted = S;

  uint16_t* sample_keys = reinterpret_cast<uint16_t*>(cand);
  for (int b = tid; b < 256 * kHistCopies; b += kThreads) hist[b] = 0;
  __syncthreads();
  {
    const int64_t head = align_head_elems<8>(row, row_width);
    const uint4* vp = reinterpret_cast<const uint4*>(row + head);
    const int64_t nvec = (row_width - head) >> 3;
    constexpr int block_vecs = kBlockElems >> 3;
    const int total_vecs = S >> 3;
    const int64_t span_vecs = nvec - block_vecs;
    uint4* sk_vec = reinterpret_cast<uint4*>(sample_keys);
    for (int vi = tid; vi < total_vecs; vi += kThreads) {
      const int g = vi >> 5;
      const int lv = vi & 31;
      const int64_t bstart = (static_cast<int64_t>(g) * span_vecs) / (num_blocks - 1);
      const uint4 w = __ldg(vp + bstart + lv);
      const uint32_t k0 = ordered_key_from_bits(static_cast<uint16_t>(w.x & 0xFFFFu));
      const uint32_t k1 = ordered_key_from_bits(static_cast<uint16_t>(w.x >> 16));
      const uint32_t k2 = ordered_key_from_bits(static_cast<uint16_t>(w.y & 0xFFFFu));
      const uint32_t k3 = ordered_key_from_bits(static_cast<uint16_t>(w.y >> 16));
      const uint32_t k4 = ordered_key_from_bits(static_cast<uint16_t>(w.z & 0xFFFFu));
      const uint32_t k5 = ordered_key_from_bits(static_cast<uint16_t>(w.z >> 16));
      const uint32_t k6 = ordered_key_from_bits(static_cast<uint16_t>(w.w & 0xFFFFu));
      const uint32_t k7 = ordered_key_from_bits(static_cast<uint16_t>(w.w >> 16));
      sk_vec[vi] = make_uint4(k0 | (k1 << 16), k2 | (k3 << 16),
                              k4 | (k5 << 16), k6 | (k7 << 16));
      atomicAdd(&hist[(k0 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k1 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k2 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k3 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k4 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k5 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k6 >> 8) * kHistCopies + copy], 1);
      atomicAdd(&hist[(k7 >> 8) * kHistCopies + copy], 1);
    }
  }
  __syncthreads();
  collapse_hist_copies<kHistCopies>(hist, tid);
  warp_select(hist, sample_wanted, &s_piv_hi, &s_rem);
  __syncthreads();

  uint16_t sample_pivot;
  const uint16_t shi = static_cast<uint16_t>(s_piv_hi);
  if (s_rem == 0) {
    sample_pivot =
        (shi < 0xFFu) ? static_cast<uint16_t>((shi + 1u) << 8) : 0xFF00u;
  } else {
    for (int b = tid; b < 256 * kHistCopies; b += kThreads) hist[b] = 0;
    __syncthreads();
    for (int i = tid; i < S; i += kThreads) {
      const uint16_t key = sample_keys[i];
      if ((key >> 8) == shi)
        atomicAdd(&hist[(key & 0xFFu) * kHistCopies + copy], 1);
    }
    __syncthreads();
    collapse_hist_copies<kHistCopies>(hist, tid);
    warp_select(hist, s_rem, &s_piv_lo, &s_rem);
    __syncthreads();
    sample_pivot =
        static_cast<uint16_t>((shi << 8) | static_cast<uint16_t>(s_piv_lo));
  }

  if (tid == 0) {
    s_cand_count = 0;
    s_overflow_count = 0;
    s_nan_count = 0;
  }
  __syncthreads();
  int my_n = 0;
  if (sample_pivot >= 0x8080u) {
    my_n = scan_bf16_survivors_v6<true, kThreads, kPrivSlots, kOverflowCap>(
        row, row_width, sample_pivot, cand, &s_overflow_count, &s_nan_count);
  } else {
    my_n = scan_bf16_survivors_v6<false, kThreads, kPrivSlots, kOverflowCap>(
        row, row_width, sample_pivot, cand, &s_overflow_count, &s_nan_count);
  }
  int wsum = my_n;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
  if (lane == 0) atomicAdd(&s_cand_count, wsum);
  __syncthreads();

  if (s_nan_count > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }

  const int overflow_n = s_overflow_count;
  const int total_cand = s_cand_count + overflow_n;
  if (total_cand < topk || overflow_n > kOverflowCap) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  for (int b = tid; b < kDeltaBins * kStep3Copies; b += kThreads) hist[b] = 0;
  if (tid == 0) s_output_count = 0;
  __syncthreads();
  for (int j = 0; j < my_n; ++j) {
    const uint16_t raw = static_cast<uint16_t>(cand[j * kThreads + tid].y);
    const uint32_t d16 = static_cast<uint32_t>(ordered_key_from_bits(raw)) -
                         static_cast<uint32_t>(sample_pivot);
    const uint32_t bin = d16 < static_cast<uint32_t>(kDeltaBins - 1)
                             ? d16
                             : static_cast<uint32_t>(kDeltaBins - 1);
    atomicAdd(&hist[bin * kStep3Copies + step3_copy], 1);
  }
  for (int i = tid; i < overflow_n; i += kThreads) {
    const uint16_t raw = static_cast<uint16_t>(cand[kPrivTotal + i].y);
    const uint32_t d16 = static_cast<uint32_t>(ordered_key_from_bits(raw)) -
                         static_cast<uint32_t>(sample_pivot);
    const uint32_t bin = d16 < static_cast<uint32_t>(kDeltaBins - 1)
                             ? d16
                             : static_cast<uint32_t>(kDeltaBins - 1);
    atomicAdd(&hist[bin * kStep3Copies + step3_copy], 1);
  }
  __syncthreads();
  {
    constexpr int kBinsPerT = (kDeltaBins + kThreads - 1) / kThreads;
    int sums[kBinsPerT];
#pragma unroll
    for (int u = 0; u < kBinsPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kDeltaBins)
        sums[u] = hist[b * kStep3Copies] + hist[b * kStep3Copies + 1];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kBinsPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kDeltaBins) hist[b] = sums[u];
    }
    __syncthreads();
  }
  sample_scan_bins<kThreads, kDeltaBins>(hist, topk, &s_piv_lo, &s_rem,
                                         warp_sums);
  const uint32_t piv_d16 = static_cast<uint32_t>(s_piv_lo);
  const int final_rem = s_rem;
  if (piv_d16 == static_cast<uint32_t>(kDeltaBins - 1) && final_rem > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }
  const uint16_t pivot_key =
      static_cast<uint16_t>(static_cast<uint32_t>(sample_pivot) + piv_d16);

  auto emit_step = [&](bool valid, int slot_idx) {
    const uint2 item = valid ? cand[slot_idx] : make_uint2(0u, 0u);
    const uint16_t raw = static_cast<uint16_t>(item.y);
    const uint16_t key = valid ? ordered_key_from_bits(raw) : 0u;
    const bool is_gt = valid && (key > pivot_key);
    const bool is_eq = valid && (final_rem > 0) && (key == pivot_key);
    const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
    if (gt_mask != 0u) {
      const int pos = warp_reserve(&s_output_count, gt_mask, lanes_before);
      if (is_gt && pos < topk) {
        indices[pos] = static_cast<OutIndexT>(item.x);
        if (return_value) row_values[pos] = __ushort_as_bfloat16(raw);
      }
    }
    if (final_rem > 0) {
      const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
      if (eq_mask != 0u) {
        int base_prev = 0;
        if (lane == 0) base_prev = atomicAdd(&s_rem, -__popc(eq_mask));
        base_prev = __shfl_sync(0xFFFFFFFFu, base_prev, 0);
        const int prev = base_prev - __popc(eq_mask & lanes_before);
        if (is_eq && prev > 0) {
          const int out_pos = topk - prev;
          indices[out_pos] = static_cast<OutIndexT>(item.x);
          if (return_value) row_values[out_pos] = __ushort_as_bfloat16(raw);
        }
      }
    }
  };

  int warp_max_n = my_n;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int other = __shfl_xor_sync(0xFFFFFFFFu, warp_max_n, off);
    if (other > warp_max_n) warp_max_n = other;
  }
  for (int j = 0; j < warp_max_n; ++j) {
    const bool valid = j < my_n;
    emit_step(valid, j * kThreads + tid);
  }
  if (overflow_n > 0) {
    const int aligned_ov = ((overflow_n + kThreads - 1) / kThreads) * kThreads;
    for (int base = 0; base < aligned_ov; base += kThreads) {
      const int i = base + tid;
      emit_step(i < overflow_n, kPrivTotal + i);
    }
  }
#endif
}

template <typename OutIndexT>
void launch_topk_bf16_typed(
    const __mt_bfloat16* input_ptr, OutIndexT* output_ptr, int rows,
    int64_t width, int64_t input_stride, int64_t output_stride,
    __mt_bfloat16* values, int64_t value_stride, const int* end_ptr,
    OutIndexT idx_fill, __mt_bfloat16 value_fill, int topk,
    bool return_value, bool abort_when_nan_found, int num_sms,
    int max_threads_per_sm, bool is_mp32_plus, musaStream_t stream,
    const int* begin_ptr = nullptr) {
  const bool use_short = rows <= 8 && width <= 2048 && topk <= 1024 &&
      topk <= width && begin_ptr == nullptr && end_ptr == nullptr &&
      input_stride == width && values == nullptr && !return_value &&
      !abort_when_nan_found;
  if (use_short) {
    topk_bf16_short_kernel<OutIndexT><<<rows, 256, 0, stream>>>(
        input_ptr, output_ptr, static_cast<int>(width), input_stride,
        output_stride, topk, abort_when_nan_found);
    return;
  }
  const int threads =
      select_threads(rows, width, num_sms, max_threads_per_sm, is_mp32_plus);
  if (is_mp32_plus && topk <= 2048 && width >= 16384 &&
      width >= static_cast<int64_t>(topk) * 4) {
    const int safe_sms = num_sms > 0 ? num_sms : 1;
    if (topk <= 512) {
      if (rows <= 2 * safe_sms)
        topk_bf16_sample_survivor_gen_kernel<1024, 7, 1024, OutIndexT>
            <<<rows, 1024, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, end_ptr, idx_fill, value_fill, topk,
                return_value, begin_ptr);
      else if (rows > 4 * safe_sms && width <= 32768)
        topk_bf16_sample_survivor_gen_kernel<256, 11, 512, OutIndexT>
            <<<rows, 256, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, end_ptr, idx_fill, value_fill, topk,
                return_value, begin_ptr);
      else
        topk_bf16_sample_survivor_gen_kernel<512, 11, 512, OutIndexT>
            <<<rows, 512, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, end_ptr, idx_fill, value_fill, topk,
                return_value, begin_ptr);
    } else {
      if (rows <= 2 * safe_sms)
        topk_bf16_sample_survivor_gen_kernel<1024, 10, 2048, OutIndexT>
            <<<rows, 1024, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, end_ptr, idx_fill, value_fill, topk,
                return_value, begin_ptr);
      else
        topk_bf16_sample_survivor_gen_kernel<512, 13, 768, OutIndexT>
            <<<rows, 512, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, end_ptr, idx_fill, value_fill, topk,
                return_value, begin_ptr);
    }
    topk_bf16_compact12_kernel<256, 1024, OutIndexT, true>
        <<<rows, 256, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
    return;
  }
  const bool use_sample_survivor =
      rows >= 512 && width >= 65536 && topk == 512 && begin_ptr == nullptr &&
      end_ptr == nullptr && input_stride == width;
  if (use_sample_survivor) {
    const bool sample_threads_1024 = rows < 2048 && width >= 524288;
    if (sample_threads_1024)
      topk_bf16_sample_survivor_kernel<1024, OutIndexT, 2>
          <<<rows, 1024, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride,
              values, value_stride, return_value, 8192, 1536, true);
    else
      topk_bf16_sample_survivor_kernel<512, OutIndexT, 2>
          <<<rows, 512, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride,
              values, value_stride, return_value, 8192, 1536, true);
    topk_bf16_compact12_kernel<256, 1024, OutIndexT, true>
        <<<rows, 256, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
    return;
  }
  const bool use_compact12 =
      (is_mp32_plus && width >= 8192 && rows >= 96 && rows <= 512 &&
       compact12_topk_ok(topk)) ||
      (rows > 8 && width >= 65536 && compact12_topk_ok(topk)) ||
      (rows == 6 && width == 16384 && topk == 512 && begin_ptr == nullptr &&
       end_ptr == nullptr && input_stride == width);
  if (use_compact12) {
    launch_topk_bf16_compact12_typed(
        input_ptr, output_ptr, rows, threads, width, input_stride,
        output_stride, values, value_stride, end_ptr, idx_fill, value_fill,
        topk, return_value, stream, begin_ptr);
    return;
  }
  if (threads == 1024)
    topk_bf16_kernel<1024, OutIndexT><<<rows, 1024, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else if (threads == 512)
    topk_bf16_kernel<512, OutIndexT><<<rows, 512, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else if (threads == 256)
    topk_bf16_kernel<256, OutIndexT><<<rows, 256, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else
    topk_bf16_kernel<128, OutIndexT><<<rows, 128, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
}

union F32Bits {
  float value;
  uint32_t bits;
};

__device__ __forceinline__ uint32_t raw_bits(float value) {
  F32Bits converted;
  converted.value = value;
  return converted.bits;
}

__device__ __forceinline__ uint32_t ordered_key_from_bits(uint32_t bits) {
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t ordered_key(float value) {
  return ordered_key_from_bits(raw_bits(value));
}

__device__ __forceinline__ float value_from_ordered_key(uint32_t key) {
  F32Bits converted;
  converted.bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
  return converted.value;
}

__device__ __forceinline__ bool is_nan_key(uint32_t bits) {
  return (bits & 0x7F800000u) == 0x7F800000u &&
         (bits & 0x007FFFFFu) != 0;
}

__device__ __forceinline__ bool is_nan_ordered_key(uint32_t key) {
  return key > 0xff800000u || key < 0x007fffffu;
}

__device__ __forceinline__ void histogram_fp32_top12(
    float value, int* histogram, int* nan_count) {
  const uint32_t bits = raw_bits(value);
  if (is_nan_key(bits)) atomicAdd(nan_count, 1);
  atomicAdd(&histogram[ordered_key(value) >> 20], 1);
}

template <typename OutIndexT>
__device__ __forceinline__ void compact_fp32_top12(
    float value, int index, OutIndexT* indices, float* row_values,
    bool return_value, int topk, uint32_t pivot12, int* histogram,
    int* output_count, int* candidate_count, int* candidate_indices,
    int candidate_capacity) {
  const uint32_t key = ordered_key(value);
  const uint32_t prefix12 = key >> 20;
  if (prefix12 > pivot12) {
    const int position = atomicAdd(output_count, 1);
    if (position < topk)
      store_topk_result(indices, row_values, return_value, position, index,
                        value);
  } else if (prefix12 == pivot12) {
    atomicAdd(&histogram[(key >> 12) & 0xFFu], 1);
    const int position = atomicAdd(candidate_count, 1);
    if (position < candidate_capacity) candidate_indices[position] = index;
  }
}

template <int kThreads, typename OutIndexT>
__global__ __launch_bounds__(
    kThreads,
    kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : (kThreads >= 256 ? 8 : 12)))
void topk_fp32_kernel(const float* __restrict__ input,
                      OutIndexT* __restrict__ output, int64_t width,
                      int64_t input_stride, int64_t output_stride,
                      float* __restrict__ values, int64_t value_stride,
                      const int* __restrict__ end_ptr, OutIndexT idx_fill,
                      float value_fill, int topk, bool return_value,
                      const int* __restrict__ begin_ptr = nullptr) {
  __shared__ int histogram[kRadix];
  __shared__ int output_count;
  __shared__ int threshold[4];
  __shared__ int remain;
  __shared__ int nan_count;
  constexpr int kCandidateCapacity = 1024;
  __shared__ int candidate_count;
  __shared__ int candidate_indices[kCandidateCapacity];

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const float* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  if (row_width <= topk) {
    if (!return_value && sizeof(OutIndexT) == 4 &&
        ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0u) &&
        ((topk & 3) == 0)) {
      int4* out4 = reinterpret_cast<int4*>(indices);
      const int n4 = topk >> 2;
      const int rw = static_cast<int>(row_width);
      const int fill32 = static_cast<int>(idx_fill);
      for (int v = tid; v < n4; v += kThreads) {
        const int p = v << 2;
        out4[v] = make_int4(
            (p + 0 < rw) ? (p + 0) : fill32,
            (p + 1 < rw) ? (p + 1) : fill32,
            (p + 2 < rw) ? (p + 2) : fill32,
            (p + 3 < rw) ? (p + 3) : fill32);
      }
      return;
    }
    for (int position = tid; position < topk; position += kThreads) {
      if (position < row_width) {
        indices[position] = static_cast<OutIndexT>(position);
        if (return_value) row_values[position] = row[position];
      } else {
        indices[position] = idx_fill;
        if (return_value) row_values[position] = value_fill;
      }
    }
    return;
  }
  for (int bin = tid; bin < kRadix; bin += kThreads) histogram[bin] = 0;
  if (tid == 0) {
    output_count = 0;
    threshold[0] = threshold[1] = threshold[2] = threshold[3] = 0;
    remain = topk;
    nan_count = 0;
    candidate_count = 0;
  }
  __syncthreads();

  for (int64_t index = tid; index < row_width; index += kThreads) {
    const float value = row[index];
    const uint32_t bits = raw_bits(value);
    if (is_nan_key(bits)) atomicAdd(&nan_count, 1);
    atomicAdd(&histogram[(ordered_key(value) >> 24) & 0xFF], 1);
  }
  __syncthreads();
  warp_select(histogram, topk, &threshold[3], &remain);
  __syncthreads();

  for (int64_t index = tid; index < row_width; index += kThreads) {
    const float value = row[index];
    const uint32_t key = ordered_key(value);
    const int b3 = (key >> 24) & 0xFF;
    if (b3 == threshold[3])
      atomicAdd(&histogram[(key >> 16) & 0xFF], 1);
  }
  __syncthreads();
  warp_select(histogram, remain, &threshold[2], &remain);
  __syncthreads();

  const uint32_t pivot_hi16 =
      (static_cast<uint32_t>(threshold[3]) << 8) |
      static_cast<uint32_t>(threshold[2]);
  for (int64_t index = tid; index < row_width; index += kThreads) {
    const float value = row[index];
    const uint32_t key = ordered_key(value);
    const uint32_t key_hi16 = key >> 16;
    if (key_hi16 > pivot_hi16) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          value);
    } else if (key_hi16 == pivot_hi16) {
      atomicAdd(&histogram[(key >> 8) & 0xFF], 1);
      const int position = atomicAdd(&candidate_count, 1);
      if (position < kCandidateCapacity)
        candidate_indices[position] = static_cast<int>(index);
    }
  }
  __syncthreads();
  warp_select(histogram, remain, &threshold[1], &remain);
  __syncthreads();

  if (candidate_count <= kCandidateCapacity) {
    for (int position = tid; position < candidate_count;
         position += kThreads) {
      const int index = candidate_indices[position];
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      const uint32_t byte1 = (key >> 8) & 0xFFu;
      if (byte1 > static_cast<uint32_t>(threshold[1])) {
        const int output_position = atomicAdd(&output_count, 1);
        if (output_position < topk)
          store_topk_result(indices, row_values, return_value,
                            output_position, index, value);
      } else if (byte1 == static_cast<uint32_t>(threshold[1])) {
        atomicAdd(&histogram[key & 0xFFu], 1);
      }
    }
    __syncthreads();
    warp_select(histogram, remain, &threshold[0], &remain);
    __syncthreads();

    for (int position = tid; position < candidate_count;
         position += kThreads) {
      const int index = candidate_indices[position];
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      if (((key >> 8) & 0xFFu) !=
          static_cast<uint32_t>(threshold[1]))
        continue;
      const uint32_t byte0 = key & 0xFFu;
      if (byte0 > static_cast<uint32_t>(threshold[0])) {
        const int output_position = atomicAdd(&output_count, 1);
        if (output_position < topk)
          store_topk_result(indices, row_values, return_value,
                            output_position, index, value);
      } else if (byte0 == static_cast<uint32_t>(threshold[0])) {
        const int previous = atomicAdd(&remain, -1);
        if (previous > 0)
          store_topk_result(indices, row_values, return_value,
                            topk - previous, index, value);
      }
    }
    __syncthreads();
    if (tid == 0 && nan_count > 0)
      indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }

  for (int64_t index = tid; index < row_width; index += kThreads) {
    const float value = row[index];
    const uint32_t key = ordered_key(value);
    if ((key >> 16) != pivot_hi16) continue;
    const uint32_t byte1 = (key >> 8) & 0xFFu;
    if (byte1 > static_cast<uint32_t>(threshold[1])) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          value);
    } else if (byte1 == static_cast<uint32_t>(threshold[1])) {
      atomicAdd(&histogram[key & 0xFF], 1);
    }
  }
  __syncthreads();
  warp_select(histogram, remain, &threshold[0], &remain);
  __syncthreads();

  for (int64_t index = tid; index < row_width; index += kThreads) {
    const float value = row[index];
    const uint32_t key = ordered_key(value);
    if ((key >> 8) !=
        ((pivot_hi16 << 8) | static_cast<uint32_t>(threshold[1])))
      continue;
    const uint32_t byte0 = key & 0xFFu;
    if (byte0 > static_cast<uint32_t>(threshold[0])) {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          value);
    } else if (byte0 == static_cast<uint32_t>(threshold[0])) {
      const int previous = atomicAdd(&remain, -1);
      if (previous > 0)
        store_topk_result(indices, row_values, return_value, topk - previous,
                          index, value);
    }
  }
  __syncthreads();
  if (tid == 0 && nan_count > 0)
    indices[0] = static_cast<OutIndexT>(kNanSentinel);
}

constexpr int kValueSortFastMax = 1024;
constexpr int kFusedSortMax = 1024;
constexpr int kValueSortBuckets = 256;
constexpr int kValueSortMaxBucket = 32;
constexpr int kValueSortScratchInts =
    3 * kValueSortFastMax + 3 * kValueSortBuckets + 4;
template <typename OutIndexT>
__device__ __forceinline__ void sort_selected_row_by_value(
    OutIndexT* __restrict__ indices, float* __restrict__ row_values,
    int valid_count, int topk, int* __restrict__ scratch);

template <typename OutIndexT, bool kParallelPrefix>
__device__ __forceinline__ void sort_selected_row_by_value_impl(
    OutIndexT* __restrict__ indices, float* __restrict__ row_values,
    int valid_count, int topk, int* __restrict__ scratch);

template <int kByte>
__device__ __forceinline__ bool fp32_sample_prefix_matches(
    uint32_t key, const int* thresholds) {
  if constexpr (kByte == 3) {
    return true;
  } else if constexpr (kByte == 2) {
    return (key >> 24) == static_cast<uint32_t>(thresholds[3]);
  } else if constexpr (kByte == 1) {
    const uint32_t prefix =
        (static_cast<uint32_t>(thresholds[3]) << 8) |
        static_cast<uint32_t>(thresholds[2]);
    return (key >> 16) == prefix;
  } else {
    const uint32_t prefix =
        (static_cast<uint32_t>(thresholds[3]) << 16) |
        (static_cast<uint32_t>(thresholds[2]) << 8) |
        static_cast<uint32_t>(thresholds[1]);
    return (key >> 8) == prefix;
  }
}

constexpr int kFp32SampleHistCopies = 4;

template <int kByte, bool kCheckNan, typename ElemT = float, int kHistCopies = 1>
__device__ __forceinline__ void fp32_sample_radix_pass(
    const ElemT* values, int count, int* histogram, int* thresholds,
    int* remain, int* nan_count, int first_wanted) {
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  if constexpr (kHistCopies > 1) {
    for (int bin = tid; bin < 256 * kHistCopies; bin += threads)
      histogram[bin] = 0;
    __syncthreads();
  } else if constexpr (kByte == 3) {
    for (int bin = tid; bin < 256; bin += threads) histogram[bin] = 0;
    __syncthreads();
  }
  const int copy = (kHistCopies > 1) ? (tid & (kHistCopies - 1)) : 0;
  if constexpr (std::is_same_v<ElemT, float>) {
    const int aligned_count = count & ~3;
    if ((reinterpret_cast<uintptr_t>(values) & uintptr_t{15}) == 0) {
      for (int position = tid * 4; position < aligned_count;
           position += threads * 4) {
        const Floatx4 v = load_floatx4(values + position);
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const uint32_t bits = raw_bits(v.values[item]);
          if constexpr (kCheckNan && kByte == 3) {
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) atomicAdd(nan_count, 1);
          }
          const uint32_t key = ordered_key_from_bits(bits);
          if (fp32_sample_prefix_matches<kByte>(key, thresholds)) {
            const uint32_t b = (key >> (8 * kByte)) & 0xFFu;
            atomicAdd(&histogram[b * kHistCopies + copy], 1);
          }
        }
      }
      for (int position = aligned_count + tid; position < count;
           position += threads) {
        const uint32_t bits = raw_bits(values[position]);
        if constexpr (kCheckNan && kByte == 3) {
          if ((bits & 0x7FFFFFFFu) > 0x7F800000u) atomicAdd(nan_count, 1);
        }
        const uint32_t key = ordered_key_from_bits(bits);
        if (fp32_sample_prefix_matches<kByte>(key, thresholds)) {
          const uint32_t b = (key >> (8 * kByte)) & 0xFFu;
          atomicAdd(&histogram[b * kHistCopies + copy], 1);
        }
      }
    } else {
      for (int position = tid; position < count; position += threads) {
        const uint32_t bits = raw_bits(values[position]);
        if constexpr (kCheckNan && kByte == 3) {
          if ((bits & 0x7FFFFFFFu) > 0x7F800000u) atomicAdd(nan_count, 1);
        }
        const uint32_t key = ordered_key_from_bits(bits);
        if (fp32_sample_prefix_matches<kByte>(key, thresholds)) {
          const uint32_t b = (key >> (8 * kByte)) & 0xFFu;
          atomicAdd(&histogram[b * kHistCopies + copy], 1);
        }
      }
    }
  } else {
    for (int position = tid; position < count; position += threads) {
      const uint32_t key = values[position];
      if constexpr (kCheckNan && kByte == 3) {
        if (is_nan_ordered_key(key)) atomicAdd(nan_count, 1);
      }
      if (fp32_sample_prefix_matches<kByte>(key, thresholds)) {
        const uint32_t b = (key >> (8 * kByte)) & 0xFFu;
        atomicAdd(&histogram[b * kHistCopies + copy], 1);
      }
    }
  }
  __syncthreads();
  if constexpr (kHistCopies > 1) {
    collapse_hist_copies<kHistCopies>(histogram, tid);
  }
  const int wanted = kByte == 3 ? first_wanted : *remain;
  warp_select(histogram, wanted, thresholds + kByte, remain);
  __syncthreads();
}

template <bool kPositivePivot>
__device__ __forceinline__ void collect_fp32_sample_candidate(
    float value, int index, uint32_t sample_pivot, float* candidate_values,
    int* candidate_indices, int* candidate_count, int candidate_capacity,
    int* nan_count) {
  const uint32_t bits = raw_bits(value);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) atomicAdd(nan_count, 1);
  bool selected;
  if constexpr (kPositivePivot) {
    selected = (bits & 0x80000000u) == 0 && bits >= sample_pivot;
  } else {
    selected = ordered_key_from_bits(bits) >= sample_pivot;
  }
  if (selected) {
    const int position = atomicAdd(candidate_count, 1);
    if (position < candidate_capacity) {
      candidate_values[position] = value;
      candidate_indices[position] = index;
    }
  }
}

template <bool kPositivePivot, int kThreads, int kScanVectors = 2>
__device__ __forceinline__ void scan_fp32_sample_candidates(
    const float* __restrict__ row, int64_t width, uint32_t sample_pivot,
    float* __restrict__ candidate_values, int* __restrict__ candidate_indices,
    int* candidate_count, int candidate_capacity, int* nan_count) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kVectorElements = 4;
  constexpr int64_t kIterationElements =
      static_cast<int64_t>(kThreads) * kVectorElements * kScanVectors;
  const int64_t aligned_width = width / kIterationElements * kIterationElements;
  const bool row_is_aligned =
      (reinterpret_cast<uintptr_t>(row) & uintptr_t{15}) == 0;
  if (row_is_aligned) {
    for (int64_t tile_base = 0; tile_base < aligned_width;
         tile_base += kIterationElements) {
      const int64_t index =
          tile_base + static_cast<int64_t>(tid) * kVectorElements;
      Floatx4 vectors[kScanVectors];
#pragma unroll
      for (int vector = 0; vector < kScanVectors; ++vector)
        vectors[vector] = load_floatx4(
            row + index + static_cast<int64_t>(vector) * kThreads *
                              kVectorElements);
#pragma unroll
      for (int item = 0; item < 4; ++item)
#pragma unroll
        for (int vector = 0; vector < kScanVectors; ++vector) {
          const int64_t vector_index =
              index + static_cast<int64_t>(vector) * kThreads *
                          kVectorElements;
          collect_fp32_sample_candidate<kPositivePivot>(
              vectors[vector].values[item],
              static_cast<int>(vector_index) + item, sample_pivot,
              candidate_values, candidate_indices, candidate_count,
              candidate_capacity, nan_count);
        }
    }
    for (int64_t index = aligned_width + tid; index < width; index += kThreads)
      collect_fp32_sample_candidate<kPositivePivot>(
          row[index], static_cast<int>(index), sample_pivot, candidate_values,
          candidate_indices, candidate_count, candidate_capacity, nan_count);
  } else {
    for (int64_t index = tid; index < width; index += kThreads)
      collect_fp32_sample_candidate<kPositivePivot>(
          row[index], static_cast<int>(index), sample_pivot, candidate_values,
          candidate_indices, candidate_count, candidate_capacity, nan_count);
  }
}

template <int kThreads, typename OutIndexT, bool kSortByValue>
__global__ __launch_bounds__(
    kThreads, kThreads >= 1024 ? 2 : (kThreads >= 512 ? 4 : 4))
void topk_fp32_sample_survivor_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride, bool return_value) {
  constexpr int kSampleElements = 8192;
  constexpr int kCandidateCapacity = 3072;
  constexpr int kCandidateTarget = 1536;

  union SampleStorage {
    struct Selection {
      float values[kCandidateCapacity];
      int indices[kCandidateCapacity];
      int histogram[256 * kFp32SampleHistCopies];
    } selection;
    int sort_scratch[4096];
  };
  __shared__ SampleStorage sample_storage;
  __shared__ int thresholds[4];
  __shared__ int candidate_count;
  __shared__ int output_count;
  __shared__ int remain;
  __shared__ int nan_count;
  float* candidate_values = sample_storage.selection.values;
  int* candidate_indices = sample_storage.selection.indices;
  int* histogram = sample_storage.selection.histogram;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  const float* row = input + static_cast<int64_t>(row_index) * input_stride;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  const int sample_count = static_cast<int>(
      width < kSampleElements ? width : kSampleElements);
  if (tid == 0) {
    remain = static_cast<int>(
        (static_cast<int64_t>(kCandidateTarget) * sample_count + width - 1) /
        width);
    if (remain < 1) remain = 1;
    if (remain > sample_count) remain = sample_count;
    nan_count = 0;
  }
  __syncthreads();
  const int sample_wanted = remain;
  fp32_sample_radix_pass<3, true, float, kFp32SampleHistCopies>(
      row, sample_count, histogram, thresholds, &remain, &nan_count,
      sample_wanted);
  fp32_sample_radix_pass<2, false, float, kFp32SampleHistCopies>(
      row, sample_count, histogram, thresholds, &remain, &nan_count,
      sample_wanted);
  const uint32_t sample_pivot =
      (static_cast<uint32_t>(thresholds[3]) << 24) |
      (static_cast<uint32_t>(thresholds[2]) << 16);

  if (tid == 0) candidate_count = 0;
  __syncthreads();
  if ((sample_pivot & 0x80000000u) != 0)
    scan_fp32_sample_candidates<true, kThreads, 2>(
        row, width, sample_pivot & 0x7FFFFFFFu, candidate_values,
        candidate_indices, &candidate_count, kCandidateCapacity, &nan_count);
  else
    scan_fp32_sample_candidates<false, kThreads, 2>(
        row, width, sample_pivot, candidate_values, candidate_indices,
        &candidate_count, kCandidateCapacity, &nan_count);
  __syncthreads();

  if (candidate_count < 512 || candidate_count > kCandidateCapacity) {
    if (tid == 0)
      indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  if (tid == 0) remain = 512;
  __syncthreads();
  fp32_sample_radix_pass<3, false, float, kFp32SampleHistCopies>(
      candidate_values, candidate_count, histogram, thresholds, &remain,
      &nan_count, 512);
  fp32_sample_radix_pass<2, false, float, kFp32SampleHistCopies>(
      candidate_values, candidate_count, histogram, thresholds, &remain,
      &nan_count, 512);
  fp32_sample_radix_pass<1, false, float, kFp32SampleHistCopies>(
      candidate_values, candidate_count, histogram, thresholds, &remain,
      &nan_count, 512);
  fp32_sample_radix_pass<0, false, float, kFp32SampleHistCopies>(
      candidate_values, candidate_count, histogram, thresholds, &remain,
      &nan_count, 512);
  const uint32_t pivot_key =
      (static_cast<uint32_t>(thresholds[3]) << 24) |
      (static_cast<uint32_t>(thresholds[2]) << 16) |
      (static_cast<uint32_t>(thresholds[1]) << 8) |
      static_cast<uint32_t>(thresholds[0]);
  if (tid == 0) output_count = 0;
  __syncthreads();
  for (int position = tid; position < candidate_count;
       position += kThreads) {
    const float value = candidate_values[position];
    const uint32_t key = ordered_key(value);
    if (key > pivot_key) {
      const int output_position = atomicAdd(&output_count, 1);
      if (output_position < 512)
        store_topk_result(
            indices, row_values, return_value, output_position,
            candidate_indices[position], value);
    } else if (key == pivot_key) {
      const int previous = atomicAdd(&remain, -1);
      if (previous > 0)
        store_topk_result(
            indices, row_values, return_value, 512 - previous,
            candidate_indices[position], value);
    }
  }
  __syncthreads();
  if (tid == 0 && nan_count > 0)
    indices[0] = static_cast<OutIndexT>(kNanSentinel);
  if constexpr (kSortByValue) {
    __syncthreads();
    if (indices[0] != static_cast<OutIndexT>(kNanSentinel))
      sort_selected_row_by_value_impl<OutIndexT, true>(
          indices, row_values, 512, 512, sample_storage.sort_scratch);
  }
}

template <int kThreads, int kBitWords, int kChunk, typename OutIndexT>
__device__ __forceinline__ void emit_bitset_sorted_indices_staged(
    const uint32_t* __restrict__ s_bits, int* __restrict__ warp_totals,
    uint32_t* __restrict__ s_out, OutIndexT* __restrict__ indices,
    int num_words, int expected_count);

template <int kThreads, int kCandidateCapacity, int kBitWords,
          typename OutIndexT, bool kSortByValue, bool kSampleFallbackOnly,
          bool kParallelValuePrefix>
__device__ __forceinline__ void topk_fp32_compact12_impl(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill, float value_fill,
    int topk, bool return_value, uint32_t* s_bits, int* warp_totals,
    const int* __restrict__ begin_ptr = nullptr) {
  static_assert(!kParallelValuePrefix || kThreads >= kValueSortBuckets,
                "parallel value prefix requires at least one thread per bucket");
  static_assert(
      kBitWords == 0 ||
          (!kSortByValue && !kSampleFallbackOnly && !kParallelValuePrefix),
      "fused bitset path requires indices-only unsorted-value mode");
  constexpr int kRadix12 = 4096;
  constexpr bool kFusedBitset = (kBitWords > 0);
  __shared__ int histogram[kRadix12];
  __shared__ int candidate_indices[kCandidateCapacity];
  __shared__ int group_sums[256];
  __shared__ int output_count;
  __shared__ int candidate_count;
  __shared__ int threshold12;
  __shared__ int threshold20;
  __shared__ int threshold28;
  __shared__ int threshold32;
  __shared__ int remain;
  __shared__ int nan_count;
  __shared__ int group_threshold;
  __shared__ int group_remain;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const float* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  if constexpr (kSampleFallbackOnly) {
    if (indices[0] != static_cast<OutIndexT>(kSampleFallbackSentinel)) return;
  }
  if (row_width <= topk) {
    for (int position = tid; position < topk; position += kThreads) {
      if constexpr (kFusedBitset) {
        indices[position] = (position < row_width)
                                ? static_cast<OutIndexT>(position)
                                : idx_fill;
      } else if (position < row_width) {
        store_topk_result(indices, row_values, return_value, position,
                          position, row[position]);
      } else {
        indices[position] = idx_fill;
        if (return_value) row_values[position] = value_fill;
      }
    }
    if constexpr (kSortByValue) {
      __syncthreads();
      const int valid = static_cast<int>(row_width < topk ? row_width : topk);
      if (valid > 1 && indices[0] != static_cast<OutIndexT>(kNanSentinel)) {
        if constexpr (kParallelValuePrefix)
          sort_selected_row_by_value_impl<OutIndexT, true>(
              indices, row_values, valid, topk, histogram);
        else
          sort_selected_row_by_value<OutIndexT>(
              indices, row_values, valid, topk, histogram);
      }
    }
    return;
  }

  const int num_words =
      kFusedBitset ? ((static_cast<int>(row_width) + 31) >> 5) : 0;
  for (int bin = tid; bin < kRadix12; bin += kThreads) histogram[bin] = 0;
  if constexpr (kFusedBitset) {
    for (int w = tid; w < num_words; w += kThreads) s_bits[w] = 0u;
  }
  if (tid == 0) {
    if constexpr (!kFusedBitset) output_count = 0;
    candidate_count = 0;
    threshold12 = threshold20 = threshold28 = threshold32 = 0;
    remain = topk;
    nan_count = 0;
  }
  __syncthreads();

  const int64_t head = align_head_elems<4>(row, row_width);
  const int head_i = static_cast<int>(head);
  const float* arow = row + head;
  const int64_t nvec = (row_width - head) >> 2;
  const int64_t tail_start = head + (nvec << 2);
  const int64_t wide_width = row_width & ~int64_t{15};
  uint32_t max_abs = 0u;
  for (int64_t index = tid; index < head; index += kThreads) {
    const uint32_t b0 = raw_bits(row[index]);
    max_abs = u32_max(max_abs, b0 & 0x7FFFFFFFu);
    atomicAdd(&histogram[ordered_key_from_bits(b0) >> 20], 1);
  }
  {
    const Floatx4* vp = reinterpret_cast<const Floatx4*>(arow);
    int64_t v = tid;
    for (; v + kThreads < nvec; v += 2 * kThreads) {
      const Floatx4 v0 = vp[v];
      const Floatx4 v1 = vp[v + kThreads];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const uint32_t b0 = raw_bits(v0.values[item]);
        const uint32_t b1 = raw_bits(v1.values[item]);
        max_abs = u32_max(max_abs, u32_max(b0 & 0x7FFFFFFFu, b1 & 0x7FFFFFFFu));
        atomicAdd(&histogram[ordered_key_from_bits(b0) >> 20], 1);
        atomicAdd(&histogram[ordered_key_from_bits(b1) >> 20], 1);
      }
    }
    for (; v < nvec; v += kThreads) {
      const Floatx4 v0 = vp[v];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const uint32_t b0 = raw_bits(v0.values[item]);
        max_abs = u32_max(max_abs, b0 & 0x7FFFFFFFu);
        atomicAdd(&histogram[ordered_key_from_bits(b0) >> 20], 1);
      }
    }
  }
  for (int64_t index = tail_start + tid; index < row_width;
       index += kThreads) {
    const uint32_t b0 = raw_bits(row[index]);
    max_abs = u32_max(max_abs, b0 & 0x7FFFFFFFu);
    atomicAdd(&histogram[ordered_key_from_bits(b0) >> 20], 1);
  }
  if (max_abs > 0x7F800000u) atomicAdd(&nan_count, 1);
  __syncthreads();
  if (nan_count > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }

  block_select_4096(histogram, topk, &threshold12, &remain, group_sums,
                    &group_threshold, &group_remain);
  for (int bin = tid; bin < kRadix12; bin += kThreads) histogram[bin] = 0;
  __syncthreads();

  auto emit_strict = [&](int index, float value) {
    if constexpr (kFusedBitset) {
      atomicOr(&s_bits[index >> 5], 1u << (index & 31));
    } else {
      const int position = atomicAdd(&output_count, 1);
      if (position < topk)
        store_topk_result(indices, row_values, return_value, position, index,
                          value);
    }
  };
  auto emit_tie = [&](int index, float value) {
    const int previous = atomicAdd(&remain, -1);
    if (previous > 0) {
      if constexpr (kFusedBitset) {
        atomicOr(&s_bits[index >> 5], 1u << (index & 31));
      } else {
        store_topk_result(indices, row_values, return_value, topk - previous,
                          index, value);
      }
    }
  };
  auto compact_scalar = [&](float value, int index) {
    if constexpr (kFusedBitset) {
      const uint32_t key = ordered_key(value);
      const uint32_t prefix12 = key >> 20;
      if (prefix12 > static_cast<uint32_t>(threshold12)) {
        emit_strict(index, value);
      } else if (prefix12 == static_cast<uint32_t>(threshold12)) {
        atomicAdd(&histogram[(key >> 12) & 0xFFu], 1);
        const int position = atomicAdd(&candidate_count, 1);
        if (position < kCandidateCapacity) candidate_indices[position] = index;
      }
    } else {
      compact_fp32_top12(
          value, index, indices, row_values, return_value, topk,
          static_cast<uint32_t>(threshold12), histogram, &output_count,
          &candidate_count, candidate_indices, kCandidateCapacity);
    }
  };

  if constexpr (kFusedBitset) {
    const uint32_t p12 = static_cast<uint32_t>(threshold12);
    if (head == 0) {
      for (int64_t index = static_cast<int64_t>(tid) * 16; index < wide_width;
           index += static_cast<int64_t>(kThreads) * 16) {
        const Floatx4 v0 = load_floatx4(row + index);
        const Floatx4 v1 = load_floatx4(row + index + 4);
        const Floatx4 v2 = load_floatx4(row + index + 8);
        const Floatx4 v3 = load_floatx4(row + index + 12);
        uint32_t mask = 0u;
        auto process_vec = [&](const Floatx4& v, int vec_offset) {
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            const uint32_t key = ordered_key(v.values[item]);
            const uint32_t prefix12 = key >> 20;
            const int local_bit = vec_offset + item;
            if (prefix12 > p12) {
              mask |= (1u << local_bit);
            } else if (prefix12 == p12) {
              atomicAdd(&histogram[(key >> 12) & 0xFFu], 1);
              const int position = atomicAdd(&candidate_count, 1);
              if (position < kCandidateCapacity)
                candidate_indices[position] =
                    static_cast<int>(index) + local_bit;
            }
          }
        };
        process_vec(v0, 0);
        process_vec(v1, 4);
        process_vec(v2, 8);
        process_vec(v3, 12);
        if (mask != 0u) {
          // index is 16-aligned so all 16 elements lie in a single uint32_t word (shift 0 or 16).
          atomicOr(&s_bits[static_cast<int>(index) >> 5],
                   mask << (static_cast<int>(index) & 16));
        }
      }
      for (int64_t index = wide_width + tid; index < row_width;
           index += kThreads)
        compact_scalar(row[index], static_cast<int>(index));
    } else {
      for (int64_t index = tid; index < head; index += kThreads)
        compact_scalar(row[index], static_cast<int>(index));
      const Floatx4* vp = reinterpret_cast<const Floatx4*>(arow);
      for (int64_t v = tid; v < nvec; v += kThreads) {
        const Floatx4 x = vp[v];
        const int base_col = head_i + static_cast<int>(v << 2);
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const uint32_t key = ordered_key(x.values[item]);
          const uint32_t prefix12 = key >> 20;
          if (prefix12 > p12) {
            emit_strict(base_col + item, x.values[item]);
          } else if (prefix12 == p12) {
            atomicAdd(&histogram[(key >> 12) & 0xFFu], 1);
            const int position = atomicAdd(&candidate_count, 1);
            if (position < kCandidateCapacity)
              candidate_indices[position] = base_col + item;
          }
        }
      }
      for (int64_t index = tail_start + tid; index < row_width;
           index += kThreads)
        compact_scalar(row[index], static_cast<int>(index));
    }
  } else {
    const uint32_t p12 = static_cast<uint32_t>(threshold12);
    for (int64_t index = tid; index < head; index += kThreads)
      compact_scalar(row[index], static_cast<int>(index));
    const Floatx4* vp = reinterpret_cast<const Floatx4*>(arow);
    const int64_t full_iters = (nvec / kThreads) * kThreads;
    for (int64_t base_v = 0; base_v < full_iters; base_v += kThreads) {
      const int64_t v = base_v + tid;
      const Floatx4 x = vp[v];
      const uint32_t k0 = ordered_key(x.values[0]);
      const uint32_t k1 = ordered_key(x.values[1]);
      const uint32_t k2 = ordered_key(x.values[2]);
      const uint32_t k3 = ordered_key(x.values[3]);
      const uint32_t pr0 = k0 >> 20;
      const uint32_t pr1 = k1 >> 20;
      const uint32_t pr2 = k2 >> 20;
      const uint32_t pr3 = k3 >> 20;
      if (__ballot_sync(0xFFFFFFFFu,
                        pr0 >= p12 || pr1 >= p12 || pr2 >= p12 ||
                            pr3 >= p12) == 0u) {
        continue;
      }
      const int base_col = head_i + static_cast<int>(v << 2);
      const uint32_t ks[4] = {k0, k1, k2, k3};
      const uint32_t prs[4] = {pr0, pr1, pr2, pr3};
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        if (prs[item] > p12) {
          const int position = atomicAdd(&output_count, 1);
          if (position < topk)
            store_topk_result(indices, row_values, return_value, position,
                              base_col + item, x.values[item]);
        } else if (prs[item] == p12) {
          atomicAdd(&histogram[(ks[item] >> 12) & 0xFFu], 1);
          const int position = atomicAdd(&candidate_count, 1);
          if (position < kCandidateCapacity)
            candidate_indices[position] = base_col + item;
        }
      }
    }
    for (int64_t v = full_iters + tid; v < nvec; v += kThreads) {
      const Floatx4 x = vp[v];
      const int base_col = head_i + static_cast<int>(v << 2);
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        compact_fp32_top12(x.values[item], base_col + item, indices,
                           row_values, return_value, topk, p12, histogram,
                           &output_count, &candidate_count, candidate_indices,
                           kCandidateCapacity);
      }
    }
    for (int64_t index = tail_start + tid; index < row_width;
         index += kThreads)
      compact_scalar(row[index], static_cast<int>(index));
  }
  __syncthreads();
  warp_select(histogram, remain, &threshold20, &remain);
  __syncthreads();

  if (candidate_count <= kCandidateCapacity) {
    // histogram[0..255] was already zeroed by warp_select(); [256..4095] is untouched since stage 1.
    for (int position = tid; position < candidate_count; position += kThreads) {
      const int index = candidate_indices[position];
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      const uint32_t byte20 = (key >> 12) & 0xFFu;
      if (byte20 > static_cast<uint32_t>(threshold20)) {
        emit_strict(index, value);
      } else if (byte20 == static_cast<uint32_t>(threshold20)) {
        atomicAdd(&histogram[key & 0xFFFu], 1);
      }
    }
    __syncthreads();
    block_select_4096(histogram, remain, &threshold32, &remain, group_sums,
                      &group_threshold, &group_remain);

    for (int position = tid; position < candidate_count; position += kThreads) {
      const int index = candidate_indices[position];
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      if (((key >> 12) & 0xFFu) != static_cast<uint32_t>(threshold20)) continue;
      const uint32_t low12 = key & 0xFFFu;
      if (low12 > static_cast<uint32_t>(threshold32)) {
        emit_strict(index, value);
      } else if (low12 == static_cast<uint32_t>(threshold32)) {
        emit_tie(index, value);
      }
    }
  } else {
    // histogram[0..255] was already zeroed by warp_select() before the preceding sync.
    const uint32_t pivot20 =
        (static_cast<uint32_t>(threshold12) << 8) |
        static_cast<uint32_t>(threshold20);
    for (int64_t index = tid; index < row_width; index += kThreads) {
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      const uint32_t prefix20 = key >> 12;
      if (prefix20 > pivot20 &&
          (key >> 20) == static_cast<uint32_t>(threshold12)) {
        emit_strict(static_cast<int>(index), value);
      } else if (prefix20 == pivot20) {
        atomicAdd(&histogram[(key >> 4) & 0xFFu], 1);
      }
    }
    __syncthreads();
    warp_select(histogram, remain, &threshold28, &remain);
    __syncthreads();

    for (int64_t index = tid; index < row_width; index += kThreads) {
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      if ((key >> 12) != pivot20) continue;
      const uint32_t byte28 = (key >> 4) & 0xFFu;
      if (byte28 > static_cast<uint32_t>(threshold28)) {
        emit_strict(static_cast<int>(index), value);
      } else if (byte28 == static_cast<uint32_t>(threshold28)) {
        atomicAdd(&histogram[key & 0xFu], 1);
      }
    }
    __syncthreads();
    warp_select(histogram, remain, &threshold32, &remain);
    __syncthreads();

    const uint32_t pivot28 =
        (pivot20 << 8) | static_cast<uint32_t>(threshold28);
    for (int64_t index = tid; index < row_width; index += kThreads) {
      const float value = row[index];
      const uint32_t key = ordered_key(value);
      if ((key >> 4) != pivot28) continue;
      const uint32_t low4 = key & 0xFu;
      if (low4 > static_cast<uint32_t>(threshold32)) {
        emit_strict(static_cast<int>(index), value);
      } else if (low4 == static_cast<uint32_t>(threshold32)) {
        emit_tie(static_cast<int>(index), value);
      }
    }
  }

  if constexpr (kFusedBitset) {
    __syncthreads();
    emit_bitset_sorted_indices_staged<kThreads, kBitWords, kRadix12, OutIndexT>(
        s_bits, warp_totals, reinterpret_cast<uint32_t*>(histogram), indices,
        num_words, topk);
  } else if constexpr (kSortByValue) {
    __syncthreads();
    const int valid = static_cast<int>(row_width < topk ? row_width : topk);
    if (valid > 1 && indices[0] != static_cast<OutIndexT>(kNanSentinel)) {
      if constexpr (kParallelValuePrefix)
        sort_selected_row_by_value_impl<OutIndexT, true>(
            indices, row_values, valid, topk, histogram);
      else
        sort_selected_row_by_value<OutIndexT>(
            indices, row_values, valid, topk, histogram);
    }
  }
}

template <int kThreads, int kCandidateCapacity, typename OutIndexT,
          bool kParallelValuePrefix = false,
          bool kSampleFallbackOnly = false,
          bool kSortByValue = false>
__global__ __launch_bounds__(
    kThreads,
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
    kThreads >= 1024 ? 2 : (kThreads >= 512 ? 4 : 8)
#else
    kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : 4)
#endif
)
void topk_fp32_compact12_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill, float value_fill,
    int topk, bool return_value,
    const int* __restrict__ begin_ptr = nullptr) {
  topk_fp32_compact12_impl<kThreads, kCandidateCapacity, 0, OutIndexT,
                           kSortByValue, kSampleFallbackOnly,
                           kParallelValuePrefix>(
      input, output, width, input_stride, output_stride, values, value_stride,
      end_ptr, idx_fill, value_fill, topk, return_value, nullptr, nullptr,
      begin_ptr);
}

template <int kThreads, int kCandidateCapacity, typename OutIndexT,
          bool kParallelValuePrefix, bool kSampleFallbackOnly>
void launch_topk_fp32_compact12_typed(
    const float* input_ptr, OutIndexT* output_ptr, int rows, int64_t width,
    int64_t input_stride, int64_t output_stride, float* values,
    int64_t value_stride, const int* end_ptr, OutIndexT idx_fill,
    float value_fill, int topk, bool return_value, bool sort_by_value,
    musaStream_t stream, const int* begin_ptr = nullptr) {
  if (sort_by_value)
    topk_fp32_compact12_kernel<kThreads, kCandidateCapacity, OutIndexT,
                               kParallelValuePrefix, kSampleFallbackOnly, true>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
  else
    topk_fp32_compact12_kernel<kThreads, kCandidateCapacity, OutIndexT,
                               kParallelValuePrefix, kSampleFallbackOnly, false>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
}

template <int kThreads, int kBitWords>
__device__ __forceinline__ int bitset_load_and_prefix_sum(
    const uint32_t* __restrict__ s_bits,
    int* __restrict__ warp_totals,
    int num_words,
    uint32_t (&words)[kBitWords / kThreads],
    int* out_local_cnt) {
  static_assert((kBitWords % kThreads) == 0, "kThreads must divide kBitWords");
  constexpr int kNumWarps = kThreads >> 5;
  static_assert(kNumWarps >= 1 && kNumWarps <= 32 && (kThreads & 31) == 0,
                "bitset scan requires 1..32 full warps");
  constexpr int kWordsPerThread = kBitWords / kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int local_cnt = 0;
#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int w = tid * kWordsPerThread + i;
    const uint32_t bits = (w < num_words) ? s_bits[w] : 0u;
    words[i] = bits;
    local_cnt += __popc(bits);
  }

  int scan = local_cnt;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, scan, offset);
    if (lane >= offset) scan += v;
  }
  const int warp_sum = __shfl_sync(0xffffffffu, scan, 31);
  if (lane == 31) warp_totals[warp] = warp_sum;
  __syncthreads();

  if (warp == 0) {
    int wv = (lane < kNumWarps) ? warp_totals[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, wv, offset);
      if (lane >= offset) wv += v;
    }
    if (lane < kNumWarps) warp_totals[lane] = wv;
  }
  __syncthreads();

  *out_local_cnt = local_cnt;
  return ((warp == 0) ? 0 : warp_totals[warp - 1]) + scan - local_cnt;
}

// V2 coalesced emit reusing dead histogram[kChunk] SMEM for 100% coalesced global writes.
template <int kThreads, int kBitWords, int kChunk, typename OutIndexT>
__device__ __forceinline__ void emit_bitset_sorted_indices_staged(
    const uint32_t* __restrict__ s_bits,
    int* __restrict__ warp_totals,
    uint32_t* __restrict__ s_out,
    OutIndexT* __restrict__ indices,
    int num_words,
    int expected_count) {
  constexpr int kNumWarps = kThreads >> 5;
  constexpr int kWordsPerThread = kBitWords / kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t words[kWordsPerThread];
  int local_cnt = 0;
  const int my_base = bitset_load_and_prefix_sum<kThreads, kBitWords>(
      s_bits, warp_totals, num_words, words, &local_cnt);
  const int my_end = my_base + local_cnt;
  const int total_emit = warp_totals[kNumWarps - 1] < expected_count
                             ? warp_totals[kNumWarps - 1]
                             : expected_count;

  for (int chunk_base = 0; chunk_base < total_emit; chunk_base += kChunk) {
    const int chunk_end = (chunk_base + kChunk) < total_emit ? (chunk_base + kChunk) : total_emit;
    const int chunk_len = chunk_end - chunk_base;
    if (my_end > chunk_base && my_base < chunk_end) {
      int out_pos = my_base;
#pragma unroll
      for (int i = 0; i < kWordsPerThread; ++i) {
        uint32_t bits = words[i];
        const int base_idx = (tid * kWordsPerThread + i) << 5;
        while (bits != 0u) {
          const int bit = __ffs(bits) - 1;
          if (out_pos >= chunk_base && out_pos < chunk_end) {
            s_out[out_pos - chunk_base] = static_cast<uint32_t>(base_idx + bit);
          }
          ++out_pos;
          bits &= bits - 1u;
        }
      }
    }
    __syncthreads();
    for (int p = tid; p < chunk_len; p += kThreads) {
      indices[chunk_base + p] = static_cast<OutIndexT>(s_out[p]);
    }
    __syncthreads();
  }
}

template <int kThreads, int kBitWords, typename OutIndexT>
__device__ __forceinline__ void emit_bitset_sorted_indices(
    const uint32_t* __restrict__ s_bits,
    int* __restrict__ warp_totals,
    OutIndexT* __restrict__ indices,
    int num_words,
    int expected_count) {
  constexpr int kWordsPerThread = kBitWords / kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t words[kWordsPerThread];
  int local_cnt = 0;
  int out_pos = bitset_load_and_prefix_sum<kThreads, kBitWords>(
      s_bits, warp_totals, num_words, words, &local_cnt);

#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int w = tid * kWordsPerThread + i;
    uint32_t bits = words[i];
    const int base_idx = w << 5;
    while (bits != 0u) {
      const int bit = __ffs(bits) - 1;
      if (out_pos < expected_count) {
        indices[out_pos] = static_cast<OutIndexT>(base_idx + bit);
      }
      ++out_pos;
      bits &= bits - 1u;
    }
  }
}

template <int kThreads, int kBitWords, typename OutIndexT>
__global__ __launch_bounds__(kThreads)
void bitset_sort_index_output_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  alignas(16) __shared__ uint32_t s_bits[kBitWords];
  __shared__ int warp_totals[kThreads >> 5];

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  const int clamped_len =
      resolve_clamped_len(row_index, full_length, begin_ptr, end_ptr);
  const int valid_count = clamped_len < topk ? clamped_len : topk;
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;

  const int num_words = (clamped_len + 31) >> 5;
  for (int w = tid; w < num_words; w += kThreads) {
    s_bits[w] = 0u;
  }
  __syncthreads();

  for (int position = tid; position < valid_count; position += kThreads) {
    const int64_t idx = static_cast<int64_t>(row[position]);
    if (idx >= 0 && idx < clamped_len) {
      atomicOr(&s_bits[static_cast<int>(idx) >> 5], 1u << (static_cast<int>(idx) & 31));
    }
  }
  __syncthreads();

  emit_bitset_sorted_indices<kThreads, kBitWords, OutIndexT>(
      s_bits, warp_totals, row, num_words, valid_count);
}

// Fused compact12 + bitset ascending index sort for sorted_index=True, return_value=False.
// Eliminates output_count atomics, random global index writes, and the epilogue sort kernel.
template <int kThreads, int kCandidateCapacity, int kBitWords, typename OutIndexT>
__global__ __launch_bounds__(
    kThreads, kThreads >= 1024 ? 1 : 2)
void topk_fp32_compact12_fused_sort_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  alignas(16) __shared__ uint32_t s_bits[kBitWords];
  __shared__ int warp_totals[kThreads >> 5];
  topk_fp32_compact12_impl<kThreads, kCandidateCapacity, kBitWords, OutIndexT,
                           false, false, false>(
      input, output, width, input_stride, output_stride, nullptr, 0, end_ptr,
      idx_fill, 0.0f, topk, false, s_bits, warp_totals, begin_ptr);
}

template <typename OutIndexT, typename First, typename... Rest>
bool launch_fused_bitset_dispatch(
    BitsetTierList<First, Rest...>, const float* input_ptr,
    OutIndexT* output_ptr, int rows, int64_t width, int64_t input_stride,
    int64_t output_stride, const int* end_ptr, OutIndexT idx_fill, int topk,
    musaStream_t stream, const int* begin_ptr = nullptr) {
  if constexpr (First::kFusedCap > 0) {
    if (width <= First::kMaxWidth) {
      topk_fp32_compact12_fused_sort_kernel<
          First::kThreads, First::kFusedCap, First::kBitWords, OutIndexT>
          <<<rows, First::kThreads, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride,
              end_ptr, idx_fill, topk, begin_ptr);
      return true;
    }
  }
  if constexpr (sizeof...(Rest) > 0) {
    return launch_fused_bitset_dispatch(
        BitsetTierList<Rest...>{}, input_ptr, output_ptr, rows, width,
        input_stride, output_stride, end_ptr, idx_fill, topk, stream,
        begin_ptr);
  }
  return false;
}

template <typename OutIndexT, typename First, typename... Rest>
bool launch_standalone_bitset_dispatch(
    BitsetTierList<First, Rest...>, OutIndexT* output_ptr, int rows,
    int64_t output_stride, const int* end_ptr, int full_length, int topk,
    musaStream_t stream, const int* begin_ptr = nullptr) {
  if (full_length <= First::kMaxWidth) {
    bitset_sort_index_output_kernel<First::kThreads, First::kBitWords,
                                    OutIndexT>
        <<<rows, First::kThreads, 0, stream>>>(
            output_ptr, output_stride, end_ptr, full_length, topk, begin_ptr);
    return true;
  }
  if constexpr (sizeof...(Rest) > 0) {
    return launch_standalone_bitset_dispatch(
        BitsetTierList<Rest...>{}, output_ptr, rows, output_stride, end_ptr,
        full_length, topk, stream, begin_ptr);
  }
  return false;
}

template <bool kNormalPosPivot, int kThreads, int kPrivSlots, int kOverflowCap>
__device__ __forceinline__ int scan_fp32_survivors_v6(
    const float* __restrict__ row, int64_t row_width, uint32_t sample_pivot,
    uint2* __restrict__ cand, int* overflow_count, int* nan_count) {
  constexpr int kPrivTotal = kPrivSlots * kThreads;
  constexpr int kLimitSlots = kPrivSlots - 4;
  constexpr int kLimitIdx = kLimitSlots * kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const float f_thresh = value_from_ordered_key(sample_pivot);
  int my_idx = tid;

  auto store_slow = [&](int col, uint32_t raw_u32) {
    if (my_idx < kPrivTotal) {
      cand[my_idx] = make_uint2(static_cast<uint32_t>(col), raw_u32);
      my_idx += kThreads;
    } else {
      const int slot = atomicAdd(overflow_count, 1);
      if (slot < kOverflowCap) {
        cand[kPrivTotal + slot] =
            make_uint2(static_cast<uint32_t>(col), raw_u32);
      }
    }
  };

  auto drain_if_needed = [&]() {
    if (__builtin_expect(my_idx > kLimitIdx + tid, 0)) {
      const int excess = (my_idx - kLimitIdx - tid) / kThreads;
      const int base = atomicAdd(overflow_count, excess);
      for (int e = 0; e < excess; ++e) {
        my_idx -= kThreads;
        if (base + e < kOverflowCap) cand[kPrivTotal + base + e] = cand[my_idx];
      }
    }
  };

  const int head_i = static_cast<int>(align_head_elems<4>(row, row_width));
  const int row_w = static_cast<int>(row_width);
  uint32_t scalar_max_abs = 0u;
  for (int i = tid; i < head_i; i += kThreads) {
    const uint32_t b = raw_bits(row[i]);
    scalar_max_abs = u32_max(scalar_max_abs, b & 0x7FFFFFFFu);
    const uint32_t key = ordered_key_from_bits(b);
    if (key >= sample_pivot) store_slow(i, b);
  }
  drain_if_needed();

  const float* arow = row + head_i;
  const int nvec = (row_w - head_i) >> 2;
  const int tail_start = head_i + (nvec << 2);

  if constexpr (kNormalPosPivot) {
    const float4* vp = reinterpret_cast<const float4*>(arow);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int unroll_end = (nvec / (2 * kThreads)) * (2 * kThreads);
    for (int base_v = 0; base_v < unroll_end; base_v += 2 * kThreads) {
      const int v0_idx = base_v + tid;
      const int v1_idx = v0_idx + kThreads;
      const float4 v0 = vp[v0_idx];
      const float4 v1 = vp[v1_idx];
      acc0 = fmaf(v0.x, v0.y, fmaf(v0.z, v0.w, acc0));
      acc1 = fmaf(v1.x, v1.y, fmaf(v1.z, v1.w, acc1));
      const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
      const float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
      if (fmaxf(m0, m1) >= f_thresh) {
        if (m0 >= f_thresh) {
          const uint32_t c0 = static_cast<uint32_t>(head_i + (v0_idx << 2));
          if (v0.x >= f_thresh) {
            cand[my_idx] = make_uint2(c0 + 0, raw_bits(v0.x));
            my_idx += kThreads;
          }
          if (v0.y >= f_thresh) {
            cand[my_idx] = make_uint2(c0 + 1, raw_bits(v0.y));
            my_idx += kThreads;
          }
          if (v0.z >= f_thresh) {
            cand[my_idx] = make_uint2(c0 + 2, raw_bits(v0.z));
            my_idx += kThreads;
          }
          if (v0.w >= f_thresh) {
            cand[my_idx] = make_uint2(c0 + 3, raw_bits(v0.w));
            my_idx += kThreads;
          }
          drain_if_needed();
        }
        if (m1 >= f_thresh) {
          const uint32_t c1 = static_cast<uint32_t>(head_i + (v1_idx << 2));
          if (v1.x >= f_thresh) {
            cand[my_idx] = make_uint2(c1 + 0, raw_bits(v1.x));
            my_idx += kThreads;
          }
          if (v1.y >= f_thresh) {
            cand[my_idx] = make_uint2(c1 + 1, raw_bits(v1.y));
            my_idx += kThreads;
          }
          if (v1.z >= f_thresh) {
            cand[my_idx] = make_uint2(c1 + 2, raw_bits(v1.z));
            my_idx += kThreads;
          }
          if (v1.w >= f_thresh) {
            cand[my_idx] = make_uint2(c1 + 3, raw_bits(v1.w));
            my_idx += kThreads;
          }
          drain_if_needed();
        }
      }
    }
    for (int v = unroll_end + tid; v < nvec; v += kThreads) {
      const float4 v0 = vp[v];
      acc0 = fmaf(v0.x, v0.y, fmaf(v0.z, v0.w, acc0));
      const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
      if (m0 >= f_thresh) {
        const uint32_t c0 = static_cast<uint32_t>(head_i + (v << 2));
        if (v0.x >= f_thresh) {
          cand[my_idx] = make_uint2(c0 + 0, raw_bits(v0.x));
          my_idx += kThreads;
        }
        if (v0.y >= f_thresh) {
          cand[my_idx] = make_uint2(c0 + 1, raw_bits(v0.y));
          my_idx += kThreads;
        }
        if (v0.z >= f_thresh) {
          cand[my_idx] = make_uint2(c0 + 2, raw_bits(v0.z));
          my_idx += kThreads;
        }
        if (v0.w >= f_thresh) {
          cand[my_idx] = make_uint2(c0 + 3, raw_bits(v0.w));
          my_idx += kThreads;
        }
        drain_if_needed();
      }
    }
    const float acc = acc0 + acc1;
    if (is_nan_key(raw_bits(acc))) {
      const uint4* uvp = reinterpret_cast<const uint4*>(arow);
      uint32_t exact_max_abs = 0u;
      for (int v = tid; v < nvec; v += kThreads) {
        const uint4 w = uvp[v];
        exact_max_abs = u32_max(exact_max_abs, w.x & 0x7FFFFFFFu);
        exact_max_abs = u32_max(exact_max_abs, w.y & 0x7FFFFFFFu);
        exact_max_abs = u32_max(exact_max_abs, w.z & 0x7FFFFFFFu);
        exact_max_abs = u32_max(exact_max_abs, w.w & 0x7FFFFFFFu);
      }
      if (exact_max_abs > 0x7F800000u) atomicAdd(nan_count, 1);
    }
  } else {
    const uint4* vp = reinterpret_cast<const uint4*>(arow);
    auto process_word_gen = [&](uint32_t b, int col) {
      scalar_max_abs = u32_max(scalar_max_abs, b & 0x7FFFFFFFu);
      const uint32_t key = ordered_key_from_bits(b);
      if (key >= sample_pivot) store_slow(col, b);
    };
    for (int v = tid; v < nvec; v += kThreads) {
      const uint4 w = vp[v];
      const int base_col = head_i + (v << 2);
      process_word_gen(w.x, base_col + 0);
      process_word_gen(w.y, base_col + 1);
      process_word_gen(w.z, base_col + 2);
      process_word_gen(w.w, base_col + 3);
    }
  }

  for (int i = tail_start + tid; i < row_w; i += kThreads) {
    const uint32_t b = raw_bits(row[i]);
    scalar_max_abs = u32_max(scalar_max_abs, b & 0x7FFFFFFFu);
    const uint32_t key = ordered_key_from_bits(b);
    if (key >= sample_pivot) store_slow(i, b);
  }
  if (scalar_max_abs > 0x7F800000u) atomicAdd(nan_count, 1);
  return (my_idx - tid) / kThreads;
}

// 10-bit (1024-bin) warp-parallel threshold selection in 64 groups of 16 bins.
template <int kThreads>
__device__ __forceinline__ void block_select_1024(
    const int* __restrict__ hist, int wanted, int* __restrict__ out_thresh,
    int* __restrict__ out_remain, int* __restrict__ group_sums) {
  static_assert(kThreads >= 64, "block_select_1024 requires >= 64 threads");
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 64) {
    int s = 0;
    const int base = tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += hist[base + j];
    group_sums[tid] = s;
  }
  __syncthreads();
  if (tid < 32) {
    const int lane = tid;
    const int g0 = group_sums[lane * 2 + 0];
    const int g1 = group_sums[lane * 2 + 1];
    const int lane_sum = g0 + g1;
    int prefix = lane_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
      if (lane >= off) prefix += other;
    }
    const int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);
    const int target = total - wanted;
    if (target <= 0) {
      if (lane == 0) {
        *out_thresh = 0;
        *out_remain = hist[0];
      }
    } else {
      int win_g = -1;
      int win_base = 0;
      const int base = prefix - lane_sum;
      if (target > base && target <= prefix) {
        if (base + g0 >= target) {
          win_g = lane * 2 + 0;
          win_base = base;
        } else {
          win_g = lane * 2 + 1;
          win_base = base + g0;
        }
      }
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, win_g >= 0);
      const int wl = __ffs(m) - 1;
      win_g = __shfl_sync(0xFFFFFFFFu, win_g, wl);
      win_base = __shfl_sync(0xFFFFFFFFu, win_base, wl);
      const int bval = (lane < 16) ? hist[win_g * 16 + lane] : 0;
      int bp = bval;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const int other = __shfl_up_sync(0xFFFFFFFFu, bp, off);
        if (lane >= off) bp += other;
      }
      const int b_run = win_base + bp;
      const int b_prev = b_run - bval;
      if (lane < 16 && target > b_prev && target <= b_run) {
        *out_thresh = win_g * 16 + lane;
        *out_remain = b_run - target;
      }
    }
  }
}

// Zero-spill MP32 S6000 10-bit radix TopK with bank-replicated SMEM histogram,
// optional SMEM key cache (1x HBM read), and warp-ballot emission.
template <int kThreads, int kHistCopies, bool kCacheKeys, typename OutIndexT,
          bool kSortByValue>
__device__ __forceinline__ void topk_fp32_smem_radix10_impl(
    const float* __restrict__ row, int64_t row_width,
    OutIndexT* __restrict__ indices, float* __restrict__ row_values,
    int topk, bool return_value, int* __restrict__ buf,
    uint32_t* __restrict__ s_keys, int cand_cap,
    int* __restrict__ sort_scratch) {
  static_assert(kHistCopies == 2 || kHistCopies == 4,
                "kHistCopies must be 2 or 4");
  constexpr int kBins = 1024;
  constexpr int kShift = 22;
  constexpr int kHistInts = kBins * kHistCopies;
  __shared__ int s_gsum[64];
  __shared__ int s_out_cnt;
  __shared__ int s_cand_cnt;
  __shared__ int s_t0;
  __shared__ int s_ta;
  __shared__ int s_tb;
  __shared__ int s_tc;
  __shared__ int s_rem;
  __shared__ int s_nan;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const uint32_t lanes_before = (1u << lane) - 1u;
  const int copy = tid & (kHistCopies - 1);
  const int rw = static_cast<int>(row_width);

  // Zero replicated 10-bit histogram via 128-bit stores.
  {
    uint4* h4 = reinterpret_cast<uint4*>(buf);
    constexpr int kHistVec4 = kHistInts / 4;
    for (int i = tid; i < kHistVec4; i += kThreads) {
      h4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0) {
    s_out_cnt = 0;
    s_cand_cnt = 0;
    s_nan = 0;
  }
  __syncthreads();

  // Pass 1: Coalesced uint4 HBM load -> optional SMEM s_keys + replicated 10-bit hist.
  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  const int nvec = vec_aligned ? (rw >> 2) : 0;
  const int tail_base = nvec << 2;
  uint32_t max_abs = 0u;

  if (vec_aligned) {
    const uint4* vp = reinterpret_cast<const uint4*>(row);
    for (int v = tid; v < nvec; v += kThreads) {
      const uint4 w = vp[v];
      max_abs = u32_max(max_abs, w.x & 0x7FFFFFFFu);
      max_abs = u32_max(max_abs, w.y & 0x7FFFFFFFu);
      max_abs = u32_max(max_abs, w.z & 0x7FFFFFFFu);
      max_abs = u32_max(max_abs, w.w & 0x7FFFFFFFu);
      const uint32_t k0 = ordered_key_from_bits(w.x);
      const uint32_t k1 = ordered_key_from_bits(w.y);
      const uint32_t k2 = ordered_key_from_bits(w.z);
      const uint32_t k3 = ordered_key_from_bits(w.w);
      if constexpr (kCacheKeys) {
        reinterpret_cast<uint4*>(s_keys)[v] = make_uint4(k0, k1, k2, k3);
      }
      atomicAdd(&buf[(k0 >> kShift) * kHistCopies + copy], 1);
      atomicAdd(&buf[(k1 >> kShift) * kHistCopies + copy], 1);
      atomicAdd(&buf[(k2 >> kShift) * kHistCopies + copy], 1);
      atomicAdd(&buf[(k3 >> kShift) * kHistCopies + copy], 1);
    }
    if (tid < rw - tail_base) {
      const uint32_t bits = raw_bits(row[tail_base + tid]);
      max_abs = u32_max(max_abs, bits & 0x7FFFFFFFu);
      const uint32_t k = ordered_key_from_bits(bits);
      if constexpr (kCacheKeys) s_keys[tail_base + tid] = k;
      atomicAdd(&buf[(k >> kShift) * kHistCopies + copy], 1);
    }
  } else {
    for (int idx = tid; idx < rw; idx += kThreads) {
      const uint32_t bits = raw_bits(row[idx]);
      max_abs = u32_max(max_abs, bits & 0x7FFFFFFFu);
      const uint32_t k = ordered_key_from_bits(bits);
      if constexpr (kCacheKeys) s_keys[idx] = k;
      atomicAdd(&buf[(k >> kShift) * kHistCopies + copy], 1);
    }
  }
  if (max_abs > 0x7F800000u) atomicAdd(&s_nan, 1);
  __syncthreads();
  if (s_nan > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }

  // Collapse replicated copies race-free into buf[0..kBins-1].
  {
    constexpr int kPerT = (kBins + kThreads - 1) / kThreads;
    int collapsed[kPerT];
#pragma unroll
    for (int u = 0; u < kPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kBins) {
        int s = buf[b * kHistCopies] + buf[b * kHistCopies + 1];
        if constexpr (kHistCopies == 4) {
          s += buf[b * kHistCopies + 2] + buf[b * kHistCopies + 3];
        }
        collapsed[u] = s;
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kBins) buf[b] = collapsed[u];
    }
    __syncthreads();
    block_select_1024<kThreads>(buf, topk, &s_t0, &s_rem, s_gsum);
  }
  __syncthreads();
  for (int b = tid; b < 256; b += kThreads) buf[b] = 0;
  __syncthreads();

  int* hist256 = buf;
  uint2* cand_buf = reinterpret_cast<uint2*>(buf + 256);
  const uint32_t t0 = static_cast<uint32_t>(s_t0);
  const int rem0 = s_rem;

  auto emit_elem = [&](bool valid, int idx, uint32_t key) {
    const uint32_t p = key >> kShift;
    const bool is_gt = valid && (p > t0);
    const uint32_t gm = __ballot_sync(0xFFFFFFFFu, is_gt);
    if (gm) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_out_cnt, __popc(gm));
      wb = __shfl_sync(0xFFFFFFFFu, wb, 0);
      if (is_gt) {
        const int pos = wb + __popc(gm & lanes_before);
        if (pos < topk)
          store_topk_result(indices, row_values, return_value, pos, idx,
                            value_from_ordered_key(key));
      }
    }
    if (rem0 > 0) {
      const bool is_eq = valid && (p == t0);
      const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_eq);
      if (em) {
        int cb = 0;
        if (lane == 0) cb = atomicAdd(&s_cand_cnt, __popc(em));
        cb = __shfl_sync(0xFFFFFFFFu, cb, 0);
        if (is_eq) {
          atomicAdd(&hist256[(key >> 14) & 0xFFu], 1);
          const int cpos = cb + __popc(em & lanes_before);
          if (cpos < cand_cap) {
            cand_buf[cpos] = make_uint2(static_cast<uint32_t>(idx), key);
          }
        }
      }
    }
  };

  // Pass 2: Emit > t0 via warp-ballot & collect == t0 ties.
  if constexpr (kCacheKeys) {
    const int n_iters = (rw + kThreads - 1) / kThreads;
    for (int it = 0; it < n_iters; ++it) {
      const int idx = tid + it * kThreads;
      const bool valid = idx < rw;
      emit_elem(valid, idx, valid ? s_keys[idx] : 0u);
    }
  } else if (vec_aligned) {
    const uint4* vp = reinterpret_cast<const uint4*>(row);
    const int n_viters = (nvec + kThreads - 1) / kThreads;
    for (int it = 0; it < n_viters; ++it) {
      const int v = tid + it * kThreads;
      const bool ok = v < nvec;
      const uint4 w = ok ? vp[v] : make_uint4(0u, 0u, 0u, 0u);
      const int bi = v << 2;
      emit_elem(ok, bi + 0, ordered_key_from_bits(w.x));
      emit_elem(ok, bi + 1, ordered_key_from_bits(w.y));
      emit_elem(ok, bi + 2, ordered_key_from_bits(w.z));
      emit_elem(ok, bi + 3, ordered_key_from_bits(w.w));
    }
    if (rw > tail_base) {
      const bool ok = tid < (rw - tail_base);
      emit_elem(ok, tail_base + tid,
                ok ? ordered_key_from_bits(raw_bits(row[tail_base + tid])) : 0u);
    }
  } else {
    const int n_iters = (rw + kThreads - 1) / kThreads;
    for (int it = 0; it < n_iters; ++it) {
      const int idx = tid + it * kThreads;
      const bool ok = idx < rw;
      emit_elem(ok, idx, ok ? ordered_key_from_bits(raw_bits(row[idx])) : 0u);
    }
  }
  __syncthreads();

  // Pass 3: Resolve remaining 22 bits [21:14], [13:6], [5:0].
  if (rem0 > 0) {
    warp_select(hist256, rem0, &s_ta, &s_rem);
    __syncthreads();
    const uint32_t ta = static_cast<uint32_t>(s_ta);
    const int rem_a = s_rem;
    const int cn = s_cand_cnt;

    if (cn <= cand_cap) {
      for (int i = tid; i < cn; i += kThreads) {
        const uint2 item = cand_buf[i];
        const uint32_t k = item.y;
        const uint32_t ba = (k >> 14) & 0xFFu;
        if (ba > ta) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < topk)
            store_topk_result(indices, row_values, return_value, pos,
                              static_cast<int>(item.x),
                              value_from_ordered_key(k));
        } else if (rem_a > 0 && ba == ta) {
          atomicAdd(&hist256[(k >> 6) & 0xFFu], 1);
        }
      }
      __syncthreads();
      if (rem_a > 0) {
        warp_select(hist256, rem_a, &s_tb, &s_rem);
        __syncthreads();
        const uint32_t tb = static_cast<uint32_t>(s_tb);
        const int rem_b = s_rem;
        for (int i = tid; i < cn; i += kThreads) {
          const uint2 item = cand_buf[i];
          const uint32_t k = item.y;
          if (((k >> 14) & 0xFFu) != ta) continue;
          const uint32_t bb = (k >> 6) & 0xFFu;
          if (bb > tb) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk)
              store_topk_result(indices, row_values, return_value, pos,
                                static_cast<int>(item.x),
                                value_from_ordered_key(k));
          } else if (rem_b > 0 && bb == tb) {
            atomicAdd(&hist256[k & 0x3Fu], 1);
          }
        }
        __syncthreads();
        if (rem_b > 0) {
          warp_select(hist256, rem_b, &s_tc, &s_rem);
          __syncthreads();
          const uint32_t tc = static_cast<uint32_t>(s_tc);
          for (int i = tid; i < cn; i += kThreads) {
            const uint2 item = cand_buf[i];
            const uint32_t k = item.y;
            if (((k >> 14) & 0xFFu) != ta || ((k >> 6) & 0xFFu) != tb) continue;
            const uint32_t bc = k & 0x3Fu;
            if (bc > tc) {
              const int pos = atomicAdd(&s_out_cnt, 1);
              if (pos < topk)
                store_topk_result(indices, row_values, return_value, pos,
                                  static_cast<int>(item.x),
                                  value_from_ordered_key(k));
            } else if (bc == tc) {
              const int prev = atomicAdd(&s_rem, -1);
              if (prev > 0)
                store_topk_result(indices, row_values, return_value,
                                  topk - prev, static_cast<int>(item.x),
                                  value_from_ordered_key(k));
            }
          }
        }
      }
    } else {
      auto read_key = [&](int idx) -> uint32_t {
        if constexpr (kCacheKeys) return s_keys[idx];
        return ordered_key_from_bits(raw_bits(row[idx]));
      };
      for (int idx = tid; idx < rw; idx += kThreads) {
        const uint32_t k = read_key(idx);
        if ((k >> kShift) != t0) continue;
        const uint32_t ba = (k >> 14) & 0xFFu;
        if (ba > ta) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < topk)
            store_topk_result(indices, row_values, return_value, pos, idx,
                              value_from_ordered_key(k));
        } else if (rem_a > 0 && ba == ta) {
          atomicAdd(&hist256[(k >> 6) & 0xFFu], 1);
        }
      }
      __syncthreads();
      if (rem_a > 0) {
        warp_select(hist256, rem_a, &s_tb, &s_rem);
        __syncthreads();
        const uint32_t tb = static_cast<uint32_t>(s_tb);
        const int rem_b = s_rem;
        for (int idx = tid; idx < rw; idx += kThreads) {
          const uint32_t k = read_key(idx);
          if ((k >> kShift) != t0 || ((k >> 14) & 0xFFu) != ta) continue;
          const uint32_t bb = (k >> 6) & 0xFFu;
          if (bb > tb) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk)
              store_topk_result(indices, row_values, return_value, pos, idx,
                                value_from_ordered_key(k));
          } else if (rem_b > 0 && bb == tb) {
            atomicAdd(&hist256[k & 0x3Fu], 1);
          }
        }
        __syncthreads();
        if (rem_b > 0) {
          warp_select(hist256, rem_b, &s_tc, &s_rem);
          __syncthreads();
          const uint32_t tc = static_cast<uint32_t>(s_tc);
          for (int idx = tid; idx < rw; idx += kThreads) {
            const uint32_t k = read_key(idx);
            if ((k >> kShift) != t0 || ((k >> 14) & 0xFFu) != ta ||
                ((k >> 6) & 0xFFu) != tb)
              continue;
            const uint32_t bc = k & 0x3Fu;
            if (bc > tc) {
              const int pos = atomicAdd(&s_out_cnt, 1);
              if (pos < topk)
                store_topk_result(indices, row_values, return_value, pos, idx,
                                  value_from_ordered_key(k));
            } else if (bc == tc) {
              const int prev = atomicAdd(&s_rem, -1);
              if (prev > 0)
                store_topk_result(indices, row_values, return_value,
                                  topk - prev, idx, value_from_ordered_key(k));
            }
          }
        }
      }
    }
  }

  if constexpr (kSortByValue) {
    __syncthreads();
    if (topk > 1 && indices[0] != static_cast<OutIndexT>(kNanSentinel)) {
      if constexpr (kThreads >= kValueSortBuckets) {
        sort_selected_row_by_value_impl<OutIndexT, true>(
            indices, row_values, topk, topk, sort_scratch);
      } else {
        sort_selected_row_by_value<OutIndexT>(
            indices, row_values, topk, topk, sort_scratch);
      }
    }
  }
}

template <int kThreads, int kHistCopies, int kMaxKeys, bool kCacheKeys,
          typename OutIndexT, bool kSortByValue>
__global__ void topk_fp32_smem_radix10_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill, float value_fill,
    int topk, bool return_value,
    const int* __restrict__ begin_ptr = nullptr) {
#if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ < 320
  return;
#else
  constexpr int kCandCap = 1024;
  constexpr int kHistInts = 1024 * kHistCopies;
  constexpr int kPass2Ints = 256 + kCandCap * 2;
  constexpr int kBufInts = kHistInts > kPass2Ints ? kHistInts : kPass2Ints;
  union Radix10Smem {
    struct {
      uint32_t keys[kCacheKeys ? kMaxKeys : 1];
      int buf[kBufInts];
    } sel;
    int sort_scratch[kValueSortScratchInts];
  };
  __shared__ Radix10Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const float* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;

  if (row_width <= topk) {
    if (!return_value && sizeof(OutIndexT) == 4 &&
        ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0u) &&
        ((topk & 3) == 0)) {
      int4* out4 = reinterpret_cast<int4*>(indices);
      const int n4 = topk >> 2;
      const int rw = static_cast<int>(row_width);
      const int fill32 = static_cast<int>(idx_fill);
      for (int v = tid; v < n4; v += kThreads) {
        const int p = v << 2;
        out4[v] = make_int4(
            (p + 0 < rw) ? (p + 0) : fill32,
            (p + 1 < rw) ? (p + 1) : fill32,
            (p + 2 < rw) ? (p + 2) : fill32,
            (p + 3 < rw) ? (p + 3) : fill32);
      }
      return;
    }
    for (int pos = tid; pos < topk; pos += kThreads) {
      if (pos < row_width) {
        indices[pos] = static_cast<OutIndexT>(pos);
        if (return_value) row_values[pos] = row[pos];
      } else {
        indices[pos] = idx_fill;
        if (return_value) row_values[pos] = value_fill;
      }
    }
    if constexpr (kSortByValue) {
      __syncthreads();
      const int valid = static_cast<int>(row_width < topk ? row_width : topk);
      if (valid > 1) {
        if constexpr (kThreads >= kValueSortBuckets) {
          sort_selected_row_by_value_impl<OutIndexT, true>(
              indices, row_values, valid, topk, smem.sort_scratch);
        } else {
          sort_selected_row_by_value<OutIndexT>(
              indices, row_values, valid, topk, smem.sort_scratch);
        }
      }
    }
    return;
  }

  topk_fp32_smem_radix10_impl<kThreads, kHistCopies, kCacheKeys, OutIndexT,
                              kSortByValue>(
      row, row_width, indices, row_values, topk, return_value, smem.sel.buf,
      smem.sel.keys, kCandCap, smem.sort_scratch);
#endif
}

template <int kThreads, int kHistCopies, int kMaxKeys, bool kCacheKeys,
          typename OutIndexT>
void launch_topk_fp32_smem_radix10(
    const float* input_ptr, OutIndexT* output_ptr, int rows, int64_t width,
    int64_t input_stride, int64_t output_stride, float* values,
    int64_t value_stride, const int* end_ptr, OutIndexT idx_fill,
    float value_fill, int topk, bool return_value, bool sort_by_value,
    musaStream_t stream, const int* begin_ptr = nullptr) {
  if (sort_by_value)
    topk_fp32_smem_radix10_kernel<kThreads, kHistCopies, kMaxKeys, kCacheKeys,
                                  OutIndexT, true>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
  else
    topk_fp32_smem_radix10_kernel<kThreads, kHistCopies, kMaxKeys, kCacheKeys,
                                  OutIndexT, false>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
}

template <int kThreads, int kPrivSlots, int kOverflowCap, typename OutIndexT,
          bool kSortByValue>
__global__ __launch_bounds__(
    kThreads,
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
    kThreads >= 1024 ? 2 : (kThreads >= 512 ? 4 : 8)
#else
    kThreads >= 1024 ? 1 : (kThreads >= 512 ? 2 : 4)
#endif
)
void topk_fp32_sample_survivor_gen_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    int64_t width, int64_t input_stride, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, OutIndexT idx_fill, float value_fill,
    int topk, bool return_value,
    const int* __restrict__ begin_ptr = nullptr) {
#if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ < 320
  if (threadIdx.x == 0) {
    output[static_cast<int64_t>(blockIdx.x) * output_stride] =
        static_cast<OutIndexT>(kSampleFallbackSentinel);
  }
  return;
#else
  constexpr int kHistCopies = 4;
  constexpr int kDeltaBins = 512;
  constexpr int kStep3Copies = 2;
  constexpr int kTieCap = 384;
  constexpr int kPrivTotal = kPrivSlots * kThreads;
  constexpr int kCandCap = kPrivTotal + kOverflowCap;
  static_assert(kPrivSlots >= 6, "invalid private/overflow SMEM partition");
  union SharedBuf {
    struct {
      uint2 cand[kCandCap];
      int hist[kDeltaBins * kStep3Copies];
      int warp_sums[32];
    } select;
    int sort_scratch[4096];
  };
  __shared__ SharedBuf smem;
  __shared__ int s_thresholds[4];
  __shared__ int s_rem;
  __shared__ int s_cand_count;
  __shared__ int s_overflow_count;
  __shared__ int s_tie_count;
  __shared__ int s_output_count;
  __shared__ int s_nan_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const uint32_t lanes_before = (1u << lane) - 1u;
  const int copy = tid & (kHistCopies - 1);
  const int step3_copy = tid & (kStep3Copies - 1);
  const int row_index = static_cast<int>(blockIdx.x);
  int64_t row_begin = 0;
  int64_t row_width = 0;
  resolve_row_range(row_index, width, begin_ptr, end_ptr, &row_begin,
                    &row_width);
  const float* row =
      input + static_cast<int64_t>(row_index) * input_stride + row_begin;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;

  if (row_width <= topk) {
    if (!return_value && sizeof(OutIndexT) == 4 &&
        ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0u) &&
        ((topk & 3) == 0)) {
      int4* out4 = reinterpret_cast<int4*>(indices);
      const int n4 = topk >> 2;
      const int rw = static_cast<int>(row_width);
      const int fill32 = static_cast<int>(idx_fill);
      for (int v = tid; v < n4; v += kThreads) {
        const int p = v << 2;
        out4[v] = make_int4(
            (p + 0 < rw) ? (p + 0) : fill32,
            (p + 1 < rw) ? (p + 1) : fill32,
            (p + 2 < rw) ? (p + 2) : fill32,
            (p + 3 < rw) ? (p + 3) : fill32);
      }
      return;
    }
    for (int pos = tid; pos < topk; pos += kThreads) {
      if (pos < row_width) {
        indices[pos] = static_cast<OutIndexT>(pos);
        if (return_value) row_values[pos] = row[pos];
      } else {
        indices[pos] = idx_fill;
        if (return_value) row_values[pos] = value_fill;
      }
    }
    if constexpr (kSortByValue) {
      __syncthreads();
      const int valid = static_cast<int>(row_width < topk ? row_width : topk);
      if (valid > 1) {
        sort_selected_row_by_value_impl<OutIndexT, true>(
            indices, row_values, valid, topk, smem.sort_scratch);
      }
    }
    return;
  }

  constexpr int kSmemIntsAvail = kCandCap * 2;
  constexpr int kFastHistCopies = (kSmemIntsAvail >= 8192) ? 4 : 2;
  constexpr int kFastBufInts =
      (1024 * kFastHistCopies > 256 + 1024 * 2) ? (1024 * kFastHistCopies)
                                                : (256 + 1024 * 2);
  constexpr int kFastCandCap = (kFastBufInts - 256) / 2;
  constexpr int kFastMaxKeys =
      (kSmemIntsAvail - kFastBufInts) > 8192 ? 8192
                                             : (kSmemIntsAvail - kFastBufInts);
  if (row_width <= kFastMaxKeys &&
      (row_width < static_cast<int64_t>(topk) * 4 || row_width <= 8192)) {
    int* fast_buf = reinterpret_cast<int*>(smem.select.cand);
    uint32_t* fast_keys = reinterpret_cast<uint32_t*>(fast_buf + kFastBufInts);
    topk_fp32_smem_radix10_impl<kThreads, kFastHistCopies, true, OutIndexT,
                                kSortByValue>(
        row, row_width, indices, row_values, topk, return_value, fast_buf,
        fast_keys, kFastCandCap, smem.sort_scratch);
    return;
  }

  if (row_width < static_cast<int64_t>(topk) * 4 || row_width < 8192) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  // Alias sample_keys over candidate SMEM (disjoint lifetimes).
  constexpr int kBlockElems = 256;
  const int num_blocks =
      (topk > 512)
          ? ((row_width <= 32768) ? 6 : ((row_width <= 65536) ? 10 : 16))
          : ((row_width <= 32768) ? 4 : ((row_width <= 65536) ? 8 : 12));
  const int S = num_blocks * kBlockElems;
  const int target_full =
      (topk <= 512)
          ? (topk + 768 > topk * 2 ? topk + 768 : topk * 2)
          : ((row_width <= 32768) ? (topk + 1024) : (topk + 1408));
  int sample_wanted = static_cast<int>(
      (static_cast<int64_t>(target_full) * S + row_width - 1) / row_width);
  if (sample_wanted < 1) sample_wanted = 1;
  if (sample_wanted > S) sample_wanted = S;

  uint32_t* sample_keys = reinterpret_cast<uint32_t*>(smem.select.cand);
  for (int b = tid; b < 256 * kHistCopies; b += kThreads) smem.select.hist[b] = 0;
  __syncthreads();
  {
    const int64_t head = align_head_elems<4>(row, row_width);
    const uint4* vp = reinterpret_cast<const uint4*>(row + head);
    const int64_t nvec = (row_width - head) >> 2;
    constexpr int block_vecs = kBlockElems >> 2;
    const int total_vecs = S >> 2;
    const int64_t span_vecs = nvec - block_vecs;
    uint4* sk_vec = reinterpret_cast<uint4*>(sample_keys);
    for (int vi = tid; vi < total_vecs; vi += kThreads) {
      const int g = vi >> 6;
      const int lv = vi & 63;
      const int64_t bstart = (static_cast<int64_t>(g) * span_vecs) / (num_blocks - 1);
      const uint4 w = vp[bstart + lv];
      const uint32_t k0 = ordered_key_from_bits(w.x);
      const uint32_t k1 = ordered_key_from_bits(w.y);
      const uint32_t k2 = ordered_key_from_bits(w.z);
      const uint32_t k3 = ordered_key_from_bits(w.w);
      sk_vec[vi] = make_uint4(k0, k1, k2, k3);
      atomicAdd(&smem.select.hist[(k0 >> 24) * kHistCopies + copy], 1);
      atomicAdd(&smem.select.hist[(k1 >> 24) * kHistCopies + copy], 1);
      atomicAdd(&smem.select.hist[(k2 >> 24) * kHistCopies + copy], 1);
      atomicAdd(&smem.select.hist[(k3 >> 24) * kHistCopies + copy], 1);
    }
  }
  __syncthreads();
  collapse_hist_copies<kHistCopies>(smem.select.hist, tid);
  warp_select(smem.select.hist, sample_wanted, &s_thresholds[3], &s_rem);
  __syncthreads();

  uint32_t pivot_hi16;
  const uint32_t st3 = static_cast<uint32_t>(s_thresholds[3]);
  if (s_rem == 0) {
    pivot_hi16 = (st3 < 0xFFu) ? ((st3 + 1u) << 8) : 0xFF00u;
  } else {
    for (int b = tid; b < 256 * kHistCopies; b += kThreads)
      smem.select.hist[b] = 0;
    __syncthreads();
    for (int i = tid; i < S; i += kThreads) {
      const uint32_t key = sample_keys[i];
      if ((key >> 24) == st3)
        atomicAdd(&smem.select.hist[((key >> 16) & 0xFFu) * kHistCopies + copy], 1);
    }
    __syncthreads();
    collapse_hist_copies<kHistCopies>(smem.select.hist, tid);
    warp_select(smem.select.hist, s_rem, &s_thresholds[2], &s_rem);
    __syncthreads();
    pivot_hi16 = (st3 << 8) | static_cast<uint32_t>(s_thresholds[2]);
  }
  const uint32_t sample_pivot = pivot_hi16 << 16;

  if (tid == 0) {
    s_cand_count = 0;
    s_overflow_count = 0;
    s_nan_count = 0;
  }
  __syncthreads();
  int my_n = 0;
  if (sample_pivot >= 0x80800000u) {
    my_n = scan_fp32_survivors_v6<true, kThreads, kPrivSlots, kOverflowCap>(
        row, row_width, sample_pivot, smem.select.cand, &s_overflow_count,
        &s_nan_count);
  } else {
    my_n = scan_fp32_survivors_v6<false, kThreads, kPrivSlots, kOverflowCap>(
        row, row_width, sample_pivot, smem.select.cand, &s_overflow_count,
        &s_nan_count);
  }
  int wsum = my_n;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
  if (lane == 0) atomicAdd(&s_cand_count, wsum);
  __syncthreads();

  if (s_nan_count > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }

  const int overflow_n = s_overflow_count;
  const int total_cand = s_cand_count + overflow_n;
  if (total_cand < topk || overflow_n > kOverflowCap) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  for (int b = tid; b < kDeltaBins * kStep3Copies; b += kThreads)
    smem.select.hist[b] = 0;
  if (tid == 0) {
    s_output_count = 0;
    s_tie_count = 0;
  }
  __syncthreads();
  for (int j = 0; j < my_n; ++j) {
    const uint32_t key =
        ordered_key_from_bits(smem.select.cand[j * kThreads + tid].y);
    const uint32_t d16 = (key >> 16) - pivot_hi16;
    const uint32_t bin = d16 < static_cast<uint32_t>(kDeltaBins - 1)
                             ? d16
                             : static_cast<uint32_t>(kDeltaBins - 1);
    atomicAdd(&smem.select.hist[bin * kStep3Copies + step3_copy], 1);
  }
  for (int i = tid; i < overflow_n; i += kThreads) {
    const uint32_t key =
        ordered_key_from_bits(smem.select.cand[kPrivTotal + i].y);
    const uint32_t d16 = (key >> 16) - pivot_hi16;
    const uint32_t bin = d16 < static_cast<uint32_t>(kDeltaBins - 1)
                             ? d16
                             : static_cast<uint32_t>(kDeltaBins - 1);
    atomicAdd(&smem.select.hist[bin * kStep3Copies + step3_copy], 1);
  }
  __syncthreads();
  {
    constexpr int kBinsPerT = (kDeltaBins + kThreads - 1) / kThreads;
    int sums[kBinsPerT];
#pragma unroll
    for (int u = 0; u < kBinsPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kDeltaBins)
        sums[u] = smem.select.hist[b * kStep3Copies] +
                  smem.select.hist[b * kStep3Copies + 1];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kBinsPerT; ++u) {
      const int b = tid + u * kThreads;
      if (b < kDeltaBins) smem.select.hist[b] = sums[u];
    }
    __syncthreads();
  }
  sample_scan_bins<kThreads, kDeltaBins>(smem.select.hist, topk,
                                         &s_thresholds[2], &s_rem,
                                         smem.select.warp_sums);
  const uint32_t piv_d16 = static_cast<uint32_t>(s_thresholds[2]);
  const int rem16 = s_rem;
  if (piv_d16 == static_cast<uint32_t>(kDeltaBins - 1) && rem16 > 0) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }
  const uint32_t hi16 = pivot_hi16 + piv_d16;

  // Reuse dead hist[256..1023] as tie_idx[384] + tie_key[384] while hist[0..255] counts byte 1.
  for (int b = tid; b < 256; b += kThreads) smem.select.hist[b] = 0;
  __syncthreads();
  int* tie_idx = smem.select.hist + 256;
  uint32_t* tie_key = reinterpret_cast<uint32_t*>(smem.select.hist + 256 + kTieCap);

  auto emit_step = [&](bool valid, int slot_idx) {
    const uint2 item = valid ? smem.select.cand[slot_idx] : make_uint2(0u, 0u);
    const uint32_t key = valid ? ordered_key_from_bits(item.y) : 0u;
    const uint32_t khi16 = key >> 16;
    const bool is_gt = valid && (khi16 > hi16);
    const bool is_eq = valid && (rem16 > 0) && (khi16 == hi16);

    const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
    if (gt_mask != 0u) {
      const int pos = warp_reserve(&s_output_count, gt_mask, lanes_before);
      if (is_gt && pos < topk) {
        indices[pos] = static_cast<OutIndexT>(item.x);
        if (return_value) row_values[pos] = __uint_as_float(item.y);
      }
    }
    if (rem16 > 0 && is_eq) {
      atomicAdd(&smem.select.hist[(key >> 8) & 0xFFu], 1);
      const int tslot = atomicAdd(&s_tie_count, 1);
      if (tslot < kTieCap) {
        tie_idx[tslot] = static_cast<int>(item.x);
        tie_key[tslot] = key;
      }
    }
  };

  int warp_max_n = my_n;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int other = __shfl_xor_sync(0xFFFFFFFFu, warp_max_n, off);
    if (other > warp_max_n) warp_max_n = other;
  }
  for (int j = 0; j < warp_max_n; ++j) {
    emit_step(j < my_n, j * kThreads + tid);
  }
  if (overflow_n > 0) {
    const int aligned_ov = ((overflow_n + kThreads - 1) / kThreads) * kThreads;
    for (int base = 0; base < aligned_ov; base += kThreads) {
      const int i = base + tid;
      emit_step(i < overflow_n, kPrivTotal + i);
    }
  }
  __syncthreads();

  if (rem16 > 0) {
    warp_select(smem.select.hist, rem16, &s_thresholds[1], &s_rem);
    __syncthreads();
    const uint32_t t1 = static_cast<uint32_t>(s_thresholds[1]);
    const int rem8 = s_rem;
    const int tie_n = s_tie_count;

    if (tie_n <= kTieCap) {
      for (int i = tid; i < tie_n; i += kThreads) {
        const uint32_t k = tie_key[i];
        const uint32_t b1 = (k >> 8) & 0xFFu;
        if (b1 > t1) {
          const int pos = atomicAdd(&s_output_count, 1);
          if (pos < topk)
            store_topk_result(indices, row_values, return_value, pos,
                              tie_idx[i], value_from_ordered_key(k));
        } else if (rem8 > 0 && b1 == t1) {
          atomicAdd(&smem.select.hist[k & 0xFFu], 1);
        }
      }
      __syncthreads();
      if (rem8 > 0) {
        warp_select(smem.select.hist, rem8, &s_thresholds[0], &s_rem);
        __syncthreads();
        const uint32_t t0 = static_cast<uint32_t>(s_thresholds[0]);
        for (int i = tid; i < tie_n; i += kThreads) {
          const uint32_t k = tie_key[i];
          if (((k >> 8) & 0xFFu) != t1) continue;
          const uint32_t b0 = k & 0xFFu;
          if (b0 > t0) {
            const int pos = atomicAdd(&s_output_count, 1);
            if (pos < topk)
              store_topk_result(indices, row_values, return_value, pos,
                                tie_idx[i], value_from_ordered_key(k));
          } else if (b0 == t0) {
            const int prev = atomicAdd(&s_rem, -1);
            if (prev > 0)
              store_topk_result(indices, row_values, return_value, topk - prev,
                                tie_idx[i], value_from_ordered_key(k));
          }
        }
      }
    } else {
      auto tie_pass1 = [&](int slot_idx) {
        const uint2 item = smem.select.cand[slot_idx];
        const uint32_t k = ordered_key_from_bits(item.y);
        if ((k >> 16) != hi16) return;
        const uint32_t b1 = (k >> 8) & 0xFFu;
        if (b1 > t1) {
          const int pos = atomicAdd(&s_output_count, 1);
          if (pos < topk)
            store_topk_result(indices, row_values, return_value, pos,
                              static_cast<int>(item.x), __uint_as_float(item.y));
        } else if (rem8 > 0 && b1 == t1) {
          atomicAdd(&smem.select.hist[k & 0xFFu], 1);
        }
      };
      for (int j = 0; j < my_n; ++j) tie_pass1(j * kThreads + tid);
      for (int i = tid; i < overflow_n; i += kThreads)
        tie_pass1(kPrivTotal + i);
      __syncthreads();
      if (rem8 > 0) {
        warp_select(smem.select.hist, rem8, &s_thresholds[0], &s_rem);
        __syncthreads();
        const uint32_t t0 = static_cast<uint32_t>(s_thresholds[0]);
        auto tie_pass2 = [&](int slot_idx) {
          const uint2 item = smem.select.cand[slot_idx];
          const uint32_t k = ordered_key_from_bits(item.y);
          if ((k >> 16) != hi16 || ((k >> 8) & 0xFFu) != t1) return;
          const uint32_t b0 = k & 0xFFu;
          if (b0 > t0) {
            const int pos = atomicAdd(&s_output_count, 1);
            if (pos < topk)
              store_topk_result(indices, row_values, return_value, pos,
                                static_cast<int>(item.x), __uint_as_float(item.y));
          } else if (b0 == t0) {
            const int prev = atomicAdd(&s_rem, -1);
            if (prev > 0)
              store_topk_result(indices, row_values, return_value, topk - prev,
                                static_cast<int>(item.x), __uint_as_float(item.y));
          }
        };
        for (int j = 0; j < my_n; ++j) tie_pass2(j * kThreads + tid);
        for (int i = tid; i < overflow_n; i += kThreads)
          tie_pass2(kPrivTotal + i);
      }
    }
  }

  if constexpr (kSortByValue) {
    __syncthreads();
    if (topk > 1 && indices[0] != static_cast<OutIndexT>(kNanSentinel)) {
      sort_selected_row_by_value_impl<OutIndexT, true>(
          indices, row_values, topk, topk, smem.sort_scratch);
    }
  }
#endif
}

template <int kThreads, int kPrivSlots, int kOverflowCap, typename OutIndexT>
void launch_topk_fp32_sample_survivor_gen(
    const float* input_ptr, OutIndexT* output_ptr, int rows, int64_t width,
    int64_t input_stride, int64_t output_stride, float* values,
    int64_t value_stride, const int* end_ptr, OutIndexT idx_fill,
    float value_fill, int topk, bool return_value, bool sort_by_value,
    musaStream_t stream, const int* begin_ptr = nullptr) {
  if (sort_by_value)
    topk_fp32_sample_survivor_gen_kernel<kThreads, kPrivSlots, kOverflowCap,
                                         OutIndexT, true>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
  else
    topk_fp32_sample_survivor_gen_kernel<kThreads, kPrivSlots, kOverflowCap,
                                         OutIndexT, false>
        <<<rows, kThreads, 0, stream>>>(
            input_ptr, output_ptr, width, input_stride, output_stride, values,
            value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
            begin_ptr);
}

template <typename OutIndexT>
int launch_topk_fp32_typed(
    const float* input_ptr, OutIndexT* output_ptr, int rows, int64_t width,
    int64_t input_stride, int64_t output_stride, float* values,
    int64_t value_stride, const int* end_ptr, OutIndexT idx_fill,
    float value_fill, int topk, bool return_value, bool sort_by_value,
    int num_sms, int max_threads_per_sm, bool is_mp32_plus, musaStream_t stream,
    bool sort_by_index, bool supports_bitset,
    const int* begin_ptr = nullptr) {
  const bool use_fused_bitset = should_use_fused_bitset(
      topk, width, rows, return_value, sort_by_value, sort_by_index,
      supports_bitset);
  if (use_fused_bitset) {
    const bool launched = launch_fused_bitset_dispatch(
        BitsetTiers{}, input_ptr, output_ptr, rows, width, input_stride,
        output_stride, end_ptr, idx_fill, topk, stream, begin_ptr);
    TORCH_CHECK(launched, "width exceeds fused bitset tiers");
    return kKernelSortByIndex;
  }
  const bool fuse_sort = sort_by_value && topk <= kFusedSortMax;
  if (is_mp32_plus && topk <= 2048 && width >= 16384 &&
      width >= static_cast<int64_t>(topk) * 4) {
    const int safe_sms = num_sms > 0 ? num_sms : 1;
    if (topk <= 512) {
      if (rows <= 2 * safe_sms)
        launch_topk_fp32_sample_survivor_gen<1024, 7, 1024, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else if (rows > 4 * safe_sms && width <= 32768)
        launch_topk_fp32_sample_survivor_gen<256, 11, 512, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_sample_survivor_gen<512, 11, 512, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    } else {
      if (rows <= 2 * safe_sms)
        launch_topk_fp32_sample_survivor_gen<1024, 10, 2048, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_sample_survivor_gen<512, 13, 768, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    }
    launch_topk_fp32_compact12_typed<256, 1024, OutIndexT, true, true>(
        input_ptr, output_ptr, rows, width, input_stride, output_stride,
        values, value_stride, end_ptr, idx_fill, value_fill, topk,
        return_value, fuse_sort, stream, begin_ptr);
    return fuse_sort ? kKernelSortByValue : kKernelSortNone;
  }
  const bool use_sample_survivor =
      rows >= 256 && width >= 65536 && topk == 512 && begin_ptr == nullptr &&
      end_ptr == nullptr && input_stride == width;
  if (use_sample_survivor) {
    if (width == 65536) {
      if (sort_by_value)
        topk_fp32_sample_survivor_kernel<256, OutIndexT, true>
            <<<rows, 256, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, return_value);
      else
        topk_fp32_sample_survivor_kernel<256, OutIndexT, false>
            <<<rows, 256, 0, stream>>>(
                input_ptr, output_ptr, width, input_stride, output_stride,
                values, value_stride, return_value);
    } else if (sort_by_value)
      topk_fp32_sample_survivor_kernel<512, OutIndexT, true>
          <<<rows, 512, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride, values,
              value_stride, return_value);
    else
      topk_fp32_sample_survivor_kernel<512, OutIndexT, false>
          <<<rows, 512, 0, stream>>>(
              input_ptr, output_ptr, width, input_stride, output_stride, values,
              value_stride, return_value);
    launch_topk_fp32_compact12_typed<256, 1024, OutIndexT, true, true>(
        input_ptr, output_ptr, rows, width, input_stride, output_stride,
        values, value_stride, end_ptr, idx_fill, value_fill, topk,
        return_value, sort_by_value, stream, begin_ptr);
    return sort_by_value ? kKernelSortByValue : kKernelSortNone;
  }
  if (is_mp32_plus && width <= 8192) {
    const int safe_sms = num_sms > 0 ? num_sms : 1;
    if (width <= 1024) {
      if (rows <= 2 * safe_sms)
        launch_topk_fp32_smem_radix10<1024, 4, 1024, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_smem_radix10<128, 2, 1024, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    } else if (width <= 2048) {
      if (rows <= 2 * safe_sms) {
        launch_topk_fp32_smem_radix10<1024, 4, 2048, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
        return fuse_sort ? kKernelSortByValue : kKernelSortNone;
      }
      // Large-row Gaussian QSA prefill (W in (1024, 2048]) has higher MP32
      // occupancy in topk_fp32_kernel<128> (5 KB SMEM -> 16 CTAs/MP).
      goto fallback_radix8;
    } else if (width <= 4096) {
      if (rows <= 2 * safe_sms)
        launch_topk_fp32_smem_radix10<1024, 4, 4096, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_smem_radix10<256, 4, 4096, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    } else {
      if (rows <= 2 * safe_sms)
        launch_topk_fp32_smem_radix10<1024, 4, 8192, true, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_smem_radix10<256, 4, 1, false, OutIndexT>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    }
    return fuse_sort ? kKernelSortByValue : kKernelSortNone;
  }
fallback_radix8:
  const int threads =
      select_threads(rows, width, num_sms, max_threads_per_sm, is_mp32_plus);
  const bool use_compact12 =
      (is_mp32_plus && width >= 8192 && rows >= 96 &&
       compact12_topk_ok(topk)) ||
      (width >= 16384 && topk % 32 == 0 && compact12_topk_ok(topk)) ||
      (rows > 8 && width >= 65536 && compact12_topk_ok(topk));
  if (use_compact12) {
    if (rows <= 1024) {
      if (threads == 1024)
        launch_topk_fp32_compact12_typed<1024, 4096, OutIndexT, true, false>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
      else
        launch_topk_fp32_compact12_typed<512, 4096, OutIndexT, true, false>(
            input_ptr, output_ptr, rows, width, input_stride, output_stride,
            values, value_stride, end_ptr, idx_fill, value_fill, topk,
            return_value, fuse_sort, stream, begin_ptr);
    } else {
      launch_topk_fp32_compact12_typed<256, 1024, OutIndexT, true, false>(
          input_ptr, output_ptr, rows, width, input_stride, output_stride,
          values, value_stride, end_ptr, idx_fill, value_fill, topk,
          return_value, fuse_sort, stream, begin_ptr);
    }
    return fuse_sort ? kKernelSortByValue : kKernelSortNone;
  }
  if (threads == 1024)
    topk_fp32_kernel<1024, OutIndexT><<<rows, 1024, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else if (threads == 512)
    topk_fp32_kernel<512, OutIndexT><<<rows, 512, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else if (threads == 256)
    topk_fp32_kernel<256, OutIndexT><<<rows, 256, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  else
    topk_fp32_kernel<128, OutIndexT><<<rows, 128, 0, stream>>>(
        input_ptr, output_ptr, width, input_stride, output_stride, values,
        value_stride, end_ptr, idx_fill, value_fill, topk, return_value,
        begin_ptr);
  return kKernelSortNone;
}

constexpr int kTwoStageThreads = 256;
constexpr int kTwoStageCapacity = 768;
constexpr int kTwoStageMaxParts = 16;
constexpr int kTwoStageMaxTopK = 2048;
constexpr int kTwoStageSmallTopK = 512;
constexpr int kTwoStageMedTopK = 1024;

struct TwoStagePart {
  int strict_count;
  int equal_count;
  int has_nan;
  int strict_cols[kTwoStageCapacity];
  uint32_t strict_keys[kTwoStageCapacity];
  int equal_cols[kTwoStageCapacity];
};
static_assert(sizeof(TwoStagePart) % sizeof(int) == 0);
constexpr int kTwoStageWords =
    static_cast<int>(sizeof(TwoStagePart) / sizeof(int));

template <int kSamplesVal, int kFinishCapacityVal, bool kPrecheckVal,
          bool kAllowFusedSortVal, int kSigmaTenthsVal>
struct TwoStagePolicy {
  static constexpr int kSamples = kSamplesVal;
  static constexpr int kFinishCapacity = kFinishCapacityVal;
  static constexpr bool kPrecheck = kPrecheckVal;
  static constexpr bool kAllowFusedSort = kAllowFusedSortVal;
  static constexpr float kSigma = static_cast<float>(kSigmaTenthsVal) * 0.1f;
};

using TwoStageSmallPolicy = TwoStagePolicy<2048, 4096, false, true, 25>;
using TwoStageMedPolicy = TwoStagePolicy<4096, 8192, true, true, 35>;
using TwoStageLargePolicy = TwoStagePolicy<8192, 8192, true, false, 35>;

template <typename Policy>
__global__ void topk_fp32_scan_partitions(
    const float* input, int width, int64_t stride, int topk, int* workspace) {
  const int tid = threadIdx.x;
  const float* row = input + static_cast<int64_t>(blockIdx.y) * stride;
  TwoStagePart* part =
      reinterpret_cast<TwoStagePart*>(workspace) +
      static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  __shared__ uint32_t sample[Policy::kSamples];
  __shared__ int hist[kRadix], thresholds[4], remain;
  __shared__ int strict_count, equal_count, has_nan;
  if (tid == 0) strict_count = equal_count = has_nan = 0;
  for (int i = tid; i < Policy::kSamples; i += blockDim.x) {
    const int lo = static_cast<int64_t>(i) * width / Policy::kSamples;
    const int hi = static_cast<int64_t>(i + 1) * width / Policy::kSamples;
    const uint32_t h = static_cast<uint32_t>(i) * 0x9e3779b9u;
    const int offset =
        static_cast<uint64_t>(h ^ (h >> 16)) * (hi - lo) >> 32;
    sample[i] = ordered_key(row[lo + offset]);
  }
  __syncthreads();

  const float mean = static_cast<float>(topk * Policy::kSamples) / width;
  const int rank = min(
      Policy::kSamples,
      max(1, static_cast<int>(mean + Policy::kSigma * sqrtf(mean + 1)) + 2));
  fp32_sample_radix_pass<3, false, uint32_t>(
      sample, Policy::kSamples, hist, thresholds, &remain, nullptr, rank);
  fp32_sample_radix_pass<2, false, uint32_t>(
      sample, Policy::kSamples, hist, thresholds, &remain, nullptr, rank);
  fp32_sample_radix_pass<1, false, uint32_t>(
      sample, Policy::kSamples, hist, thresholds, &remain, nullptr, rank);
  fp32_sample_radix_pass<0, false, uint32_t>(
      sample, Policy::kSamples, hist, thresholds, &remain, nullptr, rank);
  const uint32_t pivot = (static_cast<uint32_t>(thresholds[3]) << 24) |
      (thresholds[2] << 16) | (thresholds[1] << 8) | thresholds[0];

  const uint32_t lanes_before = (1u << (tid & 31)) - 1;
  const auto collect = [&](int col, uint32_t key, bool valid) {
    const bool nan = valid && is_nan_ordered_key(key);
    const bool strict = valid && !nan && key > pivot;
    const bool equal = valid && key == pivot;
    if (nan) atomicOr(&has_nan, 1);

    const uint32_t hits = __ballot_sync(
        0xffffffffu, Policy::kPrecheck ? (strict || equal) : strict);
    if constexpr (Policy::kPrecheck) {
      if (!hits) return;
    }
    const uint32_t equal_mask = __ballot_sync(0xffffffffu, equal);
    const uint32_t strict_mask =
        Policy::kPrecheck ? (hits & ~equal_mask) : hits;
    if (strict_mask) {
      const int pos = warp_reserve(&strict_count, strict_mask, lanes_before);
      if (strict && pos < kTwoStageCapacity) {
        part->strict_cols[pos] = col;
        part->strict_keys[pos] = key;
      }
    }
    if (equal_mask) {
      const int pos = warp_reserve(&equal_count, equal_mask, lanes_before);
      if (equal && pos < kTwoStageCapacity) part->equal_cols[pos] = col;
    }
  };
  const int vecs = width / 4;
  const bool aligned = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;
  for (int tile = blockIdx.x * warps + warp; tile * 32 < vecs;
       tile += gridDim.x * warps) {
    const int i = tile * 32 + lane;
    const bool in_bounds = i < vecs;
    Floatx4 v{};
    if (in_bounds) {
      if (aligned) v = load_floatx4(row + 4 * i);
      else for (int j = 0; j < 4; ++j) v.values[j] = row[4 * i + j];
    }
    uint32_t keys[4];
    bool any = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      keys[j] = ordered_key(v.values[j]);
      if constexpr (Policy::kPrecheck) {
        any |= keys[j] >= pivot || is_nan_ordered_key(keys[j]);
      }
    }
    bool run_warp = true;
    if constexpr (Policy::kPrecheck) {
      run_warp = __ballot_sync(0xffffffffu, in_bounds && any) != 0;
    }
    if (run_warp) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) collect(4 * i + j, keys[j], in_bounds);
    }
  }
  __syncthreads();
  if (tid == 0) {
    part->strict_count = strict_count;
    part->equal_count = equal_count;
    part->has_nan = has_nan;
  }
}

template <typename OutIndexT, typename Policy>
__global__ void topk_fp32_finish_partitions(
    const float* input, int width, int64_t stride, OutIndexT* output,
    int64_t output_stride, float* values, int64_t value_stride, int topk,
    bool sort_by_value, const int* workspace, int parts) {
  const int tid = threadIdx.x;
  const float* row = input + static_cast<int64_t>(blockIdx.x) * stride;
  OutIndexT* indices = output + static_cast<int64_t>(blockIdx.x) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(blockIdx.x) * value_stride : nullptr;
  const TwoStagePart* row_parts =
      reinterpret_cast<const TwoStagePart*>(workspace) +
      static_cast<int64_t>(blockIdx.x) * parts;
  __shared__ int offsets[kTwoStageMaxParts + 1], eq_offsets[kTwoStageMaxParts + 1];
  __shared__ int exact_full, fill_ties, has_nan;
  __shared__ int thresholds[4], remain, output_count;
  union FinishStorage {
    struct {
      int hist[kRadix];
      uint32_t keys[Policy::kFinishCapacity];
      int cols[Policy::kFinishCapacity];
    } sel;
    int sort_scratch[Policy::kAllowFusedSort ? kValueSortScratchInts : 1];
  };
  __shared__ FinishStorage storage;

  storage.sel.hist[tid] = 0;
  if (tid == 0) {
    offsets[0] = eq_offsets[0] = 0;
    exact_full = has_nan = output_count = 0;
    for (int p = 0; p < parts; ++p) {
      const TwoStagePart& part = row_parts[p];
      exact_full |= part.strict_count > kTwoStageCapacity;
      has_nan |= part.has_nan;
      offsets[p + 1] = offsets[p] + min(part.strict_count, kTwoStageCapacity);
      eq_offsets[p + 1] =
          eq_offsets[p] + min(part.equal_count, kTwoStageCapacity);
    }
    const int strict = offsets[parts];
    exact_full |= strict > Policy::kFinishCapacity ||
                  strict + eq_offsets[parts] < topk;
    fill_ties = !exact_full && strict <= topk;
  }
  __syncthreads();

  if (has_nan) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kNanSentinel);
    return;
  }
  if (exact_full) {
    if (tid == 0) indices[0] = static_cast<OutIndexT>(kSampleFallbackSentinel);
    return;
  }

  const int count = offsets[parts];

  if (fill_ties) {
    for (int p = 0; p < parts; ++p) {
      const TwoStagePart& part = row_parts[p];
      const int n_strict = offsets[p + 1] - offsets[p];
      for (int s = tid; s < n_strict; s += blockDim.x) {
        const int col = part.strict_cols[s];
        store_topk_result(
            indices, row_values, values != nullptr, offsets[p] + s, col,
            values ? value_from_ordered_key(part.strict_keys[s]) : 0.0f);
      }
    }
    const int strict_total = offsets[parts];
    for (int p = 0; p < parts; ++p) {
      const int rem = topk - (strict_total + eq_offsets[p]);
      if (rem <= 0) break;
      const TwoStagePart& part = row_parts[p];
      const int take = min(rem, eq_offsets[p + 1] - eq_offsets[p]);
      for (int e = tid; e < take; e += blockDim.x) {
        const int col = part.equal_cols[e];
        store_topk_result(
            indices, row_values, values != nullptr,
            strict_total + eq_offsets[p] + e, col, values ? row[col] : 0.0f);
      }
    }
  } else {
    for (int p = 0; p < parts; ++p) {
      const TwoStagePart& part = row_parts[p];
      for (int i = offsets[p] + tid; i < offsets[p + 1]; i += blockDim.x) {
        const int slot = i - offsets[p];
        storage.sel.cols[i] = part.strict_cols[slot];
        storage.sel.keys[i] = part.strict_keys[slot];
      }
    }
    __syncthreads();
    uint32_t prefix = 0;
    uint32_t mask = 0;
    for (int byte = 3; byte >= 0; --byte) {
      for (int i = tid; i < count; i += blockDim.x) {
        const uint32_t key = storage.sel.keys[i];
        if ((key & mask) == prefix)
          atomicAdd(storage.sel.hist + ((key >> (8 * byte)) & 255), 1);
      }
      __syncthreads();
      warp_select(storage.sel.hist, byte == 3 ? topk : remain,
                  thresholds + byte, &remain);
      __syncthreads();
      const uint32_t byte_mask = 255u << (8 * byte);
      mask |= byte_mask;
      prefix |= static_cast<uint32_t>(thresholds[byte]) << (8 * byte);
    }
    const int rounds = (count + blockDim.x - 1) / blockDim.x;
    const uint32_t lanes_before = (1u << (tid & 31)) - 1;
    for (int round = 0; round < rounds; ++round) {
      const int i = round * blockDim.x + tid;
      const bool valid = i < count;
      const int col = valid ? storage.sel.cols[i] : 0;
      const uint32_t key = valid ? storage.sel.keys[i] : 0;
      const uint32_t strict_mask =
          __ballot_sync(0xffffffffu, valid && key > prefix);
      if (strict_mask) {
        const int pos = warp_reserve(&output_count, strict_mask, lanes_before);
        if (valid && key > prefix) {
          store_topk_result(
              indices, row_values, values != nullptr, pos, col,
              values ? value_from_ordered_key(key) : 0.0f);
        }
      }
      const uint32_t equal_mask =
          __ballot_sync(0xffffffffu, valid && key == prefix);
      if (equal_mask) {
        const int left = warp_lane0_atomic_add(&remain, -__popc(equal_mask));
        if (valid && key == prefix) {
          const int pos = topk - left + __popc(equal_mask & lanes_before);
          if (pos < topk) {
            store_topk_result(
                indices, row_values, values != nullptr, pos, col,
                values ? value_from_ordered_key(key) : 0.0f);
          }
        }
      }
    }
  }
  if constexpr (Policy::kAllowFusedSort) {
    if (sort_by_value) {
      __syncthreads();
      sort_selected_row_by_value_impl<OutIndexT, true>(
          indices, row_values, topk, topk, storage.sort_scratch);
    }
  }
}

int64_t two_stage_scratch_ints(int64_t rows, int64_t parts) {
  TORCH_CHECK(rows > 0 && rows <= 65535 && parts >= 1 && parts <= kTwoStageMaxParts,
              "invalid two-stage grid");
  return rows * parts * kTwoStageWords;
}

template <typename OutIndexT, typename Policy>
void launch_two_stage_partitions(
    const at::Tensor& input, at::Tensor& output, float* values,
    int64_t value_stride, bool sort_by_value, bool abort_when_nan_found,
    int* workspace, int parts, musaStream_t stream) {
  const dim3 grid(parts, input.size(0));
  topk_fp32_scan_partitions<Policy><<<grid, kTwoStageThreads, 0, stream>>>(
      input.data_ptr<float>(), input.size(1), input.stride(0), output.size(1),
      workspace);
  auto* indices = output.data_ptr<OutIndexT>();
  const int rows = input.size(0);
  const int topk = output.size(1);
  topk_fp32_finish_partitions<OutIndexT, Policy>
      <<<rows, kTwoStageThreads, 0, stream>>>(
          input.data_ptr<float>(), input.size(1), input.stride(0), indices,
          output.stride(0), values, value_stride, topk, sort_by_value,
          workspace, parts);
  launch_topk_fp32_compact12_typed<1024, 4096, OutIndexT, true, true>(
      input.data_ptr<float>(), indices, rows, input.size(1), input.stride(0),
      output.stride(0), values, value_stride, nullptr, OutIndexT{0}, 0.0f,
      topk, values != nullptr, sort_by_value, stream);
  if (abort_when_nan_found) launch_nan_guard(indices, rows, output.stride(0), stream);
}

template <typename OutIndexT>
void dispatch_two_stage_partitions(
    const at::Tensor& input, at::Tensor& output, float* values,
    int64_t value_stride, bool sort_by_value, bool abort_when_nan_found,
    int* workspace, int parts, musaStream_t stream) {
  const int topk = output.size(1);
  if (topk > kTwoStageMedTopK) {
    launch_two_stage_partitions<OutIndexT, TwoStageLargePolicy>(
        input, output, values, value_stride, sort_by_value, abort_when_nan_found,
        workspace, parts, stream);
  } else if (topk > kTwoStageSmallTopK || input.size(1) > 524288) {
    launch_two_stage_partitions<OutIndexT, TwoStageMedPolicy>(
        input, output, values, value_stride, sort_by_value, abort_when_nan_found,
        workspace, parts, stream);
  } else {
    launch_two_stage_partitions<OutIndexT, TwoStageSmallPolicy>(
        input, output, values, value_stride, sort_by_value, abort_when_nan_found,
        workspace, parts, stream);
  }
}

void launch_topk_fp32_two_stage(
    const at::Tensor& input, at::Tensor& output, at::Tensor& scratch,
    const c10::optional<at::Tensor>& output_value, bool sort_by_value,
    bool abort_when_nan_found, int parts) {
  const bool return_value = output_value.has_value();
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                  input.dim() == 2 && input.scalar_type() == at::kFloat &&
                  input.stride(1) == 1 && input.size(1) % 4 == 0 &&
                  input.size(1) < (1 << 23),
              "invalid two-stage input");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == input.size(0) &&
                  output.size(1) > 0 && output.size(1) <= kTwoStageMaxTopK &&
                  output.stride(1) == 1 &&
                  (output.scalar_type() == at::kLong || output.scalar_type() == at::kInt) &&
                  output.device() == input.device(),
              "invalid two-stage indices");
  const int64_t topk = output.size(1);
  const int min_samples =
      topk > kTwoStageMedTopK
          ? TwoStageLargePolicy::kSamples
          : ((topk > kTwoStageSmallTopK || input.size(1) > 524288)
                 ? TwoStageMedPolicy::kSamples
                 : TwoStageSmallPolicy::kSamples);
  TORCH_CHECK(input.size(1) >= min_samples, "invalid two-stage input");
  TORCH_CHECK(scratch.scalar_type() == at::kInt && scratch.is_contiguous() &&
                  scratch.device() == input.device() &&
                  scratch.numel() >= two_stage_scratch_ints(input.size(0), parts),
              "invalid two-stage scratch");
  TORCH_CHECK(!sort_by_value || (return_value && output.size(1) <= kTwoStageMedTopK),
              "invalid two-stage value flags");
  TORCH_CHECK(!return_value ||
                  (output_value->scalar_type() == at::kFloat &&
                   output_value->device() == input.device() &&
                   output_value->sizes() == output.sizes() && output_value->stride(1) == 1),
              "invalid two-stage values");

  at::musa::MUSAGuard guard(input.device());
  auto stream = at::musa::getCurrentMUSAStream(input.get_device()).stream();
  float* values = return_value ? output_value->data_ptr<float>() : nullptr;
  const int64_t value_stride = return_value ? output_value->stride(0) : 0;
  int* workspace = scratch.data_ptr<int>();
  if (output.scalar_type() == at::kLong) {
    dispatch_two_stage_partitions<int64_t>(input, output, values, value_stride, sort_by_value,
                                    abort_when_nan_found, workspace, parts, stream);
  } else {
    dispatch_two_stage_partitions<int32_t>(input, output, values, value_stride, sort_by_value,
                                    abort_when_nan_found, workspace, parts, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

struct Fp32MultiScratch {
  int* partial_hist;
  int* partial_nan;
  int* thresholds;
  int* remain;
  int* output_count;
  int* has_nan;
};

Fp32MultiScratch split_fp32_multi_scratch(
    int* scratch, int rows, int parts) {
  const int64_t hist_size =
      static_cast<int64_t>(rows) * parts * kRadix;
  const int64_t partial_size = static_cast<int64_t>(rows) * parts;
  Fp32MultiScratch result;
  result.partial_hist = scratch;
  result.partial_nan = result.partial_hist + hist_size;
  result.thresholds = result.partial_nan + partial_size;
  result.remain = result.thresholds + 4 * rows;
  result.output_count = result.remain + rows;
  result.has_nan = result.output_count + rows;
  return result;
}

__device__ __forceinline__ void fp32_multi_part_range(
    int64_t width, int part, int parts, int64_t* begin, int64_t* end) {
  *begin = part == 0 ? 0 : ((width * part / parts) & ~int64_t{3});
  *end = part + 1 == parts ? width
                           : ((width * (part + 1) / parts) & ~int64_t{3});
}

template <typename Fn>
__device__ __forceinline__ void for_each_fp32_part_element(
    const float* __restrict__ row, int64_t begin, int64_t end, int tid,
    int threads, Fn&& fn) {
  const int64_t aligned_end = end & ~int64_t{3};
  if ((reinterpret_cast<uintptr_t>(row) & uintptr_t{15}) == 0) {
    for (int64_t index = begin + static_cast<int64_t>(tid) * 4;
         index < aligned_end; index += static_cast<int64_t>(threads) * 4) {
      const Floatx4 values = load_floatx4(row + index);
#pragma unroll
      for (int item = 0; item < 4; ++item)
        fn(values.values[item], index + item);
    }
    for (int64_t index = aligned_end + tid; index < end; index += threads)
      fn(row[index], index);
  } else {
    for (int64_t index = begin + tid; index < end; index += threads)
      fn(row[index], index);
  }
}

template <int kByte>
__global__ void partial_fp32_histogram_kernel(
    const float* __restrict__ input, int* __restrict__ partial_hist,
    int* __restrict__ partial_nan, const int* __restrict__ thresholds,
    const int* __restrict__ has_nan, int64_t width, int parts) {
  __shared__ int histogram[kRadix];
  __shared__ int nan_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const int row_index = task / parts;
  if constexpr (kByte < 3) {
    if (has_nan[row_index]) return;
  }
  const int part = task - row_index * parts;
  int64_t begin = 0;
  int64_t end = 0;
  fp32_multi_part_range(width, part, parts, &begin, &end);
  const float* row = input + static_cast<int64_t>(row_index) * width;
  const int* row_thresholds = thresholds + 4 * row_index;
  const uint32_t expected_prefix =
      kByte == 3 ? 0u
      : (kByte == 2 ? static_cast<uint32_t>(row_thresholds[3])
      : (kByte == 1 ? ((static_cast<uint32_t>(row_thresholds[3]) << 8) |
                        static_cast<uint32_t>(row_thresholds[2]))
                    : ((static_cast<uint32_t>(row_thresholds[3]) << 16) |
                       (static_cast<uint32_t>(row_thresholds[2]) << 8) |
                       static_cast<uint32_t>(row_thresholds[1]))));
  for (int bin = tid; bin < kRadix; bin += blockDim.x)
    histogram[bin] = 0;
  if (tid == 0) nan_count = 0;
  __syncthreads();

  for_each_fp32_part_element(
      row, begin, end, tid, static_cast<int>(blockDim.x),
      [&](float value, int64_t) {
        const uint32_t bits = raw_bits(value);
        if constexpr (kByte == 3) {
          if (is_nan_key(bits)) atomicAdd(&nan_count, 1);
        }
        const uint32_t key = ordered_key_from_bits(bits);
        if constexpr (kByte == 3) {
          atomicAdd(&histogram[(key >> 24) & 0xFFu], 1);
        } else {
          if ((key >> (8 * (kByte + 1))) == expected_prefix)
            atomicAdd(&histogram[(key >> (8 * kByte)) & 0xFFu], 1);
        }
      });
  __syncthreads();

  int* destination =
      partial_hist + static_cast<int64_t>(task) * kRadix;
  for (int bin = tid; bin < kRadix; bin += blockDim.x)
    destination[bin] = histogram[bin];
  if constexpr (kByte == 3) {
    if (tid == 0) partial_nan[task] = nan_count;
  }
}

template <int kByte, typename OutIndexT>
__global__ void reduce_fp32_histogram_kernel(
    const int* __restrict__ partial_hist,
    const int* __restrict__ partial_nan, OutIndexT* __restrict__ output,
    int* __restrict__ thresholds, int* __restrict__ remain,
    int* __restrict__ output_count, int* __restrict__ has_nan,
    int64_t output_stride, int parts, int topk) {
  __shared__ int histogram[kRadix];
  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  if constexpr (kByte < 3) {
    if (has_nan[row_index]) return;
  }
  if (tid < kRadix) {
    int count = 0;
    for (int part = 0; part < parts; ++part)
      count += partial_hist[
          (static_cast<int64_t>(row_index) * parts + part) * kRadix + tid];
    histogram[tid] = count;
  }
  if constexpr (kByte == 3) {
    if (tid == 0) {
      int row_nan_count = 0;
      for (int part = 0; part < parts; ++part)
        row_nan_count += partial_nan[row_index * parts + part];
      has_nan[row_index] = row_nan_count != 0;
      output_count[row_index] = 0;
      remain[row_index] = topk;
      if (row_nan_count != 0)
        output[static_cast<int64_t>(row_index) * output_stride] =
            static_cast<OutIndexT>(kNanSentinel);
    }
  }
  __syncthreads();
  if (has_nan[row_index]) return;
  const int wanted = kByte == 3 ? topk : remain[row_index];
  warp_select(histogram, wanted, thresholds + 4 * row_index + kByte,
              remain + row_index);
}

template <typename OutIndexT>
__global__ void finish_fp32_multi_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ output,
    const int* __restrict__ thresholds, int* __restrict__ remain,
    int* __restrict__ output_count, const int* __restrict__ has_nan,
    int64_t width, int64_t output_stride, float* __restrict__ values,
    int64_t value_stride, int parts, int topk, bool return_value) {
  const int tid = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const int row_index = task / parts;
  if (has_nan[row_index]) return;
  const int part = task - row_index * parts;
  int64_t begin = 0;
  int64_t end = 0;
  fp32_multi_part_range(width, part, parts, &begin, &end);
  const float* row = input + static_cast<int64_t>(row_index) * width;
  OutIndexT* indices =
      output + static_cast<int64_t>(row_index) * output_stride;
  float* row_values =
      values ? values + static_cast<int64_t>(row_index) * value_stride : nullptr;
  const int* row_thresholds = thresholds + 4 * row_index;
  const uint32_t pivot_key =
      (static_cast<uint32_t>(row_thresholds[3]) << 24) |
      (static_cast<uint32_t>(row_thresholds[2]) << 16) |
      (static_cast<uint32_t>(row_thresholds[1]) << 8) |
      static_cast<uint32_t>(row_thresholds[0]);

  for_each_fp32_part_element(
      row, begin, end, tid, static_cast<int>(blockDim.x),
      [&](float value, int64_t index) {
        const uint32_t key = ordered_key(value);
        if (key > pivot_key) {
          const int position = atomicAdd(output_count + row_index, 1);
          if (position < topk)
            store_topk_result(indices, row_values, return_value, position,
                              index, value);
        } else if (key == pivot_key) {
          const int previous = atomicAdd(remain + row_index, -1);
          if (previous > 0)
            store_topk_result(indices, row_values, return_value,
                              topk - previous, index, value);
        }
      });
}

template <typename OutIndexT>
void launch_topk_fp32_multi_typed(
    const float* input_ptr, OutIndexT* output_ptr,
    const Fp32MultiScratch& buffers, int rows, int parts,
    int worker_threads, int64_t width, int64_t output_stride, float* values,
    int64_t value_stride, int topk, bool return_value, musaStream_t stream) {
  const int tasks = rows * parts;
  partial_fp32_histogram_kernel<3><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, buffers.partial_hist, buffers.partial_nan,
      buffers.thresholds, buffers.has_nan, width, parts);
  reduce_fp32_histogram_kernel<3, OutIndexT><<<rows, 256, 0, stream>>>(
      buffers.partial_hist, buffers.partial_nan, output_ptr,
      buffers.thresholds, buffers.remain, buffers.output_count,
      buffers.has_nan, output_stride, parts, topk);
  partial_fp32_histogram_kernel<2><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, buffers.partial_hist, buffers.partial_nan,
      buffers.thresholds, buffers.has_nan, width, parts);
  reduce_fp32_histogram_kernel<2, OutIndexT><<<rows, 256, 0, stream>>>(
      buffers.partial_hist, buffers.partial_nan, output_ptr,
      buffers.thresholds, buffers.remain, buffers.output_count,
      buffers.has_nan, output_stride, parts, topk);
  partial_fp32_histogram_kernel<1><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, buffers.partial_hist, buffers.partial_nan,
      buffers.thresholds, buffers.has_nan, width, parts);
  reduce_fp32_histogram_kernel<1, OutIndexT><<<rows, 256, 0, stream>>>(
      buffers.partial_hist, buffers.partial_nan, output_ptr,
      buffers.thresholds, buffers.remain, buffers.output_count,
      buffers.has_nan, output_stride, parts, topk);
  partial_fp32_histogram_kernel<0><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, buffers.partial_hist, buffers.partial_nan,
      buffers.thresholds, buffers.has_nan, width, parts);
  reduce_fp32_histogram_kernel<0, OutIndexT><<<rows, 256, 0, stream>>>(
      buffers.partial_hist, buffers.partial_nan, output_ptr,
      buffers.thresholds, buffers.remain, buffers.output_count,
      buffers.has_nan, output_stride, parts, topk);
  finish_fp32_multi_kernel<OutIndexT><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, output_ptr, buffers.thresholds, buffers.remain,
      buffers.output_count, buffers.has_nan, width, output_stride, values,
      value_stride, parts, topk, return_value);
}

void launch_topk_fp32_multi(
    const at::Tensor& input, at::Tensor& output, at::Tensor& scratch,
    int64_t parts64, int64_t worker_threads64,
    const c10::optional<at::Tensor>& output_value = c10::nullopt,
    bool abort_when_nan_found = true) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  TORCH_CHECK(output.device() == input.device() &&
                  scratch.device() == input.device(),
              "output/scratch device mismatch");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
  TORCH_CHECK((output.scalar_type() == at::kInt ||
               output.scalar_type() == at::kLong) &&
                  scratch.scalar_type() == at::kInt,
              "output must be int32/int64; scratch must be int32");
  TORCH_CHECK(input.is_contiguous() && output.stride(1) == 1 &&
                  scratch.is_contiguous(),
              "MUSA FP32 multi-CTA topk requires contiguous input/scratch and "
              "output last dim");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scratch.dim() == 1,
              "invalid tensor ranks");
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kFloat &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be FP32 [batch, topk]");
  TORCH_CHECK(output.size(0) == input.size(0) && topk > 0 &&
                  topk <= kMaxTopK && input.size(1) > topk &&
                  input.size(1) < (1 << 23),
              "invalid FP32 multi-CTA shape");
  TORCH_CHECK(parts64 > 1 && parts64 <= 64, "parts must be in [2, 64]");
  TORCH_CHECK(worker_threads64 == 128 || worker_threads64 == 256 ||
                  worker_threads64 == 512,
              "worker_threads must be 128, 256, or 512");

  const int rows = static_cast<int>(input.size(0));
  if (rows == 0) return;
  const int parts = static_cast<int>(parts64);
  const int worker_threads = static_cast<int>(worker_threads64);
  const int64_t required =
      static_cast<int64_t>(rows) * parts * kRadix +
      static_cast<int64_t>(rows) * parts + 7LL * rows;
  TORCH_CHECK(scratch.numel() >= required, "scratch tensor is too small");
  const int64_t width = input.size(1);
  const int64_t output_stride = output.stride(0);
  const int64_t value_stride =
      output_value.has_value() ? output_value->stride(0) : 0;
  float* value_ptr =
      output_value.has_value() ? output_value->data_ptr<float>() : nullptr;
  const Fp32MultiScratch buffers = split_fp32_multi_scratch(
      scratch.data_ptr<int>(), rows, parts);
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(input.device().index());
  if (output.scalar_type() == at::kInt)
    launch_topk_fp32_multi_typed(
        input.data_ptr<float>(), output.data_ptr<int32_t>(), buffers, rows,
        parts, worker_threads, width, output_stride, value_ptr, value_stride,
        topk, output_value.has_value(), stream);
  else
    launch_topk_fp32_multi_typed(
        input.data_ptr<float>(), output.data_ptr<int64_t>(), buffers, rows,
        parts, worker_threads, width, output_stride, value_ptr, value_stride,
        topk, output_value.has_value(), stream);
  if (abort_when_nan_found) {
    if (output.scalar_type() == at::kInt)
      launch_nan_guard(output.data_ptr<int32_t>(), rows, output_stride, stream);
    else
      launch_nan_guard(output.data_ptr<int64_t>(), rows, output_stride, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

template <typename OutIndexT>
__global__ void output_idx_offset_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    const int* __restrict__ end_ptr, const int* __restrict__ offset_ptr,
    int full_length, int topk, const int* __restrict__ begin_ptr = nullptr) {
  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 0) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  const int64_t offset = offset_ptr[row_index];
  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    const OutIndexT index = row[position];
    if (index != static_cast<OutIndexT>(kNanSentinel))
      row[position] = static_cast<OutIndexT>(
          static_cast<int64_t>(index) + offset);
  }
}

void launch_output_idx_offset(
    at::Tensor& output, const c10::optional<at::Tensor>& end,
    const at::Tensor& offset, int64_t full_length64,
    const c10::optional<at::Tensor>& begin = c10::nullopt) {
  TORCH_CHECK(output.device().type() == c10::DeviceType::PrivateUse1 &&
                  offset.device() == output.device() &&
                  (!begin.has_value() || begin->device() == output.device()) &&
                  (!end.has_value() || end->device() == output.device()),
              "output/begin/end/offset must be MUSA tensors on the same device");
  TORCH_CHECK(output.dim() == 2 && output.stride(1) == 1 &&
                  (output.scalar_type() == at::kInt ||
                   output.scalar_type() == at::kLong),
              "output must be contiguous-last-dim int32/int64 [batch, topk]");
  TORCH_CHECK(offset.scalar_type() == at::kInt && offset.dim() == 1 &&
                  offset.size(0) == output.size(0) && offset.is_contiguous(),
              "offset must be contiguous int32 [batch]");
  TORCH_CHECK(!begin.has_value() ||
                  (begin->scalar_type() == at::kInt && begin->dim() == 1 &&
                   begin->size(0) == output.size(0) && begin->is_contiguous()),
              "begin must be contiguous int32 [batch]");
  TORCH_CHECK(!end.has_value() ||
                  (end->scalar_type() == at::kInt && end->dim() == 1 &&
                   end->size(0) == output.size(0) && end->is_contiguous()),
              "end must be contiguous int32 [batch]");
  const int rows = static_cast<int>(output.size(0));
  if (rows == 0) return;
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(full_length64 > 0 && full_length64 < (1 << 23),
              "full_length must be in (0, 2^23)");
  const int full_length = static_cast<int>(full_length64);
  const int* begin_ptr = begin.has_value() ? begin->data_ptr<int>() : nullptr;
  const int* end_ptr = end.has_value() ? end->data_ptr<int>() : nullptr;
  const int* offset_ptr = offset.data_ptr<int>();
  at::musa::MUSAGuard guard(output.device());
  const auto stream = at::musa::getCurrentMUSAStream(output.device().index());
  if (output.scalar_type() == at::kInt)
    output_idx_offset_kernel<int32_t><<<rows, 256, 0, stream>>>(
        output.data_ptr<int32_t>(), output.stride(0), end_ptr, offset_ptr,
        full_length, topk, begin_ptr);
  else
    output_idx_offset_kernel<int64_t><<<rows, 256, 0, stream>>>(
        output.data_ptr<int64_t>(), output.stride(0), end_ptr, offset_ptr,
        full_length, topk, begin_ptr);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}


constexpr int kSortBucketBits = 8;
constexpr int kSortBuckets = 1 << kSortBucketBits;
constexpr int kSortBucketMask = kSortBuckets - 1;
constexpr int kMaxBucket = 32;

template <typename OutIndexT, typename ValueT, bool kCarryValue, int kTopkBuf>
__global__ void sort_output_offset_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    ValueT* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, const int* __restrict__ offset_ptr,
    int full_length, int topk, const int* __restrict__ begin_ptr = nullptr) {
  __shared__ int keys[kTopkBuf];
  __shared__ int staged[kTopkBuf];
  __shared__ int sorted[kTopkBuf];
  __shared__ ValueT value_in[kCarryValue ? kTopkBuf : 1];
  __shared__ ValueT value_out[kCarryValue ? kTopkBuf : 1];
  __shared__ int histogram[kSortBuckets + 1];
  __shared__ int cursor[kSortBuckets];
  __shared__ int bucket_limit;
  const int threads = static_cast<int>(blockDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 0) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  const int64_t offset =
      offset_ptr ? static_cast<int64_t>(offset_ptr[row_index]) : 0;
  ValueT* row_values =
      kCarryValue ? values + static_cast<int64_t>(row_index) * value_stride
                  : nullptr;
  if constexpr (kCarryValue) {
    for (int position = tid; position < valid_count; position += threads)
      value_in[position] = row_values[position];
  }
  __syncthreads();
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) {
    for (int position = 1 + tid; position < valid_count; position += threads)
      row[position] = static_cast<OutIndexT>(
          static_cast<int64_t>(row[position]) + offset);
    return;
  }
  if (valid_count == 1) {
    if (tid == 0) {
      row[0] = static_cast<OutIndexT>(static_cast<int64_t>(row[0]) + offset);
    }
    return;
  }
  if (full_length > kSortBuckets * 256) {
    for (int position = tid; position < valid_count; position += threads)
      keys[position] = static_cast<int>(row[position]);
    __syncthreads();
    for (int sequence = 2; sequence <= kTopkBuf; sequence <<= 1) {
      for (int distance = sequence >> 1; distance > 0; distance >>= 1) {
        for (int position = tid; position < kTopkBuf; position += threads) {
          const int partner = position ^ distance;
          if (partner <= position) continue;
          const bool ascending = (position & sequence) == 0;
          const int left = position < valid_count ? keys[position] : INT_MAX;
          const int right = partner < valid_count ? keys[partner] : INT_MAX;
          if (partner < valid_count &&
              ((ascending && left > right) || (!ascending && left < right))) {
            keys[position] = right;
            keys[partner] = left;
            if constexpr (kCarryValue) {
              const ValueT carried = value_in[position];
              value_in[position] = value_in[partner];
              value_in[partner] = carried;
            }
          }
        }
        __syncthreads();
      }
    }
    for (int position = tid; position < valid_count; position += threads) {
      row[position] = static_cast<OutIndexT>(
          static_cast<int64_t>(keys[position]) + offset);
      if constexpr (kCarryValue) row_values[position] = value_in[position];
    }
    return;
  }
  for (int bucket = tid; bucket <= kSortBuckets; bucket += threads)
    histogram[bucket] = 0;
  if (tid == 0) bucket_limit = 0;
  __syncthreads();
  for (int position = tid; position < valid_count; position += threads) {
    const int key = static_cast<int>(row[position]);
    keys[position] = key;
    atomicAdd(&histogram[key >> kSortBucketBits], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int running = 0;
    int largest = 0;
    for (int bucket = 0; bucket < kSortBuckets; ++bucket) {
      const int count = histogram[bucket];
      histogram[bucket] = running;
      cursor[bucket] = running;
      running += count;
      largest = count > largest ? count : largest;
    }
    bucket_limit = largest;
  }
  __syncthreads();
  if (bucket_limit > kMaxBucket) {
    for (int position = tid; position < kTopkBuf; position += threads)
      staged[position] = position < valid_count ? keys[position] : INT_MAX;
    __syncthreads();
    for (int position = tid; position < valid_count; position += threads) {
      const int self = staged[position];
      int rank = 0;
      for (int other = 0; other < kTopkBuf; ++other) {
        const int value = staged[other];
        rank += static_cast<int>(value < self) +
            static_cast<int>(value == self && other < position);
      }
      sorted[rank] = self;
      if constexpr (kCarryValue) value_out[rank] = value_in[position];
    }
    __syncthreads();
  } else {
    for (int position = tid; position < valid_count; position += threads) {
      const int key = keys[position];
      const int slot = atomicAdd(&cursor[key >> kSortBucketBits], 1);
      staged[slot] = key;
    }
    __syncthreads();
    for (int position = tid; position < valid_count; position += threads) {
      const int key = keys[position];
      const int bucket = key >> kSortBucketBits;
      const int low = key & kSortBucketMask;
      const int begin = histogram[bucket];
      const int end = cursor[bucket];
      int rank = 0;
      for (int slot = begin; slot < end; ++slot)
        rank += static_cast<int>((staged[slot] & kSortBucketMask) < low);
      sorted[begin + rank] = key;
      if constexpr (kCarryValue) value_out[begin + rank] = value_in[position];
    }
    __syncthreads();
  }
  for (int position = tid; position < valid_count; position += threads) {
    row[position] = static_cast<OutIndexT>(
        static_cast<int64_t>(sorted[position]) + offset);
    if constexpr (kCarryValue) row_values[position] = value_out[position];
  }
}

template <typename OutIndexT, int kTopkBuf>
static void launch_sort_output_offset_typed(
    at::Tensor& output, const c10::optional<at::Tensor>& output_value,
    const int* end_ptr, const int* offset_ptr, int full_length, int topk,
    int threads, musaStream_t stream, const int* begin_ptr = nullptr) {
  OutIndexT* out_ptr = output.data_ptr<OutIndexT>();
  const int64_t out_stride = output.stride(0);
  const int rows = static_cast<int>(output.size(0));
  if (!output_value.has_value()) {
    sort_output_offset_kernel<OutIndexT, int, false, kTopkBuf>
        <<<rows, threads, 0, stream>>>(
            out_ptr, out_stride, static_cast<int*>(nullptr), 0, end_ptr,
            offset_ptr, full_length, topk, begin_ptr);
  } else if (output_value->scalar_type() == at::kFloat) {
    sort_output_offset_kernel<OutIndexT, float, true, kTopkBuf>
        <<<rows, threads, 0, stream>>>(
            out_ptr, out_stride, output_value->data_ptr<float>(),
            output_value->stride(0), end_ptr, offset_ptr, full_length, topk,
            begin_ptr);
  } else {
    sort_output_offset_kernel<OutIndexT, __mt_bfloat16, true, kTopkBuf>
        <<<rows, threads, 0, stream>>>(
            out_ptr, out_stride,
            reinterpret_cast<__mt_bfloat16*>(output_value->data_ptr()),
            output_value->stride(0), end_ptr, offset_ptr, full_length, topk,
            begin_ptr);
  }
}

void launch_sort_output_fused(
    at::Tensor& output, const c10::optional<at::Tensor>& output_value,
    const c10::optional<at::Tensor>& end,
    const c10::optional<at::Tensor>& offset, int64_t full_length64,
    const c10::optional<at::Tensor>& begin = c10::nullopt) {
  TORCH_CHECK(output.device().type() == c10::DeviceType::PrivateUse1 &&
                  (!begin.has_value() || begin->device() == output.device()) &&
                  (!end.has_value() || end->device() == output.device()) &&
                  (!offset.has_value() || offset->device() == output.device()),
              "output/begin/end/offset must be MUSA tensors on the same device");
  TORCH_CHECK(output.dim() == 2 && output.stride(1) == 1 &&
                  (output.scalar_type() == at::kInt ||
                   output.scalar_type() == at::kLong),
              "output must be contiguous-last-dim int32/int64 [batch, topk]");
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->dim() == 2 &&
                   output_value->sizes() == output.sizes() &&
                   output_value->stride(1) == 1 &&
                   (output_value->scalar_type() == at::kBFloat16 ||
                    output_value->scalar_type() == at::kFloat)),
              "output_value must be BF16/FP32 [batch, topk]");
  TORCH_CHECK(!begin.has_value() ||
                  (begin->scalar_type() == at::kInt && begin->dim() == 1 &&
                   begin->size(0) == output.size(0) && begin->is_contiguous()),
              "begin must be contiguous int32 [batch]");
  TORCH_CHECK(!end.has_value() ||
                  (end->scalar_type() == at::kInt && end->dim() == 1 &&
                   end->size(0) == output.size(0) && end->is_contiguous()),
              "end must be contiguous int32 [batch]");
  TORCH_CHECK(!offset.has_value() ||
                  (offset->scalar_type() == at::kInt && offset->dim() == 1 &&
                   offset->size(0) == output.size(0) && offset->is_contiguous()),
              "offset must be contiguous int32 [batch]");
  const int rows = static_cast<int>(output.size(0));
  if (rows == 0) return;
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(topk <= 1024, "fused epilogue supports topk <= 1024");
  TORCH_CHECK(full_length64 > 0 && full_length64 < (1 << 23),
              "full_length must be in (0, 2^23)");
  const int full_length = static_cast<int>(full_length64);
  const int* begin_ptr = begin.has_value() ? begin->data_ptr<int>() : nullptr;
  const int* end_ptr = end.has_value() ? end->data_ptr<int>() : nullptr;
  const int* offset_ptr = offset.has_value() ? offset->data_ptr<int>() : nullptr;
  const int threads = topk >= 512 ? 512 : (topk >= 256 ? 256 : 128);
  at::musa::MUSAGuard guard(output.device());
  const auto stream = at::musa::getCurrentMUSAStream(output.device().index());
  if (output.scalar_type() == at::kInt) {
    if (topk <= 512)
      launch_sort_output_offset_typed<int32_t, 512>(
          output, output_value, end_ptr, offset_ptr, full_length, topk, threads,
          stream, begin_ptr);
    else
      launch_sort_output_offset_typed<int32_t, 1024>(
          output, output_value, end_ptr, offset_ptr, full_length, topk, threads,
          stream, begin_ptr);
  } else {
    if (topk <= 512)
      launch_sort_output_offset_typed<int64_t, 512>(
          output, output_value, end_ptr, offset_ptr, full_length, topk, threads,
          stream, begin_ptr);
    else
      launch_sort_output_offset_typed<int64_t, 1024>(
          output, output_value, end_ptr, offset_ptr, full_length, topk, threads,
          stream, begin_ptr);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

template <typename OutIndexT, typename ValueT, bool kSortByValue,
          bool kCarryValue>
__global__ void sort_output_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    ValueT* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  __shared__ OutIndexT shared_indices[kSortOutputSmallCap];
  __shared__ ValueT shared_values[kCarryValue ? kSortOutputSmallCap : 1];

  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;
  ValueT* row_values =
      kCarryValue ? values + static_cast<int64_t>(row_index) * value_stride
                  : nullptr;

  int sort_width = 1;
  while (sort_width < valid_count) sort_width <<= 1;
  for (int position = static_cast<int>(threadIdx.x); position < sort_width;
       position += static_cast<int>(blockDim.x)) {
    if (position < valid_count) {
      shared_indices[position] = row[position];
      if constexpr (kCarryValue)
        shared_values[position] = row_values[position];
    } else if constexpr (kSortByValue) {
      shared_indices[position] = static_cast<OutIndexT>(-1);
      shared_values[position] = -INFINITY;
    } else {
      shared_indices[position] = std::numeric_limits<OutIndexT>::max();
      if constexpr (kCarryValue) shared_values[position] = ValueT{};
    }
  }
  __syncthreads();

  for (int sequence = 2; sequence <= sort_width; sequence <<= 1) {
    for (int distance = sequence >> 1; distance > 0; distance >>= 1) {
      for (int position = static_cast<int>(threadIdx.x);
           position < sort_width;
           position += static_cast<int>(blockDim.x)) {
        const int partner = position ^ distance;
        if (partner <= position) continue;
        bool ascending = (position & sequence) == 0;
        if constexpr (kSortByValue) ascending = !ascending;

        bool greater;
        bool less;
        if constexpr (kSortByValue) {
          const ValueT left = shared_values[position];
          const ValueT right = shared_values[partner];
          const bool left_valid = shared_indices[position] >= 0;
          const bool right_valid = shared_indices[partner] >= 0;
          greater = left > right ||
              (left == right && left_valid > right_valid);
          less = left < right ||
              (left == right && left_valid < right_valid);
        } else {
          greater = shared_indices[position] > shared_indices[partner];
          less = shared_indices[position] < shared_indices[partner];
        }
        if ((ascending && greater) || (!ascending && less)) {
          const OutIndexT index = shared_indices[position];
          shared_indices[position] = shared_indices[partner];
          shared_indices[partner] = index;
          if constexpr (kCarryValue) {
            const ValueT value = shared_values[position];
            shared_values[position] = shared_values[partner];
            shared_values[partner] = value;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    row[position] = shared_indices[position];
    if constexpr (kCarryValue)
      row_values[position] = shared_values[position];
  }
}

template <typename OutIndexT>
__global__ void radix_sort_large_index_output_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  using BlockRadixSort = cub::BlockRadixSort<uint32_t, 1024, 8>;
  __shared__ typename BlockRadixSort::TempStorage sort_storage;

  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;

  const int end_bit = full_length < (1 << 16)
                          ? 16
                          : (full_length < (1 << 20) ? 20 : 23);
  const uint32_t sentinel = (1u << end_bit) - 1u;
  uint32_t items[8];
#pragma unroll
  for (int item = 0; item < 8; ++item) {
    const int position = item * 1024 + static_cast<int>(threadIdx.x);
    items[item] = position < valid_count
                      ? static_cast<uint32_t>(row[position])
                      : sentinel;
  }
  BlockRadixSort(sort_storage).Sort(items, 0, end_bit);
#pragma unroll
  for (int item = 0; item < 8; ++item) {
    const int position = static_cast<int>(threadIdx.x) * 8 + item;
    if (position < valid_count)
      row[position] = static_cast<OutIndexT>(items[item]);
  }
}

template <typename OutIndexT, typename ValueT, bool kCarryValue>
__global__ void sort_output_large_index_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    ValueT* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  // Indices are < 2^23 so int32 fits; 4B values reuse primary SMEM after sort
  // via uint16 orig_pos to keep total SMEM <= 48 KB on MP31.
  constexpr bool kUsePosGather = kCarryValue && (sizeof(ValueT) > 2);
  constexpr bool kDirectCarryValue = kCarryValue && !kUsePosGather;
  using GatherValueT = std::conditional_t<kUsePosGather, ValueT, int32_t>;
  __shared__ union {
    int32_t indices[kSortOutputLargeCap];
    GatherValueT gathered_values[kUsePosGather ? kSortOutputLargeCap : 1];
  } shared_primary;
  __shared__ union {
    ValueT values[kDirectCarryValue ? kSortOutputLargeCap : 1];
    uint16_t orig_pos[kUsePosGather ? kSortOutputLargeCap : 1];
  } shared_secondary;
  static_assert(sizeof(shared_primary) + sizeof(shared_secondary) <= 49152,
                "sort_output_large_index_kernel exceeds 48 KB SMEM");
  static_assert(kSortOutputLargeCap < 0xFFFFu,
                "orig_pos sentinel 0xFFFFu requires kSortOutputLargeCap < 0xFFFFu");

  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;
  ValueT* row_values =
      kCarryValue ? values + static_cast<int64_t>(row_index) * value_stride
                  : nullptr;

  int sort_width = 1;
  while (sort_width < valid_count) sort_width <<= 1;
  for (int position = static_cast<int>(threadIdx.x); position < sort_width;
       position += static_cast<int>(blockDim.x)) {
    if (position < valid_count) {
      shared_primary.indices[position] = static_cast<int32_t>(row[position]);
      if constexpr (kDirectCarryValue)
        shared_secondary.values[position] = row_values[position];
      else if constexpr (kUsePosGather)
        shared_secondary.orig_pos[position] = static_cast<uint16_t>(position);
    } else {
      shared_primary.indices[position] = std::numeric_limits<int32_t>::max();
      if constexpr (kDirectCarryValue)
        shared_secondary.values[position] = ValueT{};
      else if constexpr (kUsePosGather)
        shared_secondary.orig_pos[position] = 0xFFFFu;
    }
  }
  __syncthreads();

  for (int sequence = 2; sequence <= sort_width; sequence <<= 1) {
    for (int distance = sequence >> 1; distance > 0; distance >>= 1) {
      for (int position = static_cast<int>(threadIdx.x);
           position < sort_width;
           position += static_cast<int>(blockDim.x)) {
        const int partner = position ^ distance;
        if (partner <= position) continue;
        const bool ascending = (position & sequence) == 0;
        const int32_t left = shared_primary.indices[position];
        const int32_t right = shared_primary.indices[partner];
        if ((ascending && left > right) || (!ascending && left < right)) {
          shared_primary.indices[position] = right;
          shared_primary.indices[partner] = left;
          if constexpr (kDirectCarryValue) {
            const ValueT value = shared_secondary.values[position];
            shared_secondary.values[position] = shared_secondary.values[partner];
            shared_secondary.values[partner] = value;
          } else if constexpr (kUsePosGather) {
            const uint16_t orig = shared_secondary.orig_pos[position];
            shared_secondary.orig_pos[position] =
                shared_secondary.orig_pos[partner];
            shared_secondary.orig_pos[partner] = orig;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    row[position] = static_cast<OutIndexT>(shared_primary.indices[position]);
    if constexpr (kDirectCarryValue)
      row_values[position] = shared_secondary.values[position];
  }
  if constexpr (kUsePosGather) {
    __syncthreads();
    for (int position = static_cast<int>(threadIdx.x); position < valid_count;
         position += static_cast<int>(blockDim.x)) {
      shared_primary.gathered_values[position] =
          row_values[shared_secondary.orig_pos[position]];
    }
    __syncthreads();
    for (int position = static_cast<int>(threadIdx.x); position < valid_count;
         position += static_cast<int>(blockDim.x)) {
      row_values[position] = shared_primary.gathered_values[position];
    }
  }
}

template <typename OutIndexT>
__global__ void sort_output_large_value_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  __shared__ union {
    uint32_t keys[kSortOutputLargeCap];
    int32_t indices[kSortOutputLargeCap];
  } shared_primary;
  __shared__ uint16_t shared_orig_pos[kSortOutputLargeCap];
  static_assert(sizeof(shared_primary) + sizeof(shared_orig_pos) <= 49152,
                "sort_output_large_value_kernel exceeds 48 KB SMEM");
  static_assert(kSortOutputLargeCap < 0xFFFFu,
                "orig_pos sentinel 0xFFFFu requires kSortOutputLargeCap < 0xFFFFu");

  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;
  float* row_values = values + static_cast<int64_t>(row_index) * value_stride;

  int sort_width = 1;
  while (sort_width < valid_count) sort_width <<= 1;
  for (int position = static_cast<int>(threadIdx.x); position < sort_width;
       position += static_cast<int>(blockDim.x)) {
    if (position < valid_count) {
      shared_primary.keys[position] = ordered_key(row_values[position]);
      shared_orig_pos[position] = static_cast<uint16_t>(position);
    } else {
      shared_primary.keys[position] = 0u;
      shared_orig_pos[position] = 0xFFFFu;
    }
  }
  __syncthreads();

  for (int sequence = 2; sequence <= sort_width; sequence <<= 1) {
    for (int distance = sequence >> 1; distance > 0; distance >>= 1) {
      for (int position = static_cast<int>(threadIdx.x);
           position < sort_width;
           position += static_cast<int>(blockDim.x)) {
        const int partner = position ^ distance;
        if (partner <= position) continue;
        const bool descending = (position & sequence) == 0;
        const uint32_t left_key = shared_primary.keys[position];
        const uint32_t right_key = shared_primary.keys[partner];
        const uint16_t left_pos = shared_orig_pos[position];
        const uint16_t right_pos = shared_orig_pos[partner];
        const bool left_valid = left_pos != 0xFFFFu;
        const bool right_valid = right_pos != 0xFFFFu;
        auto is_less = [](bool a_valid, uint32_t a_key, uint16_t a_pos,
                          bool b_valid, uint32_t b_key, uint16_t b_pos) {
          if (a_valid != b_valid) return !a_valid;
          if (a_key != b_key) return a_key < b_key;
          return a_pos > b_pos;
        };
        const bool should_swap =
            descending
                ? is_less(left_valid, left_key, left_pos, right_valid,
                          right_key, right_pos)
                : is_less(right_valid, right_key, right_pos, left_valid,
                          left_key, left_pos);
        if (should_swap) {
          shared_primary.keys[position] = right_key;
          shared_primary.keys[partner] = left_key;
          shared_orig_pos[position] = right_pos;
          shared_orig_pos[partner] = left_pos;
        }
      }
      __syncthreads();
    }
  }

  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    row_values[position] = value_from_ordered_key(shared_primary.keys[position]);
  }
  __syncthreads();
  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    shared_primary.indices[position] =
        static_cast<int32_t>(row[shared_orig_pos[position]]);
  }
  __syncthreads();
  for (int position = static_cast<int>(threadIdx.x); position < valid_count;
       position += static_cast<int>(blockDim.x)) {
    row[position] = static_cast<OutIndexT>(shared_primary.indices[position]);
  }
}



__device__ __forceinline__ unsigned long long value_sort_pack(
    unsigned key, int index) {
  return (static_cast<unsigned long long>(key) << 24) |
         (static_cast<unsigned long long>(index) << 1) | 1ull;
}

__device__ __forceinline__ int value_sort_bucket(
    unsigned key, unsigned low, unsigned span) {
  if (span == 0u) return 0;
  const unsigned long long scaled =
      (static_cast<unsigned long long>(key - low) *
       static_cast<unsigned long long>(kValueSortBuckets - 1)) /
      span;
  return static_cast<int>(scaled);
}

template <typename OutIndexT, bool kParallelPrefix>
__device__ __forceinline__ void sort_selected_row_by_value_impl(
    OutIndexT* __restrict__ indices, float* __restrict__ row_values,
    int valid_count, int topk, int* __restrict__ scratch) {
  unsigned* s_key = reinterpret_cast<unsigned*>(scratch);
  int* s_idx = scratch + kValueSortFastMax;
  int* s_staged = scratch + 2 * kValueSortFastMax;
  int* s_hist = scratch + 3 * kValueSortFastMax;
  int* s_cursor = s_hist + kValueSortBuckets;
  int* s_prefix = s_cursor + kValueSortBuckets;
  unsigned* s_low = reinterpret_cast<unsigned*>(s_prefix + kValueSortBuckets + 1);
  unsigned* s_high = s_low + 1;
  int* s_max_bucket = reinterpret_cast<int*>(s_low + 2);

  const int tid = static_cast<int>(threadIdx.x);
  const int block_threads = static_cast<int>(blockDim.x);
  if (tid == 0) {
    *s_low = 0xFFFFFFFFu;
    *s_high = 0u;
    *s_max_bucket = 0;
  }
  for (int b = tid; b < kValueSortBuckets; b += block_threads) s_hist[b] = 0;
  __syncthreads();

  unsigned local_low = 0xFFFFFFFFu;
  unsigned local_high = 0u;
  for (int i = tid; i < valid_count; i += block_threads) {
    const unsigned key = ordered_key(row_values[i]);
    s_key[i] = key;
    s_idx[i] = static_cast<int>(indices[i]);
    local_low = key < local_low ? key : local_low;
    local_high = key > local_high ? key : local_high;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned other_low = __shfl_xor_sync(0xFFFFFFFFu, local_low, offset);
    const unsigned other_high = __shfl_xor_sync(0xFFFFFFFFu, local_high, offset);
    local_low = other_low < local_low ? other_low : local_low;
    local_high = other_high > local_high ? other_high : local_high;
  }
  if ((tid & 31) == 0) {
    atomicMin(s_low, local_low);
    atomicMax(s_high, local_high);
  }
  __syncthreads();

  const unsigned low = *s_low;
  const unsigned span = *s_high - low;
  if (span == 0u) return;
  for (int i = tid; i < valid_count; i += block_threads)
    atomicAdd(&s_hist[value_sort_bucket(s_key[i], low, span)], 1);
  __syncthreads();

  if constexpr (kParallelPrefix) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int count = tid < kValueSortBuckets ? s_hist[tid] : 0;
    int inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, inclusive, offset);
      if (lane >= offset) inclusive += other;
    }
    if (tid < kValueSortBuckets && lane == 31) s_staged[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
      int warp_prefix = lane < (kValueSortBuckets / 32) ? s_staged[lane] : 0;
      const int warp_count = warp_prefix;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xFFFFFFFFu, warp_prefix, offset);
        if (lane >= offset) warp_prefix += other;
      }
      if (lane < (kValueSortBuckets / 32))
        s_staged[lane] = warp_prefix - warp_count;
    }
    __syncthreads();
    if (tid < kValueSortBuckets) {
      const int prefix = s_staged[warp] + inclusive - count;
      s_prefix[tid] = prefix;
      s_cursor[tid] = prefix;
      atomicMax(s_max_bucket, count);
      if (tid == kValueSortBuckets - 1)
        s_prefix[kValueSortBuckets] = prefix + count;
    }
  } else {
    if (tid == 0) {
      int running = 0;
      for (int b = 0; b < kValueSortBuckets; ++b) {
        s_prefix[b] = running;
        running += s_hist[b];
      }
      s_prefix[kValueSortBuckets] = running;
    }
    __syncthreads();
    for (int b = tid; b < kValueSortBuckets; b += block_threads) {
      s_cursor[b] = s_prefix[b];
      atomicMax(s_max_bucket, s_hist[b]);
    }
  }
  __syncthreads();

  if (*s_max_bucket <= kValueSortMaxBucket) {
    for (int i = tid; i < valid_count; i += block_threads) {
      const int b = value_sort_bucket(s_key[i], low, span);
      const int position = atomicAdd(&s_cursor[b], 1);
      s_staged[position] = (b << 12) | i;
    }
    __syncthreads();
    for (int p = tid; p < valid_count; p += block_threads) {
      const int entry = s_staged[p];
      const int i = entry & 0xFFFu;
      const int b = entry >> 12;
      const unsigned key = s_key[i];
      const int idx = s_idx[i];
      const int begin = s_prefix[b];
      const int bucket_end = s_prefix[b + 1];
      int greater_in_bucket = 0;
      for (int q = begin; q < bucket_end; ++q) {
        const int j = s_staged[q] & 0xFFFu;
        const unsigned kj = s_key[j];
        if (kj > key || (kj == key && s_idx[j] > idx)) ++greater_in_bucket;
      }
      const int position = (valid_count - bucket_end) + greater_in_bucket;
      indices[position] = static_cast<OutIndexT>(idx);
      row_values[position] = value_from_ordered_key(key);
    }
  } else {
    for (int b = tid; b <= kValueSortBuckets; b += block_threads) {
      s_staged[b] = 0;
    }
    __syncthreads();
    for (int i = tid; i < valid_count; i += block_threads) {
      const int b = value_sort_bucket(s_key[i], low, span);
      s_staged[b] = static_cast<int>(s_key[i]);
    }
    __syncthreads();
    for (int i = tid; i < valid_count; i += block_threads) {
      const int b = value_sort_bucket(s_key[i], low, span);
      if (static_cast<unsigned>(s_staged[b]) != s_key[i]) {
        atomicExch(&s_staged[kValueSortBuckets], 1);
      }
    }
    __syncthreads();
    if (s_staged[kValueSortBuckets] == 0) {
      for (int i = tid; i < valid_count; i += block_threads) {
        const int b = value_sort_bucket(s_key[i], low, span);
        const int slot = atomicAdd(&s_cursor[b], 1);
        const int position =
            (valid_count - s_prefix[b + 1]) + (slot - s_prefix[b]);
        indices[position] = static_cast<OutIndexT>(s_idx[i]);
        row_values[position] = value_from_ordered_key(s_key[i]);
      }
      return;
    }
    int sort_width = 1;
    while (sort_width < valid_count) sort_width <<= 1;
    for (int i = valid_count + tid; i < sort_width; i += block_threads) {
      s_key[i] = 0u;
      s_idx[i] = -1;
    }
    __syncthreads();
    for (int seq = 2; seq <= sort_width; seq <<= 1) {
      for (int dist = seq >> 1; dist > 0; dist >>= 1) {
        for (int pos = tid; pos < sort_width; pos += block_threads) {
          const int partner = pos ^ dist;
          if (partner <= pos) continue;
          const bool descending = (pos & seq) == 0;
          const unsigned kp = s_key[pos];
          const unsigned kq = s_key[partner];
          const int ip = s_idx[pos];
          const int iq = s_idx[partner];
          const bool swap = descending ? (kp < kq || (kp == kq && ip < iq))
                                       : (kp > kq || (kp == kq && ip > iq));
          if (swap) {
            s_key[pos] = kq;
            s_key[partner] = kp;
            s_idx[pos] = iq;
            s_idx[partner] = ip;
          }
        }
        __syncthreads();
      }
    }
    for (int i = tid; i < valid_count; i += block_threads) {
      indices[i] = static_cast<OutIndexT>(s_idx[i]);
      row_values[i] = value_from_ordered_key(s_key[i]);
    }
  }
}

template <typename OutIndexT>
__device__ __forceinline__ void sort_selected_row_by_value(
    OutIndexT* __restrict__ indices, float* __restrict__ row_values,
    int valid_count, int topk, int* __restrict__ scratch) {
  sort_selected_row_by_value_impl<OutIndexT, false>(
      indices, row_values, valid_count, topk, scratch);
}

template <typename OutIndexT>
__global__ void sort_value_output_bucket_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  __shared__ unsigned s_key[kValueSortFastMax];
  __shared__ OutIndexT s_idx[kValueSortFastMax];
  __shared__ int s_staged[kValueSortFastMax];
  __shared__ int s_hist[kValueSortBuckets];
  __shared__ int s_cursor[kValueSortBuckets];
  __shared__ int s_prefix[kValueSortBuckets + 1];
  __shared__ unsigned s_low, s_high;
  __shared__ int s_max_bucket;

  const int tid = static_cast<int>(threadIdx.x);
  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;
  float* row_values = values + static_cast<int64_t>(row_index) * value_stride;

  if (tid == 0) {
    s_low = 0xFFFFFFFFu;
    s_high = 0u;
    s_max_bucket = 0;
  }
  for (int b = tid; b < kValueSortBuckets; b += blockDim.x) s_hist[b] = 0;
  __syncthreads();

  for (int i = tid; i < valid_count; i += blockDim.x) {
    const unsigned key = ordered_key(row_values[i]);
    s_key[i] = key;
    s_idx[i] = row[i];
    atomicMin(&s_low, key);
    atomicMax(&s_high, key);
  }
  __syncthreads();

  const unsigned low = s_low;
  const unsigned span = s_high - s_low;
  for (int i = tid; i < valid_count; i += blockDim.x)
    atomicAdd(&s_hist[value_sort_bucket(s_key[i], low, span)], 1);
  __syncthreads();

  if (tid == 0) {
    int running = 0;
    for (int b = 0; b < kValueSortBuckets; ++b) {
      s_prefix[b] = running;
      running += s_hist[b];
    }
    s_prefix[kValueSortBuckets] = running;
  }
  __syncthreads();
  for (int b = tid; b < kValueSortBuckets; b += blockDim.x) {
    s_cursor[b] = s_prefix[b];
    atomicMax(&s_max_bucket, s_hist[b]);
  }
  __syncthreads();

  if (s_max_bucket <= kValueSortMaxBucket) {
    for (int i = tid; i < valid_count; i += blockDim.x) {
      const int b = value_sort_bucket(s_key[i], low, span);
      const int position = atomicAdd(&s_cursor[b], 1);
      s_staged[position] = i;
    }
    __syncthreads();
    for (int p = tid; p < valid_count; p += blockDim.x) {
      const int i = s_staged[p];
      const unsigned key = s_key[i];
      const unsigned long long packed = value_sort_pack(key, s_idx[i]);
      const int b = value_sort_bucket(key, low, span);
      const int begin = s_prefix[b];
      const int bucket_end = s_prefix[b] + s_hist[b];
      int greater_in_bucket = 0;
      for (int q = begin; q < bucket_end; ++q) {
        const int j = s_staged[q];
        if (value_sort_pack(s_key[j], s_idx[j]) > packed) ++greater_in_bucket;
      }
      const int position = (valid_count - bucket_end) + greater_in_bucket;
      row[position] = s_idx[i];
      row_values[position] = value_from_ordered_key(key);
    }
  } else {
    for (int i = tid; i < valid_count; i += blockDim.x) {
      const unsigned long long packed = value_sort_pack(s_key[i], s_idx[i]);
      int greater = 0;
      for (int j = 0; j < valid_count; ++j)
        if (value_sort_pack(s_key[j], s_idx[j]) > packed) ++greater;
      row[greater] = s_idx[i];
      row_values[greater] = value_from_ordered_key(s_key[i]);
    }
  }
}

template <typename OutIndexT, int kThreads, int kItemsPerThread>
__global__ void radix_sort_packed_value_output_kernel(
    OutIndexT* __restrict__ output, int64_t output_stride,
    float* __restrict__ values, int64_t value_stride,
    const int* __restrict__ end_ptr, int full_length, int topk,
    const int* __restrict__ begin_ptr = nullptr) {
  using BlockRadixSort =
      cub::BlockRadixSort<uint64_t, kThreads, kItemsPerThread>;
  __shared__ typename BlockRadixSort::TempStorage sort_storage;

  const int row_index = static_cast<int>(blockIdx.x);
  const int valid_count =
      resolve_valid_count(row_index, full_length, topk, begin_ptr, end_ptr);
  if (valid_count <= 1) return;
  OutIndexT* row = output + static_cast<int64_t>(row_index) * output_stride;
  if (row[0] == static_cast<OutIndexT>(kNanSentinel)) return;
  float* row_values = values + static_cast<int64_t>(row_index) * value_stride;

  uint64_t items[kItemsPerThread];
#pragma unroll
  for (int item = 0; item < kItemsPerThread; ++item) {
    const int position = static_cast<int>(threadIdx.x) * kItemsPerThread + item;
    if (position < valid_count) {
      const uint64_t value_key = ordered_key(row_values[position]);
      const uint64_t index = static_cast<uint64_t>(row[position]);
      items[item] = (value_key << 24) | (index << 1) | 1u;
    } else {
      items[item] = 0;
    }
  }
  BlockRadixSort(sort_storage).SortDescending(items);
#pragma unroll
  for (int item = 0; item < kItemsPerThread; ++item) {
    const int position = static_cast<int>(threadIdx.x) * kItemsPerThread + item;
    if (position < valid_count) {
      const uint64_t packed = items[item];
      row[position] = static_cast<OutIndexT>((packed >> 1) & 0x7FFFFFu);
      row_values[position] =
          value_from_ordered_key(static_cast<uint32_t>(packed >> 24));
    }
  }
}

template <typename OutIndexT>
void launch_sort_output_typed(
    at::Tensor& output, const c10::optional<at::Tensor>& output_value,
    const int* end_ptr, int full_length, bool sort_by_value,
    bool supports_bitset, musaStream_t stream,
    const int* begin_ptr = nullptr) {
  const int rows = static_cast<int>(output.size(0));
  const int topk = static_cast<int>(output.size(1));
  const int64_t output_stride = output.stride(0);
  const int sort_threads = topk > 1024 ? 1024 : (topk > 512 ? 512 : 256);
  if (sort_by_value) {
    TORCH_CHECK(topk <= kSortOutputLargeCap,
                "value sorting supports topk <= 8192");
    if (topk > 4096)
      sort_output_large_value_kernel<OutIndexT>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              output_value->data_ptr<float>(), output_value->stride(0),
              end_ptr, full_length, topk, begin_ptr);
    else if (topk > 2048)
      radix_sort_packed_value_output_kernel<OutIndexT, 1024, 4>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              output_value->data_ptr<float>(), output_value->stride(0),
              end_ptr, full_length, topk, begin_ptr);
    else if (topk > 1024)
      radix_sort_packed_value_output_kernel<OutIndexT, 1024, 2>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              output_value->data_ptr<float>(), output_value->stride(0),
              end_ptr, full_length, topk, begin_ptr);
    else
      sort_value_output_bucket_kernel<OutIndexT>
          <<<rows, 256, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              output_value->data_ptr<float>(), output_value->stride(0),
              end_ptr, full_length, topk, begin_ptr);
  } else if (should_use_bitset_sort(topk, full_length, rows,
                                    output_value.has_value(), sort_by_value,
                                    supports_bitset)) {
    const bool launched = launch_standalone_bitset_dispatch(
        BitsetTiers{}, output.data_ptr<OutIndexT>(), rows, output_stride,
        end_ptr, full_length, topk, stream, begin_ptr);
    TORCH_CHECK(launched, "full_length exceeds bitset tiers");
  } else if (topk > 4096) {
    TORCH_CHECK(topk <= kSortOutputLargeCap,
                "large index sort fallback supports topk <= 8192");
    if (!output_value.has_value()) {
      radix_sort_large_index_output_kernel<OutIndexT>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride, end_ptr, full_length,
              topk, begin_ptr);
    } else if (output_value->scalar_type() == at::kFloat) {
      sort_output_large_index_kernel<OutIndexT, float, true>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              output_value->data_ptr<float>(), output_value->stride(0), end_ptr,
              full_length, topk, begin_ptr);
    } else {
      sort_output_large_index_kernel<OutIndexT, __mt_bfloat16, true>
          <<<rows, 1024, 0, stream>>>(
              output.data_ptr<OutIndexT>(), output_stride,
              reinterpret_cast<__mt_bfloat16*>(output_value->data_ptr()),
              output_value->stride(0), end_ptr, full_length, topk, begin_ptr);
    }
  } else if (!output_value.has_value()) {
    sort_output_kernel<OutIndexT, int, false, false>
        <<<rows, sort_threads, 0, stream>>>(
            output.data_ptr<OutIndexT>(), output_stride, nullptr, 0, end_ptr,
            full_length, topk, begin_ptr);
  } else if (output_value->scalar_type() == at::kFloat) {
    sort_output_kernel<OutIndexT, float, false, true>
        <<<rows, sort_threads, 0, stream>>>(
            output.data_ptr<OutIndexT>(), output_stride,
            output_value->data_ptr<float>(), output_value->stride(0), end_ptr,
            full_length, topk, begin_ptr);
  } else {
    sort_output_kernel<OutIndexT, __mt_bfloat16, false, true>
        <<<rows, sort_threads, 0, stream>>>(
            output.data_ptr<OutIndexT>(), output_stride,
            reinterpret_cast<__mt_bfloat16*>(output_value->data_ptr()),
            output_value->stride(0), end_ptr, full_length, topk, begin_ptr);
  }
}

void launch_sort_output(
    at::Tensor& output, const c10::optional<at::Tensor>& output_value,
    const c10::optional<at::Tensor>& end, int64_t full_length64,
    bool sort_by_value,
    const c10::optional<at::Tensor>& begin = c10::nullopt) {
  TORCH_CHECK(output.device().type() == c10::DeviceType::PrivateUse1 &&
                  (!output_value.has_value() ||
                   output_value->device() == output.device()) &&
                  (!begin.has_value() || begin->device() == output.device()) &&
                  (!end.has_value() || end->device() == output.device()),
              "output/value/begin/end must be MUSA tensors on the same device");
  TORCH_CHECK(output.dim() == 2 && output.stride(1) == 1 &&
                  (output.scalar_type() == at::kInt ||
                   output.scalar_type() == at::kLong),
              "output must be contiguous-last-dim int32/int64 [batch, topk]");
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->dim() == 2 &&
                   output_value->sizes() == output.sizes() &&
                   output_value->stride(1) == 1 &&
                   (output_value->scalar_type() == at::kBFloat16 ||
                    output_value->scalar_type() == at::kFloat)),
              "output_value must be BF16/FP32 [batch, topk]");
  TORCH_CHECK(!sort_by_value ||
                  (output_value.has_value() &&
                   output_value->scalar_type() == at::kFloat),
              "value sorting requires FP32 output_value");
  TORCH_CHECK(!begin.has_value() ||
                  (begin->scalar_type() == at::kInt && begin->dim() == 1 &&
                   begin->size(0) == output.size(0) && begin->is_contiguous()),
              "begin must be contiguous int32 [batch]");
  TORCH_CHECK(!end.has_value() ||
                  (end->scalar_type() == at::kInt && end->dim() == 1 &&
                   end->size(0) == output.size(0) && end->is_contiguous()),
              "end must be contiguous int32 [batch]");
  TORCH_CHECK(full_length64 > 0 && full_length64 < (1 << 23),
              "full_length must be in (0, 2^23)");
  const int rows = static_cast<int>(output.size(0));
  if (rows == 0) return;
  const int full_length = static_cast<int>(full_length64);
  const int* begin_ptr = begin.has_value() ? begin->data_ptr<int>() : nullptr;
  const int* end_ptr = end.has_value() ? end->data_ptr<int>() : nullptr;
  at::musa::MUSAGuard guard(output.device());
  const auto stream = at::musa::getCurrentMUSAStream(output.device().index());
  const bool supports_bitset = is_mp31_or_newer_device(output.device().index());
  if (output.scalar_type() == at::kInt)
    launch_sort_output_typed<int32_t>(
        output, output_value, end_ptr, full_length, sort_by_value,
        supports_bitset, stream, begin_ptr);
  else
    launch_sort_output_typed<int64_t>(
        output, output_value, end_ptr, full_length, sort_by_value,
        supports_bitset, stream, begin_ptr);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

int launch_topk_fp32(
    const at::Tensor& input, at::Tensor& output,
    const c10::optional<at::Tensor>& output_value = c10::nullopt,
    const c10::optional<at::Tensor>& end = c10::nullopt,
    int64_t idx_fill64 = 2147483647,
    double value_fill64 = -INFINITY,
    bool abort_when_nan_found = true, bool sort_by_value = false,
    bool sort_by_index = false,
    const c10::optional<at::Tensor>& begin = c10::nullopt) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
  TORCH_CHECK(output.device() == input.device() &&
                  (output.scalar_type() == at::kInt ||
                   output.scalar_type() == at::kLong),
              "output must be an int32/int64 MUSA tensor");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  output.size(0) == input.size(0) && input.stride(1) == 1 &&
                  output.stride(1) == 1,
              "invalid FP32 native tensor layout");
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(topk > 0 && topk <= kMaxTopK && input.size(1) > 0 &&
                  input.size(1) < (1 << 23),
              "invalid FP32 native topk/width");
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kFloat &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be FP32 [batch, topk]");
  TORCH_CHECK(!begin.has_value() ||
                  (begin->device() == input.device() &&
                   begin->scalar_type() == at::kInt && begin->dim() == 1 &&
                   begin->size(0) == input.size(0) && begin->is_contiguous()),
              "begin must be contiguous int32 [batch]");
  TORCH_CHECK(!end.has_value() ||
                  (end->device() == input.device() && end->scalar_type() == at::kInt &&
                   end->dim() == 1 && end->size(0) == input.size(0) &&
                   end->is_contiguous()),
              "end must be contiguous int32 [batch]");
  const int rows = static_cast<int>(input.size(0));
  if (rows == 0) return kKernelSortNone;
  const int64_t width = input.size(1);
  const int64_t input_stride = input.stride(0);
  const int64_t output_stride = output.stride(0);
  const int64_t value_stride = output_value.has_value()
      ? output_value->stride(0)
      : 0;
  float* values = output_value.has_value()
      ? output_value->data_ptr<float>()
      : nullptr;
  const int* begin_ptr = begin.has_value() ? begin->data_ptr<int>() : nullptr;
  const int* end_ptr = end.has_value() ? end->data_ptr<int>() : nullptr;
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(input.device().index());
  int major = 0;
  int minor = 0;
  int num_sms = 0;
  int max_threads_per_sm = 0;
  get_cached_device_props(input.device().index(), &major, &minor, &num_sms,
                          &max_threads_per_sm);
  const bool supports_bitset = major > 3 || (major == 3 && minor >= 1);
  const bool is_mp32_plus = major > 3 || (major == 3 && minor >= 2);
  const float* input_ptr = input.data_ptr<float>();
  int kernel_sort = kKernelSortNone;
  if (output.scalar_type() == at::kInt)
    kernel_sort = launch_topk_fp32_typed(
        input_ptr, output.data_ptr<int32_t>(), rows, width, input_stride,
        output_stride, values, value_stride, end_ptr,
        static_cast<int32_t>(idx_fill64), static_cast<float>(value_fill64),
        topk, output_value.has_value(), sort_by_value, num_sms,
        max_threads_per_sm, is_mp32_plus, stream, sort_by_index,
        supports_bitset, begin_ptr);
  else
    kernel_sort = launch_topk_fp32_typed(
        input_ptr, output.data_ptr<int64_t>(), rows, width, input_stride,
        output_stride, values, value_stride, end_ptr,
        static_cast<int64_t>(idx_fill64), static_cast<float>(value_fill64),
        topk, output_value.has_value(), sort_by_value, num_sms,
        max_threads_per_sm, is_mp32_plus, stream, sort_by_index,
        supports_bitset, begin_ptr);
  if (abort_when_nan_found) {
    if (output.scalar_type() == at::kInt)
      launch_nan_guard(output.data_ptr<int32_t>(), rows, output_stride, stream);
    else
      launch_nan_guard(output.data_ptr<int64_t>(), rows, output_stride, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return kernel_sort;
}

void launch_topk_bf16(
    const at::Tensor& input, at::Tensor& output,
    const c10::optional<at::Tensor>& output_value = c10::nullopt,
    const c10::optional<at::Tensor>& end = c10::nullopt,
    int64_t idx_fill64 = 2147483647,
    double value_fill64 = -INFINITY,
    bool abort_when_nan_found = true,
    const c10::optional<at::Tensor>& begin = c10::nullopt) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  TORCH_CHECK(output.device() == input.device(), "output device mismatch");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
  TORCH_CHECK(output.scalar_type() == at::kInt ||
                  output.scalar_type() == at::kLong,
              "output must be int32 or int64");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2, "expected 2-D tensors");
  TORCH_CHECK(input.stride(1) == 1 && output.stride(1) == 1,
              "MUSA C++ topk requires contiguous last dimensions");
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kBFloat16 &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be BF16 [batch, topk] with contiguous last dim");
  TORCH_CHECK(!begin.has_value() ||
                  (begin->device() == input.device() &&
                   begin->scalar_type() == at::kInt && begin->dim() == 1 &&
                   begin->size(0) == input.size(0) && begin->is_contiguous()),
              "begin must be contiguous int32 [batch]");
  TORCH_CHECK(!end.has_value() ||
                  (end->device() == input.device() && end->scalar_type() == at::kInt &&
                   end->dim() == 1 && end->size(0) == input.size(0) &&
                   end->is_contiguous()),
              "end must be contiguous int32 [batch]");
  TORCH_CHECK(output.size(0) == input.size(0) && topk > 0 &&
                  topk <= kMaxTopK,
              "output must have shape [batch, topk], topk in [1, 16384]");
  TORCH_CHECK(input.size(1) > 0 && input.size(1) < (1 << 23),
              "width must be in (0, 2^23)");

  const int rows = static_cast<int>(input.size(0));
  if (rows == 0) return;
  const int64_t width = input.size(1);
  const int64_t input_stride = input.stride(0);
  const int64_t output_stride = output.stride(0);
  const int64_t value_stride = output_value.has_value()
      ? output_value->stride(0)
      : 0;
  auto* value_ptr = output_value.has_value()
      ? reinterpret_cast<__mt_bfloat16*>(output_value->data_ptr())
      : nullptr;
  const int* begin_ptr = begin.has_value() ? begin->data_ptr<int>() : nullptr;
  const int* end_ptr = end.has_value() ? end->data_ptr<int>() : nullptr;
  Bf16Bits fill_bits;
  fill_bits.value = static_cast<__mt_bfloat16>(static_cast<float>(value_fill64));
  const auto* input_ptr =
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr());
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(input.device().index());
  int major = 0;
  int minor = 0;
  int num_sms = 0;
  int max_threads_per_sm = 0;
  get_cached_device_props(input.device().index(), &major, &minor, &num_sms,
                          &max_threads_per_sm);
  const bool is_mp32_plus = major > 3 || (major == 3 && minor >= 2);
  if (output.scalar_type() == at::kInt)
    launch_topk_bf16_typed(
        input_ptr, output.data_ptr<int32_t>(), rows, width, input_stride,
        output_stride, value_ptr, value_stride, end_ptr,
        static_cast<int32_t>(idx_fill64), fill_bits.value, topk,
        output_value.has_value(), abort_when_nan_found, num_sms,
        max_threads_per_sm, is_mp32_plus, stream, begin_ptr);
  else
    launch_topk_bf16_typed(
        input_ptr, output.data_ptr<int64_t>(), rows, width, input_stride,
        output_stride, value_ptr, value_stride, end_ptr,
        static_cast<int64_t>(idx_fill64), fill_bits.value, topk,
        output_value.has_value(), abort_when_nan_found, num_sms,
        max_threads_per_sm, is_mp32_plus, stream, begin_ptr);
  if (abort_when_nan_found) {
    if (output.scalar_type() == at::kInt)
      launch_nan_guard(output.data_ptr<int32_t>(), rows, output_stride, stream);
    else
      launch_nan_guard(output.data_ptr<int64_t>(), rows, output_stride, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

template <typename OutIndexT>
void launch_topk_bf16_multi_typed(
    const __mt_bfloat16* input_ptr, OutIndexT* output_ptr,
    const MultiScratch& buffers, int rows, int parts, int worker_threads,
    int64_t width, int64_t output_stride, __mt_bfloat16* values,
    int64_t value_stride, int topk, bool return_value, musaStream_t stream) {
  const int tasks = rows * parts;
  partial_high_histogram_kernel<<<tasks, worker_threads, 0, stream>>>(
      input_ptr, buffers.high_hist, buffers.partial_nan, width, parts);
  reduce_high_histogram_kernel<OutIndexT><<<rows, 256, 0, stream>>>(
      buffers.high_hist, buffers.partial_nan, output_ptr,
      buffers.threshold_hi, buffers.remain_hi, buffers.output_count,
      buffers.has_nan, output_stride, parts, topk);
  partial_low_histogram_kernel<OutIndexT>
      <<<tasks, worker_threads, 0, stream>>>(
          input_ptr, output_ptr, buffers.low_hist, buffers.threshold_hi,
          buffers.output_count, buffers.has_nan, buffers.candidate_counts,
          buffers.candidate_indices, width, output_stride, values, value_stride,
          parts, topk, return_value);
  reduce_low_histogram_kernel<<<rows, 256, 0, stream>>>(
      buffers.low_hist, buffers.threshold_lo, buffers.remain_lo,
      buffers.remain_hi, buffers.has_nan, parts);
  finish_topk_kernel<OutIndexT><<<tasks, worker_threads, 0, stream>>>(
      input_ptr, output_ptr, buffers.threshold_hi, buffers.threshold_lo,
      buffers.remain_lo, buffers.output_count, buffers.has_nan,
      buffers.candidate_counts, buffers.candidate_indices, width,
      output_stride, values, value_stride, parts, topk, return_value);
}

void launch_topk_bf16_multi(const at::Tensor& input, at::Tensor& output,
                            at::Tensor& scratch, int64_t parts64,
                            int64_t worker_threads64,
                            const c10::optional<at::Tensor>& output_value =
                                c10::nullopt,
                            bool abort_when_nan_found = true) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  TORCH_CHECK(output.device() == input.device() && scratch.device() == input.device(),
              "output/scratch device mismatch");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
  TORCH_CHECK((output.scalar_type() == at::kInt ||
               output.scalar_type() == at::kLong) &&
                  scratch.scalar_type() == at::kInt,
              "output must be int32 or int64; scratch must be int32");
  TORCH_CHECK(input.is_contiguous() && output.stride(1) == 1 &&
                  scratch.is_contiguous(),
              "MUSA multi-CTA topk requires contiguous input/scratch and "
              "output last dim");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scratch.dim() == 1,
              "invalid tensor ranks");
  const int topk = static_cast<int>(output.size(1));
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kBFloat16 &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be BF16 [batch, topk] with contiguous last dim");
  TORCH_CHECK(output.size(0) == input.size(0) && topk > 0 &&
                  topk <= kMaxTopK,
              "output must have shape [batch, topk], topk in [1, 16384]");
  TORCH_CHECK(input.size(1) > topk && input.size(1) < (1 << 23),
              "width must be in (topk, 2^23)");
  TORCH_CHECK(parts64 > 1 && parts64 <= 64, "parts must be in [2, 64]");
  TORCH_CHECK(worker_threads64 == 128 || worker_threads64 == 256 ||
                  worker_threads64 == 512,
              "worker_threads must be 128, 256, or 512");

  const int rows = static_cast<int>(input.size(0));
  const int parts = static_cast<int>(parts64);
  const int worker_threads = static_cast<int>(worker_threads64);
  if (rows == 0) return;
  const int64_t required =
      2LL * rows * parts * kRadix + 2LL * rows * parts + 6LL * rows +
      1LL * rows * input.size(1);
  TORCH_CHECK(scratch.numel() >= required, "scratch tensor is too small");
  const int64_t width = input.size(1);
  const int64_t output_stride = output.stride(0);
  const int64_t value_stride = output_value.has_value()
      ? output_value->stride(0)
      : 0;
  auto* value_ptr = output_value.has_value()
      ? reinterpret_cast<__mt_bfloat16*>(output_value->data_ptr())
      : nullptr;
  const auto* input_ptr =
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr());
  auto* scratch_ptr = static_cast<int*>(scratch.data_ptr());
  const MultiScratch buffers = split_scratch(scratch_ptr, rows, parts, width);
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(input.device().index());
  if (output.scalar_type() == at::kInt)
    launch_topk_bf16_multi_typed(
        input_ptr, output.data_ptr<int32_t>(), buffers, rows, parts,
        worker_threads, width, output_stride, value_ptr, value_stride, topk,
        output_value.has_value(), stream);
  else
    launch_topk_bf16_multi_typed(
        input_ptr, output.data_ptr<int64_t>(), buffers, rows, parts,
        worker_threads, width, output_stride, value_ptr, value_stride, topk,
        output_value.has_value(), stream);
  if (abort_when_nan_found) {
    if (output.scalar_type() == at::kInt)
      launch_nan_guard(output.data_ptr<int32_t>(), rows, output_stride, stream);
    else
      launch_nan_guard(output.data_ptr<int64_t>(), rows, output_stride, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

constexpr int kPersistOutCap = 2048;
constexpr int kPersistMaxSpins = 1 << 26;
constexpr int kPersistCacheLineInts = 32;
constexpr int kPersistBarrierWords = 3 * kPersistCacheLineInts;
constexpr int kPersistRadix11 = 2048;
constexpr int kPersistLowBins = 32;
constexpr int kPersistCandCap = 16384;
constexpr int kPersistCandShmem = 2048;
constexpr int kPersistHistCopies = 4;
constexpr int kPersistLowCopies = 8;

__host__ __device__ __forceinline__ int64_t persist_align_cl(int64_t ints) {
  return (ints + kPersistCacheLineInts - 1) / kPersistCacheLineInts *
         kPersistCacheLineInts;
}

__host__ __device__ __forceinline__ int64_t persist_slot_words(int64_t rows) {
  return rows * kPersistRadix11 + rows * kPersistCacheLineInts +
         persist_align_cl(3 * rows) + persist_align_cl(rows) +
         rows * kPersistCandCap;
}

struct PersistBf16 {
  using Elem = __mt_bfloat16;
  static constexpr int kVec = 8;
  struct __align__(16) Vec {
    Elem v[8];
  };
  static __device__ __forceinline__ unsigned key(Elem x) {
    return static_cast<unsigned>(ordered_key(x));
  }
  static __device__ __forceinline__ Elem from_key(uint16_t k) {
    Bf16Bits c;
    c.bits = (k & 0x8000u) ? static_cast<uint16_t>(k & 0x7FFFu)
                             : static_cast<uint16_t>(~k);
    return c.value;
  }
  static __device__ __forceinline__ bool is_nan(Elem x) {
    return is_nan_key(raw_bits(x));
  }
};

// MP32+ uses 128 B cache-line isolated L2 atomics; MP31 uses volatile spin.
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
__device__ __forceinline__ void persist_grid_barrier(int* bar, int grid,
                                                     int expected_gen) {
  int* cnt = bar;
  int* gen = bar + kPersistCacheLineInts;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(cnt, 1) == grid - 1) {
      atomicExch(cnt, 0);
      __threadfence();
      atomicExch(gen, expected_gen + 1);
    } else {
      while (atomicAdd(gen, 0) == expected_gen) {
      }
    }
  }
  __syncthreads();
}
#else
__device__ __forceinline__ void persist_grid_barrier(volatile int* bar,
                                                     int grid) {
  volatile int* cnt = bar;
  volatile int* gen = bar + 1;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int observed = *gen;
    __threadfence();  // release this CTA's histogram contributions
    if (atomicAdd(const_cast<int*>(cnt), 1) == grid - 1) {
      *cnt = 0;
      __threadfence();
      *gen = observed + 1;
    } else {
      int spins = 0;
      while (*gen == observed && ++spins < kPersistMaxSpins) {
      }
      if (*gen == observed) {
        // Fault via null store: __trap() adds a 16 KB/thread frame and
        // __assert_fail() adds per-CTA runtime launch overhead on MP31.
        *reinterpret_cast<volatile int*>(0) = 0xDEAD;
      }
    }
  }
  __syncthreads();
}
#endif

template <int kThreads>
__device__ __forceinline__ void persist_scan_2048(const int* s_hist, int wanted,
                                                  int* s_piv, int* s_rem,
                                                  int* s_warp) {
  constexpr int kItems = kPersistRadix11 / kThreads;
  constexpr int kWarps = kThreads >> 5;
  const int t = static_cast<int>(threadIdx.x);
  int bins[kItems];
  int lane_sum = 0;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    bins[j] = s_hist[t * kItems + j];
    lane_sum += bins[j];
  }
  int x = lane_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
    if ((t & 31) >= off) x += y;
  }
  if ((t & 31) == 31) s_warp[t >> 5] = x;
  __syncthreads();
  if (t < 32) {
    int y = (t < kWarps) ? s_warp[t] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int z = __shfl_up_sync(0xFFFFFFFFu, y, off);
      if (t >= off) y += z;
    }
    if (t < kWarps) s_warp[t] = y;
  }
  __syncthreads();
  const int prefix = ((t >> 5) ? s_warp[(t >> 5) - 1] : 0) + x;
  const int total = s_warp[kWarps - 1];
  const int target = total - wanted;
  if (target <= 0) {
    if (t == 0) {
      *s_piv = 0;
      *s_rem = wanted - (total - bins[0]);
    }
  } else {
    const int base = prefix - lane_sum;
    if (target > base && target <= prefix) {
      int running = base;
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        running += bins[j];
        if (running >= target) {
          *s_piv = t * kItems + j;
          *s_rem = running - target;
          break;
        }
      }
    }
  }
  __syncthreads();
}

#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
template <int kThreads>
__device__ __forceinline__ void persist_hist11(
    const __mt_bfloat16* __restrict__ row, int start, int end,
    int* __restrict__ ghist, int* __restrict__ g_nan, int* s_hist11) {
  constexpr int kV = PersistBf16::kVec;
  const int tid = static_cast<int>(threadIdx.x);
  for (int b = tid; b < kPersistRadix11 * kPersistHistCopies; b += kThreads) {
    s_hist11[b] = 0;
  }
  __syncthreads();
  int nan_count = 0;
  const int copy = tid & (kPersistHistCopies - 1);
  const int nfull = (end - start) / kV;
  const typename PersistBf16::Vec* vp =
      reinterpret_cast<const typename PersistBf16::Vec*>(row + start);
  for (int c = tid; c < nfull; c += kThreads) {
    const typename PersistBf16::Vec vec = vp[c];
#pragma unroll
    for (int j = 0; j < kV; ++j) {
      const uint16_t raw = raw_bits(vec.v[j]);
      if (is_nan_key(raw)) ++nan_count;
      const unsigned k = ordered_key_from_bits(raw);
      atomicAdd(&s_hist11[(k >> 5) * kPersistHistCopies + copy], 1);
    }
  }
  for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
    const uint16_t raw = raw_bits(row[i]);
    if (is_nan_key(raw)) ++nan_count;
    const unsigned k = ordered_key_from_bits(raw);
    atomicAdd(&s_hist11[(k >> 5) * kPersistHistCopies + copy], 1);
  }
  __syncthreads();
  if (nan_count) atomicAdd(g_nan, nan_count);
  for (int b = tid; b < kPersistRadix11; b += kThreads) {
    int sum = 0;
#pragma unroll
    for (int c = 0; c < kPersistHistCopies; ++c) {
      sum += s_hist11[b * kPersistHistCopies + c];
    }
    if (sum) atomicAdd(ghist + b, sum);
  }
}

__device__ __forceinline__ void persist_warp_select_32(const int* s_low,
                                                       int wanted, int* s_piv5,
                                                       int* s_rem5) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 32) {
    const int cnt = s_low[tid];
    int prefix = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
      if (tid >= off) prefix += other;
    }
    const int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);
    const int target = total - wanted;
    if (target <= 0) {
      if (tid == 0) {
        *s_piv5 = 0;
        *s_rem5 = wanted - (total - cnt);
      }
    } else if (target > prefix - cnt && target <= prefix) {
      *s_piv5 = tid;
      *s_rem5 = prefix - target;
    }
  }
  __syncthreads();
}

template <int kThreads, typename OutIndexT>
__global__ __launch_bounds__(
    kThreads, kThreads >= 1024 ? 2 : 4) void topk_bf16_persist_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ out,
    __mt_bfloat16* __restrict__ out_value, int* __restrict__ scratch,
    int* __restrict__ bar, int rows, int width, int topk, int64_t out_stride,
    int64_t value_stride, int abort_when_nan) {
  union PersistShmem {
    int hist11[kPersistRadix11 * kPersistHistCopies];
    struct {
      int hist_local[kPersistRadix11];
      int warp_sums[32];
    } scan;
    struct {
      int buf[kPersistOutCap];
      __mt_bfloat16 buf_val[kPersistOutCap];
      int cand[kPersistCandShmem];
      int low[kPersistLowBins * kPersistLowCopies];
    } pass2;
    struct {
      int buf[kPersistOutCap];
      int tie[kPersistOutCap];
      __mt_bfloat16 buf_val[kPersistOutCap];
      int low[kPersistLowBins];
    } emit;
  };
  __shared__ PersistShmem smem;
  __shared__ int s_piv, s_rem;
  __shared__ int s_nh, s_nt, s_nc, s_base_h, s_base_t, s_base_c;
  __shared__ int s_nan_total, s_piv5, s_rem5;
  __shared__ int s_gen0, s_slot;

  const int tid = static_cast<int>(threadIdx.x);
  const int grid = static_cast<int>(gridDim.x);
  const int bx = static_cast<int>(blockIdx.x);
  const int row_id = bx % rows;
  const int parts = grid / rows;
  const int part = bx / rows;
  const int raw_chunk = (width + parts - 1) / parts;
  const int chunk =
      (raw_chunk + PersistBf16::kVec - 1) & ~(PersistBf16::kVec - 1);
  const int start = (part * chunk < width) ? part * chunk : width;
  const int end = (start + chunk < width) ? start + chunk : width;
  const __mt_bfloat16* row = input + static_cast<int64_t>(row_id) * width;
  OutIndexT* out_row = out + static_cast<int64_t>(row_id) * out_stride;
  __mt_bfloat16* val_row =
      out_value ? out_value + static_cast<int64_t>(row_id) * value_stride
                : nullptr;
  const bool write_value = out_value != nullptr;
  const int64_t hist0_words = static_cast<int64_t>(rows) * kPersistRadix11;
  const int64_t hist1_words = static_cast<int64_t>(rows) * kPersistCacheLineInts;
  const int64_t pos_words = persist_align_cl(static_cast<int64_t>(3) * rows);
  const int64_t nan_words = persist_align_cl(rows);

  if (tid == 0) {
    s_gen0 = atomicAdd(bar + kPersistCacheLineInts, 0);
    s_slot = atomicAdd(bar + 2 * kPersistCacheLineInts, 0) & 1;
  }
  __syncthreads();
  const int gen0 = s_gen0;
  const int slot = s_slot;
  const int64_t slot_words = persist_slot_words(rows);
  int* slot_base = scratch + slot * slot_words;
  int* next_base = scratch + (slot ^ 1) * slot_words;
  int* hist0 = slot_base + static_cast<int64_t>(row_id) * kPersistRadix11;
  int* hist1 =
      slot_base + hist0_words + static_cast<int64_t>(row_id) * kPersistCacheLineInts;
  int* pos = slot_base + hist0_words + hist1_words + 3 * row_id;
  int* row_nan = slot_base + hist0_words + hist1_words + pos_words + row_id;
  int* cand_buf = slot_base + hist0_words + hist1_words + pos_words +
                  nan_words + static_cast<int64_t>(row_id) * kPersistCandCap;

  int* next_hist0 = next_base + static_cast<int64_t>(row_id) * kPersistRadix11;
  for (int b = part * kThreads + tid; b < kPersistRadix11;
       b += parts * kThreads) {
    atomicExch(next_hist0 + b, 0);
  }
  if (part == 0 && tid < kPersistLowBins) {
    int* next_hist1 = next_base + hist0_words +
                      static_cast<int64_t>(row_id) * kPersistCacheLineInts;
    atomicExch(next_hist1 + tid, 0);
  }
  if (part == 0 && tid == 0) {
    int* next_pos = next_base + hist0_words + hist1_words + 3 * row_id;
    int* next_nan = next_base + hist0_words + hist1_words + pos_words + row_id;
    atomicExch(next_pos, 0);
    atomicExch(next_pos + 1, 0);
    atomicExch(next_pos + 2, 0);
    atomicExch(next_nan, 0);
  }

  persist_hist11<kThreads>(row, start, end, hist0, row_nan, smem.hist11);
  persist_grid_barrier(bar, grid, gen0);
  if (bx == 0 && tid == 0) {
    atomicExch(bar + 2 * kPersistCacheLineInts, slot ^ 1);
  }

  for (int b = tid; b < kPersistRadix11; b += kThreads) {
    smem.scan.hist_local[b] = atomicAdd(hist0 + b, 0);
  }
  if (tid == 0) s_nan_total = atomicAdd(row_nan, 0);
  __syncthreads();

  persist_scan_2048<kThreads>(smem.scan.hist_local, topk, &s_piv, &s_rem,
                              smem.scan.warp_sums);
  const unsigned piv11 = static_cast<unsigned>(s_piv);
  const int remain11 = s_rem;
  const int cnt_eq = smem.scan.hist_local[piv11];
  const bool has_nan = s_nan_total > 0;
  const bool fast_exact = !has_nan && (remain11 == 0);
  const bool use_cand_buf = !has_nan && !fast_exact && (cnt_eq <= kPersistCandCap);
  const bool use_overflow = !has_nan && !fast_exact && (cnt_eq > kPersistCandCap);
  __syncthreads();

  if (has_nan && part == 0 && tid == 0) {
    out_row[0] = static_cast<OutIndexT>(kNanSentinel);
  }
  if (rows == 1 && has_nan) return;

  constexpr int kV = PersistBf16::kVec;
  const int nfull = (end - start) / kV;
  const typename PersistBf16::Vec* vp =
      reinterpret_cast<const typename PersistBf16::Vec*>(row + start);

  if (fast_exact) {
    if (tid == 0) s_nh = 0;
    __syncthreads();
    for (int c = tid; c < nfull; c += kThreads) {
      const typename PersistBf16::Vec vec = vp[c];
      const int base = start + c * kV;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        if ((PersistBf16::key(vec.v[j]) >> 5) > piv11) {
          const int s = atomicAdd(&s_nh, 1);
          if (s < kPersistOutCap) {
            smem.pass2.buf[s] = base + j;
            if (write_value) smem.pass2.buf_val[s] = vec.v[j];
          }
        }
      }
    }
    for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
      const __mt_bfloat16 v = row[i];
      if ((PersistBf16::key(v) >> 5) > piv11) {
        const int s = atomicAdd(&s_nh, 1);
        if (s < kPersistOutCap) {
          smem.pass2.buf[s] = i;
          if (write_value) smem.pass2.buf_val[s] = v;
        }
      }
    }
    __syncthreads();
    const int nh = (s_nh < kPersistOutCap) ? s_nh : kPersistOutCap;
    if (tid == 0 && nh > 0) s_base_h = atomicAdd(pos, nh);
    __syncthreads();
    const int base_h = s_base_h;
    for (int i = tid; i < nh; i += kThreads) {
      const int p = base_h + i;
      if (p < topk) {
        out_row[p] = static_cast<OutIndexT>(smem.pass2.buf[i]);
        if (write_value) val_row[p] = smem.pass2.buf_val[i];
      }
    }
    if (rows == 1) return;
  } else if (!has_nan) {
    if (tid == 0) {
      s_nh = 0;
      s_nc = 0;
    }
    for (int b = tid; b < kPersistLowBins * kPersistLowCopies; b += kThreads) {
      smem.pass2.low[b] = 0;
    }
    __syncthreads();
    const int low_copy = tid & (kPersistLowCopies - 1);
    for (int c = tid; c < nfull; c += kThreads) {
      const typename PersistBf16::Vec vec = vp[c];
      const int base = start + c * kV;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        const unsigned k = PersistBf16::key(vec.v[j]);
        const unsigned p11 = k >> 5;
        if (p11 > piv11) {
          const int s = atomicAdd(&s_nh, 1);
          if (s < kPersistOutCap) {
            smem.pass2.buf[s] = base + j;
            if (write_value) smem.pass2.buf_val[s] = vec.v[j];
          }
        } else if (p11 == piv11) {
          const unsigned low5 = k & 0x1Fu;
          atomicAdd(&smem.pass2.low[low5 * kPersistLowCopies + low_copy], 1);
          if (use_cand_buf) {
            const int sc = atomicAdd(&s_nc, 1);
            const int packed = ((base + j) << 5) | static_cast<int>(low5);
            if (sc < kPersistCandShmem) {
              smem.pass2.cand[sc] = packed;
            } else {
              const int gc = atomicAdd(pos + 2, 1);
              if (gc < kPersistCandCap) cand_buf[gc] = packed;
            }
          }
        }
      }
    }
    for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
      const __mt_bfloat16 v = row[i];
      const unsigned k = PersistBf16::key(v);
      const unsigned p11 = k >> 5;
      if (p11 > piv11) {
        const int s = atomicAdd(&s_nh, 1);
        if (s < kPersistOutCap) {
          smem.pass2.buf[s] = i;
          if (write_value) smem.pass2.buf_val[s] = v;
        }
      } else if (p11 == piv11) {
        const unsigned low5 = k & 0x1Fu;
        atomicAdd(&smem.pass2.low[low5 * kPersistLowCopies + low_copy], 1);
        if (use_cand_buf) {
          const int sc = atomicAdd(&s_nc, 1);
          const int packed = (i << 5) | static_cast<int>(low5);
          if (sc < kPersistCandShmem) {
            smem.pass2.cand[sc] = packed;
          } else {
            const int gc = atomicAdd(pos + 2, 1);
            if (gc < kPersistCandCap) cand_buf[gc] = packed;
          }
        }
      }
    }
    __syncthreads();
    const int nh = (s_nh < kPersistOutCap) ? s_nh : kPersistOutCap;
    const int nc =
        use_cand_buf ? ((s_nc < kPersistCandShmem) ? s_nc : kPersistCandShmem)
                     : 0;
    if (tid == 0) {
      s_base_h = nh ? atomicAdd(pos, nh) : 0;
      s_base_c = nc ? atomicAdd(pos + 2, nc) : 0;
    }
    if (tid < kPersistLowBins) {
      int sum = 0;
#pragma unroll
      for (int c = 0; c < kPersistLowCopies; ++c) {
        sum += smem.pass2.low[tid * kPersistLowCopies + c];
      }
      if (sum) atomicAdd(hist1 + tid, sum);
    }
    __syncthreads();
    const int base_h = s_base_h;
    for (int i = tid; i < nh; i += kThreads) {
      const int p = base_h + i;
      if (p < topk) {
        out_row[p] = static_cast<OutIndexT>(smem.pass2.buf[i]);
        if (write_value) val_row[p] = smem.pass2.buf_val[i];
      }
    }
    const int base_c = s_base_c;
    for (int i = tid; i < nc; i += kThreads) {
      if (base_c + i < kPersistCandCap) {
        cand_buf[base_c + i] = smem.pass2.cand[i];
      }
    }
  }

  persist_grid_barrier(bar, grid, gen0 + 1);
  if (has_nan || fast_exact) return;

  if (tid < kPersistLowBins) {
    smem.emit.low[tid] = atomicAdd(hist1 + tid, 0);
  }
  __syncthreads();
  persist_warp_select_32(smem.emit.low, remain11, &s_piv5, &s_rem5);
  const unsigned piv5 = static_cast<unsigned>(s_piv5);
  const int remain5 = s_rem5;
  const int count_above_all = topk - remain5;
  const bool no_high_low5 = (remain5 == remain11);

  if (tid == 0) {
    s_nh = 0;
    s_nt = 0;
  }
  __syncthreads();

  if (use_cand_buf) {
    for (int i = part * kThreads + tid; i < cnt_eq; i += parts * kThreads) {
      const uint32_t packed = static_cast<uint32_t>(cand_buf[i]);
      const int idx = static_cast<int>(packed >> 5);
      const unsigned low5 = packed & 0x1Fu;
      if (low5 > piv5) {
        const int s = atomicAdd(&s_nh, 1);
        if (s < kPersistOutCap) {
          smem.emit.buf[s] = idx;
          if (write_value) {
            smem.emit.buf_val[s] = PersistBf16::from_key(
                static_cast<uint16_t>((piv11 << 5) | low5));
          }
        }
      } else if (low5 == piv5) {
        const int s = atomicAdd(&s_nt, 1);
        if (s < kPersistOutCap) smem.emit.tie[s] = idx;
      }
    }
  } else if (use_overflow) {
    for (int c = tid; c < nfull; c += kThreads) {
      if (no_high_low5 && *static_cast<volatile const int*>(&s_nt) >= remain5) {
        break;
      }
      const typename PersistBf16::Vec vec = vp[c];
      const int base = start + c * kV;
#pragma unroll
      for (int j = 0; j < kV; ++j) {
        const unsigned k = PersistBf16::key(vec.v[j]);
        if ((k >> 5) != piv11) continue;
        const unsigned low5 = k & 0x1Fu;
        if (low5 > piv5) {
          const int s = atomicAdd(&s_nh, 1);
          if (s < kPersistOutCap) {
            smem.emit.buf[s] = base + j;
            if (write_value) smem.emit.buf_val[s] = vec.v[j];
          }
        } else if (low5 == piv5) {
          const int s = atomicAdd(&s_nt, 1);
          if (s < kPersistOutCap) smem.emit.tie[s] = base + j;
        }
      }
    }
    for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
      const __mt_bfloat16 v = row[i];
      const unsigned k = PersistBf16::key(v);
      if ((k >> 5) != piv11) continue;
      const unsigned low5 = k & 0x1Fu;
      if (low5 > piv5) {
        const int s = atomicAdd(&s_nh, 1);
        if (s < kPersistOutCap) {
          smem.emit.buf[s] = i;
          if (write_value) smem.emit.buf_val[s] = v;
        }
      } else if (low5 == piv5) {
        const int s = atomicAdd(&s_nt, 1);
        if (s < kPersistOutCap) smem.emit.tie[s] = i;
      }
    }
  }
  __syncthreads();

  const int nh = (s_nh < kPersistOutCap) ? s_nh : kPersistOutCap;
  const int nt = (s_nt < kPersistOutCap) ? s_nt : kPersistOutCap;
  if (tid == 0) {
    s_base_h = nh ? atomicAdd(pos, nh) : 0;
    s_base_t = nt ? atomicAdd(pos + 1, nt) : 0;
  }
  __syncthreads();
  const int base_h = s_base_h;
  const int tbase = s_base_t;
  for (int i = tid; i < nh; i += kThreads) {
    const int p = base_h + i;
    if (p < topk) {
      out_row[p] = static_cast<OutIndexT>(smem.emit.buf[i]);
      if (write_value) val_row[p] = smem.emit.buf_val[i];
    }
  }
  const __mt_bfloat16 tie_val =
      write_value
          ? PersistBf16::from_key(static_cast<uint16_t>((piv11 << 5) | piv5))
          : __mt_bfloat16{};
  for (int i = tid; i < nt; i += kThreads) {
    const int ticket = tbase + i;
    if (ticket < remain5) {
      const int p = count_above_all + ticket;
      out_row[p] = static_cast<OutIndexT>(smem.emit.tie[i]);
      if (write_value) val_row[p] = tie_val;
    }
  }
}
#else
template <int kThreads, int kShift, int kBits, int kFiltShift>
__device__ __forceinline__ void persist_level_hist(
    const __mt_bfloat16* __restrict__ row, int start, int end,
    int* __restrict__ ghist, int* __restrict__ g_nan, unsigned prefix,
    int* s_lvl) {
  constexpr int kV = PersistBf16::kVec;
  constexpr unsigned kMask = (1u << kBits) - 1u;
  const int tid = static_cast<int>(threadIdx.x);
  for (int b = tid; b < (1 << kBits); b += kThreads) s_lvl[b] = 0;
  __syncthreads();
  int nan_count = 0;
  const int nfull = (end - start) / kV;
  const typename PersistBf16::Vec* vp =
      reinterpret_cast<const typename PersistBf16::Vec*>(row + start);
  for (int c = tid; c < nfull; c += kThreads) {
    const typename PersistBf16::Vec vec = vp[c];
#pragma unroll
    for (int j = 0; j < kV; ++j) {
      const PersistBf16::Elem value = vec.v[j];
      const unsigned k = PersistBf16::key(value);
      if (kFiltShift == 0) nan_count += PersistBf16::is_nan(value);
      if (kFiltShift != 0 && (k >> kFiltShift) != prefix) continue;
      atomicAdd(&s_lvl[(k >> kShift) & kMask], 1);
    }
  }
  for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
    const PersistBf16::Elem value = row[i];
    const unsigned k = PersistBf16::key(value);
    if (kFiltShift == 0) nan_count += PersistBf16::is_nan(value);
    if (kFiltShift != 0 && (k >> kFiltShift) != prefix) continue;
    atomicAdd(&s_lvl[(k >> kShift) & kMask], 1);
  }
  __syncthreads();
  if (kFiltShift == 0 && nan_count) atomicAdd(g_nan, nan_count);
  for (int b = tid; b < (1 << kBits); b += kThreads) {
    const int count = s_lvl[b];
    if (count) atomicAdd(ghist + b, count);
  }
}

template <int kThreads>
__device__ __forceinline__ void persist_scan(volatile const int* hist,
                                             int wanted, int* s_piv,
                                             int* s_rem, int* s_warp) {
  constexpr int kWarps = kThreads >> 5;
  const int t = static_cast<int>(threadIdx.x);
  const int cnt = (t < kRadix) ? hist[t] : 0;
  int x = cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
    if ((t & 31) >= off) x += y;
  }
  if ((t & 31) == 31) s_warp[t >> 5] = x;
  __syncthreads();
  if (t < kWarps) {
    int y = s_warp[t];
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int z = __shfl_up_sync(0xFFFFFFFFu, y, off);
      if (t >= off) y += z;
    }
    s_warp[t] = y;
  }
  __syncthreads();
  const int prefix = ((t >> 5) ? s_warp[(t >> 5) - 1] : 0) + x;
  const int total = s_warp[kWarps - 1];
  const int target = total - wanted;
  if (target > 0) {
    if (t < kRadix && target > prefix - cnt && target <= prefix) {
      *s_piv = t;
      *s_rem = prefix - target;
    }
  } else if (t == 0) {
    *s_piv = 0;
    *s_rem = wanted - (total - cnt);
  }
  __syncthreads();
}

template <int kThreads>
__device__ __forceinline__ void persist_emit(
    const __mt_bfloat16* __restrict__ row, int start, int end, int* s_buf,
    int* s_tie, int* s_nh, int* s_nt, unsigned thr) {
  constexpr int kV = PersistBf16::kVec;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    *s_nh = 0;
    *s_nt = 0;
  }
  __syncthreads();
  const int nfull = (end - start) / kV;
  const typename PersistBf16::Vec* vp =
      reinterpret_cast<const typename PersistBf16::Vec*>(row + start);
  for (int c = tid; c < nfull; c += kThreads) {
    const typename PersistBf16::Vec vec = vp[c];
    const int base = start + c * kV;
#pragma unroll
    for (int j = 0; j < kV; ++j) {
      const unsigned k = PersistBf16::key(vec.v[j]);
      if (k > thr) {
        const int slot = atomicAdd(s_nh, 1);
        if (slot < kPersistOutCap) s_buf[slot] = base + j;
      } else if (k == thr) {
        const int slot = atomicAdd(s_nt, 1);
        if (slot < kPersistOutCap) s_tie[slot] = base + j;
      }
    }
  }
  for (int i = start + nfull * kV + tid; i < end; i += kThreads) {
    const unsigned k = PersistBf16::key(row[i]);
    if (k > thr) {
      const int slot = atomicAdd(s_nh, 1);
      if (slot < kPersistOutCap) s_buf[slot] = i;
    } else if (k == thr) {
      const int slot = atomicAdd(s_nt, 1);
      if (slot < kPersistOutCap) s_tie[slot] = i;
    }
  }
  __syncthreads();
}

template <int kThreads, typename OutIndexT>
__global__ __launch_bounds__(kThreads, 1) void topk_bf16_persist_kernel(
    const __mt_bfloat16* __restrict__ input, OutIndexT* __restrict__ out,
    __mt_bfloat16* __restrict__ out_value, int* __restrict__ scratch,
    int* __restrict__ bar, int rows, int width, int topk, int64_t out_stride,
    int64_t value_stride, int abort_when_nan) {
  __shared__ int s_lvl[kRadix];
  __shared__ int s_buf[kPersistOutCap];
  __shared__ int s_tie[kPersistOutCap];
  __shared__ int s_warp[kThreads >> 5];
  __shared__ int s_piv, s_rem, s_nh, s_nt, s_base_h, s_base_t;

  const int tid = static_cast<int>(threadIdx.x);
  const int grid = static_cast<int>(gridDim.x);
  const int bx = static_cast<int>(blockIdx.x);
  const int row_id = bx % rows;
  const int parts = grid / rows;
  const int part = bx / rows;
  const int raw_chunk = (width + parts - 1) / parts;
  const int chunk =
      (raw_chunk + PersistBf16::kVec - 1) & ~(PersistBf16::kVec - 1);
  const int start = (part * chunk < width) ? part * chunk : width;
  const int end = (start + chunk < width) ? start + chunk : width;
  const __mt_bfloat16* row = input + static_cast<int64_t>(row_id) * width;
  OutIndexT* out_row = out + static_cast<int64_t>(row_id) * out_stride;
  __mt_bfloat16* val_row =
      out_value ? out_value + static_cast<int64_t>(row_id) * value_stride
                : nullptr;
  const bool write_value = out_value != nullptr;
  const int64_t hist_words = static_cast<int64_t>(rows) * (2 * kRadix);
  int* hist0 = scratch + static_cast<int64_t>(row_id) * kRadix;
  int* hist1 = scratch + static_cast<int64_t>(rows + row_id) * kRadix;
  int* pos = scratch + hist_words + 2 * row_id;
  int* row_nan = scratch + hist_words + 2 * rows + row_id;
  volatile int* barv = bar;

  if (part == 0 && tid == 0) {
    pos[0] = 0;
    pos[1] = 0;
    row_nan[0] = 0;
  }

  persist_level_hist<kThreads, 8, 8, 0>(row, start, end, hist0, row_nan, 0u,
                                        s_lvl);
  persist_grid_barrier(barv, grid);
  persist_scan<kThreads>(hist0, topk, &s_piv, &s_rem, s_warp);
  const unsigned hi = static_cast<unsigned>(s_piv);
  int remain = s_rem;

  persist_level_hist<kThreads, 0, 8, 8>(row, start, end, hist1, nullptr, hi,
                                        s_lvl);
  persist_grid_barrier(barv, grid);
  persist_scan<kThreads>(hist1, remain, &s_piv, &s_rem, s_warp);
  const unsigned thr = (hi << 8) | static_cast<unsigned>(s_piv);
  remain = s_rem;
  const int count_above = topk - remain;

  const int nan_total = row_nan[0];

  persist_emit<kThreads>(row, start, end, s_buf, s_tie, &s_nh, &s_nt, thr);
  const int nh = (s_nh < kPersistOutCap) ? s_nh : kPersistOutCap;
  const int nt = (s_nt < kPersistOutCap) ? s_nt : kPersistOutCap;
  if (tid == 0) {
    s_base_h = nh ? atomicAdd(pos, nh) : 0;
    s_base_t = nt ? atomicAdd(pos + 1, nt) : 0;
  }
  __syncthreads();
  const int base_h = s_base_h;
  const int tbase = s_base_t;
  for (int i = tid; i < nh; i += kThreads) {
    const int p = base_h + i;
    if (p < topk) {
      const int index = s_buf[i];
      out_row[p] = static_cast<OutIndexT>(index);
      if (write_value) val_row[p] = row[index];
    }
  }
  for (int i = tid; i < nt; i += kThreads) {
    const int ticket = tbase + i;
    if (ticket < remain) {
      const int index = s_tie[i];
      const int p = count_above + ticket;
      out_row[p] = static_cast<OutIndexT>(index);
      if (write_value) val_row[p] = row[index];
    }
  }
  __syncthreads();

  if (nan_total > 0 && tid == 0) {
    out_row[0] = static_cast<OutIndexT>(kNanSentinel);
  }

  for (int b = part * kThreads + tid; b < kRadix; b += parts * kThreads) {
    hist0[b] = 0;
    hist1[b] = 0;
  }
}
#endif

constexpr int kFp32PersistHist0 = 2048;
constexpr int kFp32PersistHist1 = 2048;
constexpr int kFp32PersistHist2 = 1024;
constexpr int kFp32PersistHistCopies = 4;
constexpr int kFp32PersistOutShmem = 2048;
constexpr int kFp32PersistCandShmem = 2048;
constexpr int kFp32PersistCandCap = 16384;

__device__ __forceinline__ float float_from_bits(uint32_t bits) {
  F32Bits converted;
  converted.bits = bits;
  return converted.value;
}

__device__ __forceinline__ int fp32_persist_l2_load(const int* ptr) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
  return atomicAdd(const_cast<int*>(ptr), 0);
#else
  return *reinterpret_cast<const volatile int*>(ptr);
#endif
}

__device__ __forceinline__ void fp32_persist_barrier(int* bar, int grid,
                                                     int& local_gen) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
  persist_grid_barrier(bar, grid, local_gen);
  ++local_gen;
#else
  (void)local_gen;
  persist_grid_barrier(static_cast<volatile int*>(bar), grid);
#endif
}

__host__ __device__ __forceinline__ int64_t
fp32_persist_slot_words(int64_t rows) {
  return rows * (kFp32PersistHist0 + kFp32PersistHist1 + kFp32PersistHist2 +
                 2 * kFp32PersistCandCap) +
         persist_align_cl(2 * rows) + 2 * persist_align_cl(rows) +
         kPersistCacheLineInts;
}

__device__ __forceinline__ void block_select_1024(
    int* histogram, int wanted, int* threshold, int* remain, int* cnt_eq,
    int* group_sums, int* group_threshold, int* group_remain) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 256) {
    int sum = 0;
#pragma unroll
    for (int item = 0; item < 4; ++item)
      sum += histogram[tid * 4 + item];
    group_sums[tid] = sum;
  }
  __syncthreads();
  warp_select(group_sums, wanted, group_threshold, group_remain);
  __syncthreads();
  if (tid == *group_threshold) {
    int needed = *group_remain;
#pragma unroll
    for (int item = 3; item >= 0; --item) {
      const int bin = tid * 4 + item;
      const int count = histogram[bin];
      if (needed > count) {
        needed -= count;
      } else {
        *threshold = bin;
        *remain = needed;
        *cnt_eq = count;
        break;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ int warp_reserve_shmem(int* count, uint32_t mask,
                                                  uint32_t lanes_before) {
  int base = 0;
  if ((threadIdx.x & 31) == 0) base = atomicAdd(count, __popc(mask));
  return __shfl_sync(0xFFFFFFFFu, base, 0) + __popc(mask & lanes_before);
}

__device__ __forceinline__ void fp32_hist_add_uniform_1(
    uint32_t bin, bool active, int* s_hist, int lane) {
  const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
  if (active_mask == 0u) return;
  if (active_mask == 0xFFFFFFFFu) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, bin, 0);
    if (__ballot_sync(0xFFFFFFFFu, bin != b0) == 0u) {
      if (lane == 0) atomicAdd(&s_hist[b0], 32);
      return;
    }
  }
  if (active) atomicAdd(&s_hist[bin], 1);
}

__device__ __forceinline__ void fp32_persist_fast_emit(
    float value, int64_t index, uint32_t piv11, bool emit_ge, int* s_nh,
    int* buf_idx, float* buf_val, bool write_value) {
  const uint32_t p11 = ordered_key(value) >> 21;
  if (emit_ge ? (p11 >= piv11) : (p11 > piv11)) {
    const int s = atomicAdd(s_nh, 1);
    if (s < kFp32PersistOutShmem) {
      buf_idx[s] = static_cast<int>(index);
      if (write_value) buf_val[s] = value;
    }
  }
}

__device__ __forceinline__ void fp32_persist_cand_collect(
    float value, int64_t index, uint32_t piv11, int* s_nh, int* buf_idx,
    float* buf_val, bool write_value, int* s_nc, int* s_cand_idx,
    uint32_t* s_cand_bits, int* cand_count, int* g_cand_idx,
    uint32_t* g_cand_bits) {
  const uint32_t bits = raw_bits(value);
  const uint32_t p11 = ordered_key_from_bits(bits) >> 21;
  if (p11 > piv11) {
    const int s = atomicAdd(s_nh, 1);
    if (s < kFp32PersistOutShmem) {
      buf_idx[s] = static_cast<int>(index);
      if (write_value) buf_val[s] = value;
    }
  } else if (p11 == piv11) {
    const int sc = atomicAdd(s_nc, 1);
    if (sc < kFp32PersistCandShmem) {
      s_cand_idx[sc] = static_cast<int>(index);
      s_cand_bits[sc] = bits;
    } else {
      const int gc = atomicAdd(cand_count, 1);
      if (gc < kFp32PersistCandCap) {
        g_cand_idx[gc] = static_cast<int>(index);
        g_cand_bits[gc] = bits;
      }
    }
  }
}

template <typename OutIndexT>
__device__ __forceinline__ void fp32_persist_overflow_emit(
    float value, int64_t index, uint32_t piv11, uint32_t piv22,
    OutIndexT* out_row, float* val_row, bool write_value, int topk,
    int* pos_out, int* s_hist) {
  const uint32_t key = ordered_key(value);
  if ((key >> 21) != piv11) return;
  const uint32_t mid = (key >> 10) & 0x7FFu;
  if (mid > piv22) {
    const int pos = atomicAdd(pos_out, 1);
    if (pos < topk) {
      store_topk_result(out_row, val_row, write_value, pos, index, value);
    }
  } else if (mid == piv22) {
    atomicAdd(&s_hist[key & 0x3FFu], 1);
  }
}

template <int kThreads, typename OutIndexT, bool kSortByValue>
__global__ __launch_bounds__(kThreads, kThreads >= 1024 ? 1 : 2)
void topk_fp32_persist_kernel(
    const float* __restrict__ input, OutIndexT* __restrict__ out,
    float* __restrict__ out_value, int* __restrict__ scratch,
    int* __restrict__ bar, int rows, int64_t width, int topk,
    int64_t out_stride, int64_t value_stride) {
  enum RowMode : int {
    kModeDone = 0,
    kModeFastExact = 1,
    kModeCandBuf = 2,
    kModeOverflow = 3,
  };

  union Fp32PersistShmem {
    int hist11[kFp32PersistHist0 * kFp32PersistHistCopies];
    struct {
      int hist_local[kFp32PersistHist0];
      int warp_sums[32];
    } scan;
    struct {
      int buf_idx[kFp32PersistOutShmem];
      float buf_val[kFp32PersistOutShmem];
      int cand_idx[kFp32PersistCandShmem];
      uint32_t cand_bits[kFp32PersistCandShmem];
    } pass2;
    struct {
      int hist[kFp32PersistHist1];
      int warp_sums[32];
    } cand;
    struct {
      int hist[kFp32PersistHist2];
      int group[256];
    } low10;
    int sort_scratch[kValueSortScratchInts];
  };
  __shared__ Fp32PersistShmem smem;
  __shared__ int s_slot;
  __shared__ int s_gen0;
  __shared__ int s_nan_total;
  __shared__ int s_cand_n;
  __shared__ int s_grid_overflow;
  __shared__ int s_need_pass4;
  __shared__ int s_piv;
  __shared__ int s_rem;
  __shared__ int s_cnt_eq;
  __shared__ int s_g_piv;
  __shared__ int s_g_rem;
  __shared__ int s_nh;
  __shared__ int s_nc;
  __shared__ int s_base_h;
  __shared__ int s_base_c;
  __shared__ int s_out_cursor;
  __shared__ int s_tie_taken;
  __shared__ uint32_t s_min_k;
  __shared__ uint32_t s_max_k;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int copy = tid & (kFp32PersistHistCopies - 1);
  const uint32_t lanes_before = (1u << lane) - 1u;
  const int grid = static_cast<int>(gridDim.x);
  const int bx = static_cast<int>(blockIdx.x);
  const int row_id = bx % rows;
  const int parts = grid / rows;
  const int part = bx / rows;

  const int64_t raw_chunk = (width + parts - 1) / parts;
  const int64_t chunk = (raw_chunk + 3) & ~int64_t{3};
  const int64_t start =
      (static_cast<int64_t>(part) * chunk < width)
          ? static_cast<int64_t>(part) * chunk
          : width;
  const int64_t end = (start + chunk < width) ? start + chunk : width;

  const float* row = input + static_cast<int64_t>(row_id) * width;
  OutIndexT* out_row = out + static_cast<int64_t>(row_id) * out_stride;
  float* val_row =
      out_value ? out_value + static_cast<int64_t>(row_id) * value_stride
                : nullptr;
  const bool write_value = out_value != nullptr;
  const bool row_aligned =
      (reinterpret_cast<uintptr_t>(row) & uintptr_t{15}) == 0;

  if (tid == 0) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
    s_gen0 = atomicAdd(bar + kPersistCacheLineInts, 0);
#else
    s_gen0 = 0;
#endif
    s_slot = atomicAdd(bar + 2 * kPersistCacheLineInts, 0) & 1;
  }
  __syncthreads();

  int local_gen = s_gen0;
  const int slot = s_slot;
  const int64_t hist_words =
      static_cast<int64_t>(rows) *
      (kFp32PersistHist0 + kFp32PersistHist1 + kFp32PersistHist2);
  const int64_t cand_words =
      static_cast<int64_t>(rows) * (2 * kFp32PersistCandCap);
  const int64_t pos_words = persist_align_cl(static_cast<int64_t>(2) * rows);
  const int64_t row_cl_words = persist_align_cl(rows);
  const int64_t slot_words = fp32_persist_slot_words(rows);

  int* slot_base = scratch + slot * slot_words;
  int* next_base = scratch + (slot ^ 1) * slot_words;

  int* hist0 = slot_base + static_cast<int64_t>(row_id) * kFp32PersistHist0;
  int* hist1 = slot_base + static_cast<int64_t>(rows) * kFp32PersistHist0 +
               static_cast<int64_t>(row_id) * kFp32PersistHist1;
  int* hist2 = slot_base +
               static_cast<int64_t>(rows) *
                   (kFp32PersistHist0 + kFp32PersistHist1) +
               static_cast<int64_t>(row_id) * kFp32PersistHist2;
  int* cand_idx = slot_base + hist_words +
                  static_cast<int64_t>(row_id) * kFp32PersistCandCap;
  uint32_t* cand_bits =
      reinterpret_cast<uint32_t*>(slot_base + hist_words +
                                  static_cast<int64_t>(rows) *
                                      kFp32PersistCandCap +
                                  static_cast<int64_t>(row_id) *
                                      kFp32PersistCandCap);
  int* pos_out = slot_base + hist_words + cand_words + 2 * row_id;
  int* pos_tie = pos_out + 1;
  int* row_nan = slot_base + hist_words + cand_words + pos_words + row_id;
  int* cand_count =
      slot_base + hist_words + cand_words + pos_words + row_cl_words + row_id;
  int* grid_flags =
      slot_base + hist_words + cand_words + pos_words + 2 * row_cl_words;

  int* next_hist0 =
      next_base + static_cast<int64_t>(row_id) * kFp32PersistHist0;
  for (int b = part * kThreads + tid; b < kFp32PersistHist0;
       b += parts * kThreads)
    atomicExch(next_hist0 + b, 0);
  if (part == 0 && tid == 0) {
    int* next_pos = next_base + hist_words + cand_words + 2 * row_id;
    int* next_nan = next_base + hist_words + cand_words + pos_words + row_id;
    int* next_cc = next_base + hist_words + cand_words + pos_words +
                   row_cl_words + row_id;
    atomicExch(next_pos, 0);
    atomicExch(next_pos + 1, 0);
    atomicExch(next_nan, 0);
    atomicExch(next_cc, 0);
  }
  if (bx == 0 && tid < 4) {
    int* next_flags =
        next_base + hist_words + cand_words + pos_words + 2 * row_cl_words;
    atomicExch(next_flags + tid, 0);
  }

  for (int b = tid; b < kFp32PersistHist0 * kFp32PersistHistCopies;
       b += kThreads)
    smem.hist11[b] = 0;
  __syncthreads();

  int nan_local = 0;
  if (row_aligned) {
    const int64_t aligned_end = start + ((end - start) & ~int64_t{3});
    const int64_t nvec = (aligned_end - start) >> 2;
    const Floatx4* vp = reinterpret_cast<const Floatx4*>(row + start);
    int64_t v = tid;
    for (; v + kThreads < nvec; v += 2 * kThreads) {
      const Floatx4 x0 = vp[v];
      const Floatx4 x1 = vp[v + kThreads];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const uint32_t b0 = raw_bits(x0.values[item]);
        const uint32_t b1 = raw_bits(x1.values[item]);
        nan_local += is_nan_key(b0) + is_nan_key(b1);
        atomicAdd(
            &smem.hist11[(ordered_key_from_bits(b0) >> 21) *
                             kFp32PersistHistCopies +
                         copy],
            1);
        atomicAdd(
            &smem.hist11[(ordered_key_from_bits(b1) >> 21) *
                             kFp32PersistHistCopies +
                         copy],
            1);
      }
    }
    for (; v < nvec; v += kThreads) {
      const Floatx4 x = vp[v];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const uint32_t bits = raw_bits(x.values[item]);
        nan_local += is_nan_key(bits);
        atomicAdd(
            &smem.hist11[(ordered_key_from_bits(bits) >> 21) *
                             kFp32PersistHistCopies +
                         copy],
            1);
      }
    }
    for (int64_t i = aligned_end + tid; i < end; i += kThreads) {
      const uint32_t bits = raw_bits(row[i]);
      nan_local += is_nan_key(bits);
      atomicAdd(
          &smem.hist11[(ordered_key_from_bits(bits) >> 21) *
                           kFp32PersistHistCopies +
                       copy],
          1);
    }
  } else {
    for (int64_t i = start + tid; i < end; i += kThreads) {
      const uint32_t bits = raw_bits(row[i]);
      nan_local += is_nan_key(bits);
      atomicAdd(
          &smem.hist11[(ordered_key_from_bits(bits) >> 21) *
                           kFp32PersistHistCopies +
                       copy],
          1);
    }
  }
  if (nan_local) atomicAdd(row_nan, nan_local);
  __syncthreads();
  for (int b = tid; b < kFp32PersistHist0; b += kThreads) {
    int sum = 0;
#pragma unroll
    for (int c = 0; c < kFp32PersistHistCopies; ++c) {
      sum += smem.hist11[b * kFp32PersistHistCopies + c];
    }
    if (sum) atomicAdd(hist0 + b, sum);
  }

  fp32_persist_barrier(bar, grid, local_gen);
  if (tid == 0) {
    if (bx == 0) atomicExch(bar + 2 * kPersistCacheLineInts, slot ^ 1);
    s_nan_total = fp32_persist_l2_load(row_nan);
  }
  __syncthreads();

  const int nan_total = s_nan_total;
  int row_mode = kModeDone;
  uint32_t piv11 = 0;
  int remain11 = 0;
  int cnt_eq11 = 0;

  if (nan_total > 0) {
    if (part == 0 && tid == 0) {
      out_row[0] = static_cast<OutIndexT>(kNanSentinel);
    }
    row_mode = kModeDone;
  } else {
    for (int b = tid; b < kFp32PersistHist0; b += kThreads) {
      smem.scan.hist_local[b] = fp32_persist_l2_load(hist0 + b);
    }
    __syncthreads();
    persist_scan_2048<kThreads>(smem.scan.hist_local, topk, &s_piv, &s_rem,
                                smem.scan.warp_sums);
    piv11 = static_cast<uint32_t>(s_piv);
    remain11 = s_rem;
    cnt_eq11 = smem.scan.hist_local[piv11];
    if (remain11 == 0 || remain11 == cnt_eq11) {
      row_mode = kModeFastExact;
    } else if (cnt_eq11 <= kFp32PersistCandCap) {
      row_mode = kModeCandBuf;
    } else {
      row_mode = kModeOverflow;
    }
  }

  const bool need_b2 =
      (rows > 1) || (row_mode == kModeCandBuf) || (row_mode == kModeOverflow) ||
      (row_mode == kModeFastExact && kSortByValue);

  if (row_mode == kModeOverflow && part == 0 && tid == 0) {
    atomicExch(grid_flags, 1);
  }
  __syncthreads();

  if (row_mode == kModeFastExact) {
    const bool emit_ge = (remain11 == cnt_eq11);
    if (tid == 0) s_nh = 0;
    __syncthreads();
    if (row_aligned) {
      const int64_t aligned_end = start + ((end - start) & ~int64_t{3});
      const int64_t nvec = (aligned_end - start) >> 2;
      const int64_t full_warp_vecs = nvec & ~int64_t{31};
      const Floatx4* vp = reinterpret_cast<const Floatx4*>(row + start);
      for (int64_t v = tid; v < full_warp_vecs; v += kThreads) {
        const Floatx4 x = vp[v];
        const int64_t base = start + (v << 2);
        const uint32_t p0 = ordered_key(x.values[0]) >> 21;
        const uint32_t p1 = ordered_key(x.values[1]) >> 21;
        const uint32_t p2 = ordered_key(x.values[2]) >> 21;
        const uint32_t p3 = ordered_key(x.values[3]) >> 21;
        const bool any_hit =
            emit_ge ? (p0 >= piv11 || p1 >= piv11 || p2 >= piv11 || p3 >= piv11)
                    : (p0 > piv11 || p1 > piv11 || p2 > piv11 || p3 > piv11);
        if (__ballot_sync(0xFFFFFFFFu, any_hit) == 0u) continue;
        const uint32_t p[4] = {p0, p1, p2, p3};
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const bool hit = emit_ge ? (p[item] >= piv11) : (p[item] > piv11);
          if (hit) {
            const int s = atomicAdd(&s_nh, 1);
            if (s < kFp32PersistOutShmem) {
              smem.pass2.buf_idx[s] = static_cast<int>(base + item);
              if (write_value) smem.pass2.buf_val[s] = x.values[item];
            }
          }
        }
      }
      for (int64_t tv = full_warp_vecs + tid; tv < nvec; tv += kThreads) {
        const Floatx4 x = vp[tv];
        const int64_t base = start + (tv << 2);
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          fp32_persist_fast_emit(x.values[item], base + item, piv11, emit_ge,
                                 &s_nh, smem.pass2.buf_idx,
                                 smem.pass2.buf_val, write_value);
        }
      }
      for (int64_t i = aligned_end + tid; i < end; i += kThreads) {
        fp32_persist_fast_emit(row[i], i, piv11, emit_ge, &s_nh,
                               smem.pass2.buf_idx, smem.pass2.buf_val,
                               write_value);
      }
    } else {
      for (int64_t i = start + tid; i < end; i += kThreads) {
        fp32_persist_fast_emit(row[i], i, piv11, emit_ge, &s_nh,
                               smem.pass2.buf_idx, smem.pass2.buf_val,
                               write_value);
      }
    }
    __syncthreads();
    const int nh = (s_nh < kFp32PersistOutShmem) ? s_nh : kFp32PersistOutShmem;
    if (tid == 0 && nh > 0) s_base_h = atomicAdd(pos_out, nh);
    __syncthreads();
    const int base_h = s_base_h;
    for (int i = tid; i < nh; i += kThreads) {
      const int p = base_h + i;
      if (p < topk) {
        store_topk_result(out_row, val_row, write_value, p,
                          smem.pass2.buf_idx[i],
                          write_value ? smem.pass2.buf_val[i] : 0.0f);
      }
    }
  } else if (row_mode == kModeCandBuf) {
    if (tid == 0) {
      s_nh = 0;
      s_nc = 0;
    }
    __syncthreads();
    if (row_aligned) {
      const int64_t aligned_end = start + ((end - start) & ~int64_t{3});
      const int64_t nvec = (aligned_end - start) >> 2;
      const int64_t full_warp_vecs = nvec & ~int64_t{31};
      const Floatx4* vp = reinterpret_cast<const Floatx4*>(row + start);
      for (int64_t v = tid; v < full_warp_vecs; v += kThreads) {
        const Floatx4 x = vp[v];
        const int64_t base = start + (v << 2);
        const uint32_t b0 = raw_bits(x.values[0]);
        const uint32_t b1 = raw_bits(x.values[1]);
        const uint32_t b2 = raw_bits(x.values[2]);
        const uint32_t b3 = raw_bits(x.values[3]);
        const uint32_t p0 = ordered_key_from_bits(b0) >> 21;
        const uint32_t p1 = ordered_key_from_bits(b1) >> 21;
        const uint32_t p2 = ordered_key_from_bits(b2) >> 21;
        const uint32_t p3 = ordered_key_from_bits(b3) >> 21;
        if (__ballot_sync(0xFFFFFFFFu,
                          p0 >= piv11 || p1 >= piv11 || p2 >= piv11 ||
                              p3 >= piv11) == 0u) {
          continue;
        }
        const uint32_t bits_arr[4] = {b0, b1, b2, b3};
        const uint32_t p_arr[4] = {p0, p1, p2, p3};
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const bool is_gt = p_arr[item] > piv11;
          const bool is_eq = p_arr[item] == piv11;
          if (is_gt) {
            const int s = atomicAdd(&s_nh, 1);
            if (s < kFp32PersistOutShmem) {
              smem.pass2.buf_idx[s] = static_cast<int>(base + item);
              if (write_value) smem.pass2.buf_val[s] = x.values[item];
            }
          }
          const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
          if (eq_mask) {
            const int sc = warp_reserve_shmem(&s_nc, eq_mask, lanes_before);
            if (is_eq) {
              if (sc < kFp32PersistCandShmem) {
                smem.pass2.cand_idx[sc] = static_cast<int>(base + item);
                smem.pass2.cand_bits[sc] = bits_arr[item];
              } else {
                const int gc = atomicAdd(cand_count, 1);
                if (gc < kFp32PersistCandCap) {
                  cand_idx[gc] = static_cast<int>(base + item);
                  cand_bits[gc] = bits_arr[item];
                }
              }
            }
          }
        }
      }
      for (int64_t tv = full_warp_vecs + tid; tv < nvec; tv += kThreads) {
        const Floatx4 x = vp[tv];
        const int64_t base = start + (tv << 2);
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          fp32_persist_cand_collect(
              x.values[item], base + item, piv11, &s_nh, smem.pass2.buf_idx,
              smem.pass2.buf_val, write_value, &s_nc, smem.pass2.cand_idx,
              smem.pass2.cand_bits, cand_count, cand_idx, cand_bits);
        }
      }
      for (int64_t i = aligned_end + tid; i < end; i += kThreads) {
        fp32_persist_cand_collect(
            row[i], i, piv11, &s_nh, smem.pass2.buf_idx, smem.pass2.buf_val,
            write_value, &s_nc, smem.pass2.cand_idx, smem.pass2.cand_bits,
            cand_count, cand_idx, cand_bits);
      }
    } else {
      for (int64_t i = start + tid; i < end; i += kThreads) {
        fp32_persist_cand_collect(
            row[i], i, piv11, &s_nh, smem.pass2.buf_idx, smem.pass2.buf_val,
            write_value, &s_nc, smem.pass2.cand_idx, smem.pass2.cand_bits,
            cand_count, cand_idx, cand_bits);
      }
    }
    __syncthreads();
    const int nh = (s_nh < kFp32PersistOutShmem) ? s_nh : kFp32PersistOutShmem;
    const int nc = (s_nc < kFp32PersistCandShmem) ? s_nc : kFp32PersistCandShmem;
    if (tid == 0) {
      s_base_h = nh ? atomicAdd(pos_out, nh) : 0;
      s_base_c = nc ? atomicAdd(cand_count, nc) : 0;
    }
    __syncthreads();
    const int base_h = s_base_h;
    for (int i = tid; i < nh; i += kThreads) {
      const int p = base_h + i;
      if (p < topk) {
        store_topk_result(out_row, val_row, write_value, p,
                          smem.pass2.buf_idx[i],
                          write_value ? smem.pass2.buf_val[i] : 0.0f);
      }
    }
    const int base_c = s_base_c;
    for (int i = tid; i < nc; i += kThreads) {
      if (base_c + i < kFp32PersistCandCap) {
        cand_idx[base_c + i] = smem.pass2.cand_idx[i];
        cand_bits[base_c + i] = smem.pass2.cand_bits[i];
      }
    }
  } else if (row_mode == kModeOverflow) {
    for (int b = tid; b < kFp32PersistHist1; b += kThreads)
      smem.cand.hist[b] = 0;
    __syncthreads();
    if (row_aligned) {
      const int64_t aligned_end = start + ((end - start) & ~int64_t{3});
      const int64_t nvec = (aligned_end - start) >> 2;
      const int64_t full_warp_vecs = nvec & ~int64_t{31};
      const Floatx4* vp = reinterpret_cast<const Floatx4*>(row + start);
      for (int64_t v = tid; v < full_warp_vecs; v += kThreads) {
        const Floatx4 x = vp[v];
        const int64_t base = start + (v << 2);
        const uint32_t k0 = ordered_key(x.values[0]);
        const uint32_t k1 = ordered_key(x.values[1]);
        const uint32_t k2 = ordered_key(x.values[2]);
        const uint32_t k3 = ordered_key(x.values[3]);
        const uint32_t p0 = k0 >> 21;
        const uint32_t p1 = k1 >> 21;
        const uint32_t p2 = k2 >> 21;
        const uint32_t p3 = k3 >> 21;
        if (__ballot_sync(0xFFFFFFFFu,
                          p0 >= piv11 || p1 >= piv11 || p2 >= piv11 ||
                              p3 >= piv11) == 0u) {
          continue;
        }
        const uint32_t k_arr[4] = {k0, k1, k2, k3};
        const uint32_t p_arr[4] = {p0, p1, p2, p3};
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const bool is_gt = p_arr[item] > piv11;
          const bool is_eq = p_arr[item] == piv11;
          const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
          if (gt_mask) {
            const int pos = warp_reserve(pos_out, gt_mask, lanes_before);
            if (is_gt && pos < topk) {
              store_topk_result(out_row, val_row, write_value, pos, base + item,
                                x.values[item]);
            }
          }
          fp32_hist_add_uniform_1((k_arr[item] >> 10) & 0x7FFu, is_eq,
                                  smem.cand.hist, lane);
        }
      }
      for (int64_t tv = full_warp_vecs + tid; tv < nvec; tv += kThreads) {
        const Floatx4 x = vp[tv];
        const int64_t base = start + (tv << 2);
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const uint32_t key = ordered_key(x.values[item]);
          const uint32_t p11 = key >> 21;
          if (p11 > piv11) {
            const int pos = atomicAdd(pos_out, 1);
            if (pos < topk) {
              store_topk_result(out_row, val_row, write_value, pos, base + item,
                                x.values[item]);
            }
          } else if (p11 == piv11) {
            atomicAdd(&smem.cand.hist[(key >> 10) & 0x7FFu], 1);
          }
        }
      }
      for (int64_t i = aligned_end + tid; i < end; i += kThreads) {
        const float value = row[i];
        const uint32_t key = ordered_key(value);
        const uint32_t p11 = key >> 21;
        if (p11 > piv11) {
          const int pos = atomicAdd(pos_out, 1);
          if (pos < topk) {
            store_topk_result(out_row, val_row, write_value, pos, i, value);
          }
        } else if (p11 == piv11) {
          atomicAdd(&smem.cand.hist[(key >> 10) & 0x7FFu], 1);
        }
      }
    } else {
      for (int64_t i = start + tid; i < end; i += kThreads) {
        const float value = row[i];
        const uint32_t key = ordered_key(value);
        const uint32_t p11 = key >> 21;
        if (p11 > piv11) {
          const int pos = atomicAdd(pos_out, 1);
          if (pos < topk) {
            store_topk_result(out_row, val_row, write_value, pos, i, value);
          }
        } else if (p11 == piv11) {
          atomicAdd(&smem.cand.hist[(key >> 10) & 0x7FFu], 1);
        }
      }
    }
    __syncthreads();
    for (int b = tid; b < kFp32PersistHist1; b += kThreads) {
      const int count = smem.cand.hist[b];
      if (count) atomicAdd(hist1 + b, count);
    }
  }

  if (!need_b2) return;

  fp32_persist_barrier(bar, grid, local_gen);
  if (tid == 0) {
    s_grid_overflow = fp32_persist_l2_load(grid_flags);
    if (row_mode == kModeCandBuf && part == 0) {
      s_cand_n = fp32_persist_l2_load(cand_count);
    }
  }
  __syncthreads();

  if (row_mode == kModeCandBuf && part == 0) {
    const int cand_n =
        (s_cand_n < kFp32PersistCandCap) ? s_cand_n : kFp32PersistCandCap;
    const int strict11 = topk - remain11;
    for (int b = tid; b < kFp32PersistHist1; b += kThreads)
      smem.cand.hist[b] = 0;
    if (tid == 0) {
      s_out_cursor = strict11;
      s_min_k = 0xFFFFFFFFu;
      s_max_k = 0u;
    }
    __syncthreads();

    uint32_t local_min_k = 0xFFFFFFFFu;
    uint32_t local_max_k = 0u;
    for (int i = tid; i < cand_n; i += kThreads) {
      const uint32_t key = ordered_key_from_bits(cand_bits[i]);
      local_min_k = key < local_min_k ? key : local_min_k;
      local_max_k = key > local_max_k ? key : local_max_k;
      atomicAdd(&smem.cand.hist[(key >> 10) & 0x7FFu], 1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o_min = __shfl_xor_sync(0xFFFFFFFFu, local_min_k, off);
      const uint32_t o_max = __shfl_xor_sync(0xFFFFFFFFu, local_max_k, off);
      local_min_k = o_min < local_min_k ? o_min : local_min_k;
      local_max_k = o_max > local_max_k ? o_max : local_max_k;
    }
    if (lane == 0) {
      atomicMin(&s_min_k, local_min_k);
      atomicMax(&s_max_k, local_max_k);
    }
    __syncthreads();

    if (s_min_k == s_max_k) {
      const int take = (remain11 < cand_n) ? remain11 : cand_n;
      for (int i = tid; i < take; i += kThreads) {
        store_topk_result(out_row, val_row, write_value, strict11 + i,
                          cand_idx[i], float_from_bits(cand_bits[i]));
      }
    } else {
      persist_scan_2048<kThreads>(smem.cand.hist, remain11, &s_piv, &s_rem,
                                  smem.cand.warp_sums);
      const uint32_t piv22 = static_cast<uint32_t>(s_piv);
      const int remain22 = s_rem;
      const int cnt_eq22 = smem.cand.hist[piv22];

      if (remain22 == 0 || remain22 == cnt_eq22) {
        const bool emit_ge = (remain22 == cnt_eq22);
        for (int base = 0; base < cand_n; base += kThreads) {
          const int i = base + tid;
          const bool valid = i < cand_n;
          const uint32_t bits = valid ? cand_bits[i] : 0u;
          const uint32_t mid = (ordered_key_from_bits(bits) >> 10) & 0x7FFu;
          const bool hit = valid && (emit_ge ? (mid >= piv22) : (mid > piv22));
          const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
          if (mask) {
            const int p = warp_reserve_shmem(&s_out_cursor, mask, lanes_before);
            if (hit && p < topk) {
              store_topk_result(out_row, val_row, write_value, p, cand_idx[i],
                                float_from_bits(bits));
            }
          }
        }
      } else {
        for (int b = tid; b < kFp32PersistHist2; b += kThreads)
          smem.low10.hist[b] = 0;
        if (tid == 0) {
          s_min_k = 0xFFFFFFFFu;
          s_max_k = 0u;
        }
        __syncthreads();
        uint32_t eq_min_k = 0xFFFFFFFFu;
        uint32_t eq_max_k = 0u;
        for (int base = 0; base < cand_n; base += kThreads) {
          const int i = base + tid;
          const bool valid = i < cand_n;
          const uint32_t bits = valid ? cand_bits[i] : 0u;
          const uint32_t key = ordered_key_from_bits(bits);
          const uint32_t mid = (key >> 10) & 0x7FFu;
          const bool is_gt = valid && (mid > piv22);
          const bool is_eq = valid && (mid == piv22);
          const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
          if (gt_mask) {
            const int p =
                warp_reserve_shmem(&s_out_cursor, gt_mask, lanes_before);
            if (is_gt && p < topk) {
              store_topk_result(out_row, val_row, write_value, p, cand_idx[i],
                                float_from_bits(bits));
            }
          }
          if (is_eq) {
            eq_min_k = key < eq_min_k ? key : eq_min_k;
            eq_max_k = key > eq_max_k ? key : eq_max_k;
          }
          fp32_hist_add_uniform_1(key & 0x3FFu, is_eq, smem.low10.hist, lane);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const uint32_t o_min = __shfl_xor_sync(0xFFFFFFFFu, eq_min_k, off);
          const uint32_t o_max = __shfl_xor_sync(0xFFFFFFFFu, eq_max_k, off);
          eq_min_k = o_min < eq_min_k ? o_min : eq_min_k;
          eq_max_k = o_max > eq_max_k ? o_max : eq_max_k;
        }
        if (lane == 0) {
          atomicMin(&s_min_k, eq_min_k);
          atomicMax(&s_max_k, eq_max_k);
        }
        __syncthreads();

        if (s_min_k == s_max_k) {
          const int tie_cursor = topk - remain22;
          if (tid == 0) s_tie_taken = 0;
          __syncthreads();
          for (int base = 0; base < cand_n; base += kThreads) {
            const int i = base + tid;
            const bool valid = i < cand_n;
            const uint32_t bits = valid ? cand_bits[i] : 0u;
            const uint32_t key = ordered_key_from_bits(bits);
            const bool hit = valid && (((key >> 10) & 0x7FFu) == piv22);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
            if (mask) {
              const int t = warp_reserve_shmem(&s_tie_taken, mask, lanes_before);
              if (hit && t < remain22) {
                store_topk_result(out_row, val_row, write_value,
                                  tie_cursor + t, cand_idx[i],
                                  float_from_bits(bits));
              }
            }
          }
        } else {
          block_select_1024(smem.low10.hist, remain22, &s_piv, &s_rem,
                            &s_cnt_eq, smem.low10.group, &s_g_piv, &s_g_rem);
          const uint32_t piv32 = static_cast<uint32_t>(s_piv);
          const int remain32 = s_rem;
          const int tie_cursor = topk - remain32;
          if (tid == 0) s_tie_taken = 0;
          __syncthreads();

          for (int base = 0; base < cand_n; base += kThreads) {
            const int i = base + tid;
            const bool valid = i < cand_n;
            const uint32_t bits = valid ? cand_bits[i] : 0u;
            const uint32_t key = ordered_key_from_bits(bits);
            const bool in22 = valid && (((key >> 10) & 0x7FFu) == piv22);
            const uint32_t low10 = key & 0x3FFu;
            const bool is_gt = in22 && (low10 > piv32);
            const bool is_eq = in22 && (low10 == piv32);
            const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
            if (gt_mask) {
              const int p =
                  warp_reserve_shmem(&s_out_cursor, gt_mask, lanes_before);
              if (is_gt && p < topk) {
                store_topk_result(out_row, val_row, write_value, p, cand_idx[i],
                                  float_from_bits(bits));
              }
            }
            const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (eq_mask) {
              const int t =
                  warp_reserve_shmem(&s_tie_taken, eq_mask, lanes_before);
              if (is_eq && t < remain32) {
                store_topk_result(out_row, val_row, write_value,
                                  tie_cursor + t, cand_idx[i],
                                  float_from_bits(bits));
              }
            }
          }
        }
      }
    }
    __syncthreads();
    if constexpr (kSortByValue) {
      if (topk > 1) {
        sort_selected_row_by_value_impl<OutIndexT, true>(
            out_row, val_row, topk, topk, smem.sort_scratch);
      }
    }
  } else if (row_mode == kModeFastExact && part == 0) {
    if constexpr (kSortByValue) {
      if (topk > 1) {
        sort_selected_row_by_value_impl<OutIndexT, true>(
            out_row, val_row, topk, topk, smem.sort_scratch);
      }
    }
  }

  if (s_grid_overflow == 0) return;

  uint32_t piv22 = 0;
  int remain22 = 0;
  int cnt_eq22 = 0;
  bool row_needs_pass4 = false;

  if (row_mode == kModeOverflow) {
    for (int b = tid; b < kFp32PersistHist1; b += kThreads) {
      smem.scan.hist_local[b] = fp32_persist_l2_load(hist1 + b);
    }
    __syncthreads();
    persist_scan_2048<kThreads>(smem.scan.hist_local, remain11, &s_piv, &s_rem,
                                smem.scan.warp_sums);
    piv22 = static_cast<uint32_t>(s_piv);
    remain22 = s_rem;
    cnt_eq22 = smem.scan.hist_local[piv22];

    const uint32_t pivot22 = (piv11 << 11) | piv22;
    if (remain22 == 0 || remain22 == cnt_eq22) {
      const bool emit_ge = (remain22 == cnt_eq22);
      for (int64_t i = start + tid; i < end; i += kThreads) {
        const float value = row[i];
        const uint32_t key = ordered_key(value);
        if ((key >> 21) != piv11) continue;
        const uint32_t mid = (key >> 10) & 0x7FFu;
        if (emit_ge ? (mid >= piv22) : (mid > piv22)) {
          const int pos = atomicAdd(pos_out, 1);
          if (pos < topk) {
            store_topk_result(out_row, val_row, write_value, pos, i, value);
          }
        }
      }
    } else {
      row_needs_pass4 = true;
      if (part == 0 && tid == 0) atomicExch(grid_flags + 1, 1);
      for (int b = tid; b < kFp32PersistHist2; b += kThreads)
        smem.low10.hist[b] = 0;
      __syncthreads();

      if (row_aligned) {
        const int64_t aligned_end = start + ((end - start) & ~int64_t{3});
        const int64_t nvec = (aligned_end - start) >> 2;
        const int64_t full_warp_vecs = nvec & ~int64_t{31};
        const Floatx4* vp = reinterpret_cast<const Floatx4*>(row + start);
        for (int64_t v = tid; v < full_warp_vecs; v += kThreads) {
          const Floatx4 x = vp[v];
          const int64_t base = start + (v << 2);
          const uint32_t k0 = ordered_key(x.values[0]);
          const uint32_t k1 = ordered_key(x.values[1]);
          const uint32_t k2 = ordered_key(x.values[2]);
          const uint32_t k3 = ordered_key(x.values[3]);
          if (__ballot_sync(0xFFFFFFFFu,
                            (k0 >> 21) == piv11 || (k1 >> 21) == piv11 ||
                                (k2 >> 21) == piv11 ||
                                (k3 >> 21) == piv11) == 0u) {
            continue;
          }
          const uint32_t k_arr[4] = {k0, k1, k2, k3};
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            const uint32_t key = k_arr[item];
            const bool in11 = (key >> 21) == piv11;
            const uint32_t p22 = key >> 10;
            const bool is_gt = in11 && (p22 > pivot22);
            const bool is_eq = (p22 == pivot22);
            const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
            if (gt_mask) {
              const int pos = warp_reserve(pos_out, gt_mask, lanes_before);
              if (is_gt && pos < topk) {
                store_topk_result(out_row, val_row, write_value, pos,
                                  base + item, x.values[item]);
              }
            }
            fp32_hist_add_uniform_1(key & 0x3FFu, is_eq, smem.low10.hist,
                                    lane);
          }
        }
        for (int64_t tv = full_warp_vecs + tid; tv < nvec; tv += kThreads) {
          const Floatx4 x = vp[tv];
          const int64_t base = start + (tv << 2);
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            fp32_persist_overflow_emit(x.values[item], base + item, piv11,
                                       piv22, out_row, val_row, write_value,
                                       topk, pos_out, smem.low10.hist);
          }
        }
        for (int64_t i = aligned_end + tid; i < end; i += kThreads) {
          fp32_persist_overflow_emit(row[i], i, piv11, piv22, out_row, val_row,
                                     write_value, topk, pos_out,
                                     smem.low10.hist);
        }
      } else {
        for (int64_t i = start + tid; i < end; i += kThreads) {
          fp32_persist_overflow_emit(row[i], i, piv11, piv22, out_row, val_row,
                                     write_value, topk, pos_out,
                                     smem.low10.hist);
        }
      }
      __syncthreads();
      for (int b = tid; b < kFp32PersistHist2; b += kThreads) {
        const int count = smem.low10.hist[b];
        if (count) atomicAdd(hist2 + b, count);
      }
    }
  }

  fp32_persist_barrier(bar, grid, local_gen);
  if (tid == 0) s_need_pass4 = fp32_persist_l2_load(grid_flags + 1);
  __syncthreads();

  if (s_need_pass4 != 0 && row_needs_pass4) {
    for (int b = tid; b < kFp32PersistHist2; b += kThreads) {
      smem.low10.hist[b] = fp32_persist_l2_load(hist2 + b);
    }
    __syncthreads();

    block_select_1024(smem.low10.hist, remain22, &s_piv, &s_rem, &s_cnt_eq,
                      smem.low10.group, &s_g_piv, &s_g_rem);
    const uint32_t piv32 = static_cast<uint32_t>(s_piv);
    const int remain32 = s_rem;

    const uint32_t pivot22 = (piv11 << 11) | piv22;
    const uint32_t pivot32 = (pivot22 << 10) | piv32;
    const int tie_base = topk - remain32;

    for (int64_t i = start + tid; i < end; i += kThreads) {
      const float value = row[i];
      const uint32_t key = ordered_key(value);
      if ((key >> 10) != pivot22) continue;
      if (key > pivot32) {
        const int pos = atomicAdd(pos_out, 1);
        if (pos < topk) {
          store_topk_result(out_row, val_row, write_value, pos, i, value);
        }
      } else if (key == pivot32) {
        const int t = atomicAdd(pos_tie, 1);
        if (t < remain32) {
          store_topk_result(out_row, val_row, write_value, tie_base + t, i,
                            value);
        }
      }
    }
  }

  fp32_persist_barrier(bar, grid, local_gen);
  if constexpr (kSortByValue) {
    if (row_mode == kModeOverflow && part == 0 && topk > 1) {
      sort_selected_row_by_value_impl<OutIndexT, true>(
          out_row, val_row, topk, topk, smem.sort_scratch);
    }
  }
  if (row_mode == kModeOverflow) {
    for (int b = part * kThreads + tid; b < kFp32PersistHist1;
         b += parts * kThreads)
      atomicExch(hist1 + b, 0);
    for (int b = part * kThreads + tid; b < kFp32PersistHist2;
         b += parts * kThreads)
      atomicExch(hist2 + b, 0);
  }
}

int64_t fp32_persist_scratch_ints(int64_t rows) {
  return 2 * fp32_persist_slot_words(rows) + kPersistBarrierWords;
}

inline const void* fp32_persist_kernel_ptr(int threads, bool out32,
                                           bool sort_by_value) {
  if (threads == 1024) {
    if (sort_by_value) {
      return out32 ? reinterpret_cast<const void*>(
                         &topk_fp32_persist_kernel<1024, int32_t, true>)
                   : reinterpret_cast<const void*>(
                         &topk_fp32_persist_kernel<1024, int64_t, true>);
    }
    return out32 ? reinterpret_cast<const void*>(
                       &topk_fp32_persist_kernel<1024, int32_t, false>)
                 : reinterpret_cast<const void*>(
                       &topk_fp32_persist_kernel<1024, int64_t, false>);
  }
  if (sort_by_value) {
    return out32 ? reinterpret_cast<const void*>(
                       &topk_fp32_persist_kernel<512, int32_t, true>)
                 : reinterpret_cast<const void*>(
                       &topk_fp32_persist_kernel<512, int64_t, true>);
  }
  return out32 ? reinterpret_cast<const void*>(
                     &topk_fp32_persist_kernel<512, int32_t, false>)
               : reinterpret_cast<const void*>(
                     &topk_fp32_persist_kernel<512, int64_t, false>);
}

template <int kThreads>
inline void launch_fp32_persist_with_threads(
    int grid, musaStream_t stream, const float* input_ptr, at::Tensor& output,
    float* value_ptr, int* scratch_ptr, int* bar, int rows, int64_t width,
    int topk, int64_t out_stride, int64_t value_stride, bool out32,
    bool sorted_in_kernel) {
  if (sorted_in_kernel) {
    if (out32)
      topk_fp32_persist_kernel<kThreads, int32_t, true>
          <<<grid, kThreads, 0, stream>>>(
              input_ptr, output.data_ptr<int32_t>(), value_ptr, scratch_ptr,
              bar, rows, width, topk, out_stride, value_stride);
    else
      topk_fp32_persist_kernel<kThreads, int64_t, true>
          <<<grid, kThreads, 0, stream>>>(
              input_ptr, output.data_ptr<int64_t>(), value_ptr, scratch_ptr,
              bar, rows, width, topk, out_stride, value_stride);
  } else {
    if (out32)
      topk_fp32_persist_kernel<kThreads, int32_t, false>
          <<<grid, kThreads, 0, stream>>>(
              input_ptr, output.data_ptr<int32_t>(), value_ptr, scratch_ptr,
              bar, rows, width, topk, out_stride, value_stride);
    else
      topk_fp32_persist_kernel<kThreads, int64_t, false>
          <<<grid, kThreads, 0, stream>>>(
              input_ptr, output.data_ptr<int64_t>(), value_ptr, scratch_ptr,
              bar, rows, width, topk, out_stride, value_stride);
  }
}

inline int query_max_resident_ctas(int device, const void* kernel,
                                   int threads) {
  at::musa::MUSAGuard guard(device);
  if (!is_mp31_or_newer_device(device)) {
    return 0;
  }
  int num_sms = 0;
  get_cached_device_props(device, nullptr, nullptr, &num_sms, nullptr);
  int blocks_per_sm = 0;
  const musaError_t err = musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      &blocks_per_sm, kernel, threads, 0, musaOccupancyDefault);
  if (err != musaSuccess) {
    (void)musaGetLastError();
    return 0;
  }
  return blocks_per_sm > 0 ? blocks_per_sm * num_sms : 0;
}

inline musaFuncAttributes query_func_attrs(const void* fn) {
  musaFuncAttributes a{};
  const musaError_t err = musaFuncGetAttributes(&a, fn);
  if (err != musaSuccess) {
    (void)musaGetLastError();
    TORCH_CHECK(false,
                "musaFuncGetAttributes failed: ", musaGetErrorString(err));
  }
  return a;
}

int64_t fp32_persist_max_resident_ctas(int64_t device_index, int64_t threads64,
                                        bool out32, bool sort_by_value) {
  const int device = static_cast<int>(device_index);
  const int threads = static_cast<int>(threads64);
  TORCH_CHECK(threads == 512 || threads == 1024,
              "FP32 persist worker threads must be 512 or 1024");
  constexpr int kMaxCachedDevices = 32;
  static std::atomic<int> cache[kMaxCachedDevices][2][2][2]{};
  const int t_idx = (threads == 1024) ? 1 : 0;
  const int o_idx = out32 ? 1 : 0;
  const int s_idx = sort_by_value ? 1 : 0;
  if (device >= 0 && device < kMaxCachedDevices) {
    const int cached =
        cache[device][t_idx][o_idx][s_idx].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }

  const int max_resident = query_max_resident_ctas(
      device, fp32_persist_kernel_ptr(threads, out32, sort_by_value), threads);
  if (device >= 0 && device < kMaxCachedDevices && max_resident > 0) {
    cache[device][t_idx][o_idx][s_idx].store(max_resident,
                                             std::memory_order_relaxed);
  }
  return max_resident;
}

pybind11::dict fp32_persist_kernel_attrs() {
  const musaFuncAttributes a512_s = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_persist_kernel<512, int64_t, true>));
  const musaFuncAttributes a512_u = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_persist_kernel<512, int64_t, false>));
  const musaFuncAttributes a1024_s = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_persist_kernel<1024, int64_t, true>));
  const musaFuncAttributes a1024_u = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_persist_kernel<1024, int64_t, false>));
  pybind11::dict d;
  d["numRegs_sorted"] = a512_s.numRegs;
  d["localBytes_sorted"] = static_cast<int64_t>(a512_s.localSizeBytes);
  d["sharedBytes_sorted"] = static_cast<int64_t>(a512_s.sharedSizeBytes);
  d["numRegs_unsorted"] = a512_u.numRegs;
  d["localBytes_unsorted"] = static_cast<int64_t>(a512_u.localSizeBytes);
  d["sharedBytes_unsorted"] = static_cast<int64_t>(a512_u.sharedSizeBytes);
  d["numRegs_1024_sorted"] = a1024_s.numRegs;
  d["localBytes_1024_sorted"] = static_cast<int64_t>(a1024_s.localSizeBytes);
  d["sharedBytes_1024_sorted"] = static_cast<int64_t>(a1024_s.sharedSizeBytes);
  d["numRegs_1024_unsorted"] = a1024_u.numRegs;
  d["localBytes_1024_unsorted"] = static_cast<int64_t>(a1024_u.localSizeBytes);
  d["sharedBytes_1024_unsorted"] =
      static_cast<int64_t>(a1024_u.sharedSizeBytes);
  return d;
}

bool launch_topk_fp32_persist(const at::Tensor& input, at::Tensor& output,
                              at::Tensor& scratch,
                              const c10::optional<at::Tensor>& output_value,
                              int64_t parts64, int64_t threads64,
                              bool abort_when_nan_found,
                              bool sort_by_value) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  const int dev_idx = input.get_device();
  TORCH_CHECK(is_mp31_or_newer_device(dev_idx),
              "the FP32 persistent path requires MP31 or newer");
  TORCH_CHECK(input.scalar_type() == at::kFloat,
              "FP32 persistent path requires float32 input");
  TORCH_CHECK(output.scalar_type() == at::kInt ||
                  output.scalar_type() == at::kLong,
              "FP32 persistent path requires int32 or int64 output");
  TORCH_CHECK(scratch.scalar_type() == at::kInt,
              "scratch must be int32");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scratch.dim() == 1,
              "invalid tensor ranks");
  TORCH_CHECK(input.is_contiguous() && scratch.is_contiguous() &&
                  output.stride(1) == 1,
              "FP32 persistent path requires contiguous input/scratch and "
              "contiguous output last dim");
  const int rows = static_cast<int>(input.size(0));
  const int64_t width = input.size(1);
  const int topk = static_cast<int>(output.size(1));
  const int parts = static_cast<int>(parts64);
  const int threads = static_cast<int>(threads64);
  TORCH_CHECK(threads == 512 || threads == 1024,
              "FP32 persist worker threads must be 512 or 1024");
  const bool out32 = output.scalar_type() == at::kInt;
  const bool sorted_in_kernel =
      sort_by_value && topk <= kValueSortFastMax;
  const int64_t max_resident = fp32_persist_max_resident_ctas(
      dev_idx, threads, out32, sorted_in_kernel);
  const int64_t grid64 = static_cast<int64_t>(rows) * parts;
  TORCH_CHECK(rows > 0 && parts > 0 && max_resident > 0 &&
                  grid64 <= max_resident,
              "FP32 persistent grid must stay resident");
  TORCH_CHECK(topk > 0 && topk <= kPersistOutCap,
              "FP32 persistent path supports topk <= 2048");
  TORCH_CHECK(width > topk && width < (1 << 23),
              "width must be in (topk, 2^23)");
  TORCH_CHECK(output.size(0) == input.size(0) && output.stride(0) >= topk,
              "bad output shape");
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kFloat &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be FP32 [batch, topk] with contiguous last dim");
  TORCH_CHECK(!sort_by_value || output_value.has_value(),
              "value sorting requires FP32 output_value");
  TORCH_CHECK(scratch.numel() >= fp32_persist_scratch_ints(rows),
              "FP32 persistent scratch tensor is too small");

  const int64_t out_stride = output.stride(0);
  const int64_t value_stride =
      output_value.has_value() ? output_value->stride(0) : 0;
  float* value_ptr =
      output_value.has_value() ? output_value->data_ptr<float>() : nullptr;
  const float* input_ptr = input.data_ptr<float>();
  int* scratch_ptr = scratch.data_ptr<int>();
  int* bar = scratch_ptr + 2 * fp32_persist_slot_words(rows);
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(input.device().index());
  const int grid = static_cast<int>(grid64);
  if (threads == 1024) {
    launch_fp32_persist_with_threads<1024>(
        grid, stream, input_ptr, output, value_ptr, scratch_ptr, bar, rows,
        width, topk, out_stride, value_stride, out32, sorted_in_kernel);
  } else {
    launch_fp32_persist_with_threads<512>(
        grid, stream, input_ptr, output, value_ptr, scratch_ptr, bar, rows,
        width, topk, out_stride, value_stride, out32, sorted_in_kernel);
  }
  if (abort_when_nan_found) {
    if (out32)
      launch_nan_guard(output.data_ptr<int32_t>(), rows, out_stride, stream);
    else
      launch_nan_guard(output.data_ptr<int64_t>(), rows, out_stride, stream);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return sorted_in_kernel;
}

pybind11::dict fp32_kernel_attrs() {
  const musaFuncAttributes a = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_compact12_kernel<1024, 4096, int64_t, true, false, true>));
  const musaFuncAttributes u = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_compact12_kernel<1024, 4096, int64_t, true, false,
                                      false>));
  const musaFuncAttributes c512 = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_compact12_kernel<512, 4096, int32_t, true, false, true>));
  const musaFuncAttributes c256 = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_compact12_kernel<256, 1024, int32_t, true, false, true>));
  const musaFuncAttributes s512 = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_sample_survivor_kernel<512, int32_t, true>));
  const musaFuncAttributes s512u = query_func_attrs(
      reinterpret_cast<const void*>(
          &topk_fp32_sample_survivor_kernel<512, int32_t, false>));
  pybind11::dict d;
  auto record_attrs = [&](const char* prefix, const void* fn) {
    const musaFuncAttributes fa = query_func_attrs(fn);
    d[(std::string(prefix) + "_numRegs").c_str()] = fa.numRegs;
    d[(std::string(prefix) + "_localBytes").c_str()] =
        static_cast<int64_t>(fa.localSizeBytes);
    d[(std::string(prefix) + "_sharedBytes").c_str()] =
        static_cast<int64_t>(fa.sharedSizeBytes);
  };
  // Every dispatched MP32 FP32/BF16 sample-survivor tier:
  record_attrs("sg256_k512", reinterpret_cast<const void*>(
      &topk_fp32_sample_survivor_gen_kernel<256, 11, 512, int32_t, false>));
  record_attrs("sg512_k512", reinterpret_cast<const void*>(
      &topk_fp32_sample_survivor_gen_kernel<512, 11, 512, int32_t, false>));
  record_attrs("sg1024_k512", reinterpret_cast<const void*>(
      &topk_fp32_sample_survivor_gen_kernel<1024, 7, 1024, int32_t, false>));
  record_attrs("sg512_k2048", reinterpret_cast<const void*>(
      &topk_fp32_sample_survivor_gen_kernel<512, 13, 768, int32_t, false>));
  record_attrs("sg1024_k2048", reinterpret_cast<const void*>(
      &topk_fp32_sample_survivor_gen_kernel<1024, 10, 2048, int32_t, false>));
  record_attrs("bsg256_k512", reinterpret_cast<const void*>(
      &topk_bf16_sample_survivor_gen_kernel<256, 11, 512, int32_t>));
  record_attrs("bsg512_k512", reinterpret_cast<const void*>(
      &topk_bf16_sample_survivor_gen_kernel<512, 11, 512, int32_t>));
  record_attrs("bsg1024_k512", reinterpret_cast<const void*>(
      &topk_bf16_sample_survivor_gen_kernel<1024, 7, 1024, int32_t>));
  record_attrs("bsg512_k2048", reinterpret_cast<const void*>(
      &topk_bf16_sample_survivor_gen_kernel<512, 13, 768, int32_t>));
  record_attrs("bsg1024_k2048", reinterpret_cast<const void*>(
      &topk_bf16_sample_survivor_gen_kernel<1024, 10, 2048, int32_t>));
  // Every dispatched MP32 SMEM radix10 tier:
  record_attrs("r10_128_1k", reinterpret_cast<const void*>(
      &topk_fp32_smem_radix10_kernel<128, 2, 1024, true, int32_t, false>));
  record_attrs("r10_256_4k", reinterpret_cast<const void*>(
      &topk_fp32_smem_radix10_kernel<256, 4, 4096, true, int32_t, false>));
  record_attrs("r10_256_l2", reinterpret_cast<const void*>(
      &topk_fp32_smem_radix10_kernel<256, 4, 1, false, int32_t, false>));
  record_attrs("r10_1024_8k", reinterpret_cast<const void*>(
      &topk_fp32_smem_radix10_kernel<1024, 4, 8192, true, int32_t, false>));
  d["numRegs"] = a.numRegs;
  d["localBytes"] = static_cast<int64_t>(a.localSizeBytes);
  d["sharedBytes"] = static_cast<int64_t>(a.sharedSizeBytes);
  d["unsortedNumRegs"] = u.numRegs;
  d["unsortedLocalBytes"] = static_cast<int64_t>(u.localSizeBytes);
  d["compact512_numRegs"] = c512.numRegs;
  d["compact512_localBytes"] = static_cast<int64_t>(c512.localSizeBytes);
  d["compact256_numRegs"] = c256.numRegs;
  d["compact256_localBytes"] = static_cast<int64_t>(c256.localSizeBytes);
  d["sample512_numRegs"] = s512.numRegs;
  d["sample512_localBytes"] = static_cast<int64_t>(s512.localSizeBytes);
  d["sample512_sharedBytes"] = static_cast<int64_t>(s512.sharedSizeBytes);
  d["sample512u_numRegs"] = s512u.numRegs;
  d["sample512u_localBytes"] = static_cast<int64_t>(s512u.localSizeBytes);
  return d;
}

template <typename Tier, typename PackFn>
inline void record_bitset_tier_attrs(pybind11::dict& out, PackFn&& pack) {
  const std::string suffix = Tier::kSuffix;
  out[("bitset_" + suffix + "_i32").c_str()] = pack(
      reinterpret_cast<const void*>(
          &bitset_sort_index_output_kernel<Tier::kThreads, Tier::kBitWords,
                                           int32_t>));
  out[("bitset_" + suffix + "_i64").c_str()] = pack(
      reinterpret_cast<const void*>(
          &bitset_sort_index_output_kernel<Tier::kThreads, Tier::kBitWords,
                                           int64_t>));
  if constexpr (Tier::kFusedCap > 0) {
    out[("fused_bitset_" + suffix + "_i32").c_str()] = pack(
        reinterpret_cast<const void*>(
            &topk_fp32_compact12_fused_sort_kernel<
                Tier::kThreads, Tier::kFusedCap, Tier::kBitWords, int32_t>));
    out[("fused_bitset_" + suffix + "_i64").c_str()] = pack(
        reinterpret_cast<const void*>(
            &topk_fp32_compact12_fused_sort_kernel<
                Tier::kThreads, Tier::kFusedCap, Tier::kBitWords, int64_t>));
  }
}

template <typename... Tiers, typename PackFn>
inline void collect_bitset_tier_attrs(BitsetTierList<Tiers...>,
                                      pybind11::dict& out, PackFn&& pack) {
  (record_bitset_tier_attrs<Tiers>(out, pack), ...);
}

pybind11::dict sort_large_kernel_attrs() {
  auto pack = [](const void* fn) {
    const musaFuncAttributes a = query_func_attrs(fn);
    pybind11::dict d;
    d["numRegs"] = a.numRegs;
    d["localBytes"] = static_cast<int64_t>(a.localSizeBytes);
    d["sharedBytes"] = static_cast<int64_t>(a.sharedSizeBytes);
    return d;
  };
  pybind11::dict out;
  out["idx_i32_none"] = pack(reinterpret_cast<const void*>(
      &radix_sort_large_index_output_kernel<int32_t>));
  out["idx_i64_none"] = pack(reinterpret_cast<const void*>(
      &radix_sort_large_index_output_kernel<int64_t>));
  out["idx_i32_bf16"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_index_kernel<int32_t, __mt_bfloat16, true>));
  out["idx_i64_bf16"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_index_kernel<int64_t, __mt_bfloat16, true>));
  out["idx_i32_fp32"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_index_kernel<int32_t, float, true>));
  out["idx_i64_fp32"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_index_kernel<int64_t, float, true>));
  out["val_i32_fp32"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_value_kernel<int32_t>));
  out["val_i64_fp32"] = pack(reinterpret_cast<const void*>(
      &sort_output_large_value_kernel<int64_t>));
  collect_bitset_tier_attrs(BitsetTiers{}, out, pack);
  return out;
}

inline const void* bf16_persist_kernel_ptr(int threads, bool out32) {
  if (threads == 1024) {
    return out32 ? reinterpret_cast<const void*>(
                       &topk_bf16_persist_kernel<1024, int32_t>)
                 : reinterpret_cast<const void*>(
                       &topk_bf16_persist_kernel<1024, int64_t>);
  }
  return out32 ? reinterpret_cast<const void*>(
                     &topk_bf16_persist_kernel<256, int32_t>)
               : reinterpret_cast<const void*>(
                     &topk_bf16_persist_kernel<256, int64_t>);
}

pybind11::dict bf16_persist_kernel_attrs(int64_t threads64, bool out32) {
  const int threads = static_cast<int>(threads64);
  TORCH_CHECK(threads == 256 || threads == 1024,
              "worker threads must be 256 or 1024");
  const musaFuncAttributes a =
      query_func_attrs(bf16_persist_kernel_ptr(threads, out32));
  pybind11::dict d;
  d["numRegs"] = a.numRegs;
  d["localBytes"] = static_cast<int64_t>(a.localSizeBytes);
  d["sharedBytes"] = static_cast<int64_t>(a.sharedSizeBytes);
  return d;
}

int64_t persist_scratch_ints(int64_t rows) {
  return 2 * persist_slot_words(rows) + kPersistBarrierWords;
}

int64_t persist_max_resident_ctas(int64_t device_index, int64_t threads64,
                                  bool out32) {
  const int device = static_cast<int>(device_index);
  const int threads = static_cast<int>(threads64);
  TORCH_CHECK(threads == 256 || threads == 1024,
              "worker threads must be 256 or 1024");
  constexpr int kMaxCachedDevices = 32;
  static std::atomic<int> cache[kMaxCachedDevices][2][2]{};
  const int t_idx = (threads == 1024) ? 1 : 0;
  const int o_idx = out32 ? 1 : 0;
  if (device >= 0 && device < kMaxCachedDevices) {
    const int cached = cache[device][t_idx][o_idx].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }

  const int max_resident = query_max_resident_ctas(
      device, bf16_persist_kernel_ptr(threads, out32), threads);
  if (device >= 0 && device < kMaxCachedDevices && max_resident > 0) {
    cache[device][t_idx][o_idx].store(max_resident, std::memory_order_relaxed);
  }
  return max_resident;
}

void launch_topk_bf16_persist(const at::Tensor& input, at::Tensor& output,
                              at::Tensor& scratch,
                              const c10::optional<at::Tensor>& output_value,
                              int64_t parts64, int64_t threads64,
                              bool abort_when_nan_found) {
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
              "input must be a MUSA tensor");
  const int dev_idx = input.get_device();
  TORCH_CHECK(is_mp31_or_newer_device(dev_idx),
              "the BF16 persistent path requires MP31 or newer");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16,
              "persistent path requires bfloat16 input");
  TORCH_CHECK(output.scalar_type() == at::kInt ||
                  output.scalar_type() == at::kLong,
              "persistent path requires int32 or int64 output");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scratch.dim() == 1,
              "invalid tensor ranks");
  TORCH_CHECK(input.is_contiguous() && scratch.is_contiguous() &&
                  output.stride(1) == 1,
              "persistent path requires contiguous input/scratch and a "
              "contiguous output last dim");
  const int rows = static_cast<int>(input.size(0));
  const int width = static_cast<int>(input.size(1));
  const int topk = static_cast<int>(output.size(1));
  const int parts = static_cast<int>(parts64);
  const int threads = static_cast<int>(threads64);
  TORCH_CHECK(threads == 256 || threads == 1024,
              "worker threads must be 256 or 1024");
  const bool out32 = output.scalar_type() == at::kInt;
  const int64_t max_resident =
      persist_max_resident_ctas(dev_idx, threads, out32);
  const int64_t grid64 = static_cast<int64_t>(rows) * parts;
  TORCH_CHECK(rows > 0 && parts > 0 && max_resident > 0 &&
                  grid64 <= max_resident,
              "persistent grid must stay resident");
  TORCH_CHECK(topk > 0 && topk <= kPersistOutCap,
              "persistent path supports topk <= 2048");
  TORCH_CHECK(width > topk && width % 8 == 0,
              "width must be a multiple of 8 and greater than topk");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0,
              "input must be 16 B aligned");
  TORCH_CHECK(output.size(0) == input.size(0) && output.stride(0) >= topk,
              "bad output shape");
  TORCH_CHECK(!output_value.has_value() ||
                  (output_value->device() == input.device() &&
                   output_value->scalar_type() == at::kBFloat16 &&
                   output_value->dim() == 2 &&
                   output_value->size(0) == input.size(0) &&
                   output_value->size(1) == topk &&
                   output_value->stride(1) == 1),
              "output_value must be BF16 [batch, topk] with contiguous last dim");
  TORCH_CHECK(scratch.numel() >= persist_scratch_ints(rows),
              "persistent scratch tensor is too small");
  TORCH_CHECK(!abort_when_nan_found,
              "the persistent path does not carry a device abort");
  const int64_t out_stride = output.stride(0);
  const int64_t value_stride =
      output_value.has_value() ? output_value->stride(0) : 0;
  auto* value_ptr = output_value.has_value()
                        ? reinterpret_cast<__mt_bfloat16*>(
                              output_value->data_ptr())
                        : nullptr;
  const auto* input_ptr =
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr());
  auto* scratch_ptr = static_cast<int*>(scratch.data_ptr());
  int* bar = scratch_ptr + 2 * persist_slot_words(rows);
  at::musa::MUSAGuard guard(input.device());
  const auto stream = at::musa::getCurrentMUSAStream(dev_idx);
  const int abort_flag = abort_when_nan_found ? 1 : 0;
  const int grid = static_cast<int>(grid64);
  if (threads == 1024) {
    if (out32)
      topk_bf16_persist_kernel<1024, int32_t><<<grid, 1024, 0, stream>>>(
          input_ptr, output.data_ptr<int32_t>(), value_ptr, scratch_ptr, bar,
          rows, width, topk, out_stride, value_stride, abort_flag);
    else
      topk_bf16_persist_kernel<1024, int64_t><<<grid, 1024, 0, stream>>>(
          input_ptr, output.data_ptr<int64_t>(), value_ptr, scratch_ptr, bar,
          rows, width, topk, out_stride, value_stride, abort_flag);
  } else {
    if (out32)
      topk_bf16_persist_kernel<256, int32_t><<<grid, 256, 0, stream>>>(
          input_ptr, output.data_ptr<int32_t>(), value_ptr, scratch_ptr, bar,
          rows, width, topk, out_stride, value_stride, abort_flag);
    else
      topk_bf16_persist_kernel<256, int64_t><<<grid, 256, 0, stream>>>(
          input_ptr, output.data_ptr<int64_t>(), value_ptr, scratch_ptr, bar,
          rows, width, topk, out_stride, value_stride, abort_flag);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

}  // namespace deepselect

using namespace deepselect;

#ifndef DEEP_SELECT_DISABLE_PYBIND
#define DEEP_SELECT_STRINGIFY_IMPL(arg) #arg
#define DEEP_SELECT_STRINGIFY(arg) DEEP_SELECT_STRINGIFY_IMPL(arg)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
#ifdef DEEP_SELECT_MUSA_ARCHS
  module.attr("compiled_architectures") = DEEP_SELECT_STRINGIFY(DEEP_SELECT_MUSA_ARCHS);
#endif
  module.def("topk_bf16", &launch_topk_bf16, "DeepSelect BF16 MUSA topk",
             pybind11::arg("input"), pybind11::arg("output"),
             pybind11::arg("output_value") = c10::nullopt,
             pybind11::arg("end") = c10::nullopt,
             pybind11::arg("idx_fill") = 2147483647,
             pybind11::arg("value_fill") = -INFINITY,
             pybind11::arg("abort_when_nan_found") = true,
             pybind11::arg("begin") = c10::nullopt);
  module.def("topk_fp32", &launch_topk_fp32, "DeepSelect FP32 MUSA topk",
             pybind11::arg("input"), pybind11::arg("output"),
             pybind11::arg("output_value") = c10::nullopt,
             pybind11::arg("end") = c10::nullopt,
             pybind11::arg("idx_fill") = 2147483647,
             pybind11::arg("value_fill") = -INFINITY,
             pybind11::arg("abort_when_nan_found") = true,
             pybind11::arg("sort_by_value") = false,
             pybind11::arg("sort_by_index") = false,
             pybind11::arg("begin") = c10::nullopt);
  module.def("topk_fp32_multi", &launch_topk_fp32_multi,
             "DeepSelect FP32 MUSA multi-CTA topk");
  module.def("topk_fp32_two_stage", &launch_topk_fp32_two_stage,
             "Experimental exact two-stage FP32 MUSA topk");
  module.def("two_stage_scratch_ints", &two_stage_scratch_ints,
             "Experimental two-stage scratch size in int32 words");
  module.def("output_idx_offset", &launch_output_idx_offset,
             "DeepSelect MUSA output index offset epilogue",
             pybind11::arg("output"), pybind11::arg("end"),
             pybind11::arg("offset"), pybind11::arg("full_length"),
             pybind11::arg("begin") = c10::nullopt);
  module.def("sort_output", &launch_sort_output,
             "DeepSelect MUSA native sort epilogue",
             pybind11::arg("output"), pybind11::arg("output_value"),
             pybind11::arg("end"), pybind11::arg("full_length"),
             pybind11::arg("sort_by_value"),
             pybind11::arg("begin") = c10::nullopt);
  module.def("sort_output_fused", &launch_sort_output_fused,
             "DeepSelect MUSA fused sort+offset epilogue",
             pybind11::arg("output"), pybind11::arg("output_value"),
             pybind11::arg("end"), pybind11::arg("offset"),
             pybind11::arg("full_length"),
             pybind11::arg("begin") = c10::nullopt);
  module.def("topk_bf16_multi", &launch_topk_bf16_multi,
             "DeepSelect BF16 MUSA multi-CTA topk");
  module.def("topk_bf16_persist", &launch_topk_bf16_persist,
             "DeepSelect BF16 MUSA persistent-grid topk");
  module.def("fp32_kernel_attrs", &fp32_kernel_attrs,
             "resources of the fp32 compact12 selector");
  module.def("bf16_persist_kernel_attrs", &bf16_persist_kernel_attrs,
             "resources of the bf16 persistent selector");
  module.def("persist_scratch_ints", &persist_scratch_ints,
             "DeepSelect BF16 persistent-grid scratch size in int32 words");
  module.def("persist_max_resident_ctas", &persist_max_resident_ctas,
             "Max simultaneously resident CTAs for the BF16 persistent kernel");
  module.def("topk_fp32_persist", &launch_topk_fp32_persist,
             "DeepSelect FP32 MUSA persistent-grid topk");
  module.def("fp32_persist_scratch_ints", &fp32_persist_scratch_ints,
             "DeepSelect FP32 persistent-grid scratch size in int32 words");
  module.def("fp32_persist_max_resident_ctas", &fp32_persist_max_resident_ctas,
             "Max simultaneously resident CTAs for the FP32 persistent kernel");
  module.def("fp32_persist_kernel_attrs", &fp32_persist_kernel_attrs,
             "resources of the fp32 persistent selector");
  module.def("sort_large_kernel_attrs", &sort_large_kernel_attrs,
             "resources of the large sort epilogue and bitset selector kernels");
  module.def("topk_native_supported", &topk_native_supported,
             "whether native MUSA kernels support the given topk configuration",
             pybind11::arg("topk"), pybind11::arg("width"),
             pybind11::arg("return_value"), pybind11::arg("sorted_value"),
             pybind11::arg("sorted_index"), pybind11::arg("supports_bitset"));
}
#endif
