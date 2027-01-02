#include "ctranslate2/ops/single_query_attention.h"

#ifndef CT2_USE_HIP

#include "cuda/helpers.h"
#include "cuda/utils.h"

namespace ctranslate2 {
  namespace ops {

    // The keys of each key head are split between blocks. A block computes the attention of the
    // query heads that share the key head to its own keys, and the last block to finish combines
    // the partial results of the key head, so no other kernel is needed. Everything is computed in
    // FP32, and only the output is rounded.
    constexpr int warp_size = C10_WARP_SIZE;
    constexpr int vector_size = 8;
    constexpr int max_block_keys = 256;
    constexpr int max_splits = 256;
    constexpr int max_group_size = 8;
    constexpr int unroll = 4;

    // Limits the shared memory, which is proportional to the number of warps and the group size.
    __host__ __device__ constexpr int get_num_warps(int group_size) {
      return group_size <= 4 ? 8 : 4;
    }

    __host__ __device__ constexpr int next_power_of_2(int x) {
      int y = 1;
      while (y < x)
        y *= 2;
      return y;
    }

    __device__ __forceinline__ void load_vector(const uint4& x, float* y, __nv_bfloat16) {
      const uint32_t words[4] = {x.x, x.y, x.z, x.w};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        y[2 * i] = __uint_as_float(words[i] << 16);
        y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
      }
    }

    __device__ __forceinline__ void load_vector(const uint4& x, float* y, __half) {
      const half2* pairs = reinterpret_cast<const half2*>(&x);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 pair = __half22float2(pairs[i]);
        y[2 * i] = pair.x;
        y[2 * i + 1] = pair.y;
      }
    }

    __device__ __forceinline__ float warp_max(float x) {
      #pragma unroll
      for (int offset = warp_size / 2; offset > 0; offset /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
      return x;
    }

    __device__ __forceinline__ float warp_sum(float x) {
      #pragma unroll
      for (int offset = warp_size / 2; offset > 0; offset /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
      return x;
    }

    template <int depth, int group_size, typename T>
    __global__ void single_query_attention_kernel(const T* __restrict__ queries,
                                                  const T* __restrict__ keys,
                                                  const T* __restrict__ values,
                                                  const int num_keys,
                                                  const int capacity,
                                                  const int splits,
                                                  const float queries_scale,
                                                  const float softcap,
                                                  float* __restrict__ partial_results,
                                                  unsigned int* __restrict__ counters,
                                                  T* __restrict__ output) {
      constexpr int num_warps = get_num_warps(group_size);
      constexpr int num_threads = num_warps * warp_size;
      constexpr int key_vectors = depth / vector_size;
      constexpr int key_lanes = next_power_of_2(key_vectors);  // Lanes that share a key.
      constexpr int warp_keys = warp_size / key_lanes;
      constexpr int step_keys = num_warps * warp_keys;
      // A partial result has the weighted sums, and the maximum score and total weight of each query.
      constexpr int sums_size = group_size * depth;
      constexpr int partial_size = sums_size + 2 * group_size;

      __shared__ float scores[group_size][max_block_keys];
      __shared__ float sums[step_keys][sums_size];
      __shared__ float max_scores[group_size];
      __shared__ float totals[group_size];
      __shared__ bool is_last;

      const int thread = threadIdx.y * warp_size + threadIdx.x;
      const int lane = threadIdx.x % key_lanes;
      const int slot = threadIdx.y * warp_keys + threadIdx.x / key_lanes;
      const bool has_vector = lane < key_vectors;

      const int head = blockIdx.x / splits;
      const int split_keys = (num_keys + splits - 1) / splits;
      const int first_key = min(int(blockIdx.x % splits) * split_keys, num_keys);
      const int block_keys = min(split_keys, num_keys - first_key);
      const size_t cache_offset = (static_cast<size_t>(head) * capacity + first_key) * depth;
      const uint4* key_data = reinterpret_cast<const uint4*>(keys + cache_offset) + lane;
      const uint4* value_data = reinterpret_cast<const uint4*>(values + cache_offset) + lane;
      const uint4 zero = make_uint4(0, 0, 0, 0);

      float query[group_size][vector_size];
      #pragma unroll
      for (int g = 0; g < group_size; ++g) {
        const T* data = queries + static_cast<size_t>(head * group_size + g) * depth;
        load_vector(has_vector ? reinterpret_cast<const uint4*>(data)[lane] : zero, query[g], T());
      }

      // The lanes of a warp exchange values, so they must all run the same number of iterations even
      // when only some of them have a key left.
      for (int first = 0; first < block_keys; first += step_keys * unroll) {
        const int k = first + slot;
        uint4 loaded[unroll];
        float dots[unroll][group_size];
        #pragma unroll
        for (int u = 0; u < unroll; ++u) {
          const int key = k + u * step_keys;
          loaded[u] = has_vector && key < block_keys ? key_data[key * key_vectors] : zero;
        }
        #pragma unroll
        for (int u = 0; u < unroll; ++u) {
          float x[vector_size];
          load_vector(loaded[u], x, T());
          #pragma unroll
          for (int g = 0; g < group_size; ++g) {
            dots[u][g] = 0;
            #pragma unroll
            for (int i = 0; i < vector_size; ++i)
              dots[u][g] = fmaf(query[g][i], x[i], dots[u][g]);
          }
        }
        #pragma unroll
        for (int offset = key_lanes / 2; offset > 0; offset /= 2) {
          #pragma unroll
          for (int u = 0; u < unroll; ++u) {
            #pragma unroll
            for (int g = 0; g < group_size; ++g)
              dots[u][g] += __shfl_xor_sync(0xffffffffu, dots[u][g], offset);
          }
        }
        if (lane == 0) {
          #pragma unroll
          for (int u = 0; u < unroll; ++u) {
            const int key = k + u * step_keys;
            if (key < block_keys) {
              #pragma unroll
              for (int g = 0; g < group_size; ++g) {
                const float score = dots[u][g] * queries_scale;
                scores[g][key] = softcap != 0 ? softcap * tanhf(score / softcap) : score;
              }
            }
          }
        }
      }
      __syncthreads();

      // Weights relative to the maximum score of the block.
      for (int g = threadIdx.y; g < group_size; g += num_warps) {
        float max_score = -INFINITY;
        for (int k = threadIdx.x; k < block_keys; k += warp_size)
          max_score = fmaxf(max_score, scores[g][k]);
        max_score = warp_max(max_score);
        float total = 0;
        for (int k = threadIdx.x; k < block_keys; k += warp_size) {
          const float weight = expf(scores[g][k] - max_score);
          scores[g][k] = weight;
          total += weight;
        }
        total = warp_sum(total);
        if (threadIdx.x == 0) {
          max_scores[g] = max_score;
          totals[g] = total;
        }
      }
      __syncthreads();

      float sum[group_size][vector_size];
      #pragma unroll
      for (int g = 0; g < group_size; ++g) {
        #pragma unroll
        for (int i = 0; i < vector_size; ++i)
          sum[g][i] = 0;
      }
      if (has_vector) {
        for (int k = slot; k < block_keys; k += step_keys * unroll) {
          uint4 loaded[unroll];
          #pragma unroll
          for (int u = 0; u < unroll; ++u) {
            const int key = k + u * step_keys;
            loaded[u] = key < block_keys ? value_data[key * key_vectors] : zero;
          }
          #pragma unroll
          for (int u = 0; u < unroll; ++u) {
            const int key = k + u * step_keys;
            if (key < block_keys) {
              float x[vector_size];
              load_vector(loaded[u], x, T());
              #pragma unroll
              for (int g = 0; g < group_size; ++g) {
                const float weight = scores[g][key];
                #pragma unroll
                for (int i = 0; i < vector_size; ++i)
                  sum[g][i] = fmaf(weight, x[i], sum[g][i]);
              }
            }
          }
        }
        #pragma unroll
        for (int g = 0; g < group_size; ++g) {
          #pragma unroll
          for (int i = 0; i < vector_size; ++i)
            sums[slot][g * depth + lane * vector_size + i] = sum[g][i];
        }
      }
      __syncthreads();

      T* head_output = output + static_cast<size_t>(head) * sums_size;
      float* partial_result = partial_results + static_cast<size_t>(blockIdx.x) * partial_size;
      for (int i = thread; i < sums_size; i += num_threads) {
        float value = 0;
        #pragma unroll
        for (int j = 0; j < step_keys; ++j)
          value += sums[j][i];
        if (splits == 1)
          head_output[i] = T(value / totals[i / depth]);
        else
          partial_result[i] = value;
      }
      if (splits == 1)
        return;

      if (thread < group_size) {
        partial_result[sums_size + thread] = max_scores[thread];
        partial_result[sums_size + group_size + thread] = totals[thread];
      }

      // The partial result must be visible to the other blocks before it is counted. The last
      // block resets the counter for the next launch.
      __threadfence();
      __syncthreads();
      if (thread == 0) {
        is_last = atomicAdd(counters + head, 1u) == static_cast<unsigned int>(splits) - 1;
        if (is_last)
          counters[head] = 0;
      }
      __syncthreads();
      if (!is_last)
        return;
      __threadfence();

      const float* head_results = (partial_results
                                   + static_cast<size_t>(head) * splits * partial_size);
      // Reuse the scores for the weight of each split.
      for (int g = threadIdx.y; g < group_size; g += num_warps) {
        float max_score = -INFINITY;
        for (int s = threadIdx.x; s < splits; s += warp_size) {
          const float score = head_results[static_cast<size_t>(s) * partial_size + sums_size + g];
          scores[g][s] = score;
          max_score = fmaxf(max_score, score);
        }
        max_score = warp_max(max_score);
        float total = 0;
        for (int s = threadIdx.x; s < splits; s += warp_size) {
          const float weight = expf(scores[g][s] - max_score);
          scores[g][s] = weight;
          total += weight * head_results[(static_cast<size_t>(s) * partial_size
                                          + sums_size + group_size + g)];
        }
        total = warp_sum(total);
        if (threadIdx.x == 0)
          totals[g] = total;
      }
      __syncthreads();

      for (int i = thread; i < sums_size; i += num_threads) {
        const int g = i / depth;
        float value = 0;
        for (int s = 0; s < splits; ++s)
          value = fmaf(scores[g][s], head_results[static_cast<size_t>(s) * partial_size + i], value);
        head_output[i] = T(value / totals[g]);
      }
    }

    template <int depth, int group_size, typename T, typename... Args>
    static void launch(const dim_t blocks, const dim_t current_group_size, Args... args) {
      if (current_group_size == group_size)
        single_query_attention_kernel<depth, group_size, T>
          <<<dim3(blocks), dim3(warp_size, get_num_warps(group_size)), 0, cuda::get_cuda_stream()>>>(
            args...);
      else if constexpr (group_size < max_group_size)
        launch<depth, group_size + 1, T>(blocks, current_group_size, args...);
    }

    template <typename T>
    bool SingleQueryAttention::compute(const StorageView& queries,
                                       const StorageView& keys,
                                       const StorageView& values,
                                       dim_t num_keys,
                                       Workspace& workspace,
                                       StorageView& output) const {
      const dim_t depth = queries.dim(-1);
      const dim_t batch_size = queries.dim(0);
      const dim_t capacity = keys.dim(-2);
      if (queries.empty() || keys.empty() || num_keys <= 0 || num_keys > capacity
          || keys.dim(0) != batch_size
          || keys.dim(-1) != depth
          || values.shape() != keys.shape()
          || (depth != 64 && depth != 96 && depth != 128 && depth != 256)
          || num_keys > max_splits * max_block_keys)
        return false;
      if (queries.rank() == 4 ? queries.dim(2) != 1 || keys.rank() != 4
                              : queries.rank() != 3 || keys.rank() != 3)
        return false;

      const dim_t num_heads = queries.size() / depth;
      const dim_t num_heads_kv = keys.size() / (capacity * depth);
      const dim_t group_size = num_heads / num_heads_kv;
      if (num_heads % num_heads_kv != 0 || group_size > max_group_size)
        return false;

      const auto aligned = [](const StorageView& x) {
        return reinterpret_cast<uintptr_t>(x.buffer()) % sizeof (uint4) == 0;
      };
      if (!aligned(queries) || !aligned(keys) || !aligned(values))
        return false;

      // Use enough blocks to keep the GPU busy, but leave several keys to each of them.
      dim_t splits = std::min(dim_t(32), ceil_divide(num_keys, dim_t(16)));
      splits = std::min(splits, std::max(512 / num_heads_kv, dim_t(1)));
      splits = std::max(splits, ceil_divide(num_keys, dim_t(max_block_keys)));

      if (workspace.counters.device() != Device::CUDA || workspace.counters.size() < num_heads_kv) {
        workspace.counters = StorageView({num_heads_kv}, DataType::INT32, Device::CUDA);
        workspace.counters.zero();
      }
      const dim_t partial_size = num_heads_kv * splits * group_size * (depth + 2);
      if (workspace.partial_results.device() != Device::CUDA
          || workspace.partial_results.size() < partial_size)
        workspace.partial_results = StorageView({partial_size}, DataType::FLOAT32, Device::CUDA);

      output.resize_as(queries);

      const auto run = [&](auto depth_constant) {
        launch<decltype(depth_constant)::value, 1, cuda::device_type<T>>(
          num_heads_kv * splits,
          group_size,
          cuda::device_cast(queries.data<T>()),
          cuda::device_cast(keys.data<T>()),
          cuda::device_cast(values.data<T>()),
          static_cast<int>(num_keys),
          static_cast<int>(capacity),
          static_cast<int>(splits),
          _queries_scale,
          _softcap,
          workspace.partial_results.data<float>(),
          reinterpret_cast<unsigned int*>(workspace.counters.data<int32_t>()),
          cuda::device_cast(output.data<T>()));
      };

      switch (depth) {
      case 64:
        run(std::integral_constant<int, 64>());
        break;
      case 96:
        run(std::integral_constant<int, 96>());
        break;
      case 128:
        run(std::integral_constant<int, 128>());
        break;
      default:
        run(std::integral_constant<int, 256>());
        break;
      }
      return true;
    }

#define DECLARE_IMPL(T)                                                 \
    template bool                                                       \
    SingleQueryAttention::compute<T>(const StorageView&,                \
                                     const StorageView&,                \
                                     const StorageView&,                \
                                     dim_t,                             \
                                     Workspace&,                        \
                                     StorageView&) const;

    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}

#endif
