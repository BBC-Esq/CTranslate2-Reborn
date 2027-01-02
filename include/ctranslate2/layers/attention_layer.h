#pragma once

#include <algorithm>
#include <memory>

#include "ctranslate2/layers/common.h"
#include "ctranslate2/ops/single_query_attention.h"
#include "ctranslate2/padder.h"

namespace ctranslate2 {
  namespace layers {
    StorageView make_relative_positions(dim_t queries_length,
                                        dim_t keys_length,
                                        dim_t max_position);

    class RotaryEmbeddings;
    class Alibi;

    // Settings of a self-attention cache with spare positions. New keys and values are written in
    // place instead of copying the whole cache at each step.
    struct StaticCache {
      // The cache grows by this many positions when it is full. 0 disables the static cache.
      dim_t block_size = 0;
      // The cache of a sliding window becomes a ring once the window is full. Its positions were
      // last in order when this many positions were decoded.
      dim_t ordered_length = 0;
      // Lets single steps use ops::SingleQueryAttention when it is set.
      std::shared_ptr<ops::SingleQueryAttention::Workspace> workspace;

      // Returns the index of a position in the ring of a sliding window.
      dim_t ring_index(dim_t position, dim_t window) const {
        return (position - std::max(ordered_length - window, dim_t(0))) % window;
      }
    };

    class AttentionLayer : public Layer
    {
    public:
      AttentionLayer(const models::Model& model,
                         const std::string& scope,
                         dim_t num_heads,
                         bool self_attention,
                         bool pre_norm = true,
                         bool is_decoder = false,
                         Alibi* alibi = nullptr,
                         bool is_flash_attn = false);
      virtual ~AttentionLayer() {};
      DataType output_type() const override;
      dim_t output_size() const override;

      // static_cache enables the self-attention cache that is written in place, see StaticCache.
      virtual void operator()(const StorageView& queries,
                      const StorageView& values,
                      const StorageView* values_lengths,
                      StorageView& output,
                      StorageView* cached_keys = nullptr,
                      StorageView* cached_values = nullptr,
                      StorageView* attention = nullptr,
                      const Padder* queries_padder = nullptr,
                      const Padder* values_padder = nullptr,
                      bool return_normalized_attention = true,
                      StorageView* position_bias = nullptr,
                      dim_t offset = 0,
                      const StaticCache& static_cache = StaticCache()) const = 0;

      virtual bool has_positional_embeddings() const = 0;

      bool multi_query() const {
        return _multi_query;
      }

      static StorageView prepare_length_mask(const StorageView& lengths,
                                             const dim_t num_heads,
                                             const dim_t num_queries,
                                             const bool mask_future = false,
                                             const bool multi_query = false);

    protected:
      const bool _tensor_parallel;
      const dim_t _num_heads;
      const bool _self_attention;
      const bool _is_decoder;
      const std::vector<Dense> _linear;
      const dim_t _d_model;
      const dim_t _d_head;
      const bool _pre_norm;
      const std::unique_ptr<const LayerNorm> _layer_norm;
      const std::unique_ptr<RotaryEmbeddings> _rotary_embeddings;
      Alibi* _alibi;
      const float _queries_scale;
      const bool _multi_query;
      const dim_t _num_heads_kv;
      const dim_t _sliding_window;
    };

    enum class RotaryScalingType {
      None = -1,
      Linear,
      Su,
      Llama3,
    };

    class RotaryEmbeddings {
    public:
      RotaryEmbeddings(const dim_t dim = 0,
                       const bool interleave = true,
                       const RotaryScalingType scaling_type = RotaryScalingType::None,
                       const float scaling_factor = 1,
                       const float base = 10000,
                       const dim_t num_initial_positions = 2048,
                       const StorageView* long_scaling_factor = nullptr,
                       const StorageView* short_scaling_factor = nullptr,
                       const float low_freq_factor = 1.0,
                       const float high_freq_factor = 4.0,
                       const dim_t original_max_position_embeddings = 0,
                       const dim_t max_position_embeddings = 0,
                       const bool transpose = true,
                       const bool round_products = false);

      void apply(StorageView& x, const dim_t offset = 0, bool fa2 = false);

      // The sin and cos values of positions offset to offset + max_time - 1, [max_time, rotary_dim],
      // for an op that applies the rotation itself. depth is the size of the rotated heads.
      void get_sin_cos(const dim_t offset,
                       const dim_t max_time,
                       const dim_t depth,
                       StorageView& sin,
                       StorageView& cos);

      // Some models rotate sequences longer than their original maximum length differently. When a
      // sequence grows from offset to length positions, updates its cached keys if needed.
      // Whether decoding the positions from offset to length changes the cached keys.
      bool updates_cached_keys(const dim_t offset, const dim_t length) const;
      void update_cached_keys(StorageView& keys, const dim_t offset, const dim_t length) const;

      StorageView& get_cos_half() {
        return *_cos_half;
      }

      StorageView& get_sin_half() {
        return *_sin_half;
      }

      bool get_interleave() const {
        return _interleave;
      }

      bool round_products() const {
        return _round_products;
      }

    private:
      bool use_long_factors(const dim_t length) const;
      bool needs_new_tables(const dim_t length) const;
      float get_scaled_inv_freq(const dim_t index, const dim_t dim, const bool long_factors) const;
      void compute_sin_cos(StorageView inv_freq,
                           const dim_t first_position,
                           const dim_t num_positions,
                           StorageView& sin,
                           StorageView& cos) const;
      void initialize(const dim_t length,
                      const dim_t dim,
                      const Device device,
                      const DataType dtype);

      const dim_t _dim;
      const bool _interleave;
      const bool _round_products;
      const RotaryScalingType _scaling_type;
      const float _scaling_factor;
      const float _base;
      const dim_t _num_initial_positions;
      std::unique_ptr<StorageView> _rotary_scaling_long_factor;
      std::unique_ptr<StorageView> _rotary_scaling_short_factor;
      const float _rotary_low_freq_factor;
      const float _rotary_high_freq_factor;
      const dim_t _original_max_position_embeddings;
      const dim_t _max_position_embeddings;
      const ops::Rotary _rotary_op;
      const bool _transpose;

      bool _long_factors = false;
      StorageView _sin;
      StorageView _cos;
      std::unique_ptr<StorageView> _sin_half;
      std::unique_ptr<StorageView> _cos_half;
    };


    class Alibi {
    public:
      Alibi(const bool use_positive_positions = false, const bool scale_alibi = false, const dim_t num_initial_positions = 2048);

      void apply(StorageView& x, const float scale = 1);

    private:
      const bool _use_positive_positions;
      const dim_t _num_initial_positions;
      const bool _scale_alibi;
      const ops::AlibiAdd _alibi_op;

      StorageView _alibi;
    };
  }
}
