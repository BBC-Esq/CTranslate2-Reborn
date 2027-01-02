#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    // Attention of one query position to the first num_keys positions of cached keys and values,
    // as in each step of a decoder, in a single CUDA kernel:
    //
    //   output = softmax(queries_scale * queries x keys^T) x values
    //
    // When softcap is not 0, each score x becomes softcap * tanh(x / softcap) before the softmax.
    //
    // The queries are [batch, heads, 1, depth] and the keys and values are [batch, heads_kv,
    // capacity, depth], where heads is a multiple of heads_kv. With one key head, they can also be
    // [batch, heads, depth] and [batch, capacity, depth]. The output has the shape of the queries.
    class SingleQueryAttention : public Op {
    public:
      // Buffers that are reused by all the layers and steps of a decoder.
      struct Workspace {
        StorageView counters;
        StorageView partial_results;
      };

      explicit SingleQueryAttention(float queries_scale, float softcap = 0);

      // Returns false, without doing anything, when the inputs are not supported.
      bool operator()(const StorageView& queries,
                      const StorageView& keys,
                      const StorageView& values,
                      dim_t num_keys,
                      Workspace& workspace,
                      StorageView& output) const;

    private:
      const float _queries_scale;
      const float _softcap;

      template <typename T>
      bool compute(const StorageView& queries,
                   const StorageView& keys,
                   const StorageView& values,
                   dim_t num_keys,
                   Workspace& workspace,
                   StorageView& output) const;
    };

  }
}
