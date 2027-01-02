#include "ctranslate2/ops/single_query_attention.h"

namespace ctranslate2 {
  namespace ops {

    SingleQueryAttention::SingleQueryAttention(float queries_scale, float softcap)
      : _queries_scale(queries_scale)
      , _softcap(softcap) {
    }

    bool SingleQueryAttention::operator()(const StorageView& queries,
                                          const StorageView& keys,
                                          const StorageView& values,
                                          dim_t num_keys,
                                          Workspace& workspace,
                                          StorageView& output) const {
      PROFILE("SingleQueryAttention");
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
      if (queries.device() == Device::CUDA) {
        if (queries.dtype() == DataType::FLOAT16)
          return compute<float16_t>(queries, keys, values, num_keys, workspace, output);
        if (queries.dtype() == DataType::BFLOAT16)
          return compute<bfloat16_t>(queries, keys, values, num_keys, workspace, output);
      }
#else
      (void)queries;
      (void)keys;
      (void)values;
      (void)num_keys;
      (void)workspace;
      (void)output;
#endif
      return false;
    }

  }
}
