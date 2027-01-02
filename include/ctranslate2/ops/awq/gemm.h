#pragma once

#include "../activation.h"
#include "../gemm.h"

namespace ctranslate2 {
  namespace ops {
    class GemmAwq : public Gemm {
    public:
      using Gemm::Gemm;
      void operator()(const StorageView& a,
                      const StorageView& b,
                      const StorageView& scale,
                      const StorageView& zero,
                      StorageView& c,
                      const StorageView* bias = nullptr,
                      const StorageView* residual = nullptr) const;

      // Whether the input is a single row that compute_row can process, in FP16 or BF16.
      static bool is_row_supported(const StorageView& a);

    private:
      void compute_row(const StorageView& a,
                       const StorageView& b,
                       const StorageView& scale,
                       const StorageView& zero,
                       StorageView& c) const;

      template <Device D, typename In, typename Out>
      void compute(const StorageView& a,
                   const StorageView& b,
                   const StorageView& scale,
                   const StorageView& zero,
                   StorageView& c) const;
    };
  }
}