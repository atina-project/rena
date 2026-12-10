#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_SEMANTIC_BUILTIN_EMBEDDING_UTILS_H
#define RENA_CLASSIFIER_BACKEND_SEMANTIC_BUILTIN_EMBEDDING_UTILS_H

#include <optional>
#include <vector>

#include "rena/core/common/span.h"
#include "rena/core/types.h"

namespace rena::classifier_backend::builtin::embedding_utils {

    void l2_normalize(std::vector<float>& vec);
    double dot_product(core::common::span<float> a, core::common::span<float> b);

    std::vector<core::classification_result>
    temperature_softmax(core::common::span<double> raw_scores, double temperature,
                        core::common::span<core::category_id_t> category_filter = {},
                        std::optional<double> bg_score = std::nullopt);

} // namespace rena::classifier_backend::builtin::embedding_utils

#endif // RENA_CLASSIFIER_BACKEND_SEMANTIC_BUILTIN_EMBEDDING_UTILS_H
