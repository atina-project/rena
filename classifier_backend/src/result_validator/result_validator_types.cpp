#include "rena/classifier_backend/result_validator/result_validator_types.h"

using namespace rena;
using namespace rena::classifier_backend::result_validator;

const cosine_similarity_result_validator_config&
cosine_similarity_result_validator_config::embedding_gemma_preset() noexcept {
    static const cosine_similarity_result_validator_config preset = {
        /*min_similarity=*/0.45, /*min_similarity_margin=*/0.05, /*min_single_similarity=*/0.45,
        /*min_single_softmax_score=*/0.75, /*min_hidden_ratio=*/2.0
    };

    return preset;
}

const cosine_similarity_result_validator_config&
cosine_similarity_result_validator_config::multilingual_e5_preset() noexcept {
    static const cosine_similarity_result_validator_config preset = {
        /*min_similarity=*/0.82, /*min_similarity_margin=*/0.02, /*min_single_similarity=*/0.82,
        /*min_single_softmax_score=*/0.9, /*min_hidden_ratio=*/2.0
    };

    return preset;
}
