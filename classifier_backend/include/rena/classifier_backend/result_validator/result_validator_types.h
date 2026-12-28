#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_RESULT_VALIDATOR_TYPES_H
#define RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_RESULT_VALIDATOR_TYPES_H

namespace rena::classifier_backend::result_validator {

    // clang-format off

    struct cosine_similarity_result_validator_config {
        double min_similarity = 0;
        double min_similarity_margin = 0;
        double min_single_similarity = 0;
        double min_single_softmax_score = 0.75;
        double min_hidden_ratio = 2;

        static const cosine_similarity_result_validator_config& embedding_gemma_preset() noexcept;
        static const cosine_similarity_result_validator_config& multilingual_e5_preset() noexcept;
    }; // struct cosine_similarity_result_validator_config

    struct softmax_result_validator_config {
        double min_score = 0.6;
        double min_score_margin = 0.25;
        double min_single_score = 0.75;
    }; // struct softmax_result_validator_config

    // clang-format on

} // namespace rena::classifier_backend::result_validator

#endif // RENA_CLASSIFIER_BACKEND_RESULT_VALIDATOR_RESULT_VALIDATOR_TYPES_H
