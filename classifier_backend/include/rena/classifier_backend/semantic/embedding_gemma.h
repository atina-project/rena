#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_SEMANTIC_EMBEDDING_GEMMA_H
#define RENA_CLASSIFIER_BACKEND_SEMANTIC_EMBEDDING_GEMMA_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "rena/classifier_backend/semantic/llama_backend.h"
#include "rena/core/category_registry.h"
#include "rena/core/common/span.h"
#include "rena/core/interface/classifier_interface.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace rena::classifier_backend::builtin {
    class llama_ctx_pool;
} // namespace rena::classifier_backend::builtin

namespace rena::classifier_backend::semantic {

    class embedding_gemma : public core::interface::classifier_interface {
        public:
            using category_registry_shared_ptr = std::shared_ptr<const core::category_registry>;

        public:
            static std::shared_ptr<embedding_gemma> create(const category_registry_shared_ptr& p_category_registry,
                                                           const llama_backend::config& config);

        public:
            ~embedding_gemma() override;
            RENA_DISABLE_COPY_CONSTRUCTOR(embedding_gemma);
            RENA_DISABLE_MOVE_CONSTRUCTOR(embedding_gemma);

            std::vector<core::classification_result>
            classify(const core::classification_input& input,
                     core::common::span<core::category_id_t> candidate_category_ids = {}) override;

            std::string_view get_model_name() const noexcept override;
            core::common::span<core::lang> get_supported_langs() const noexcept override;

            bool is_semantic_classifier() const noexcept override;

        private:
            embedding_gemma() = default;

            bool _init(const category_registry_shared_ptr& p_category_registry, const llama_backend::config& config);
            std::vector<float> _encode_text(std::string_view text);

            std::string _model_name = "embeddinggemma";

            llama_model* _p_model = nullptr;
            std::unique_ptr<builtin::llama_ctx_pool> _p_ctx_pool;
            const llama_vocab* _p_vocab = nullptr;
            std::size_t _n_categories = 0;
            int32_t _n_embd = 0;
            float _temperature = 0.05;

            std::vector<float> _category_embds;
    }; // class embedding_gemma

} // namespace rena::classifier_backend::semantic

#endif // RENA_CLASSIFIER_BACKEND_SEMANTIC_EMBEDDING_GEMMA_H
