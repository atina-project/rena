#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_CLASSIFIER_H
#define RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_CLASSIFIER_H

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include "rena/classifier_backend/lexical/lexical_types.h"
#include "rena/core/category_registry.h"
#include "rena/core/common/span.h"
#include "rena/core/interface/classifier_interface.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

namespace rena::classifier_backend::builtin {
    struct raw_hit;
    class weight_table;
    struct weight_table_snapshot;
} // namespace rena::classifier_backend::builtin

namespace rena::classifier_backend::lexical {

    // Core weighted Aho-Corasick lexical classifier (per-category linear log-odds model).
    // TODO: batch insert weights / set bias / ... transaction
    // TODO: kws should also be normalized with the same way all texts do
    class lexical_classifier : public core::interface::classifier_interface {
        public:
            using category_registry_shared_ptr = std::shared_ptr<const core::category_registry>;

        public:
            static std::shared_ptr<lexical_classifier> create(const category_registry_shared_ptr& p_category_registry,
                                                              const lexical_config& config = {});

        public:
            ~lexical_classifier() override;
            RENA_DISABLE_COPY_CONSTRUCTOR(lexical_classifier);
            RENA_DISABLE_MOVE_CONSTRUCTOR(lexical_classifier);

            // Core classification path: matches ONLY against input.normalized_text.
            std::vector<core::classification_result>
            classify(const core::classification_input& input,
                     core::common::span<core::category_id_t> candidate_category_ids = {}) override;

            std::string_view get_model_name() const noexcept override;
            core::common::span<core::lang> get_supported_langs() const noexcept override;
            bool is_semantic_classifier() const noexcept override;

            // Runtime strategy & hyperparameter configuration.
            // Note: overlap, tf, boundary, scoring, bm25_k1, and softmax_temperature take effect immediately
            // without recompiling the automaton; automaton and default_bias apply on the next apply_weights().
            lexical_config get_config() const noexcept;
            bool set_config(const lexical_config& config) noexcept;

            overlap_mode get_overlap_mode() const noexcept;
            void set_overlap_mode(overlap_mode mode) noexcept;
            tf_mode get_tf_mode() const noexcept;
            void set_tf_mode(tf_mode mode) noexcept;
            boundary_mode get_boundary_mode() const noexcept;
            void set_boundary_mode(boundary_mode mode) noexcept;
            scoring_mode get_scoring_mode() const noexcept;
            void set_scoring_mode(scoring_mode mode) noexcept;
            automaton_type get_automaton_type() const noexcept;
            void set_automaton_type(automaton_type type) noexcept;
            float get_default_bias() const noexcept;
            bool set_default_bias(float bias) noexcept;
            float get_bm25_k1() const noexcept;
            bool set_bm25_k1(float bm25_k1) noexcept;
            float get_softmax_temperature() const noexcept;
            bool set_softmax_temperature(float temperature) noexcept;

            // Mutable weight-table operations (staged until apply_weights() is called).
            std::optional<float> get_keyword_weight(std::string_view keyword,
                                                    core::category_id_t category_id) const noexcept;
            std::optional<float> get_keyword_weight(std::string_view keyword,
                                                    std::string_view category_name) const noexcept;
            std::vector<category_weight> get_keyword_weights(std::string_view keyword) const;
            bool set_keyword_weight(std::string_view keyword, core::category_id_t category_id, float weight);
            bool set_keyword_weight(std::string_view keyword, std::string_view category_name, float weight);
            bool set_keyword_weights(std::string_view keyword, core::common::span<category_weight> weights,
                                     bool allow_overwrite = true);

            bool update_keyword_weight(std::string_view keyword, core::category_id_t category_id, float delta_weight);
            bool update_keyword_weight(std::string_view keyword, std::string_view category_name, float delta_weight);

            bool remove_keyword_weight(std::string_view keyword, core::category_id_t category_id);
            bool remove_keyword_weight(std::string_view keyword, std::string_view category_name);

            std::optional<lexical::word_boundary_hint>
            get_keyword_boundary_hint(std::string_view keyword) const noexcept;
            bool set_keyword_boundary_hint(std::string_view keyword, lexical::word_boundary_hint hint) noexcept;

            bool remove_keyword(std::string_view keyword);
            bool contains_keyword(std::string_view keyword) const noexcept;

            std::optional<float> get_category_bias(core::category_id_t category_id) const noexcept;
            std::optional<float> get_category_bias(std::string_view category_name) const noexcept;
            bool set_category_bias(core::category_id_t category_id, float bias) noexcept;
            bool set_category_bias(std::string_view category_name, float bias) noexcept;
            bool reset_category_bias(core::category_id_t category_id) noexcept;
            bool reset_category_bias(std::string_view category_name) noexcept;
            void reset_all_category_biases() noexcept;

            void reserve_weight_table(std::size_t n_keywords, std::size_t n_weights = 0);
            void clear_weights();

            std::size_t keyword_count() const noexcept;
            std::size_t weight_count() const noexcept;
            std::size_t category_count() const noexcept;
            bool empty() const noexcept;

            bool apply_weights();
            bool is_ready() const noexcept;

        private:
            static void _on_ac_pattern_hit(const keyword_id_t& keyword_id, std::size_t begin_pos, std::size_t end_pos,
                                           void* user_data);

            static double _calc_term_frequency_scale(std::size_t tf, tf_mode mode, float bm25_k1) noexcept;
            static std::size_t _resolve_hit_overlaps(builtin::raw_hit* hits, std::size_t n_hits,
                                                     overlap_mode mode) noexcept;
            static bool _validate_config(const lexical_config& config) noexcept;

        private:
            lexical_classifier() = default;

            bool _init(const category_registry_shared_ptr& p_category_registry, const lexical_config& config);

            category_registry_shared_ptr _p_category_registry;

            mutable std::mutex _table_mutex;
            std::unique_ptr<builtin::weight_table> _p_weight_table;

            mutable std::mutex _snapshot_mutex;
            std::shared_ptr<const builtin::weight_table_snapshot> _p_snapshot;
            lexical_config _config;
    }; // class lexical_classifier

} // namespace rena::classifier_backend::lexical

#endif // RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_CLASSIFIER_H
