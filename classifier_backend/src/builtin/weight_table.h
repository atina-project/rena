#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_BUILTIN_WEIGHT_TABLE_H
#define RENA_CLASSIFIER_BACKEND_BUILTIN_WEIGHT_TABLE_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "builtin/ac_automaton_interface.h"
#include "rena/classifier_backend/lexical/lexical_types.h"
#include "rena/core/common/hashmap.h"
#include "rena/core/common/span.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

namespace rena::classifier_backend::builtin {

    using offset_t = uint32_t;
    using capacity_t = uint16_t;

    // clang-format off

    // Immutable compiled CSR + Aho-Corasick snapshot read lock-free by lexical_classifier::classify().
    struct weight_table_snapshot {
        // Compact 8-byte per-keyword metadata indexed by keyword_id (AC automaton payload).
        struct keyword_entry {
            offset_t weight_offset = 0;  // start index in weight_table_snapshot::weights
            capacity_t weight_count = 0; // number of (category_id, weight) weights for this keyword
            uint8_t boundary_flags = 0;  // precomputed 4-bit boundary mask (word_boundary::FLAG_*)
            uint8_t reserved = 0;
        }; // struct keyword_entry

        std::unique_ptr<ac_automaton_interface<lexical::keyword_id_t>> p_automaton; // TODO: Trule should be customizable
        std::vector<keyword_entry> keywords;           // [n_keywords]
        std::vector<lexical::category_weight> weights; // [n_weights], flattened CSR array
        std::vector<float> category_bias;              // [n_categories], per-category prior b_c
    }; // struct weight_table_snapshot

    // clang-format on

    /*
     * keywords should be normalized in the same way as the texts
     */

    class weight_table {
        public:
            using category_weight_span = core::common::span<lexical::category_weight>;

            static_assert(sizeof(offset_t) >= sizeof(capacity_t), "offset_t should be larger than capacity_t");

        public:
            explicit weight_table(std::size_t n_categories, float default_bias = -2.0f,
                                  std::size_t init_keyword_capacity = 64);
            ~weight_table() = default;
            RENA_DISABLE_COPY_CONSTRUCTOR(weight_table);
            RENA_DISABLE_MOVE_CONSTRUCTOR(weight_table);

            std::optional<float> get_keyword_weight(std::string_view keyword,
                                                    core::category_id_t category_id) const noexcept;
            category_weight_span get_keyword_weights(std::string_view keyword) const noexcept;

            // Set or overwrite a single (keyword -> category_id) weight.
            // Passing weight == 0.0f removes that category's weight (and removes the keyword if no weights remain).
            bool set_keyword_weight(std::string_view keyword, core::category_id_t category_id, float weight);

            // Set the full sparse category-weight list for a keyword in one batch.
            bool set_keyword_weights(std::string_view keyword, category_weight_span weights,
                                     bool allow_overwrite = true);

            // Incrementally add delta_weight to an existing (keyword -> category_id) weight (or insert if absent).
            bool update_keyword_weight(std::string_view keyword, core::category_id_t category_id, float delta_weight);

            bool remove_keyword_weight(std::string_view keyword, core::category_id_t category_id);

            std::optional<lexical::word_boundary_hint>
            get_keyword_boundary_hint(std::string_view keyword) const noexcept;
            bool set_keyword_boundary_hint(std::string_view keyword, lexical::word_boundary_hint hint) noexcept;

            bool remove_keyword(std::string_view keyword);
            bool contains_keyword(std::string_view keyword) const noexcept;

            std::optional<float> get_category_bias(core::category_id_t category_id) const noexcept;
            bool has_custom_bias(core::category_id_t category_id) const noexcept;
            bool set_category_bias(core::category_id_t category_id, float bias) noexcept;
            bool reset_category_bias(core::category_id_t category_id) noexcept;
            void reset_all_category_biases() noexcept;

            float get_default_bias() const noexcept;
            bool set_default_bias(float bias) noexcept;

            void reserve(std::size_t n_keywords, std::size_t n_weights = 0);
            // This won't reset all category biases.
            void clear();

            std::size_t keyword_count() const noexcept;
            std::size_t weight_count() const noexcept;
            std::size_t category_count() const noexcept;
            bool empty() const noexcept;

            // Export the entire mutable weight table into a compact immutable CSR + AC automaton snapshot.
            std::unique_ptr<const weight_table_snapshot>
            compile_snapshot(lexical::automaton_type automaton = lexical::automaton_type::DOUBLE_ARRAY) const;

            std::unique_ptr<weight_table> clone() const;
            std::unique_ptr<weight_table> clone_biases_only() const;

        private:
            // clang-format off

            struct keyword_meta {
                offset_t weight_offset = 0;
                capacity_t weight_count = 0;
                capacity_t weight_capacity = 0;
                uint8_t boundary_flags = 0;
                lexical::word_boundary_hint boundary_hint = lexical::word_boundary_hint::AUTO;
            }; // struct keyword_meta

            struct clone_tag {};
            struct clone_biases_tag {};

            // clang-format on

            using keyword_map_t = core::common::hashmap<std::string, keyword_meta, lexical::keyword_id_t>;

        private:
            weight_table(const weight_table& other, clone_tag);
            weight_table(const weight_table& other, clone_biases_tag);
            static constexpr float ZERO_WEIGHT_EPS = 1e-6f;
            static constexpr offset_t MAX_POOL_CAPACITY = std::numeric_limits<offset_t>::max();
            static constexpr capacity_t MAX_WEIGHT_CAPACITY = std::numeric_limits<capacity_t>::max();
            static constexpr lexical::word_boundary_hint DEFAULT_BOUNDARY_HINT = lexical::word_boundary_hint::AUTO;

        private:
            std::size_t _dead_weights() const noexcept;
            void _compact_pool();
            void _compact_pool_if_needed();
            bool _ensure_pool_space(std::size_t needed, bool no_compact = false);
            inline bool _is_valid_category_id(core::category_id_t id) const noexcept {
                // category registry doesn't provide a remove_category method
                // therefore if a category id is equal or greater than total category count, it's invalid
                // otherwise it's valid
                return id < this->_n_categories;
            }

            std::size_t _n_categories = 0;
            float _default_bias = -2.0f;
            std::vector<float> _category_bias;
            std::vector<uint8_t> _has_custom_bias;

            keyword_map_t _keyword_map;
            std::vector<lexical::category_weight> _weight_pool;
            std::size_t _live_weights = 0;
    }; // class weight_table

} // namespace rena::classifier_backend::builtin

#endif // RENA_CLASSIFIER_BACKEND_BUILTIN_WEIGHT_TABLE_H
