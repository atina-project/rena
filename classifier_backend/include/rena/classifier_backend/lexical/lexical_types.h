#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_TYPES_H
#define RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_TYPES_H

#include <cstdint>

#include "rena/core/types.h"

namespace rena::classifier_backend::lexical {

    using keyword_id_t = uint32_t;

    // Strategy for resolving overlapping keyword hits from the AC automaton.
    enum class overlap_mode : uint8_t {
        ALL,                // Keep every boundary-valid keyword match
        SUPPRESS_CONTAINED, // Drop hits completely covered by a longer hit (recommended default)
        LEFTMOST_LONGEST    // Greedy non-overlapping leftmost-longest match
    }; // enum class overlap_mode : uint8_t

    // Term-frequency saturation function g(tf) to suppress keyword-stuffing spam.
    enum class tf_mode : uint8_t {
        BINARY, // g(tf) = 1
        LOG,    // g(tf) = 1 + ln(tf) (recommended default)
        BM25,   // g(tf) = tf * (k1 + 1) / (tf + k1)
        RAW     // g(tf) = tf (linear count, no saturation)
    }; // enum class tf_mode : uint8_t

    // Runtime word-boundary enforcement policy.
    enum class boundary_mode : uint8_t {
        NONE,             // Pure substring matching with no boundary checks
        ASCII_ONLY,       // Enforce word boundaries on ASCII [a-zA-Z0-9_] edges
        AUTO_MULTILINGUAL // Script-aware UTF-8 boundary checks (Latin/Cyrillic/Arabic/Indic vs CJK/Kana/Hangul/Thai)
    }; // enum class boundary_mode : uint8_t

    // Per-keyword boundary hint used when adding rules to the weight table.
    enum class word_boundary_hint : uint8_t {
        AUTO,       // Automatically infer left/right boundary flags from the keyword's first/last codepoint
        NONE,       // Never check boundaries for this keyword (substring match)
        LEFT_ONLY,  // Require a word boundary on the left edge only (prefix match)
        RIGHT_ONLY, // Require a word boundary on the right edge only (suffix match)
        BOTH        // Require word boundaries on both left and right edges (whole-word match)
    }; // enum class word_boundary_hint : uint8_t

    // Output probability mapping applied to accumulated category log-odds z_c.
    enum class scoring_mode : uint8_t {
        SIGMOID, // Independent per-category logistic sigmoid: p_c = 1 / (1 + exp(-z_c))
        SOFTMAX  // Temperature-scaled softmax normalized across all categories
    }; // enum class scoring_mode : uint8_t

    // Underlying Aho-Corasick automaton implementation used in compiled snapshots.
    enum class automaton_type : uint8_t {
        DOUBLE_ARRAY, // Double-array AC (compact memory for 100k+ keywords, full 256-byte alphabet)
        DENSE_DFA     // Pre-multiplied dense DFA AC (fastest transitions for small/medium tables)
    }; // enum class automaton_type : uint8_t

    // clang-format off

    struct category_weight {
        core::category_id_t category_id = 0;
        float weight = 0.0f; // positive = boost, negative = penalty
    }; // struct category_weight

    struct lexical_config {
        overlap_mode overlap = overlap_mode::SUPPRESS_CONTAINED;
        tf_mode tf = tf_mode::LOG;
        boundary_mode boundary = boundary_mode::AUTO_MULTILINGUAL;
        scoring_mode scoring = scoring_mode::SIGMOID;
        automaton_type automaton = automaton_type::DOUBLE_ARRAY;
        float default_bias = -2.0f;
        float bm25_k1 = 1.2f;
        float softmax_temperature = 1.0f;
    }; // struct lexical_config

    // clang-format on

} // namespace rena::classifier_backend::lexical

#endif // RENA_CLASSIFIER_BACKEND_LEXICAL_LEXICAL_TYPES_H
