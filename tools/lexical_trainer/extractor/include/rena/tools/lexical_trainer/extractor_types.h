#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_EXTRACTOR_TYPES_H
#define RENA_TOOLS_LEXICAL_TRAINER_EXTRACTOR_TYPES_H

#include <cstddef>
#include <cstdint>
#include <string>

#include "rena/classifier_backend/lexical/lexical_types.h"

namespace rena::tools::lexical_trainer {

    // clang-format off

    struct vocab_input_item {
        std::string keyword;
        classifier_backend::lexical::word_boundary_hint boundary_hint =
            classifier_backend::lexical::word_boundary_hint::AUTO;
    }; // struct vocab_input_item

    struct extracted_vocab_entry {
        classifier_backend::lexical::keyword_id_t keyword_id = 0;
        std::string normalized_keyword;
        classifier_backend::lexical::word_boundary_hint boundary_hint =
            classifier_backend::lexical::word_boundary_hint::AUTO;
        uint8_t boundary_flags = 0;
        uint64_t doc_freq = 0;
    }; // struct extracted_vocab_entry

    struct corpus_document {
        uint64_t doc_id = 0;
        std::string text;
    }; // struct corpus_document

    struct feature_entry {
        classifier_backend::lexical::keyword_id_t keyword_id = 0;
        double value = 0.0;
    }; // struct feature_entry

    struct extractor_config {
        classifier_backend::lexical::lexical_config lexical;
        std::size_t num_threads = 1;
        std::size_t batch_size = 4096;
        bool text_already_normalized = false;
    }; // struct extractor_config

    struct extraction_stats {
        uint64_t n_docs = 0;
        uint64_t n_vocab = 0;
        uint64_t n_merged_dup_keywords = 0;
        uint64_t n_skipped_empty_keywords = 0;
        uint64_t nnz = 0;
    }; // struct extraction_stats

    // clang-format on

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_EXTRACTOR_TYPES_H
