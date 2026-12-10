#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_FEATURE_EXTRACTOR_H
#define RENA_TOOLS_LEXICAL_TRAINER_FEATURE_EXTRACTOR_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "rena/core/interface/text_normalizer_interface.h"
#include "rena/core/macros.h"
#include "rena/tools/lexical_trainer/corpus_reader_interface.h"
#include "rena/tools/lexical_trainer/extractor_types.h"
#include "rena/tools/lexical_trainer/feature_sink_interface.h"

namespace rena::classifier_backend::builtin {
    template<class Trule>
    class ac_automaton_interface;
} // namespace rena::classifier_backend::builtin

namespace rena::tools::lexical_trainer {

    // Exact training-time mirror of lexical_classifier::classify()'s feature extraction stage.
    // Normalizes keywords and documents through a pluggable text_normalizer_interface and compiles
    // an AC automaton with case_insensitive=false so matches are byte-for-byte consistent with runtime.
    class feature_extractor {
        public:
            explicit feature_extractor(const extractor_config& cfg = {},
                                       std::shared_ptr<const core::interface::text_normalizer_interface> p_normalizer =
                                           nullptr);
            ~feature_extractor();
            RENA_DISABLE_COPY_CONSTRUCTOR(feature_extractor);
            RENA_DISABLE_MOVE_CONSTRUCTOR(feature_extractor);

            bool compile_vocab(const std::vector<vocab_input_item>& raw_vocab);

            void extract_document(std::string_view text, std::vector<feature_entry>& out_entries) const;

            bool extract_corpus(corpus_reader_interface& reader, feature_sink_interface& sink,
                                extraction_stats* p_stats = nullptr);

            bool normalize_corpus(corpus_reader_interface& reader, const std::string& out_path, bool binary_output,
                                  uint64_t* p_doc_count = nullptr) const;

            bool write_vocab_tsv(const std::string& out_path) const;

            const std::vector<extracted_vocab_entry>& vocab() const noexcept;
            const extractor_config& config() const noexcept;
            uint64_t merged_duplicate_count() const noexcept;
            uint64_t skipped_empty_count() const noexcept;
            bool is_compiled() const noexcept;

        private:
            void _extract_normalized_document(std::string_view norm_text,
                                              std::vector<feature_entry>& out_entries) const;
            void _extract_batch(const std::vector<corpus_document>& batch,
                                std::vector<std::vector<feature_entry>>& out_batch_entries) const;

        private:
            extractor_config _cfg;
            std::shared_ptr<const core::interface::text_normalizer_interface> _p_normalizer;
            std::unique_ptr<classifier_backend::builtin::ac_automaton_interface<classifier_backend::lexical::keyword_id_t>>
                _p_automaton;
            std::vector<extracted_vocab_entry> _vocab;
            uint64_t _n_merged_dup = 0;
            uint64_t _n_skipped_empty = 0;
    }; // class feature_extractor

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_FEATURE_EXTRACTOR_H
