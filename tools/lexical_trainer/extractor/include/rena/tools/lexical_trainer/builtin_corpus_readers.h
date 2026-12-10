#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_CORPUS_READERS_H
#define RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_CORPUS_READERS_H

#include <cstdint>
#include <fstream>
#include <string>

#include "rena/tools/lexical_trainer/corpus_reader_interface.h"

namespace rena::tools::lexical_trainer {

    // Reads little-endian RLCP v1 binary corpus files:
    //   Header: magic[4] = "RLCP", uint32_t version = 1, uint64_t n_docs
    //   Records (n_docs times): uint32_t byte_len, uint8_t utf8_bytes[byte_len]
    class binary_corpus_reader : public corpus_reader_interface {
        public:
            explicit binary_corpus_reader(const std::string& path);
            ~binary_corpus_reader() override = default;

            bool read_next(corpus_document& out) override;
            bool has_error() const noexcept override;

            uint64_t expected_doc_count() const noexcept;

        private:
            std::ifstream _stream;
            uint64_t _n_docs = 0;
            uint64_t _read_count = 0;
            bool _has_error = false;
    }; // class binary_corpus_reader

    // Reads UTF-8 line-delimited text or TSV (`doc_id\ttext`) files.
    class tsv_corpus_reader : public corpus_reader_interface {
        public:
            explicit tsv_corpus_reader(const std::string& path, bool has_id_column = false);
            ~tsv_corpus_reader() override = default;

            bool read_next(corpus_document& out) override;
            bool has_error() const noexcept override;

        private:
            std::ifstream _stream;
            bool _has_id_column = false;
            uint64_t _next_doc_id = 0;
            bool _has_error = false;
    }; // class tsv_corpus_reader

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_CORPUS_READERS_H
