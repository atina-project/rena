#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_FEATURE_SINKS_H
#define RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_FEATURE_SINKS_H

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "rena/tools/lexical_trainer/feature_sink_interface.h"

namespace rena::tools::lexical_trainer {

    // Writes little-endian RLFX v1 CSR sparse feature matrix files:
    //   Header (48 bytes):
    //     char magic[4]       = "RLFX"
    //     uint32_t version    = 1
    //     uint64_t n_docs
    //     uint64_t n_vocab
    //     uint64_t nnz
    //     uint8_t tf_mode
    //     uint8_t overlap_mode
    //     uint8_t boundary_mode
    //     uint8_t value_dtype = 2 (float64)
    //     float bm25_k1
    //     uint32_t flags      = 0
    //     uint32_t reserved   = 0
    //   Payload:
    //     uint64_t indptr[n_docs + 1]
    //     uint32_t indices[nnz]
    //     double   data[nnz]
    class csr_binary_feature_sink : public feature_sink_interface {
        public:
            explicit csr_binary_feature_sink(std::string out_path);
            ~csr_binary_feature_sink() override = default;

            bool begin(uint64_t n_vocab, const classifier_backend::lexical::lexical_config& cfg) override;
            bool write_row(uint64_t doc_id, core::common::span<feature_entry> entries) override;
            bool finish() override;

        private:
            std::string _out_path;
            uint64_t _n_vocab = 0;
            classifier_backend::lexical::lexical_config _cfg;
            std::vector<uint64_t> _indptr;
            std::vector<uint32_t> _indices;
            std::vector<double> _data;
            bool _begun = false;
            bool _finished = false;
    }; // class csr_binary_feature_sink

    // Writes human-readable sparse TSV (`doc_id\tkw_id:val kw_id:val...\n`) for inspection/debugging.
    class tsv_feature_sink : public feature_sink_interface {
        public:
            explicit tsv_feature_sink(std::string out_path);
            ~tsv_feature_sink() override = default;

            bool begin(uint64_t n_vocab, const classifier_backend::lexical::lexical_config& cfg) override;
            bool write_row(uint64_t doc_id, core::common::span<feature_entry> entries) override;
            bool finish() override;

        private:
            std::string _out_path;
            std::ofstream _stream;
            bool _begun = false;
            bool _finished = false;
    }; // class tsv_feature_sink

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_BUILTIN_FEATURE_SINKS_H
