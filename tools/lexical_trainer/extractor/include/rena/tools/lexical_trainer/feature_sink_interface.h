#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_FEATURE_SINK_INTERFACE_H
#define RENA_TOOLS_LEXICAL_TRAINER_FEATURE_SINK_INTERFACE_H

#include <cstdint>

#include "rena/classifier_backend/lexical/lexical_types.h"
#include "rena/core/common/span.h"
#include "rena/tools/lexical_trainer/extractor_types.h"

namespace rena::tools::lexical_trainer {

    // Pluggable feature matrix output interface for extracted CSR rows.
    class feature_sink_interface {
        public:
            virtual ~feature_sink_interface() = default;

            virtual bool begin(uint64_t n_vocab, const classifier_backend::lexical::lexical_config& cfg) = 0;
            virtual bool write_row(uint64_t doc_id, core::common::span<feature_entry> entries) = 0;
            virtual bool finish() = 0;
    }; // class feature_sink_interface

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_FEATURE_SINK_INTERFACE_H
