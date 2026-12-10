#pragma once

#ifndef RENA_TOOLS_LEXICAL_TRAINER_CORPUS_READER_INTERFACE_H
#define RENA_TOOLS_LEXICAL_TRAINER_CORPUS_READER_INTERFACE_H

#include "rena/tools/lexical_trainer/extractor_types.h"

namespace rena::tools::lexical_trainer {

    // Pluggable corpus input stream interface for offline feature extraction & normalization.
    class corpus_reader_interface {
        public:
            virtual ~corpus_reader_interface() = default;

            // Reads the next document into `out`. Returns false on EOF or read error.
            virtual bool read_next(corpus_document& out) = 0;

            // Returns true if an I/O or format error occurred (as opposed to clean EOF).
            virtual bool has_error() const noexcept = 0;
    }; // class corpus_reader_interface

} // namespace rena::tools::lexical_trainer

#endif // RENA_TOOLS_LEXICAL_TRAINER_CORPUS_READER_INTERFACE_H
