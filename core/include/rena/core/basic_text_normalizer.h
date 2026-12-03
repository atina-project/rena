#pragma once

#ifndef RENA_CORE_BASIC_TEXT_NORMALIZER_H
#define RENA_CORE_BASIC_TEXT_NORMALIZER_H

#include <string>
#include <string_view>

#include "rena/core/interface/text_normalizer_interface.h"
#include "rena/core/types.h"

namespace rena::core {

    class basic_text_normalizer : public interface::text_normalizer_interface {
        public:
            basic_text_normalizer() = default;
            ~basic_text_normalizer() override = default;

            std::string normalize(std::string_view text, lang lang_hint = lang::UNKNOWN) const override;
    }; // class basic_text_normalizer

} // namespace rena::core

#endif // RENA_CORE_BASIC_TEXT_NORMALIZER_H
