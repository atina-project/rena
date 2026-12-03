#pragma once

#ifndef RENA_CORE_INTERFACE_TEXT_NORMALIZER_INTERFACE_H
#define RENA_CORE_INTERFACE_TEXT_NORMALIZER_INTERFACE_H

#include <string>
#include <string_view>

#include "rena/core/types.h"

namespace rena::core::interface {

    class text_normalizer_interface {
        public:
            virtual ~text_normalizer_interface() = default;

            virtual std::string normalize(std::string_view text, lang lang_hint = lang::UNKNOWN) const = 0;
    }; // class text_normalizer_interface

} // namespace rena::core::interface

#endif // RENA_CORE_INTERFACE_TEXT_NORMALIZER_INTERFACE_H
