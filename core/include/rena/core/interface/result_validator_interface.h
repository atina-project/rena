#pragma once

#ifndef RENA_CORE_INTERFACE_RESULT_VALIDATOR_INTERFACE_H
#define RENA_CORE_INTERFACE_RESULT_VALIDATOR_INTERFACE_H

#include "rena/core/common/span.h"
#include "rena/core/types.h"

namespace rena::core::interface {

    class result_validator_interface {
        public:
            virtual ~result_validator_interface() = default;

            virtual bool validate(common::span<classification_result> results, lang lang_hint) const noexcept = 0;
    }; // class result_validator_interface

} // namespace rena::core::interface

#endif // RENA_CORE_INTERFACE_RESULT_VALIDATOR_INTERFACE_H
