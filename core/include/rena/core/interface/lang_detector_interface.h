#pragma once

#ifndef RENA_CORE_INTERFACE_LANG_DETECTOR_INTERFACE
#define RENA_CORE_INTERFACE_LANG_DETECTOR_INTERFACE

#include <string_view>

#include "rena/core/types.h"

namespace rena::core::interface {

    class lang_detector_interface {
        public:
            virtual ~lang_detector_interface() = default;

            virtual lang_detection_result detect(std::string_view text) const = 0;
    }; // class lang_detector_interface

} // namespace rena::core::interface

#endif // RENA_CORE_INTERFACE_LANG_DETECTOR_INTERFACE
