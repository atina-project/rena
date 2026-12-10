#pragma once

#ifndef RENA_CORE_COMMON_SCOPE_H
#define RENA_CORE_COMMON_SCOPE_H

#include <type_traits>
#include <utility>

#include "rena/core/macros.h"

namespace rena::core::common::scope {

    template<typename Fn>
    class [[nodiscard]] scope_exit {
            static_assert(std::is_invocable_v<Fn&>, "Fn must be invocable with no arguments");

        public:
            explicit scope_exit(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>)
                : _fn(std::move(fn)) {}
            ~scope_exit() noexcept {
                this->_fn();
                return;
            }
            RENA_DISABLE_COPY_CONSTRUCTOR(scope_exit);
            RENA_DISABLE_MOVE_CONSTRUCTOR(scope_exit);

        private:
            Fn _fn;
    }; // class scope_exit

    template<typename Fn>
    scope_exit(Fn) -> scope_exit<Fn>;

} // namespace rena::core::common::scope

#endif // RENA_CORE_COMMON_SCOPE_H
