#pragma once

#ifndef RENA_CORE_COMMON_SCOPE_H
#define RENA_CORE_COMMON_SCOPE_H

#include <exception>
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

    template<typename Fn>
    class [[nodiscard]] scope_fail {
            static_assert(std::is_invocable_v<Fn&>, "Fn must be invocable with no arguments");

        public:
            explicit scope_fail(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>)
                : _fn(std::move(fn)),
                  _n_uncaught_exceptions_on_enter(std::uncaught_exceptions()) {}
            ~scope_fail() noexcept {
                if (std::uncaught_exceptions() > this->_n_uncaught_exceptions_on_enter)
                {
                    this->_fn();
                }
                return;
            }
            RENA_DISABLE_COPY_CONSTRUCTOR(scope_fail);
            RENA_DISABLE_MOVE_CONSTRUCTOR(scope_fail);

        private:
            Fn _fn;
            int _n_uncaught_exceptions_on_enter = 0;
    }; // class scope_fail

} // namespace rena::core::common::scope

#endif // RENA_CORE_COMMON_SCOPE_H
