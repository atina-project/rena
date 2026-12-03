#pragma once

#ifndef RENA_CORE_MACROS_H
#define RENA_CORE_MACROS_H

#define RENA_DISABLE_COPY_CONSTRUCTOR(class) \
    class(const class&) = delete;            \
    class& operator=(const class&) = delete

#define RENA_DISABLE_MOVE_CONSTRUCTOR(class) \
    class(class&&) = delete;                 \
    class& operator=(class&&) = delete

#endif // RENA_CORE_MACROS_H
