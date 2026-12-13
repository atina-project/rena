#pragma once

#ifndef RENA_CORE_MACROS_H
#define RENA_CORE_MACROS_H

#if defined(__GNUC__) || defined(__clang__)
#define RENA_API __attribute__((visibility("default")))
#define RENA_HIDDEN __attribute__((visibility("hidden")))
#else
#define RENA_API
#define RENA_HIDDEN
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#define RENA_CACHELINE_SIZE 128
#else
#define RENA_CACHELINE_SIZE 64
#endif

#define RENA_CACHELINE_ALIGNED alignas(RENA_CACHELINE_SIZE)

#define RENA_DISABLE_COPY_CONSTRUCTOR(class) \
    class(const class&) = delete;            \
    class& operator=(const class&) = delete

#define RENA_DISABLE_MOVE_CONSTRUCTOR(class) \
    class(class&&) = delete;                 \
    class& operator=(class&&) = delete

#endif // RENA_CORE_MACROS_H
