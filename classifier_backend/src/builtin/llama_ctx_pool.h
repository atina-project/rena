#pragma once

#ifndef RENA_CLASSIFIER_BACKEND_BUILTIN_LLAMA_CTX_POOL_H
#define RENA_CLASSIFIER_BACKEND_BUILTIN_LLAMA_CTX_POOL_H

#include <condition_variable>
#include <mutex>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_context_params;

namespace rena::classifier_backend::builtin {

    class llama_ctx_pool {
        public:
            class ctx_guard {
                public:
                    ~ctx_guard();
                    ctx_guard(const ctx_guard&) = delete;
                    ctx_guard& operator=(const ctx_guard&) = delete;
                    ctx_guard(ctx_guard&& other) noexcept;
                    ctx_guard& operator=(ctx_guard&& other) noexcept;

                    llama_context* get() const noexcept;
                    explicit operator bool() const noexcept;

                private:
                    friend class llama_ctx_pool;

                    ctx_guard(llama_ctx_pool* pool, llama_context* ctx) noexcept;

                    llama_ctx_pool* _pool = nullptr;
                    llama_context* _ctx = nullptr;
            }; // class ctx_guard

        public:
            llama_ctx_pool() = default;
            ~llama_ctx_pool();
            llama_ctx_pool(const llama_ctx_pool&) = delete;
            llama_ctx_pool& operator=(const llama_ctx_pool&) = delete;
            llama_ctx_pool(llama_ctx_pool&&) = delete;
            llama_ctx_pool& operator=(llama_ctx_pool&&) = delete;

            bool init(llama_model* model, const llama_context_params& params, int n_ctx);
            void free();

            ctx_guard acquire(bool clear_memory = true);

        private:
            void _release(llama_context* ctx);

            std::vector<llama_context*> _all_ctx_list;
            std::vector<llama_context*> _free_ctx_list;
            std::mutex _pool_mutex;
            std::condition_variable _pool_cv;
            bool _closing = false;
    }; // class llama_ctx_pool

} // namespace rena::classifier_backend::builtin

#endif // RENA_CLASSIFIER_BACKEND_BUILTIN_LLAMA_CTX_POOL_H
