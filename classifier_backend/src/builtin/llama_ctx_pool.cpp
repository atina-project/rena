#include "builtin/llama_ctx_pool.h"

#include "llama.h"

using namespace rena::classifier_backend::builtin;

llama_ctx_pool::ctx_guard::~ctx_guard() {
    if (this->_pool && this->_ctx)
    {
        this->_pool->_release(this->_ctx);
    }
    return;
}

llama_ctx_pool::ctx_guard::ctx_guard(llama_ctx_pool::ctx_guard&& other) noexcept
    : _pool(other._pool),
      _ctx(other._ctx) {
    other._pool = nullptr;
    other._ctx = nullptr;
}

llama_ctx_pool::ctx_guard& llama_ctx_pool::ctx_guard::operator=(llama_ctx_pool::ctx_guard&& other) noexcept {
    if (this != &other)
    {
        if (this->_pool && this->_ctx)
        {
            this->_pool->_release(this->_ctx);
        }
        this->_pool = other._pool;
        this->_ctx = other._ctx;
        other._pool = nullptr;
        other._ctx = nullptr;
    }
    return *this;
}

llama_context* llama_ctx_pool::ctx_guard::get() const noexcept { return this->_ctx; }

llama_ctx_pool::ctx_guard::operator bool() const noexcept { return this->_ctx != nullptr; }

llama_ctx_pool::ctx_guard::ctx_guard(llama_ctx_pool* pool, llama_context* ctx) noexcept
    : _pool(pool),
      _ctx(ctx) {}

llama_ctx_pool::~llama_ctx_pool() {
    this->free();
    return;
}

bool llama_ctx_pool::init(llama_model* model, const llama_context_params& params, int n_ctx) {
    if (!model)
    {
        return false;
    }

    if (n_ctx < 1)
    {
        n_ctx = 1;
    }

    for (int i = 0; i < n_ctx; i++)
    {
        llama_context* this_ctx = llama_init_from_model(model, params);
        if (!this_ctx)
        {
            this->free();
            return false;
        } // failed to create ctx
        this->_all_ctx_list.push_back(this_ctx);
        this->_free_ctx_list.push_back(this_ctx);
    }
    return true;
}

void llama_ctx_pool::free() {
    std::vector<llama_context*> ctx_to_free_list;
    {
        std::unique_lock<std::mutex> lock(this->_pool_mutex);

        this->_closing = true;
        this->_pool_cv.notify_all();
        this->_pool_cv.wait(lock, [this] { return this->_free_ctx_list.size() == this->_all_ctx_list.size(); });
        ctx_to_free_list.swap(this->_all_ctx_list);
        // move ctx list to a local vector in order to speed up releasing the lock
        // also avoid double release
        this->_free_ctx_list.clear();
    }
    for (llama_context* it_ctx : ctx_to_free_list)
    {
        llama_free(it_ctx);
    }
    return;
}

llama_ctx_pool::ctx_guard llama_ctx_pool::acquire(bool clear_memory) {
    llama_context* ctx;
    {
        std::unique_lock<std::mutex> lock(this->_pool_mutex);

        this->_pool_cv.wait(lock, [this] { return this->_closing || !this->_free_ctx_list.empty(); });
        if (this->_closing)
        {
            return ctx_guard(this, nullptr);
        } // closing, return an empty ctx

        ctx = this->_free_ctx_list.back();
        this->_free_ctx_list.pop_back();
    }
    if (clear_memory)
    {
        llama_memory_clear(llama_get_memory(ctx), true);
    }
    return ctx_guard(this, ctx);
}

void llama_ctx_pool::_release(llama_context* ctx) {
    if (!ctx)
    {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(this->_pool_mutex);
        this->_free_ctx_list.push_back(ctx);
        // no need to check, _release can only be called by ~ctx_guard()
        if (this->_closing && this->_free_ctx_list.size() == this->_all_ctx_list.size())
        {
            this->_pool_cv.notify_all();
            return;
        } // closing, notify free()
    }
    this->_pool_cv.notify_one();

    return;
}
