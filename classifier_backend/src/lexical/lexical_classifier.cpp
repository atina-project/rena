#include "rena/classifier_backend/lexical/lexical_classifier.h"

#include "builtin/weight_table.h"
#include "builtin/word_boundary.h"
#include "rena/core/common/scope.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

using namespace rena;
using namespace rena::classifier_backend;
using namespace rena::classifier_backend::lexical;
using lock_guard = std::lock_guard<std::mutex>;

constexpr std::size_t STACK_HIT_CAPACITY = 64;
constexpr std::size_t STACK_CATEGORY_CAPACITY = 128;

constexpr uint8_t FLAG_CATEGORY_TOUCHED = 0x01;
constexpr uint8_t FLAG_CATEGORY_CANDIDATE = 0x02;

namespace rena::classifier_backend::builtin {
    // clang-format off

    struct raw_hit {
        keyword_id_t keyword_id;
        std::size_t begin_pos;
        std::size_t end_pos;
    }; // struct raw_hit

    struct ac_match_context {
        std::string_view text;
        const builtin::weight_table_snapshot::keyword_entry* keywords = nullptr;
        boundary_mode bmode = boundary_mode::AUTO_MULTILINGUAL;
        raw_hit stack_hits[STACK_HIT_CAPACITY];
        std::size_t n_stack_hits = 0;
        std::vector<raw_hit> heap_hits;
    }; // struct ac_match_context

    struct tls_cat_scratch {
        std::vector<double> scores;
        std::vector<uint8_t> flags;
        std::vector<core::category_id_t> touched;
    }; // struct tls_cat_scratch

    // clang-format on
} // namespace rena::classifier_backend::builtin

std::shared_ptr<lexical_classifier>
lexical_classifier::create(const lexical_classifier::category_registry_shared_ptr& p_category_registry,
                           const lexical_config& config) {
    std::shared_ptr<lexical_classifier> p_instance(new lexical_classifier());
    if (!p_instance->_init(p_category_registry, config))
    {
        return nullptr;
    }
    return p_instance;
}

lexical_classifier::~lexical_classifier() = default;

std::vector<core::classification_result>
lexical_classifier::classify(const core::classification_input& input,
                             core::common::span<core::category_id_t> candidate_category_ids) {
    const std::string_view text = input.normalized_text;
    if (text.empty())
    {
        return {};
    } // only match normalized text

    std::shared_ptr<const builtin::weight_table_snapshot> p_snapshot;
    lexical_config cfg;
    {
        lock_guard lock(this->_snapshot_mutex);
        p_snapshot = this->_p_snapshot;
        cfg = this->_config;
    } // get snapshot & cfg view, so that it won't be disturbed while classifying
    // and we won't block anyone

    if (!p_snapshot || !p_snapshot->p_automaton || p_snapshot->keywords.empty())
    {
        return {};
    }

    builtin::ac_match_context mctx;
    mctx.text = text;
    mctx.keywords = p_snapshot->keywords.data();
    mctx.bmode = cfg.boundary;

    p_snapshot->p_automaton->match(text, &lexical_classifier::_on_ac_pattern_hit, &mctx);

    builtin::raw_hit* p_hits = mctx.heap_hits.empty() ? mctx.stack_hits : mctx.heap_hits.data();
    std::size_t n_hits = mctx.heap_hits.empty() ? mctx.n_stack_hits : mctx.heap_hits.size();
    if (n_hits == 0)
    {
        return {};
    } // no hits
    // get hits from stack / heap

    n_hits = lexical_classifier::_resolve_hit_overlaps(p_hits, n_hits, cfg.overlap);
    assert(n_hits > 0);
    // resolve hit overlaps & update hits count after that

    if (n_hits > 1)
    {
        std::sort(p_hits, p_hits + n_hits,
                  [](const builtin::raw_hit& a, const builtin::raw_hit& b) { return a.keyword_id < b.keyword_id; });
    } // hits may have been sorted with begin_pos & end_pos, resort with kw id

    // Accumulate sparse per-category log-odds z_c = b_c + sum_k g(tf_k) * w_{k,c}

    const std::size_t n_categories = this->_p_category_registry->size();
    double stack_scores[STACK_CATEGORY_CAPACITY];
    uint8_t stack_flags[STACK_CATEGORY_CAPACITY] = {};
    core::category_id_t stack_touched[STACK_CATEGORY_CAPACITY];
    // stack data

    double* p_scores = stack_scores;
    uint8_t* p_flags = stack_flags;
    core::category_id_t* p_touched = stack_touched;
    std::size_t n_touched = 0;

    const bool use_tls = (n_categories > STACK_CATEGORY_CAPACITY);
    // check if need to use thread local storage (heap)
    if (use_tls)
    {
        thread_local builtin::tls_cat_scratch tls_scratch;
        if (tls_scratch.flags.size() < n_categories)
        {
            tls_scratch.scores.resize(n_categories);
            tls_scratch.touched.resize(n_categories);
            tls_scratch.flags.assign(n_categories, 0);
            // assign last to avoid bad alloc
        }
        p_scores = tls_scratch.scores.data();
        p_flags = tls_scratch.flags.data();
        p_touched = tls_scratch.touched.data();
    } // use tls, update ptrs

    core::common::scope::scope_exit tls_cleanup_guard([&]() {
        if (use_tls)
        {
            for (std::size_t i = 0; i < n_touched; i++)
            {
                p_flags[p_touched[i]] = 0;
            }
            for (core::category_id_t it_category_id : candidate_category_ids)
            {
                if (it_category_id < n_categories)
                {
                    p_flags[it_category_id] = 0;
                }
            }
        }
        return;
    }); // tls_cleanup_guard

    const builtin::weight_table_snapshot::keyword_entry* keyword_table = p_snapshot->keywords.data();
    const category_weight* weight_table = p_snapshot->weights.data();
    const float* bias_table = p_snapshot->category_bias.data();

    std::size_t index = 0;
    while (index < n_hits)
    {
        const keyword_id_t this_keyword_id = p_hits[index].keyword_id;
        std::size_t next_index = index + 1;
        while (next_index < n_hits && p_hits[next_index].keyword_id == this_keyword_id)
        {
            next_index++;
        }

        const std::size_t tf = next_index - index; // term frequency
        const double tf_scale = lexical_classifier::_calc_term_frequency_scale(tf, cfg.tf, cfg.bm25_k1);

        const auto& keyword_entry = keyword_table[this_keyword_id];
        const category_weight* keyword_weights = weight_table + keyword_entry.weight_offset;
        for (builtin::capacity_t p = 0; p < keyword_entry.weight_count; p++)
        {
            const core::category_id_t this_category_id = keyword_weights[p].category_id;
            const double this_delta = tf_scale * static_cast<double>(keyword_weights[p].weight);
            if ((p_flags[this_category_id] & FLAG_CATEGORY_TOUCHED) == 0)
            {
                p_flags[this_category_id] |= FLAG_CATEGORY_TOUCHED;
                p_touched[n_touched] = this_category_id;
                p_scores[this_category_id] = static_cast<double>(bias_table[this_category_id]) + this_delta;
                n_touched++;
            } // first touch, score = bias + delta
            else
            {
                p_scores[this_category_id] += this_delta;
            } // category already touched
        }

        index = next_index; // jump to next hit with different kw id
    } // calc category scores (with tf scale if needed)
    assert(n_touched > 0);

    const bool has_category_filter = !candidate_category_ids.empty();
    std::size_t n_output = n_touched;
    if (has_category_filter)
    {
        for (core::category_id_t it_category_id : candidate_category_ids)
        {
            if (it_category_id < n_categories)
            {
                p_flags[it_category_id] |= FLAG_CATEGORY_CANDIDATE;
            } // is a valid category id
            // if it is not, just skip
        }
        n_output = 0;
        for (std::size_t i = 0; i < n_touched; i++)
        {
            if ((p_flags[p_touched[i]] & FLAG_CATEGORY_CANDIDATE) != 0)
            {
                n_output++;
            }
        } // count how many candidate categories actually got hit
        if (n_output == 0)
        {
            return {};
        } // well, no
    } // has category filter

    // Score transformation (SIGMOID or SOFTMAX) over touched categories & descending raw_score sort

    std::vector<core::classification_result> results;
    results.reserve(n_output);

    if (cfg.scoring == scoring_mode::SOFTMAX)
    {
        const double tau = (cfg.softmax_temperature > 0.0f) ? static_cast<double>(cfg.softmax_temperature) : 1.0;
        double max_z = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < n_categories; c++)
        {
            const double z =
                ((p_flags[c] & FLAG_CATEGORY_TOUCHED) != 0) ? p_scores[c] : static_cast<double>(bias_table[c]);
            max_z = std::max(max_z, z);
        }

        double denom = 0.0;
        for (std::size_t c = 0; c < n_categories; c++)
        {
            const double z =
                ((p_flags[c] & FLAG_CATEGORY_TOUCHED) != 0) ? p_scores[c] : static_cast<double>(bias_table[c]);
            denom += std::exp((z - max_z) / tau);
        }

        for (std::size_t i = 0; i < n_touched; i++)
        {
            const core::category_id_t category_id = p_touched[i];
            if (has_category_filter && (p_flags[category_id] & FLAG_CATEGORY_CANDIDATE) == 0)
            {
                continue;
            }
            const double z = p_scores[category_id];
            const double score = (denom > 0.0) ? (std::exp((z - max_z) / tau) / denom) : 0.0;
            results.push_back({ category_id, score, z });
        }
    } // SOFTMAX
    else
    {
        for (std::size_t i = 0; i < n_touched; i++)
        {
            const core::category_id_t category_id = p_touched[i];
            if (has_category_filter && (p_flags[category_id] & FLAG_CATEGORY_CANDIDATE) == 0)
            {
                continue;
            }
            const double z = p_scores[category_id];
            double score;
            if (z >= 0)
            {
                score = 1.0 / (1.0 + std::exp(-z));
            }
            else
            {
                const double expz = std::exp(z);
                score = expz / (1.0 + expz);
            } // avoid exp(+large) for negative logits
            results.push_back({ category_id, score, z });
        }
    } // SIGMOID

    std::sort(results.begin(), results.end(),
              [](const core::classification_result& a, const core::classification_result& b) {
                  if (a.raw_score != b.raw_score)
                  {
                      return a.raw_score > b.raw_score;
                  }
                  return a.category_id < b.category_id;
              });

    return results;
}

std::string_view lexical_classifier::get_model_name() const noexcept { return "lexical_classifier"; }

core::common::span<core::lang> lexical_classifier::get_supported_langs() const noexcept {
    static constexpr core::lang supported_langs[] = { core::lang::UNIVERSAL };
    return supported_langs;
}

bool lexical_classifier::is_semantic_classifier() const noexcept { return false; }

lexical_config lexical_classifier::get_config() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config;
}

bool lexical_classifier::set_config(const lexical_config& config) noexcept {
    if (!lexical_classifier::_validate_config(config))
    {
        return false;
    }

    {
        lock_guard table_lock(this->_table_mutex);
        this->_p_weight_table->set_default_bias(config.default_bias);
        lock_guard snapshot_lock(this->_snapshot_mutex);
        this->_config = config;
    }
    return true;
}

overlap_mode lexical_classifier::get_overlap_mode() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.overlap;
}

void lexical_classifier::set_overlap_mode(overlap_mode mode) noexcept {
    lock_guard lock(this->_snapshot_mutex);
    this->_config.overlap = mode;
    return;
}

tf_mode lexical_classifier::get_tf_mode() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.tf;
}

void lexical_classifier::set_tf_mode(tf_mode mode) noexcept {
    lock_guard lock(this->_snapshot_mutex);
    this->_config.tf = mode;
    return;
}

boundary_mode lexical_classifier::get_boundary_mode() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.boundary;
}

void lexical_classifier::set_boundary_mode(boundary_mode mode) noexcept {
    lock_guard lock(this->_snapshot_mutex);
    this->_config.boundary = mode;
    return;
}

scoring_mode lexical_classifier::get_scoring_mode() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.scoring;
}

void lexical_classifier::set_scoring_mode(scoring_mode mode) noexcept {
    lock_guard lock(this->_snapshot_mutex);
    this->_config.scoring = mode;
    return;
}

automaton_type lexical_classifier::get_automaton_type() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.automaton;
}

void lexical_classifier::set_automaton_type(automaton_type type) noexcept {
    lock_guard lock(this->_snapshot_mutex);
    this->_config.automaton = type;
    return;
}

float lexical_classifier::get_default_bias() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    // it is possible to call default bias getter & setter in two threads,
    // getting default bias from cfg while setting it in weight table
    // but why even do that? so we don't care
    return this->_config.default_bias;
}

bool lexical_classifier::set_default_bias(float bias) noexcept {
    if (!std::isfinite(bias))
    {
        return false;
    } // illegal bias
    lock_guard table_lock(this->_table_mutex);
    this->_p_weight_table->set_default_bias(bias);
    // no need to check again
    lock_guard snapshot_lock(this->_snapshot_mutex);
    this->_config.default_bias = bias;
    return true;
}

float lexical_classifier::get_bm25_k1() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.bm25_k1;
}

bool lexical_classifier::set_bm25_k1(float bm25_k1) noexcept {
    if (!std::isfinite(bm25_k1) || bm25_k1 <= 0.0f)
    {
        return false;
    } // illegal
    lock_guard lock(this->_snapshot_mutex);
    this->_config.bm25_k1 = bm25_k1;
    return true;
}

float lexical_classifier::get_softmax_temperature() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_config.softmax_temperature;
}

bool lexical_classifier::set_softmax_temperature(float temperature) noexcept {
    if (!std::isfinite(temperature) || temperature <= 0.0f)
    {
        return false;
    } // illegal temperature
    lock_guard lock(this->_snapshot_mutex);
    this->_config.softmax_temperature = temperature;
    return true;
}

std::optional<float> lexical_classifier::get_keyword_weight(std::string_view keyword,
                                                            core::category_id_t category_id) const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->get_keyword_weight(keyword, category_id);
}

std::optional<float> lexical_classifier::get_keyword_weight(std::string_view keyword,
                                                            std::string_view category_name) const noexcept {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return std::nullopt;
    } // category doesn't exist
    return this->get_keyword_weight(keyword, category_id);
}

std::vector<category_weight> lexical_classifier::get_keyword_weights(std::string_view keyword) const {
    lock_guard lock(this->_table_mutex);
    auto keyword_weights_span = this->_p_weight_table->get_keyword_weights(keyword);
    std::vector<category_weight> keyword_weights_list;
    keyword_weights_list.reserve(keyword_weights_span.size());
    for (const auto& it : keyword_weights_span)
    {
        keyword_weights_list.push_back(it);
    }
    return keyword_weights_list;
}

bool lexical_classifier::set_keyword_weight(std::string_view keyword, core::category_id_t category_id, float weight) {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->set_keyword_weight(keyword, category_id, weight);
}

bool lexical_classifier::set_keyword_weight(std::string_view keyword, std::string_view category_name, float weight) {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return false;
    } // category doesn't exist
    return this->set_keyword_weight(keyword, category_id, weight);
}

bool lexical_classifier::set_keyword_weights(std::string_view keyword, core::common::span<category_weight> weights,
                                             bool allow_overwrite) {
    lock_guard lock(this->_table_mutex);
    // category ids checked by weight table
    return this->_p_weight_table->set_keyword_weights(keyword, weights, allow_overwrite);
}

bool lexical_classifier::update_keyword_weight(std::string_view keyword, core::category_id_t category_id,
                                               float delta_weight) {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->update_keyword_weight(keyword, category_id, delta_weight);
}

bool lexical_classifier::update_keyword_weight(std::string_view keyword, std::string_view category_name,
                                               float delta_weight) {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return false;
    } // category doesn't exist
    return this->update_keyword_weight(keyword, category_id, delta_weight);
}

bool lexical_classifier::remove_keyword_weight(std::string_view keyword, core::category_id_t category_id) {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->remove_keyword_weight(keyword, category_id);
}

bool lexical_classifier::remove_keyword_weight(std::string_view keyword, std::string_view category_name) {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return false;
    } // category doesn't exist
    return this->remove_keyword_weight(keyword, category_id);
}

std::optional<word_boundary_hint>
lexical_classifier::get_keyword_boundary_hint(std::string_view keyword) const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->get_keyword_boundary_hint(keyword);
}

bool lexical_classifier::set_keyword_boundary_hint(std::string_view keyword, word_boundary_hint hint) noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->set_keyword_boundary_hint(keyword, hint);
}

bool lexical_classifier::remove_keyword(std::string_view keyword) {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->remove_keyword(keyword);
}

bool lexical_classifier::contains_keyword(std::string_view keyword) const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->contains_keyword(keyword);
}

std::optional<float> lexical_classifier::get_category_bias(core::category_id_t category_id) const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->get_category_bias(category_id);
}

std::optional<float> lexical_classifier::get_category_bias(std::string_view category_name) const noexcept {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return std::nullopt;
    } // category doesn't exist
    return this->get_category_bias(category_id);
}

bool lexical_classifier::set_category_bias(core::category_id_t category_id, float bias) noexcept {
    lock_guard lock(this->_table_mutex);
    // bias checked by weight table
    return this->_p_weight_table->set_category_bias(category_id, bias);
}

bool lexical_classifier::set_category_bias(std::string_view category_name, float bias) noexcept {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return false;
    } // category doesn't exist
    return this->set_category_bias(category_id, bias);
}

bool lexical_classifier::reset_category_bias(core::category_id_t category_id) noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->reset_category_bias(category_id);
}

bool lexical_classifier::reset_category_bias(std::string_view category_name) noexcept {
    const core::category_id_t category_id = this->_p_category_registry->find_id(category_name);
    if (category_id == core::category::INVALID_CATEGORY_ID)
    {
        return false;
    } // category doesn't exist
    return this->reset_category_bias(category_id);
}

void lexical_classifier::reset_all_category_biases() noexcept {
    lock_guard lock(this->_table_mutex);
    this->_p_weight_table->reset_all_category_biases();
    return;
}

void lexical_classifier::reserve_weight_table(std::size_t n_keywords, std::size_t n_weights) {
    lock_guard lock(this->_table_mutex);
    this->_p_weight_table->reserve(n_keywords, n_weights);
    return;
}

void lexical_classifier::clear_weights() {
    lock_guard lock(this->_table_mutex);
    this->_p_weight_table->clear();
    return;
}

std::size_t lexical_classifier::keyword_count() const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->keyword_count();
}

std::size_t lexical_classifier::weight_count() const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->weight_count();
}

std::size_t lexical_classifier::category_count() const noexcept { return this->_p_category_registry->size(); }

bool lexical_classifier::empty() const noexcept {
    lock_guard lock(this->_table_mutex);
    return this->_p_weight_table->empty();
}

bool lexical_classifier::apply_weights() {
    std::shared_ptr<const builtin::weight_table_snapshot> old_snapshot;
    std::shared_ptr<const builtin::weight_table_snapshot> new_snapshot;
    {
        lock_guard table_lock(this->_table_mutex);

        this->_snapshot_mutex.lock();
        automaton_type auto_type = this->_config.automaton;
        this->_snapshot_mutex.unlock();

        new_snapshot = this->_p_weight_table->compile_snapshot(auto_type);
        if (!new_snapshot)
        {
            return false;
        }

        lock_guard snapshot_lock(this->_snapshot_mutex);
        old_snapshot = std::move(this->_p_snapshot);
        this->_p_snapshot = std::move(new_snapshot);
    }
    return true;
}

bool lexical_classifier::is_ready() const noexcept {
    lock_guard lock(this->_snapshot_mutex);
    return this->_p_snapshot != nullptr && this->_p_snapshot->p_automaton != nullptr &&
           !this->_p_snapshot->keywords.empty();
}

void lexical_classifier::_on_ac_pattern_hit(const keyword_id_t& keyword_id, std::size_t begin_pos, std::size_t end_pos,
                                            void* user_data) {
    auto* ctx = static_cast<builtin::ac_match_context*>(user_data);
    const uint8_t boundary_flags = ctx->keywords[keyword_id].boundary_flags;
    if (!builtin::word_boundary::check_hit_boundary(ctx->text, begin_pos, end_pos, boundary_flags, ctx->bmode))
    {
        return;
    }

    if (ctx->heap_hits.empty())
    {
        if (ctx->n_stack_hits < STACK_HIT_CAPACITY)
        {
            ctx->stack_hits[ctx->n_stack_hits++] = { keyword_id, begin_pos, end_pos };
            return;
        } // use stack hits first
        // but is it necessary??
        ctx->heap_hits.reserve(STACK_HIT_CAPACITY * 2);
        ctx->heap_hits.assign(ctx->stack_hits, ctx->stack_hits + ctx->n_stack_hits);
        // out of stack hits capacity, move into heap hits
    }
    ctx->heap_hits.push_back({ keyword_id, begin_pos, end_pos });
    // normal path
    return;
}

double lexical_classifier::_calc_term_frequency_scale(std::size_t tf, tf_mode mode, float bm25_k1) noexcept {
    if (tf <= 1)
    {
        return 1.0;
    }

    switch (mode)
    {
        case tf_mode::BINARY:
            return 1.0;
        case tf_mode::LOG:
            return 1.0 + std::log(static_cast<double>(tf));
        case tf_mode::BM25: {
            const double d_tf = static_cast<double>(tf);
            const double k1 = (bm25_k1 > 0.0f) ? static_cast<double>(bm25_k1) : 1.2;
            return (d_tf * (k1 + 1.0)) / (d_tf + k1);
        }
        case tf_mode::RAW:
        default:
            return static_cast<double>(tf);
    }
}

std::size_t lexical_classifier::_resolve_hit_overlaps(builtin::raw_hit* p_hits, std::size_t n_hits,
                                                      overlap_mode mode) noexcept {
    if (n_hits <= 1 || mode == overlap_mode::ALL)
    {
        return n_hits;
    } // keep all hits

    // *hits & n_hits are read from ac match ctx

    std::sort(p_hits, p_hits + n_hits, [](const builtin::raw_hit& a, const builtin::raw_hit& b) {
        if (a.begin_pos != b.begin_pos)
        {
            return a.begin_pos < b.begin_pos;
        }
        return a.end_pos > b.end_pos;
    }); // order by start byte ascending
    // then longer span first so covering/longest patterns precede shorter ones.

    std::size_t n_hits_left = 0;

    if (mode == overlap_mode::SUPPRESS_CONTAINED)
    {
        // Since begin_pos is non-decreasing, any earlier hit j < i has b_j <= b_i.
        // Thus hit i is completely contained in some earlier hit iff e_i <= max_{j < i} e_j.

        std::size_t max_end = 0;
        for (std::size_t i = 0; i < n_hits; i++)
        {
            if (p_hits[i].end_pos > max_end)
            {
                max_end = p_hits[i].end_pos;
                p_hits[n_hits_left] = p_hits[i];
                n_hits_left++;
            }
        }
    } // SUPPRESS_CONTAINED
    else
    {
        std::size_t occupied_end = 0;
        for (std::size_t i = 0; i < n_hits; i++)
        {
            if (p_hits[i].begin_pos >= occupied_end)
            {
                occupied_end = p_hits[i].end_pos;
                p_hits[n_hits_left] = p_hits[i];
                n_hits_left++;
            }
        }
    } // LEFTMOST_LONGEST
    return n_hits_left;
}

bool lexical_classifier::_validate_config(const lexical_config& config) noexcept {
    return std::isfinite(config.default_bias) && std::isfinite(config.bm25_k1) && config.bm25_k1 > 0.0f &&
           std::isfinite(config.softmax_temperature) && config.softmax_temperature > 0.0f;
}

bool lexical_classifier::_init(const lexical_classifier::category_registry_shared_ptr& p_category_registry,
                               const lexical_config& config) {
    if (!p_category_registry || p_category_registry->empty() || !lexical_classifier::_validate_config(config))
    {
        return false;
    }

    this->_p_category_registry = p_category_registry;
    this->_config = config;
    this->_p_weight_table = std::make_unique<builtin::weight_table>(p_category_registry->size(), config.default_bias);
    return true;
}
