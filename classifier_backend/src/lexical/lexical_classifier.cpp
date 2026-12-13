#include "rena/classifier_backend/lexical/lexical_classifier.h"

#include "builtin/lexical_matching_utils.h"
#include "builtin/weight_table.h"
#include "builtin/word_boundary.h"
#include "rena/core/common/scope.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

using namespace rena;
using namespace rena::classifier_backend;
using namespace rena::classifier_backend::lexical;
using raw_hit = builtin::lexical_matching_utils::raw_hit;
namespace urcu = core::common::urcu;

static_assert(std::is_nothrow_copy_constructible_v<lexical_config> && std::is_nothrow_copy_assignable_v<lexical_config>,
              "lexical_config must be nothrow copyable");

constexpr std::size_t STACK_HIT_CAPACITY = 64;
constexpr std::size_t STACK_CATEGORY_CAPACITY = 128;

constexpr uint8_t FLAG_CATEGORY_TOUCHED = 0x01;
constexpr uint8_t FLAG_CATEGORY_CANDIDATE = 0x02;

namespace rena::classifier_backend::builtin {
    // clang-format off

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

    auto p_state = this->_p_state.load();
    if (!p_state || !p_state->p_snapshot || !p_state->p_snapshot->p_automaton || p_state->p_snapshot->keywords.empty())
    {
        return {};
    }
    const builtin::weight_table_snapshot* p_snapshot = p_state->p_snapshot.get();
    const lexical_config cfg = p_state->config;
    // get snapshot & cfg view, so that it won't be disturbed while classifying
    // and we won't block anyone

    builtin::ac_match_context mctx;
    mctx.text = text;
    mctx.keywords = p_snapshot->keywords.data();
    mctx.bmode = cfg.boundary;

    p_snapshot->p_automaton->match(text, &lexical_classifier::_on_ac_pattern_hit, &mctx);

    raw_hit* p_hits = mctx.heap_hits.empty() ? mctx.stack_hits : mctx.heap_hits.data();
    std::size_t n_hits = mctx.heap_hits.empty() ? mctx.n_stack_hits : mctx.heap_hits.size();
    if (n_hits == 0)
    {
        return {};
    } // no hits
    // get hits from stack / heap

    n_hits = builtin::lexical_matching_utils::resolve_hit_overlaps(p_hits, n_hits, cfg.overlap);
    assert(n_hits > 0);
    // resolve hit overlaps & update hits count after that

    if (n_hits > 1)
    {
        std::sort(p_hits, p_hits + n_hits,
                  [](const raw_hit& a, const raw_hit& b) { return a.keyword_id < b.keyword_id; });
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
        const double tf_scale = builtin::lexical_matching_utils::calc_term_frequency_scale(tf, cfg.tf, cfg.bm25_k1);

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

lexical_config lexical_classifier::get_config() const noexcept { return this->_p_state.load()->config; }

bool lexical_classifier::set_config(const lexical_config& config) noexcept {
    if (!lexical_classifier::_validate_config(config))
    {
        return false;
    }

    urcu::rcu_ptr<const runtime_state>::retired_ptr old_state;
    {
        write_lock_guard lock(*this);

        std::shared_ptr<const builtin::weight_table_snapshot> current_snapshot;
        lexical_config prev_cfg;
        {
            auto cur = this->_p_state.load();
            current_snapshot = cur->p_snapshot;
            prev_cfg = cur->config;
        }
        std::unique_ptr<const runtime_state> p_next(new (std::nothrow)
                                                        runtime_state{ std::move(current_snapshot), config });
        if (!p_next)
        {
            return false;
        }

        this->_p_weight_table->set_default_bias(config.default_bias);
        if (config.automaton != prev_cfg.automaton || config.default_bias != prev_cfg.default_bias)
        {
            this->_snapshot_dirty = true;
        }
        old_state = this->_p_state.swap_deferred(std::move(p_next));
    }
    return true;
}

overlap_mode lexical_classifier::get_overlap_mode() const noexcept { return this->_p_state.load()->config.overlap; }

void lexical_classifier::set_overlap_mode(overlap_mode mode) noexcept {
    this->_update_config_field([mode](lexical_config& c) { c.overlap = mode; });
    return;
}

tf_mode lexical_classifier::get_tf_mode() const noexcept { return this->_p_state.load()->config.tf; }

void lexical_classifier::set_tf_mode(tf_mode mode) noexcept {
    this->_update_config_field([mode](lexical_config& c) { c.tf = mode; });
    return;
}

boundary_mode lexical_classifier::get_boundary_mode() const noexcept { return this->_p_state.load()->config.boundary; }

void lexical_classifier::set_boundary_mode(boundary_mode mode) noexcept {
    this->_update_config_field([mode](lexical_config& c) { c.boundary = mode; });
    return;
}

scoring_mode lexical_classifier::get_scoring_mode() const noexcept { return this->_p_state.load()->config.scoring; }

void lexical_classifier::set_scoring_mode(scoring_mode mode) noexcept {
    this->_update_config_field([mode](lexical_config& c) { c.scoring = mode; });
    return;
}

automaton_type lexical_classifier::get_automaton_type() const noexcept {
    return this->_p_state.load()->config.automaton;
}

void lexical_classifier::set_automaton_type(automaton_type type) noexcept {
    this->_update_config_field([type](lexical_config& c) { c.automaton = type; });
    return;
}

float lexical_classifier::get_default_bias() const noexcept { return this->_p_state.load()->config.default_bias; }

bool lexical_classifier::set_default_bias(float bias) noexcept {
    if (!std::isfinite(bias))
    {
        return false;
    } // illegal bias

    urcu::rcu_ptr<const runtime_state>::retired_ptr old_state;
    {
        write_lock_guard lock(*this);

        std::shared_ptr<const builtin::weight_table_snapshot> current_snapshot;
        lexical_config new_cfg;
        {
            auto current_state = this->_p_state.load();
            current_snapshot = current_state->p_snapshot;
            new_cfg = current_state->config;
        }
        const float prev_bias = new_cfg.default_bias;
        new_cfg.default_bias = bias;
        if (!lexical_classifier::_validate_config(new_cfg))
        {
            return false;
        }
        std::unique_ptr<const runtime_state> p_new_state(new (std::nothrow)
                                                             runtime_state{ std::move(current_snapshot), new_cfg });
        if (!p_new_state)
        {
            return false;
        }
        this->_p_weight_table->set_default_bias(bias);
        if (bias != prev_bias)
        {
            this->_snapshot_dirty = true;
        }
        old_state = this->_p_state.swap_deferred(std::move(p_new_state));
    }
    return true;
}

float lexical_classifier::get_bm25_k1() const noexcept { return this->_p_state.load()->config.bm25_k1; }

bool lexical_classifier::set_bm25_k1(float bm25_k1) noexcept {
    if (!std::isfinite(bm25_k1) || bm25_k1 <= 0.0f)
    {
        return false;
    } // illegal
    return this->_update_config_field([bm25_k1](lexical_config& c) { c.bm25_k1 = bm25_k1; });
}

float lexical_classifier::get_softmax_temperature() const noexcept {
    return this->_p_state.load()->config.softmax_temperature;
}

bool lexical_classifier::set_softmax_temperature(float temperature) noexcept {
    if (!std::isfinite(temperature) || temperature <= 0.0f)
    {
        return false;
    } // illegal temperature
    return this->_update_config_field([temperature](lexical_config& c) { c.softmax_temperature = temperature; });
}

std::optional<float> lexical_classifier::get_keyword_weight(std::string_view keyword,
                                                            core::category_id_t category_id) const noexcept {
    write_lock_guard lock(*this);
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
    write_lock_guard lock(*this);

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
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->set_keyword_weight(keyword, category_id, weight);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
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
    write_lock_guard lock(*this);
    // category ids checked by weight table
    const bool ok = this->_p_weight_table->set_keyword_weights(keyword, weights, allow_overwrite);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
}

bool lexical_classifier::update_keyword_weight(std::string_view keyword, core::category_id_t category_id,
                                               float delta_weight) {
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->update_keyword_weight(keyword, category_id, delta_weight);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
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
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->remove_keyword_weight(keyword, category_id);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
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
    write_lock_guard lock(*this);
    return this->_p_weight_table->get_keyword_boundary_hint(keyword);
}

bool lexical_classifier::set_keyword_boundary_hint(std::string_view keyword, word_boundary_hint hint) noexcept {
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->set_keyword_boundary_hint(keyword, hint);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
}

bool lexical_classifier::remove_keyword(std::string_view keyword) {
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->remove_keyword(keyword);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
}

bool lexical_classifier::contains_keyword(std::string_view keyword) const noexcept {
    write_lock_guard lock(*this);
    return this->_p_weight_table->contains_keyword(keyword);
}

std::optional<float> lexical_classifier::get_category_bias(core::category_id_t category_id) const noexcept {
    write_lock_guard lock(*this);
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
    write_lock_guard lock(*this);
    // bias checked by weight table
    const bool ok = this->_p_weight_table->set_category_bias(category_id, bias);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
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
    write_lock_guard lock(*this);
    const bool ok = this->_p_weight_table->reset_category_bias(category_id);
    if (ok)
    {
        this->_snapshot_dirty = true;
    }
    return ok;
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
    write_lock_guard lock(*this);
    this->_p_weight_table->reset_all_category_biases();
    this->_snapshot_dirty = true;
    return;
}

void lexical_classifier::reserve_weight_table(std::size_t n_keywords, std::size_t n_weights) {
    write_lock_guard lock(*this);
    this->_p_weight_table->reserve(n_keywords, n_weights);
    return;
}

void lexical_classifier::clear_weights() {
    write_lock_guard lock(*this);
    this->_p_weight_table->clear();
    this->_snapshot_dirty = true;
    return;
}

std::size_t lexical_classifier::keyword_count() const noexcept {
    write_lock_guard lock(*this);
    return this->_p_weight_table->keyword_count();
}

std::size_t lexical_classifier::weight_count() const noexcept {
    write_lock_guard lock(*this);
    return this->_p_weight_table->weight_count();
}

std::size_t lexical_classifier::category_count() const noexcept { return this->_p_category_registry->size(); }

lexical_classifier::category_registry_shared_ptr lexical_classifier::get_category_registry() const noexcept {
    return this->_p_category_registry;
}

bool lexical_classifier::empty() const noexcept {
    write_lock_guard lock(*this);
    return this->_p_weight_table->empty();
}

lexical_classifier::update_transaction lexical_classifier::begin_transaction() { return update_transaction(*this); }

bool lexical_classifier::apply_weights() {
    urcu::rcu_ptr<const runtime_state>::retired_ptr old_state;
    {
        write_lock_guard lock(*this);

        lexical_config current_cfg;
        {
            auto current_state = this->_p_state.load();
            current_cfg = current_state->config;
        }
        auto p_new_snapshot = this->_p_weight_table->compile_snapshot(current_cfg.automaton);
        if (!p_new_snapshot)
        {
            return false;
        }
        std::shared_ptr<const builtin::weight_table_snapshot> next_snapshot(std::move(p_new_snapshot));
        std::unique_ptr<const runtime_state> p_new_state(new (std::nothrow)
                                                             runtime_state{ std::move(next_snapshot), current_cfg });
        if (!p_new_state)
        {
            return false;
        }
        this->_snapshot_dirty = false;
        old_state = this->_p_state.swap_deferred(std::move(p_new_state));
    }
    // Grace-period wait and old state destruction execute outside _write_mutex.
    return true;
}

bool lexical_classifier::is_ready() const noexcept {
    auto p_state = this->_p_state.load();
    return p_state && p_state->p_snapshot && p_state->p_snapshot->p_automaton != nullptr &&
           !p_state->p_snapshot->keywords.empty();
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
        ctx->heap_hits.reserve(STACK_HIT_CAPACITY * 2);
        ctx->heap_hits.assign(ctx->stack_hits, ctx->stack_hits + ctx->n_stack_hits);
        // out of stack hits capacity, move into heap hits
    }
    ctx->heap_hits.push_back({ keyword_id, begin_pos, end_pos });
    // normal path
    return;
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
    this->_p_state.store(std::make_unique<const runtime_state>(runtime_state{ nullptr, config }));
    this->_p_weight_table = std::make_unique<builtin::weight_table>(p_category_registry->size(), config.default_bias);
    return true;
}

template<typename Fn>
bool lexical_classifier::_update_config_field(Fn&& mutator) noexcept {
    urcu::rcu_ptr<const runtime_state>::retired_ptr old_state;
    {
        write_lock_guard lock(*this);

        std::shared_ptr<const builtin::weight_table_snapshot> current_snapshot;
        lexical_config new_cfg;
        {
            auto current_state = this->_p_state.load();
            current_snapshot = current_state->p_snapshot;
            new_cfg = current_state->config;
        }
        const automaton_type prev_automaton = new_cfg.automaton;
        mutator(new_cfg);
        if (!lexical_classifier::_validate_config(new_cfg))
        {
            return false;
        }
        std::unique_ptr<const runtime_state> p_new_state(new (std::nothrow)
                                                             runtime_state{ std::move(current_snapshot), new_cfg });
        if (!p_new_state)
        {
            return false;
        }
        if (new_cfg.automaton != prev_automaton)
        {
            this->_snapshot_dirty = true;
        }
        old_state = this->_p_state.swap_deferred(std::move(p_new_state));
    }
    return true;
}

void lexical_classifier::_assert_not_write_owner() const noexcept {
    if (this->_write_owner_tid.load(std::memory_order_acquire) == std::this_thread::get_id())
    {
        std::fprintf(stderr, "FATAL: deadlock - cannot re-enter lexical_classifier write lock on the same thread\n");
        std::abort();
    }
    return;
}

void lexical_classifier::_assert_is_write_owner() const noexcept {
    if (this->_write_owner_tid.load(std::memory_order_acquire) != std::this_thread::get_id())
    {
        std::fprintf(stderr, "FATAL: lexical_classifier write lock unlocked from a non-owning thread\n");
        std::abort();
    }
    return;
}

void lexical_classifier::_set_write_owner() const noexcept {
    this->_write_owner_tid.store(std::this_thread::get_id(), std::memory_order_release);
    return;
}

void lexical_classifier::_clear_write_owner() const noexcept {
    this->_write_owner_tid.store(std::thread::id{}, std::memory_order_release);
    return;
}
