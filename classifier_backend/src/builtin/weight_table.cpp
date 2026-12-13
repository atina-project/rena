#include "builtin/weight_table.h"

#include "builtin/da_ac_automaton.h"
#include "builtin/dfa_ac_automaton.h"
#include "builtin/word_boundary.h"

#include <algorithm>
#include <cmath>

using namespace rena;
using namespace rena::classifier_backend;
using namespace rena::classifier_backend::builtin;
using namespace rena::classifier_backend::lexical;

weight_table::weight_table(std::size_t n_categories, float default_bias, std::size_t init_keyword_capacity)
    : _n_categories(n_categories),
      _default_bias(std::isfinite(default_bias) ? default_bias : -2.0f),
      _category_bias(n_categories, _default_bias),
      _has_custom_bias(n_categories, 0),
      _keyword_map(init_keyword_capacity > 0 ? init_keyword_capacity : 16) {
    if (init_keyword_capacity > 0)
    {
        this->_weight_pool.reserve(init_keyword_capacity * 2);
    }
}

weight_table::weight_table(const weight_table& other, clone_tag)
    : _n_categories(other._n_categories),
      _default_bias(other._default_bias),
      _category_bias(other._category_bias),
      _has_custom_bias(other._has_custom_bias),
      _keyword_map(other._keyword_map),
      _weight_pool(other._weight_pool),
      _live_weights(other._live_weights) {}

weight_table::weight_table(const weight_table& other, clone_biases_tag)
    : _n_categories(other._n_categories),
      _default_bias(other._default_bias),
      _category_bias(other._category_bias),
      _has_custom_bias(other._has_custom_bias),
      _keyword_map(16),
      _live_weights(0) {}

std::optional<float> weight_table::get_keyword_weight(std::string_view keyword,
                                                      core::category_id_t category_id) const noexcept {
    if (keyword.empty() || !this->_is_valid_category_id(category_id))
    {
        return std::nullopt;
    }

    const keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta)
    {
        return std::nullopt;
    }
    const auto* slice = this->_weight_pool.data() + p_meta->weight_offset;
    for (capacity_t i = 0; i < p_meta->weight_count; i++)
    {
        if (slice[i].category_id == category_id)
        {
            return slice[i].weight;
        } // category found, return this weight
    }
    return std::nullopt;
}

weight_table::category_weight_span weight_table::get_keyword_weights(std::string_view keyword) const noexcept {
    if (keyword.empty())
    {
        return {};
    }
    const keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta || p_meta->weight_count == 0)
    {
        return {};
    } // kw has no weight
    return category_weight_span(this->_weight_pool.data() + p_meta->weight_offset, p_meta->weight_count);
}

bool weight_table::set_keyword_weight(std::string_view keyword, core::category_id_t category_id, float weight) {
    if (keyword.empty() || !this->_is_valid_category_id(category_id) || !std::isfinite(weight))
    {
        return false;
    }

    if (std::fabs(weight) < ZERO_WEIGHT_EPS)
    {
        this->remove_keyword_weight(keyword, category_id);
        return true;
    } // weight too small, remove existing weight if any

    keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (p_meta)
    {
        auto* slice = this->_weight_pool.data() + p_meta->weight_offset;
        for (capacity_t i = 0; i < p_meta->weight_count; i++)
        {
            if (slice[i].category_id == category_id)
            {
                slice[i].weight = weight;
                return true;
            } // category weight of this kw exists, overwrite
        }

        if (p_meta->weight_count >= MAX_WEIGHT_CAPACITY)
        {
            return false;
        } // max weight capacity reached

        if (p_meta->weight_count < p_meta->weight_capacity)
        {
            slice[p_meta->weight_count] = { category_id, weight };
            p_meta->weight_count++;
            this->_live_weights++;
            return true; // direct return, no need to compact weight pool
        } // unused capacity inside current slice, insert
        // after this route: p_meta->weight_count >= p_meta->weight_capacity,
        // need to resize
        else if (static_cast<std::size_t>(p_meta->weight_offset) + p_meta->weight_capacity >= this->_weight_pool.size())
        {
            if (!this->_ensure_pool_space(1, /*no_compact=*/true))
            {
                return false;
            } // ensure pool space but no compact (otherwise p_meta->weight_offset may change)
            this->_weight_pool.push_back({ category_id, weight });
            p_meta->weight_count++;
            p_meta->weight_capacity++;
            this->_live_weights++;
        } // slice is at the end of weight pool
        // so we just need to push back, normally (if no shit happens)
        else
        {
            const capacity_t new_capacity = static_cast<capacity_t>(std::min<std::size_t>(
                std::max<std::size_t>(p_meta->weight_count + 1, static_cast<std::size_t>(p_meta->weight_count) * 2),
                std::min<std::size_t>(this->_n_categories, MAX_WEIGHT_CAPACITY)));
            // calc new weight capacity, and avoid p_meta->weight_count == 0

            if (!this->_ensure_pool_space(new_capacity))
            {
                return false;
            }

            const offset_t old_offset = p_meta->weight_offset;
            const capacity_t old_count = p_meta->weight_count;
            const offset_t new_offset = static_cast<offset_t>(this->_weight_pool.size());

            this->_weight_pool.resize(this->_weight_pool.size() + new_capacity);
            for (capacity_t i = 0; i < old_count; i++)
            {
                this->_weight_pool[new_offset + i] = this->_weight_pool[old_offset + i];
            }
            this->_weight_pool[new_offset + old_count] = { category_id, weight };
            p_meta->weight_offset = new_offset;
            p_meta->weight_count += 1;
            p_meta->weight_capacity = new_capacity;
            this->_live_weights++;
            // move whole kw weights to the end of weight pool to avoid backwards moving
        } // allocate larger slice at tail of weight pool

        this->_compact_pool_if_needed(); // compact if needed
    } // kw exists and already have weights
    else
    {
        if (this->_keyword_map.size() >= keyword_map_t::MAX_CAPACITY || !this->_ensure_pool_space(1))
        {
            return false;
        }

        this->_weight_pool.push_back({ category_id, weight });

        keyword_meta meta = { static_cast<offset_t>(this->_weight_pool.size() - 1), /*weight_count=*/1,
                              /*weight_capacity=*/1,
                              word_boundary::resolve_boundary_flags(keyword, DEFAULT_BOUNDARY_HINT),
                              DEFAULT_BOUNDARY_HINT };
        if (!this->_keyword_map.insert(keyword, meta, /*allow_overwrite=*/false))
        {
            this->_weight_pool.pop_back();
            return false;
        } // failed to insert into kw map, revert weight pool change

        this->_live_weights++;
    } // new kw

    return true;
}

bool weight_table::set_keyword_weights(std::string_view keyword, category_weight_span weights, bool allow_overwrite) {
    if (keyword.empty() || weights.empty() || weights.size() > MAX_WEIGHT_CAPACITY || this->_n_categories == 0)
    {
        return false;
    }

    std::size_t n_valid = 0;
    if (weights.size() <= 16)
    {
        for (std::size_t i = 0; i < weights.size(); i++)
        {
            const auto& [it_category_id, it_weight] = weights[i];
            if (!this->_is_valid_category_id(it_category_id) || !std::isfinite(it_weight))
            {
                return false;
            }
            for (std::size_t j = 0; j < i; j++)
            {
                if (weights[j].category_id == it_category_id)
                {
                    return false;
                } // two same category id
            }
            if (std::fabs(it_weight) >= ZERO_WEIGHT_EPS)
            {
                n_valid++;
            }
        }
    } // small weight list, avoid heap allocation
    else
    {
        std::vector<bool> category_seen(this->_n_categories, false);
        for (const auto& [it_category_id, it_weight] : weights)
        {
            if (!this->_is_valid_category_id(it_category_id) || category_seen[it_category_id] ||
                !std::isfinite(it_weight))
            {
                return false;
            }
            category_seen[it_category_id] = true;
            if (std::fabs(it_weight) >= ZERO_WEIGHT_EPS)
            {
                n_valid++;
            }
        }
    } // check all weights

    if (n_valid == 0)
    {
        return false;
    } // all weights are zero

    auto append_valid_weights = [&]() {
        for (const auto& it_w : weights)
        {
            if (std::fabs(it_w.weight) >= ZERO_WEIGHT_EPS)
            {
                this->_weight_pool.push_back(it_w);
            }
        }
    };

    const capacity_t n_weights = static_cast<capacity_t>(n_valid);
    keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (p_meta)
    {
        if (!allow_overwrite)
        {
            return false;
        } // no overwrite

        if (n_weights <= p_meta->weight_capacity)
        {
            auto* dst = this->_weight_pool.data() + p_meta->weight_offset;
            for (const auto& it_w : weights)
            {
                if (std::fabs(it_w.weight) >= ZERO_WEIGHT_EPS)
                {
                    *dst++ = it_w;
                }
            }
            this->_live_weights = this->_live_weights - p_meta->weight_count + n_weights;
            p_meta->weight_count = n_weights;
        } // new weights fit in existing slice capacity
        else
        {
            if (!this->_ensure_pool_space(n_weights))
            {
                return false;
            }

            const capacity_t old_count = p_meta->weight_count;
            const offset_t new_offset = static_cast<offset_t>(this->_weight_pool.size());

            append_valid_weights();
            this->_live_weights = this->_live_weights - old_count + n_weights;
            p_meta->weight_offset = new_offset;
            p_meta->weight_count = n_weights;
            p_meta->weight_capacity = n_weights;
        } // need to resize

        this->_compact_pool_if_needed();
    } // kw exists
    else
    {
        if (this->_keyword_map.size() >= keyword_map_t::MAX_CAPACITY || !this->_ensure_pool_space(n_weights))
        {
            return false;
        }

        const offset_t offset = static_cast<offset_t>(this->_weight_pool.size());
        append_valid_weights();

        keyword_meta meta = { offset, n_weights, n_weights,
                              word_boundary::resolve_boundary_flags(keyword, DEFAULT_BOUNDARY_HINT),
                              DEFAULT_BOUNDARY_HINT };

        if (!this->_keyword_map.insert(keyword, meta, /*allow_overwrite=*/false))
        {
            this->_weight_pool.resize(offset);
            return false;
        } // failed to insert into kw map, revert weight pool change

        this->_live_weights += n_weights;
    } // kw doesn't exist

    return true;
}

bool weight_table::update_keyword_weight(std::string_view keyword, core::category_id_t category_id,
                                         float delta_weight) {
    if (keyword.empty() || !this->_is_valid_category_id(category_id) || !std::isfinite(delta_weight))
    {
        return false;
    }

    const float current_weight = this->get_keyword_weight(keyword, category_id).value_or(0.0f);
    const float updated_weight = current_weight + delta_weight;
    if (!std::isfinite(updated_weight))
    {
        return false;
    }
    return this->set_keyword_weight(keyword, category_id, updated_weight);
}

bool weight_table::remove_keyword_weight(std::string_view keyword, core::category_id_t category_id) {
    if (keyword.empty() || !this->_is_valid_category_id(category_id))
    {
        return false;
    }

    keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta)
    {
        return false;
    }

    auto* slice = this->_weight_pool.data() + p_meta->weight_offset;
    for (capacity_t i = 0; i < p_meta->weight_count; i++)
    {
        if (slice[i].category_id == category_id)
        {
            slice[i] = slice[p_meta->weight_count - 1];
            p_meta->weight_count--;
            this->_live_weights--;
            if (p_meta->weight_count == 0)
            {
                this->_keyword_map.erase(keyword);
            } // kw has no weight any more, delete this kw from map
            this->_compact_pool_if_needed();
            return true;
        }
    }
    return false;
}

std::optional<word_boundary_hint> weight_table::get_keyword_boundary_hint(std::string_view keyword) const noexcept {
    if (keyword.empty())
    {
        return std::nullopt;
    }

    const keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta)
    {
        return std::nullopt;
    }
    return p_meta->boundary_hint;
}

bool weight_table::set_keyword_boundary_hint(std::string_view keyword, word_boundary_hint hint) noexcept {
    if (keyword.empty())
    {
        return false;
    }

    keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta)
    {
        return false;
    }
    if (p_meta->boundary_hint != hint)
    {
        p_meta->boundary_hint = hint;
        p_meta->boundary_flags = word_boundary::resolve_boundary_flags(keyword, hint);
    }

    return true;
}

bool weight_table::remove_keyword(std::string_view keyword) {
    if (keyword.empty())
    {
        return false;
    }

    const keyword_meta* p_meta = this->_keyword_map.get(keyword);
    if (!p_meta)
    {
        return false;
    }
    this->_live_weights -= p_meta->weight_count;
    this->_keyword_map.erase(keyword);
    this->_compact_pool_if_needed();
    return true;
}

bool weight_table::contains_keyword(std::string_view keyword) const noexcept {
    return this->_keyword_map.contains(keyword);
}

std::optional<float> weight_table::get_category_bias(core::category_id_t category_id) const noexcept {
    if (!this->_is_valid_category_id(category_id))
    {
        return std::nullopt;
    }
    return this->_category_bias[category_id];
}

bool weight_table::has_custom_bias(core::category_id_t category_id) const noexcept {
    return this->_is_valid_category_id(category_id) && this->_has_custom_bias[category_id] != 0;
}

bool weight_table::set_category_bias(core::category_id_t category_id, float bias) noexcept {
    if (!this->_is_valid_category_id(category_id) || !std::isfinite(bias))
    {
        return false;
    }
    this->_category_bias[category_id] = bias;
    this->_has_custom_bias[category_id] = 1;
    return true;
}

bool weight_table::reset_category_bias(core::category_id_t category_id) noexcept {
    if (!this->_is_valid_category_id(category_id))
    {
        return false;
    }
    this->_category_bias[category_id] = this->_default_bias;
    this->_has_custom_bias[category_id] = 0;
    return true;
}

void weight_table::reset_all_category_biases() noexcept {
    std::fill(this->_category_bias.begin(), this->_category_bias.end(), this->_default_bias);
    std::fill(this->_has_custom_bias.begin(), this->_has_custom_bias.end(), static_cast<uint8_t>(0));
    return;
}

float weight_table::get_default_bias() const noexcept { return this->_default_bias; }

bool weight_table::set_default_bias(float bias) noexcept {
    if (!std::isfinite(bias))
    {
        return false;
    }
    this->_default_bias = bias;
    for (std::size_t i = 0; i < this->_n_categories; i++)
    {
        if (this->_has_custom_bias[i] == 0)
        {
            this->_category_bias[i] = bias;
        }
    }
    return true;
}

void weight_table::reserve(std::size_t n_keywords, std::size_t n_weights) {
    this->_keyword_map.reserve(n_keywords);
    if (n_weights > 0)
    {
        this->_weight_pool.reserve(n_weights);
    }
    else if (n_keywords > 0)
    {
        this->_weight_pool.reserve(n_keywords * 2);
    }
    return;
}

void weight_table::clear() {
    this->_keyword_map.clear();
    this->_weight_pool.clear();
    this->_live_weights = 0;
    return;
}

std::size_t weight_table::keyword_count() const noexcept { return this->_keyword_map.size(); }

std::size_t weight_table::weight_count() const noexcept { return this->_live_weights; }

std::size_t weight_table::category_count() const noexcept { return this->_n_categories; }

bool weight_table::empty() const noexcept { return this->_keyword_map.empty(); }

std::unique_ptr<const weight_table_snapshot> weight_table::compile_snapshot(automaton_type automaton) const {
    if (this->_n_categories == 0)
    {
        return nullptr;
    } // no category in weight table

    auto p_snapshot = std::make_unique<weight_table_snapshot>();
    p_snapshot->category_bias = this->_category_bias;
    // copy category bias

    const auto entries = this->_keyword_map.entries();
    if (entries.empty())
    {
        return p_snapshot;
    } // no keyword

    p_snapshot->keywords.reserve(entries.size());
    p_snapshot->weights.reserve(this->_live_weights);

    std::vector<ac_automaton_interface<keyword_id_t>::pattern_data> patterns; // { pattern, kw_id }
    patterns.reserve(entries.size());

    for (std::size_t i = 0; i < entries.size(); i++)
    {
        const auto& this_kw_entry = entries[i];
        if (this_kw_entry.value.weight_count == 0)
        {
            continue;
        } // keyword have no weight

        const keyword_id_t kw_id = static_cast<keyword_id_t>(p_snapshot->keywords.size());
        const offset_t csr_offset = static_cast<offset_t>(p_snapshot->weights.size());
        const auto* weights_src = this->_weight_pool.data() + this_kw_entry.value.weight_offset;

        p_snapshot->weights.insert(p_snapshot->weights.end(), weights_src,
                                   weights_src + this_kw_entry.value.weight_count);
        p_snapshot->keywords.push_back(
            { csr_offset, this_kw_entry.value.weight_count, this_kw_entry.value.boundary_flags, 0 });
        patterns.push_back({ this_kw_entry.key, kw_id });
    } // update snapshot & patterns

    if (patterns.empty())
    {
        return p_snapshot;
    } // no keyword has weight

    if (automaton == automaton_type::DENSE_DFA)
    {
        p_snapshot->p_automaton = std::make_unique<dfa_ac_automaton<keyword_id_t, uint32_t>>();
    } // TODO: DENSE_DFA_U16, DENSE_DFA_U32, DENSE_DFA_U64, DENSE_DFA_AUTO
    else
    {
        p_snapshot->p_automaton = std::make_unique<da_ac_automaton<keyword_id_t>>();
    }
    // TODO: AUTO choose ac automaton

    if (!p_snapshot->p_automaton->compile(patterns, false))
    {
        return nullptr;
    }

    return p_snapshot;
} // weight_table::compile_snapshot

std::unique_ptr<weight_table> weight_table::clone() const {
    return std::unique_ptr<weight_table>(new weight_table(*this, clone_tag{}));
}

std::unique_ptr<weight_table> weight_table::clone_biases_only() const {
    return std::unique_ptr<weight_table>(new weight_table(*this, clone_biases_tag{}));
}

std::size_t weight_table::_dead_weights() const noexcept { return this->_weight_pool.size() - this->_live_weights; }

void weight_table::_compact_pool() {
    std::vector<category_weight> compacted;
    compacted.reserve(this->_live_weights);

    const auto entries = this->_keyword_map.entries();
    for (std::size_t i = 0; i < entries.size(); i++)
    {
        keyword_meta& meta = this->_keyword_map.value_at(i);
        const offset_t new_offset = static_cast<offset_t>(compacted.size());
        if (meta.weight_count > 0)
        {
            const auto* src = this->_weight_pool.data() + meta.weight_offset;
            compacted.insert(compacted.end(), src, src + meta.weight_count);
        }
        meta.weight_offset = new_offset;
        meta.weight_capacity = meta.weight_count;
    }

    this->_weight_pool.swap(compacted);
    return;
}

void weight_table::_compact_pool_if_needed() {
    const std::size_t n_dead = this->_dead_weights();
    if (n_dead > 1024 && n_dead * 2 >= this->_weight_pool.size())
    {
        this->_compact_pool();
    }
    return;
}

bool weight_table::_ensure_pool_space(std::size_t needed, bool no_compact) {
    if (needed > MAX_POOL_CAPACITY)
    {
        return false;
    } // need more than we can handle
    if (this->_weight_pool.size() <= MAX_POOL_CAPACITY - needed)
    {
        return true;
    } // there's still space available left
    if (this->_dead_weights() >= needed && !no_compact)
    {
        this->_compact_pool();
        return this->_weight_pool.size() <= MAX_POOL_CAPACITY - needed;
    } // no space available left, but there's more dead weights than we needed, compact pool
    return false;
    // well we hope this will never happen
}
