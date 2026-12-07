#pragma once

#ifndef RENA_CORE_COMMON_HASHMAP_H
#define RENA_CORE_COMMON_HASHMAP_H

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "rena/core/common/span.h"

namespace rena::core::common {

    template<typename Tkey, typename Tvalue, typename Tindex = uint32_t, typename Hash = std::hash<Tkey>>
    class hashmap {
            static_assert(std::is_unsigned_v<Tindex> && !std::is_same_v<Tindex, bool> && sizeof(Tindex) <= 8,
                          "Tindex must be an unsigned integer type");

        public:
            // clang-format off

            struct entry {
                Tkey key;
                Tvalue value;
            }; // struct entry

            // clang-format on

            using const_iterator = typename std::vector<entry>::const_iterator;
            using lookup_key_t =
                std::conditional_t<std::is_same_v<Tkey, std::string> && std::is_same_v<Hash, std::hash<std::string>>,
                                   std::string_view, const Tkey&>;

            static constexpr Tindex MAX_CAPACITY = std::numeric_limits<Tindex>::max();

        public:
            explicit hashmap(std::size_t init_capacity = 16)
                : _buckets(this->_calc_bucket_size(init_capacity)) {
                this->_entries.reserve(init_capacity);
            }

            template<typename K = Tkey,
                     std::enable_if_t<
                         std::is_constructible_v<Tkey, K&&> && std::is_convertible_v<const K&, lookup_key_t>, int> = 0>
            bool insert(K&& key, Tvalue value, bool allow_overwrite = true) {
                lookup_key_t probe_key = key;
                uint64_t hash = this->_hash_key(probe_key);
                Tindex fp = this->_calc_fingerprint(hash);
                std::size_t mask = this->_buckets.size() - 1;
                std::size_t bucket_index = static_cast<std::size_t>(hash) & mask;

                while (this->_buckets[bucket_index].fingerprint != 0)
                {
                    const bucket& this_bucket = this->_buckets[bucket_index];
                    if (this_bucket.fingerprint == fp)
                    {
                        entry& this_entry = this->_entries[this_bucket.entry_index];
                        if (this_entry.key == probe_key)
                        {
                            if (!allow_overwrite)
                            {
                                return false;
                            } // same key found but doesn't allow overwrite
                            this_entry.value = std::move(value);
                            return true;
                        } // same key found, write new value
                    }
                    bucket_index = (bucket_index + 1) & mask;
                } // find if same key exists

                if (this->_entries.size() >= MAX_CAPACITY)
                {
                    return false;
                } // max capacity reached

                if ((this->_entries.size() + 1) * 10 > this->_buckets.size() * 7)
                {
                    this->_rehash(this->_buckets.size() * 2);
                    mask = this->_buckets.size() - 1;
                    bucket_index = static_cast<std::size_t>(hash) & mask;
                    while (this->_buckets[bucket_index].fingerprint != 0)
                    {
                        bucket_index = (bucket_index + 1) & mask;
                    }
                } // load factor > 0.7

                Tindex entry_index = static_cast<Tindex>(this->_entries.size());
                this->_entries.push_back({ Tkey(std::forward<K>(key)), std::move(value) });
                this->_buckets[bucket_index] = { fp, entry_index };
                // new key, insert

                return true;
            }

            bool erase(lookup_key_t key) {
                if (this->_entries.empty())
                {
                    return false;
                }

                uint64_t hash = this->_hash_key(key);
                Tindex fp = this->_calc_fingerprint(hash);
                std::size_t mask = this->_buckets.size() - 1;
                std::size_t bucket_hole = static_cast<std::size_t>(hash) & mask;

                while (this->_buckets[bucket_hole].fingerprint != 0)
                {
                    if (this->_buckets[bucket_hole].fingerprint == fp &&
                        this->_entries[this->_buckets[bucket_hole].entry_index].key == key)
                    {
                        break;
                    } // key found in entries
                    bucket_hole = (bucket_hole + 1) & mask;
                }
                if (this->_buckets[bucket_hole].fingerprint == 0)
                {
                    return false;
                } // empty bucket

                Tindex erased_entry_index = this->_buckets[bucket_hole].entry_index;

                std::size_t current_bucket_index = (bucket_hole + 1) & mask;
                while (this->_buckets[current_bucket_index].fingerprint != 0)
                {
                    const bucket& this_bucket = this->_buckets[current_bucket_index];
                    const entry& this_entry = this->_entries[this_bucket.entry_index];
                    std::size_t this_entry_ideal_bucket_index =
                        static_cast<std::size_t>(this->_hash_key(this_entry.key)) & mask;
                    if (((bucket_hole - this_entry_ideal_bucket_index) & mask) <
                        ((current_bucket_index - this_entry_ideal_bucket_index) & mask))
                    {
                        this->_buckets[bucket_hole] = this_bucket;
                        bucket_hole = current_bucket_index;
                    }
                    current_bucket_index = (current_bucket_index + 1) & mask;
                }
                this->_buckets[bucket_hole] = {};
                // backward-shift deletion in buckets

                Tindex last_entry_index = static_cast<Tindex>(this->_entries.size() - 1);
                if (erased_entry_index != last_entry_index)
                {
                    this->_entries[erased_entry_index] = std::move(this->_entries.back());
                    uint64_t moved_hash = this->_hash_key(this->_entries[erased_entry_index].key);
                    std::size_t moved_bucket_index = static_cast<std::size_t>(moved_hash) & mask;
                    while (true)
                    {
                        assert(this->_buckets[moved_bucket_index].fingerprint != 0);
                        if (this->_buckets[moved_bucket_index].entry_index == last_entry_index)
                        {
                            break;
                        }
                        moved_bucket_index = (moved_bucket_index + 1) & mask;
                    }
                    this->_buckets[moved_bucket_index].entry_index = erased_entry_index;
                }
                this->_entries.pop_back();
                // swap-with-last removal in entries

                return true;
            }

            void clear() {
                if (this->_entries.empty())
                {
                    return;
                }
                this->_entries.clear();
                std::fill(this->_buckets.begin(), this->_buckets.end(), bucket{});
                return;
            }

            bool contains(lookup_key_t key) const { return this->_find_entry_index(key) != MAX_CAPACITY; }

            const Tvalue* get(lookup_key_t key) const {
                Tindex entry_index = this->_find_entry_index(key);
                if (entry_index == MAX_CAPACITY)
                {
                    return nullptr;
                }
                return &this->_entries[entry_index].value;
            }

            Tvalue* get(lookup_key_t key) { return const_cast<Tvalue*>(static_cast<const hashmap*>(this)->get(key)); }

            Tvalue& value_at(std::size_t index) noexcept { return this->_entries[index].value; }
            const Tvalue& value_at(std::size_t index) const noexcept { return this->_entries[index].value; }

            void reserve(std::size_t capacity) {
                this->_entries.reserve(capacity);
                // vector only resizes when .capacity() < n
                std::size_t needed_bucket_size = this->_calc_bucket_size(capacity);
                if (needed_bucket_size > this->_buckets.size())
                {
                    this->_rehash(needed_bucket_size);
                }
                return;
            }

            std::size_t size() const noexcept { return this->_entries.size(); }

            bool empty() const noexcept { return this->_entries.empty(); }

            span<entry> entries() const noexcept { return this->_entries; }

            const_iterator begin() const noexcept { return this->_entries.cbegin(); }
            const_iterator end() const noexcept { return this->_entries.cend(); }
            const_iterator cbegin() const noexcept { return this->_entries.cbegin(); }
            const_iterator cend() const noexcept { return this->_entries.cend(); }

        private:
            // clang-format off

            struct bucket {
                Tindex fingerprint = 0; // 0 for empty, LSB = 1 when not empty
                Tindex entry_index = 0;
            }; // struct bucket

            // clang-format on

        private:
            uint64_t _hash_key(lookup_key_t key) const {
                uint64_t x;

                if constexpr (std::is_same_v<Tkey, std::string> && std::is_same_v<Hash, std::hash<std::string>>)
                {
                    x = static_cast<uint64_t>(std::hash<std::string_view>{}(key));
                } // string / string_view heterogeneous hash
                else if constexpr (std::is_same_v<Hash, std::hash<Tkey>>)
                {
                    if constexpr (std::is_integral_v<Tkey> || std::is_enum_v<Tkey>)
                    {
                        x = static_cast<uint64_t>(key);
                    } // integer / enum
                    else if constexpr (std::is_pointer_v<Tkey>)
                    {
                        x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key));
                    } // pointer
                    else
                    {
                        x = static_cast<uint64_t>(this->_hasher(key));
                    } // not integer / enum / pointer, do hash
                }
                else
                {
                    x = static_cast<uint64_t>(this->_hasher(key));
                } // custom hasher, do hash

                x ^= x >> 30;
                x *= 0xbf58476d1ce4e5b9ULL;
                x ^= x >> 27;
                x *= 0x94d049bb133111ebULL;
                x ^= x >> 31;
                // Stafford Mix13

                return x;
            }

            static Tindex _calc_fingerprint(uint64_t hash) {
                constexpr std::size_t shift = (sizeof(Tindex) < 8) ? (64 - sizeof(Tindex) * 8) : 0;
                return static_cast<Tindex>((hash >> shift) | 1ULL);
            }

            static std::size_t _next_pow2(std::size_t n) {
                std::size_t x = 8;
                while (x < n && x <= (std::numeric_limits<std::size_t>::max() >> 1))
                {
                    x <<= 1;
                }
                return x;
            }

            static std::size_t _calc_bucket_size(std::size_t entry_capacity) {
                constexpr std::size_t max_safe = (std::numeric_limits<std::size_t>::max() - 6) / 10;
                std::size_t min_buckets = (entry_capacity <= max_safe) ? ((entry_capacity * 10 + 6) / 7)
                                                                       : std::numeric_limits<std::size_t>::max();
                return _next_pow2(min_buckets);
            }

            Tindex _find_entry_index(lookup_key_t key) const {
                if (this->_entries.empty())
                {
                    return MAX_CAPACITY;
                }

                uint64_t hash = this->_hash_key(key);
                Tindex fp = this->_calc_fingerprint(hash);
                std::size_t mask = this->_buckets.size() - 1;
                std::size_t bucket_index = static_cast<std::size_t>(hash) & mask;

                while (this->_buckets[bucket_index].fingerprint != 0)
                {
                    if (this->_buckets[bucket_index].fingerprint == fp &&
                        this->_entries[this->_buckets[bucket_index].entry_index].key == key)
                    {
                        return this->_buckets[bucket_index].entry_index;
                    }
                    bucket_index = (bucket_index + 1) & mask;
                }

                return MAX_CAPACITY; // is never a valid entry index
            }

            void _rehash(std::size_t new_bucket_count) {
                this->_buckets.assign(new_bucket_count, bucket{});
                std::size_t mask = new_bucket_count - 1;
                for (std::size_t i = 0; i < this->_entries.size(); i++)
                {
                    uint64_t hash = this->_hash_key(this->_entries[i].key);
                    Tindex fp = this->_calc_fingerprint(hash);
                    std::size_t bucket_index = static_cast<std::size_t>(hash) & mask;
                    while (this->_buckets[bucket_index].fingerprint != 0)
                    {
                        bucket_index = (bucket_index + 1) & mask;
                    } // bucket not empty
                    this->_buckets[bucket_index] = { fp, static_cast<Tindex>(i) };
                }
                return;
            }

            std::vector<bucket> _buckets;
            std::vector<entry> _entries;
            Hash _hasher = {};
    }; // class hashmap

} // namespace rena::core::common

#endif // RENA_CORE_COMMON_HASHMAP_H
