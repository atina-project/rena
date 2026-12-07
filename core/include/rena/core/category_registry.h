#pragma once

#ifndef RENA_CORE_CATEGORY_REGISTRY_H
#define RENA_CORE_CATEGORY_REGISTRY_H

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include "rena/core/common/hashmap.h"
#include "rena/core/common/span.h"
#include "rena/core/macros.h"
#include "rena/core/types.h"

namespace rena::core {

    class category_registry {
        public:
            static std::shared_ptr<category_registry> create(std::vector<category> category_list);

        public:
            ~category_registry() = default;
            RENA_DISABLE_COPY_CONSTRUCTOR(category_registry);
            RENA_DISABLE_MOVE_CONSTRUCTOR(category_registry);

            const category* get_category(category_id_t id) const noexcept;
            const category* get_category(std::string_view name) const noexcept;
            common::span<category> get_category_list() const noexcept;
            category_id_t find_id(std::string_view name) const noexcept;

            bool contains(category_id_t id) const noexcept;
            bool contains(std::string_view name) const noexcept;

            bool empty() const noexcept;
            std::size_t size() const noexcept;

        private:
            explicit category_registry(std::size_t size)
                : _category_name_map(size) {}

            std::vector<category> _category_list;
            common::hashmap<std::string_view, category_id_t, category_id_t> _category_name_map; // name -> index
    }; // class category_registry

} // namespace rena::core

#endif // RENA_CORE_CATEGORY_REGISTRY_H
