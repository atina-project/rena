#include "rena/core/category_registry.h"

using namespace rena::core;

std::shared_ptr<category_registry> category_registry::create(std::vector<category> category_list) {
    if (category_list.size() >= category::INVALID_CATEGORY_ID)
    {
        return nullptr;
    } // too many categories

    std::shared_ptr<category_registry> p_instance(new category_registry(category_list.size()));
    p_instance->_category_list.swap(category_list);
    p_instance->_category_list.shrink_to_fit();
    for (category_id_t i = 0; i < p_instance->_category_list.size(); i++)
    {
        category& this_category = p_instance->_category_list[i];
        if (this_category.name.empty())
        {
            return nullptr;
        } // empty category name
        if (!p_instance->_category_name_map.insert(this_category.name, i, false))
        {
            return nullptr;
        } // failed to insert, reached capacity or same category name exists
    }
    return p_instance;
}

const category* category_registry::get_category(category_id_t id) const noexcept {
    if (id >= this->_category_list.size())
    {
        return nullptr;
    } // no such id
    return &this->_category_list[id];
}

const category* category_registry::get_category(std::string_view name) const noexcept {
    const category_id_t* p_category_id = this->_category_name_map.get(name);
    if (!p_category_id)
    {
        return nullptr;
    } // no such name
    return &this->_category_list[*p_category_id];
}

common::span<category> category_registry::get_category_list() const noexcept { return this->_category_list; }

category_id_t category_registry::find_id(std::string_view name) const noexcept {
    const category_id_t* p_category_id = this->_category_name_map.get(name);
    if (!p_category_id)
    {
        return category::INVALID_CATEGORY_ID;
    } // no such name
    return *p_category_id;
}

bool category_registry::contains(category_id_t id) const noexcept { return id < this->_category_list.size(); }

bool category_registry::contains(std::string_view name) const noexcept {
    return this->_category_name_map.contains(name);
}

bool category_registry::empty() const noexcept { return this->_category_list.empty(); }

std::size_t category_registry::size() const noexcept { return this->_category_list.size(); }
