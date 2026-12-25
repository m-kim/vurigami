#pragma once
#include "json.hpp"
#include <vulkan/vulkan.h>
#include <type_traits>
namespace mock {
using test::Json;
template<class T>T handle(uint64_t x){if constexpr(std::is_pointer_v<T>)return reinterpret_cast<T>(uintptr_t(x));else return static_cast<T>(x);}
template<class T>uint64_t id(T x){if constexpr(std::is_pointer_v<T>)return uint64_t(reinterpret_cast<uintptr_t>(x));else return uint64_t(x);}
void reset(const Json& configuration=Json::Object{});
Json snapshot();
void clear_events();
}
