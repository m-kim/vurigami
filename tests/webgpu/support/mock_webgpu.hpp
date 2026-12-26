#pragma once
#include "json.hpp"
#include <webgpu/webgpu.h>
namespace mock {
template<class T>T handle(uint64_t x){return reinterpret_cast<T>(uintptr_t(x));}
template<class T>uint64_t id(T x){return uint64_t(reinterpret_cast<uintptr_t>(x));}
void reset(const test::Json&);test::Json snapshot();
}
