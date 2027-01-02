#pragma once
#include <cstdint>

namespace vurigami_layouts {
// Column-major C = op(A) * op(B). Keep TN/NT values stable for existing callers.
enum class Orientation { TN=0, NT=1, NN=2, TT=3 };
enum class InputType { FP16, BF16 };

constexpr const char* name(Orientation o) {
    switch (o) {
    case Orientation::TN: return "TN";
    case Orientation::NT: return "NT";
    case Orientation::NN: return "NN";
    case Orientation::TT: return "TT";
    }
    return nullptr;
}
constexpr bool cooperative(Orientation o, InputType t) {
    return t == InputType::FP16 && (o == Orientation::TN || o == Orientation::NT);
}

struct Problem {
    unsigned m,n,k,lda,ldb,ldc;
    Orientation orientation;
    InputType input_type = InputType::FP16;

    bool trans_a() const { return orientation == Orientation::TN || orientation == Orientation::TT; }
    bool trans_b() const { return orientation == Orientation::NT || orientation == Orientation::TT; }
    bool valid_strides() const {
        return lda >= (trans_a() ? k : m) && ldb >= (trans_b() ? n : k) && ldc >= m;
    }
    std::uint64_t a_elements() const { return std::uint64_t(trans_a() ? m : k)*lda; }
    std::uint64_t b_elements() const { return std::uint64_t(trans_b() ? k : n)*ldb; }
    std::uint64_t c_elements() const { return std::uint64_t(n)*ldc; }
    // Inputs are addressed as pairs of 16-bit elements in a 32-bit storage word.
    std::uint64_t a_bytes() const { return ((a_elements()+1)/2)*4; }
    std::uint64_t b_bytes() const { return ((b_elements()+1)/2)*4; }
    bool fits_index() const {
        return a_elements() <= UINT32_MAX && b_elements() <= UINT32_MAX && c_elements() <= UINT32_MAX;
    }
    bool valid_format() const {
        return name(orientation) && (input_type == InputType::FP16 || input_type == InputType::BF16);
    }
    // Keep the old TN/NT specialization values 0/1. Bits 0-1 encode the
    // public layout. Bit 2 selects packed BF16 instead of packed FP16.
    unsigned portable_format() const {
        return unsigned(orientation) | (unsigned(input_type == InputType::BF16) << 2);
    }
};
}
