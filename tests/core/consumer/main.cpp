#include <vurigami/core/layouts.hpp>
int main() {
    return vurigami_layouts::kernels(vurigami_layouts::Orientation::TN).size() != 23
        || vurigami_layouts::kernels(vurigami_layouts::Orientation::NT).size() != 23;
}
