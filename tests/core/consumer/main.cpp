#include <origami/core/layouts.hpp>
int main() {
    return origami_layouts::kernels(origami_layouts::Orientation::TN).size() != 23
        || origami_layouts::kernels(origami_layouts::Orientation::NT).size() != 23;
}
