#include <origami/webgpu.hpp>
#include <iostream>
int main() {
    const origami::webgpu::Capabilities caps{};
    if (caps.subgroup_matrix) return 1;
    try {
        origami::webgpu::query(nullptr);
    } catch (const origami::webgpu::Error& e) {
        if (e.status == origami::webgpu::Status::invalid_argument) {
            std::cout << "PASS installed C++ WebGPU consumer\n";
            return 0;
        }
    }
    return 1;
}
