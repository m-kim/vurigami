#include <vurigami/webgpu.hpp>
#include <iostream>
int main() {
    const vurigami::webgpu::Capabilities caps{};
    if (caps.subgroup_matrix) return 1;
    try {
        vurigami::webgpu::query(nullptr);
    } catch (const vurigami::webgpu::Error& e) {
        if (e.status == vurigami::webgpu::Status::invalid_argument) {
            std::cout << "PASS installed C++ WebGPU consumer\n";
            return 0;
        }
    }
    return 1;
}
