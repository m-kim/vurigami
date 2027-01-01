#include <vurigami/core/layouts.hpp>
#include <vurigami/vulkan.hpp>
#include <vurigami/webgpu.hpp>
#include <iostream>

int main() {
    // Exercise both implementations in one process: catches overlapping public
    // symbols as well as missing transitive core/header/package dependencies.
    bool vulkan = false, webgpu = false;
    try { vurigami::query(VK_NULL_HANDLE, VK_NULL_HANDLE); }
    catch (const vurigami::Error& error) {
        vulkan = error.status == vurigami::Status::invalid_argument;
    }
    try { vurigami::webgpu::query(nullptr); }
    catch (const vurigami::webgpu::Error& error) {
        webgpu = error.status == vurigami::webgpu::Status::invalid_argument;
    }
    const auto tn = vurigami_layouts::kernels(vurigami_layouts::Orientation::TN);
    const auto nt = vurigami_layouts::kernels(vurigami_layouts::Orientation::NT);
    if (!vulkan || !webgpu || tn.size() != 23 || nt.size() != 23) return 1;
    std::cout << "PASS both GPU backends share one core in one process\n";
    return 0;
}
