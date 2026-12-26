#include <origami/core/layouts.hpp>
#include <origami/vulkan.hpp>
#include <origami/webgpu.hpp>
#include <iostream>

int main() {
    // Exercise both implementations in one process: catches overlapping public
    // symbols as well as missing transitive core/header/package dependencies.
    bool vulkan = false, webgpu = false;
    try { origami::query(VK_NULL_HANDLE, VK_NULL_HANDLE); }
    catch (const origami::Error& error) {
        vulkan = error.status == origami::Status::invalid_argument;
    }
    try { origami::webgpu::query(nullptr); }
    catch (const origami::webgpu::Error& error) {
        webgpu = error.status == origami::webgpu::Status::invalid_argument;
    }
    const auto tn = origami_layouts::kernels(origami_layouts::Orientation::TN);
    const auto nt = origami_layouts::kernels(origami_layouts::Orientation::NT);
    if (!vulkan || !webgpu || tn.size() != 23 || nt.size() != 23) return 1;
    std::cout << "PASS both GPU backends share one core in one process\n";
    return 0;
}
