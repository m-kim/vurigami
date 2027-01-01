#!/usr/bin/env python3
"""Create an isolated, patched copy; never modify the historical checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PIN='ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1'
HERE=Path(__file__).resolve().parent
LIB=HERE.parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();source=args.source.resolve();out=args.output.resolve()
    if out.exists():raise SystemExit('output already exists; choose a new isolated directory')
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if revision!=PIN:raise SystemExit(f'adapter requires {PIN}, got {revision}')
    def ignore(directory,names):
        return [n for n in names if n in ('.git','__pycache__') or (n.startswith('build') and (Path(directory)/n).is_dir())]
    shutil.copytree(source,out,ignore=ignore)
    cpp=out/'ggml/src/ggml-vulkan/ggml-vulkan.cpp'
    text=cpp.read_text();original=text
    def edit(before,after):
        nonlocal text
        if text.count(before)!=1:raise RuntimeError(f'patch anchor mismatch: {before[:80]}')
        text=text.replace(before,after)
    edit('#include "ggml-vulkan.h"','#include "ggml-vulkan.h"\n#ifdef GGML_VULKAN_VURIGAMI\n#include <vurigami/vulkan.hpp>\n#include <array>\n#include <cstdlib>\n#endif')
    edit('struct vk_device_struct {','''struct vk_device_struct {
#ifdef GGML_VULKAN_VURIGAMI
    std::unique_ptr<vurigami::Context> vurigami_context;
#endif''')
    edit('        device.destroy();','''#ifdef GGML_VULKAN_VURIGAMI
        vurigami_context.reset();
#endif
        device.destroy();''')
    edit('struct ggml_backend_vk_context {','''struct ggml_backend_vk_context {
#ifdef GGML_VULKAN_VURIGAMI
    std::map<std::array<uint32_t,3>,vurigami::Plan> vurigami_plans;
    std::vector<vurigami::Invocation> vurigami_invocations;
#endif''')
    edit('        device->device = device->physical_device.createDevice(device_create_info);','''        device->device = device->physical_device.createDevice(device_create_info);
#ifdef GGML_VULKAN_VURIGAMI
        if (const char* enabled = std::getenv("GGML_VK_VURIGAMI")) {
            const auto caps = vurigami::query(VkInstance(vk_instance.instance), VkPhysicalDevice(device->physical_device));
            if (std::string(enabled) == "1" && caps.supported) {
                const bool matrix = caps.matrix_size != 4 && !caps.requires_subgroup_size_control &&
                    device->coopmat_support &&
                    vk12_features.shaderFloat16 && vk11_features.storageBuffer16BitAccess &&
                    vk12_features.vulkanMemoryModel && vk12_features.vulkanMemoryModelDeviceScope && device->subgroup_require_full_support;
                device->vurigami_context = std::make_unique<vurigami::Context>(vurigami::AttachInfo{
                    VkInstance(vk_instance.instance),VkPhysicalDevice(device->physical_device),VkDevice(device->device),
                    {matrix,matrix,matrix,matrix,matrix,matrix},VK_NULL_HANDLE});
                std::cerr << "vurigami-vulkan: attached matrix size " << (matrix ? caps.matrix_size : 4) << "\\n";
            }
        }
#endif''')
    anchor='static void ggml_vk_mul_mat_q_f16(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool dryrun = false) {'
    edit(anchor,'#ifdef GGML_VULKAN_VURIGAMI\n#include "vurigami_adapter.inc"\n#endif\n\n'+anchor)
    anchor='    VK_LOG_DEBUG("ggml_vk_mul_mat(" << src0 << ", " << src1 << ", " << dst << ")");'
    edit(anchor,anchor+'''\n#ifdef GGML_VULKAN_VURIGAMI
    if (ggml_vk_vurigami_mul_mat(ctx,subctx,src0,src1,dst,dryrun)) return;
#endif''')
    anchor='    VK_LOG_DEBUG("ggml_vk_graph_cleanup()");'
    edit(anchor,anchor+'''\n#ifdef GGML_VULKAN_VURIGAMI
    // The final graph submission has completed before this cleanup runs.
    ctx->vurigami_invocations.clear();
#endif''')
    anchor='    ggml_vk_graph_cleanup(ctx);\n\n    ggml_vk_destroy_buffer(ctx->prealloc_x);'
    edit(anchor,'''    ggml_vk_graph_cleanup(ctx);
#ifdef GGML_VULKAN_VURIGAMI
    ctx->vurigami_plans.clear();
#endif

    ggml_vk_destroy_buffer(ctx->prealloc_x);''')
    cpp.write_text(text)
    shutil.copyfile(HERE/'vurigami_adapter.inc',cpp.parent/'vurigami_adapter.inc')
    cmake=cpp.parent/'CMakeLists.txt'
    cmake.write_text(cmake.read_text()+'''
option(GGML_VULKAN_VURIGAMI "Use installed Vurigami Vulkan library for supported dense GEMMs" OFF)
if(GGML_VULKAN_VURIGAMI)
    find_package(Vurigami CONFIG REQUIRED COMPONENTS Vulkan)
    target_link_libraries(ggml-vulkan PRIVATE Vurigami::Vulkan)
    target_compile_definitions(ggml-vulkan PRIVATE GGML_VULKAN_VURIGAMI=1)
endif()
''')
    # Standalone graph test links the actual patched ggml Vulkan backend.
    shutil.copyfile(HERE/'graph_test.cpp',out/'vurigami_graph_test.cpp')
    with (out/'CMakeLists.txt').open('a') as f:f.write('''
if(GGML_VULKAN_VURIGAMI)
    add_executable(vurigami_ggml_graph_test vurigami_graph_test.cpp)
    target_link_libraries(vurigami_ggml_graph_test PRIVATE ggml ggml-vulkan)
endif()
''')
    import difflib
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='a/ggml/src/ggml-vulkan/ggml-vulkan.cpp',tofile='b/ggml/src/ggml-vulkan/ggml-vulkan.cpp'))
    (out/'vurigami-vulkan.patch').write_text(patch)
    (out/'vurigami-adapter-provenance.json').write_text(json.dumps({'upstream_commit':PIN,'source':str(source),'library':str(LIB),
        'original_cpp_sha256':hashlib.sha256(original.encode()).hexdigest(),'patched_cpp_sha256':hashlib.sha256(text.encode()).hexdigest()},indent=2)+'\n')
    print(out)

if __name__=='__main__':main()
