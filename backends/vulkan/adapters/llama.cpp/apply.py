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
    edit('#include "ggml-vulkan.h"','#include "ggml-vulkan.h"\n#ifdef GGML_VULKAN_ORIGAMI\n#include <origami/vulkan.hpp>\n#include <array>\n#include <cstdlib>\n#endif')
    edit('struct vk_device_struct {','''struct vk_device_struct {
#ifdef GGML_VULKAN_ORIGAMI
    std::unique_ptr<origami::Context> origami_context;
#endif''')
    edit('        device.destroy();','''#ifdef GGML_VULKAN_ORIGAMI
        origami_context.reset();
#endif
        device.destroy();''')
    edit('struct ggml_backend_vk_context {','''struct ggml_backend_vk_context {
#ifdef GGML_VULKAN_ORIGAMI
    std::map<std::array<uint32_t,3>,origami::Plan> origami_plans;
    std::vector<origami::Invocation> origami_invocations;
#endif''')
    edit('        device->device = device->physical_device.createDevice(device_create_info);','''        device->device = device->physical_device.createDevice(device_create_info);
#ifdef GGML_VULKAN_ORIGAMI
        if (const char* enabled = std::getenv("GGML_VK_ORIGAMI")) {
            const auto caps = origami::query(VkInstance(vk_instance.instance), VkPhysicalDevice(device->physical_device));
            if (std::string(enabled) == "1" && caps.supported) {
                const bool matrix = caps.matrix_size != 4 && !caps.requires_subgroup_size_control &&
                    device->coopmat_support &&
                    vk12_features.shaderFloat16 && vk11_features.storageBuffer16BitAccess &&
                    vk12_features.vulkanMemoryModel && vk12_features.vulkanMemoryModelDeviceScope && device->subgroup_require_full_support;
                device->origami_context = std::make_unique<origami::Context>(origami::AttachInfo{
                    VkInstance(vk_instance.instance),VkPhysicalDevice(device->physical_device),VkDevice(device->device),
                    {matrix,matrix,matrix,matrix,matrix,matrix},VK_NULL_HANDLE});
                std::cerr << "origami-vulkan: attached matrix size " << (matrix ? caps.matrix_size : 4) << "\\n";
            }
        }
#endif''')
    anchor='static void ggml_vk_mul_mat_q_f16(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool dryrun = false) {'
    edit(anchor,'#ifdef GGML_VULKAN_ORIGAMI\n#include "origami_adapter.inc"\n#endif\n\n'+anchor)
    anchor='    VK_LOG_DEBUG("ggml_vk_mul_mat(" << src0 << ", " << src1 << ", " << dst << ")");'
    edit(anchor,anchor+'''\n#ifdef GGML_VULKAN_ORIGAMI
    if (ggml_vk_origami_mul_mat(ctx,subctx,src0,src1,dst,dryrun)) return;
#endif''')
    anchor='    VK_LOG_DEBUG("ggml_vk_graph_cleanup()");'
    edit(anchor,anchor+'''\n#ifdef GGML_VULKAN_ORIGAMI
    // The final graph submission has completed before this cleanup runs.
    ctx->origami_invocations.clear();
#endif''')
    anchor='    ggml_vk_graph_cleanup(ctx);\n\n    ggml_vk_destroy_buffer(ctx->prealloc_x);'
    edit(anchor,'''    ggml_vk_graph_cleanup(ctx);
#ifdef GGML_VULKAN_ORIGAMI
    ctx->origami_plans.clear();
#endif

    ggml_vk_destroy_buffer(ctx->prealloc_x);''')
    cpp.write_text(text)
    shutil.copyfile(HERE/'origami_adapter.inc',cpp.parent/'origami_adapter.inc')
    cmake=cpp.parent/'CMakeLists.txt'
    cmake.write_text(cmake.read_text()+'''
option(GGML_VULKAN_ORIGAMI "Use installed Origami Vulkan library for supported dense GEMMs" OFF)
if(GGML_VULKAN_ORIGAMI)
    find_package(OrigamiVulkan CONFIG REQUIRED)
    target_link_libraries(ggml-vulkan PRIVATE Origami::Vulkan)
    target_compile_definitions(ggml-vulkan PRIVATE GGML_VULKAN_ORIGAMI=1)
endif()
''')
    # Standalone graph test links the actual patched ggml Vulkan backend.
    shutil.copyfile(HERE/'graph_test.cpp',out/'origami_graph_test.cpp')
    with (out/'CMakeLists.txt').open('a') as f:f.write('''
if(GGML_VULKAN_ORIGAMI)
    add_executable(origami_ggml_graph_test origami_graph_test.cpp)
    target_link_libraries(origami_ggml_graph_test PRIVATE ggml ggml-vulkan)
endif()
''')
    import difflib
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='a/ggml/src/ggml-vulkan/ggml-vulkan.cpp',tofile='b/ggml/src/ggml-vulkan/ggml-vulkan.cpp'))
    (out/'origami-vulkan.patch').write_text(patch)
    (out/'origami-adapter-provenance.json').write_text(json.dumps({'upstream_commit':PIN,'source':str(source),'library':str(LIB),
        'original_cpp_sha256':hashlib.sha256(original.encode()).hexdigest(),'patched_cpp_sha256':hashlib.sha256(text.encode()).hexdigest()},indent=2)+'\n')
    print(out)

if __name__=='__main__':main()
