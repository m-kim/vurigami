#!/usr/bin/env python3
"""Check coverage scope selection for CMake presets and command-line options."""
import importlib.util
from pathlib import Path
import unittest

SPEC=importlib.util.spec_from_file_location('vurigami_coverage',Path(__file__).with_name('coverage.py'))
coverage=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)
CORE={'core/src/tn/model.cpp','core/src/nt/model.cpp'}
VULKAN={'backends/vulkan/src/vulkan.cpp','backends/vulkan/src/kernels.cpp'}
WEBGPU='backends/webgpu/src/webgpu.cpp'

class CoverageScopeTests(unittest.TestCase):
    def test_webgpu_preset_true_false(self):
        cache='VURIGAMI_BUILD_VULKAN:BOOL=FALSE\nVURIGAMI_BUILD_WEBGPU:BOOL=TRUE\n'
        self.assertEqual(coverage.expected_source_files(cache),CORE|{WEBGPU})

    def test_vulkan_preset_true_false(self):
        cache='VURIGAMI_BUILD_VULKAN:BOOL=TRUE\nVURIGAMI_BUILD_WEBGPU:BOOL=FALSE\n'
        self.assertEqual(coverage.expected_source_files(cache),CORE|VULKAN)

    def test_command_line_on_off(self):
        cache='VURIGAMI_BUILD_VULKAN:BOOL=OFF\nVURIGAMI_BUILD_WEBGPU:BOOL=ON\n'
        self.assertEqual(coverage.expected_source_files(cache),CORE|{WEBGPU})

    def test_combined_backends(self):
        cache='VURIGAMI_BUILD_VULKAN:BOOL=ON\nVURIGAMI_BUILD_WEBGPU:BOOL=TRUE\n'
        self.assertEqual(coverage.expected_source_files(cache),CORE|VULKAN|{WEBGPU})

    def test_disabled_and_absent_backends(self):
        self.assertEqual(coverage.expected_source_files(''),CORE)
        for value in ['','0','OFF','off','NO','FALSE','false','N','IGNORE','NOTFOUND','library-NOTFOUND']:
            with self.subTest(value=value):
                self.assertEqual(coverage.expected_source_files('VURIGAMI_BUILD_WEBGPU:BOOL='+value),CORE)

    def test_enabled_spellings(self):
        for value in ['ON','on','TRUE','true','YES','Y','1','2']:
            with self.subTest(value=value):
                self.assertEqual(coverage.expected_source_files('VURIGAMI_BUILD_WEBGPU:BOOL='+value),CORE|{WEBGPU})

    def test_comments_and_unrelated_values_do_not_enable_backends(self):
        cache='''# VURIGAMI_BUILD_WEBGPU:BOOL=ON
//VURIGAMI_BUILD_VULKAN:BOOL=ON
OTHER:STRING=VURIGAMI_BUILD_WEBGPU:BOOL=ON
PREFIX_VURIGAMI_BUILD_WEBGPU:BOOL=ON
VURIGAMI_BUILD_WEBGPU:BOOL=FALSE
'''
        self.assertEqual(coverage.expected_source_files(cache),CORE)

if __name__=='__main__':unittest.main(verbosity=2)
