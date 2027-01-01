/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
// MIT; scheduling and staging ported from Vurigami's NVIDIA-derived shaders.
// See LICENSE.NVIDIA. TM/TN/TK/WM/WN/THREADS/TRANSPOSE are generated const values.
struct Shape { M:u32,N:u32,K:u32,lda:u32,ldb:u32,ldc:u32,tm:u32,tn:u32,tk:u32,mode:u32,parts:u32,groups:u32,slots:u32,pad0:u32,pad1:u32,pad2:u32 }
// Eight FP16 values per vector; subgroup matrix loads reinterpret packed bits.
@group(0) @binding(0) var<storage,read> a:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read> b:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;
// Fragment counts are specialized for the selected matrix size in shader_source.hpp.
const ASIZE=select(TM*(TK+8u),TK*(TM+8u),TRANSPOSE);
const BSIZE=select(TN*(TK+8u),TK*(TN+8u),TRANSPOSE);
var<workgroup> sa:array<vec4<u32>,ASIZE/8u>;
var<workgroup> sb:array<vec4<u32>,BSIZE/8u>;
@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) local:u32,@builtin(subgroup_id) subgroup:u32) {
 let gid=group.x; let L=p.K/TK; let T=(p.M/TM)*(p.N/TN); let W=T*L;
 var begin=select(W*gid/p.groups,gid*L,p.groups==T);
 let end=select(W*(gid+1u)/p.groups,(gid+1u)*L,p.groups==T);
 // Make the fixed subgroup grid explicit to Tint's bounds analysis. The
 // modulo is redundant for the enabled fixed 32-lane subgroup configuration.
 let wr=(subgroup/WN)%WM; let wc=subgroup%WN;
 while(begin<end) {
  let tile=begin/L; let kb=begin%L; let ke=min(L,end-tile*L);
  let bm=(tile/(p.N/TN))*TM; let bn=(tile%(p.N/TN))*TN;
  // VURIGAMI_ACCUMULATORS
  // VURIGAMI_PREFETCH_INITIAL
  for(var bk=kb*TK;bk<ke*TK;bk+=TK) {
   workgroupBarrier();
   // VURIGAMI_STAGE
   workgroupBarrier();
   if(bk+TK<ke*TK){
    // VURIGAMI_PREFETCH_NEXT
   }
   // VURIGAMI_FRAGMENTS
  }
  if(kb==0u && ke==L) {
   // VURIGAMI_OUTPUT
  }else {
   let first=((tile*L+1u)*p.groups-1u)/W;let slot=gid-first;
   // VURIGAMI_SCRATCH
  }
  begin=tile*L+ke;
 }
}
