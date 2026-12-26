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
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;
const RM=TM/(WM*16u); const RN=TN/(WN*16u);
const ASIZE=select(TM*(TK+8u),TK*(TM+8u),TRANSPOSE);
const BSIZE=select(TN*(TK+8u),TK*(TN+8u),TRANSPOSE);
var<workgroup> sa:array<f16,ASIZE>;
var<workgroup> sb:array<f16,BSIZE>;
@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) local:u32,@builtin(subgroup_id) subgroup:u32) {
 let gid=group.x; let L=p.K/TK; let T=(p.M/TM)*(p.N/TN); let W=T*L;
 var begin=select(W*gid/p.groups,gid*L,p.groups==T);
 let end=select(W*(gid+1u)/p.groups,(gid+1u)*L,p.groups==T);
 let wr=subgroup/WN; let wc=subgroup%WN;
 while(begin<end) {
  let tile=begin/L; let kb=begin%L; let ke=min(L,end-tile*L);
  let bm=(tile/(p.N/TN))*TM; let bn=(tile%(p.N/TN))*TN;
  var acc:array<subgroup_matrix_result<f32,16,16>,RM*RN>;
  for(var i=0u;i<RM*RN;i++){acc[i]=subgroup_matrix_result<f32,16,16>(0.0);}
  for(var bk=kb*TK;bk<ke*TK;bk+=TK) {
   workgroupBarrier();
   for(var i=0u;i<TM*TK/THREADS;i++) {
    let x=local+i*THREADS;
    if(TRANSPOSE){sa[(x/TM)*(TM+8u)+x%TM]=a[(bk+x/TM)*p.lda+bm+x%TM];}
    else {sa[(x/TK)*(TK+8u)+x%TK]=a[(bm+x/TK)*p.lda+bk+x%TK];}
   }
   for(var i=0u;i<TN*TK/THREADS;i++) {
    let x=local+i*THREADS;
    if(TRANSPOSE){sb[(x/TN)*(TN+8u)+x%TN]=b[(bk+x/TN)*p.ldb+bn+x%TN];}
    else {sb[(x/TK)*(TK+8u)+x%TK]=b[(bn+x/TK)*p.ldb+bk+x%TK];}
   }
   workgroupBarrier();
   for(var kk=0u;kk<TK;kk+=16u) {
    for(var i=0u;i<RM;i++) {
     let ao=select((wr*RM*16u+i*16u)*(TK+8u)+kk,kk*(TM+8u)+wr*RM*16u+i*16u,TRANSPOSE);
     let aa=subgroupMatrixLoad<subgroup_matrix_left<f16,16,16>>(&sa,ao,TRANSPOSE,select(TK+8u,TM+8u,TRANSPOSE));
     for(var j=0u;j<RN;j++) {
      let bo=select((wc*RN*16u+j*16u)*(TK+8u)+kk,kk*(TN+8u)+wc*RN*16u+j*16u,TRANSPOSE);
      let bb=subgroupMatrixLoad<subgroup_matrix_right<f16,16,16>>(&sb,bo,!TRANSPOSE,select(TK+8u,TN+8u,TRANSPOSE));
      acc[i*RN+j]=subgroupMatrixMultiplyAccumulate(aa,bb,acc[i*RN+j]);
     }
    }
   }
  }
  if(kb==0u && ke==L) {
   for(var i=0u;i<RM;i++){for(var j=0u;j<RN;j++) {
    subgroupMatrixStore(&c,(bm+wr*RM*16u+i*16u)*p.ldc+bn+wc*RN*16u+j*16u,acc[i*RN+j],false,p.ldc);
   }}
  }else {
   let first=((tile*L+1u)*p.groups-1u)/W;let slot=gid-first;
   for(var i=0u;i<RM;i++){for(var j=0u;j<RN;j++) {
    subgroupMatrixStore(&scratch,(tile*p.slots+slot)*TM*TN+(wr*RM*16u+i*16u)*TN+wc*RN*16u+j*16u,acc[i*RN+j],false,TN);
   }}
  }
  begin=tile*L+ke;
 }
}
