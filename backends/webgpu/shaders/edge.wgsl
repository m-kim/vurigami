// SPDX-License-Identifier: MIT
// Guarded whole tiles. The shader computes the transposed product.
struct Shape { M:u32,N:u32,K:u32,lda:u32,ldb:u32,ldc:u32,tm:u32,tn:u32,tk:u32,mode:u32,parts:u32,groups:u32,slots:u32,pad0:u32,pad1:u32,pad2:u32 }
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;

const ORIENTATION = INPUT_FORMAT & 3u;
const ROWS_FIRST = ORIENTATION == 1u || ORIENTATION == 3u;
const COLS_FIRST = ORIENTATION == 1u || ORIENTATION == 2u;
const THREADS = TM*TN/16u;
var<workgroup> sa:array<f32,TM*16u>;
var<workgroup> sb:array<f32,TN*16u>;

fn element(word:u32, index:u32) -> f32 {
    if ((INPUT_FORMAT & 4u)==0u) { return unpack2x16float(word)[index & 1u]; }
    return bitcast<f32>(select(word << 16u, word & 0xffff0000u, (index & 1u)!=0u));
}
fn load_a(m:u32,k:u32) -> f32 {
    if (m>=p.M || k>=p.K) { return 0.0; }
    let at = select(m*p.lda+k,k*p.lda+m,ROWS_FIRST);
    return element(a[at/2u],at);
}
fn load_b(n:u32,k:u32) -> f32 {
    if (n>=p.N || k>=p.K) { return 0.0; }
    let at = select(n*p.ldb+k,k*p.ldb+n,COLS_FIRST);
    return element(b[at/2u],at);
}
fn store_row(m:u32,n:u32,v:vec4<f32>) {
    if (m>=p.M) { return; }
    for (var x=0u; x<4u; x++) {
        if (n+x<p.N) { c[m*p.ldc+n+x]=v[x]; }
    }
}

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = lane/(TN/4u)*4u;
    let col = lane%(TN/4u)*4u;
    let cols = (p.N-1u)/TN+1u;
    let tiles = ((p.M-1u)/TM+1u)*cols;
    let steps = (p.K-1u)/16u+1u;
    for (var tile=group.x; tile<tiles; tile+=p.groups) {
        let bm = tile/cols*TM;
        let bn = tile%cols*TN;
        var acc:array<vec4<f32>,4>;
        for (var r=0u; r<4u; r++) { acc[r]=vec4<f32>(0.0); }
        for (var step=0u; step<steps; step++) {
            workgroupBarrier();
            for (var i=lane; i<TM*16u; i+=THREADS) {
                let x=select(i/16u,i%TM,ROWS_FIRST);
                let q=select(i%16u,i/TM,ROWS_FIRST);
                sa[q*TM+x]=load_a(bm+x,step*16u+q);
            }
            for (var i=lane; i<TN*16u; i+=THREADS) {
                let x=select(i/16u,i%TN,COLS_FIRST);
                let q=select(i%16u,i/TN,COLS_FIRST);
                sb[q*TN+x]=load_b(bn+x,step*16u+q);
            }
            workgroupBarrier();
            for (var q=0u; q<16u; q++) {
                let j=q*TN+col;
                let v=vec4<f32>(sb[j],sb[j+1u],sb[j+2u],sb[j+3u]);
                for (var r=0u; r<4u; r++) { acc[r]+=sa[q*TM+row+r]*v; }
            }
        }
        for (var r=0u; r<4u; r++) { store_row(bm+row+r,bn+col,acc[r]); }
        if (tiles-tile<=p.groups) { break; }
    }
}

// The independent variant does not use workgroup memory or barriers.
@compute @workgroup_size(THREADS)
fn direct(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let cols = (p.N-1u)/TN+1u;
    let tiles = ((p.M-1u)/TM+1u)*cols;
    for (var tile=group.x; tile<tiles; tile+=p.groups) {
        let m=tile/cols*TM+lane/(TN/4u)*4u;
        let n=tile%cols*TN+lane%(TN/4u)*4u;
        if (m<p.M && n<p.N) {
            var acc:array<vec4<f32>,4>;
            for (var r=0u; r<4u; r++) { acc[r]=vec4<f32>(0.0); }
            for (var q=0u; q<p.K; q++) {
                let v=vec4<f32>(load_b(n,q),load_b(n+1u,q),load_b(n+2u,q),load_b(n+3u,q));
                for (var r=0u; r<4u; r++) { acc[r]+=load_a(m+r,q)*v; }
            }
            for (var r=0u; r<4u; r++) { store_row(m+r,n,acc[r]); }
        }
        if (tiles-tile<=p.groups) { break; }
    }
}
