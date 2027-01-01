// Baseline WebGPU. TM/TN are row-major tile extents after swapping A and B.
// Each invocation owns four adjacent columns in four rows.
struct Shape { M:u32,N:u32,K:u32,lda:u32,ldb:u32,ldc:u32,tm:u32,tn:u32,tk:u32,mode:u32,parts:u32,groups:u32,slots:u32,pad0:u32,pad1:u32,pad2:u32 }
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;

// Internal A is public B, internal B is public A (C is transposed).
const ORIENTATION = INPUT_FORMAT & 3u;
const ROWS_FIRST = ORIENTATION == 1u || ORIENTATION == 3u;
const COLS_FIRST = ORIENTATION == 1u || ORIENTATION == 2u;
fn unpack_pair(bits:u32) -> vec2<f32> {
    if ((INPUT_FORMAT & 4u) == 0u) { return unpack2x16float(bits); }
    return bitcast<vec2<f32>>(vec2<u32>(bits << 16u, bits & 0xffff0000u));
}

const THREADS = TM*TN/16u;
var<workgroup> sa:array<f32,TM*16u>;
var<workgroup> sb:array<f32,TN*16u>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = lane/(TN/4u)*4u;
    let col = lane%(TN/4u)*4u;
    let steps = p.K/p.tk;
    let tiles = (p.M/TM)*(p.N/TN);
    let work = tiles*steps;
    var begin = select(work*group.x/p.groups, group.x*steps, p.groups==tiles);
    let end = select(work*(group.x+1u)/p.groups, (group.x+1u)*steps, p.groups==tiles);
    while (begin < end) {
        let tile = begin/steps;
        let lo = begin%steps;
        let hi = min(steps,end-tile*steps);
        let bm = tile/(p.N/TN)*TM;
        let bn = tile%(p.N/TN)*TN;
        var acc:array<vec4<f32>,4>;
        for (var k=lo*p.tk; k<hi*p.tk; k+=16u) {
            workgroupBarrier();
            // Read contiguous pairs along the physical minor axis. Stage both
            // layouts with the output dimension contiguous for the inner loop.
            for (var i=lane*2u; i<TM*16u; i+=THREADS*2u) {
                if (ROWS_FIRST) {
                    let v = unpack_pair(a[((k+i/TM)*p.lda+bm+i%TM)/2u]);
                    sa[i]=v.x; sa[i+1u]=v.y;
                } else {
                    let v = unpack_pair(a[((bm+i/16u)*p.lda+k+i%16u)/2u]);
                    let j = (i%16u)*TM+i/16u;
                    sa[j]=v.x; sa[j+TM]=v.y;
                }
            }
            for (var i=lane*2u; i<TN*16u; i+=THREADS*2u) {
                if (COLS_FIRST) {
                    let v = unpack_pair(b[((k+i/TN)*p.ldb+bn+i%TN)/2u]);
                    sb[i]=v.x; sb[i+1u]=v.y;
                } else {
                    let v = unpack_pair(b[((bn+i/16u)*p.ldb+k+i%16u)/2u]);
                    let j = (i%16u)*TN+i/16u;
                    sb[j]=v.x; sb[j+TN]=v.y;
                }
            }
            workgroupBarrier();
            // Overwrite every row on the first product of this segment, even
            // when the same workgroup just finished a different output tile.
            var q = 0u;
            if (k == lo*p.tk) {
                let v = vec4<f32>(sb[col],sb[col+1u],sb[col+2u],sb[col+3u]);
                acc[0] = sa[row]*v;
                acc[1] = sa[row+1u]*v;
                acc[2] = sa[row+2u]*v;
                acc[3] = sa[row+3u]*v;
                q = 1u;
            }
            for (; q<16u; q++) {
                let j = q*TN+col;
                let v = vec4<f32>(sb[j],sb[j+1u],sb[j+2u],sb[j+3u]);
                for (var r=0u; r<4u; r++) {
                    acc[r] += sa[q*TM+row+r]*v;
                }
            }
        }
        for (var r=0u; r<4u; r++) {
            for (var x=0u; x<4u; x++) {
                if (lo==0u && hi==steps) {
                    c[(bm+row+r)*p.ldc+bn+col+x] = acc[r][x];
                } else {
                    let first = ((tile*steps+1u)*p.groups-1u)/work;
                    let slot = group.x-first;
                    scratch[(tile*p.slots+slot)*TM*TN+(row+r)*TN+col+x] = acc[r][x];
                }
            }
        }
        begin = tile*steps+hi;
    }
}

// Independent whole-tile path. Each invocation reads its own inputs and
// writes the final result without workgroup barriers or a reduction pass.
fn store4(i:u32, v:vec4<f32>) {
    c[i]=v.x; c[i+1u]=v.y; c[i+2u]=v.z; c[i+3u]=v.w;
}

@compute @workgroup_size(THREADS)
fn direct(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = group.x/(p.N/TN)*TM + lane/(TN/4u)*4u;
    let col = group.x%(p.N/TN)*TN + lane%(TN/4u)*4u;
    var x0=vec4<f32>(0.0);
    var x1=vec4<f32>(0.0);
    var x2=vec4<f32>(0.0);
    var x3=vec4<f32>(0.0);
    for (var q=0u; q<p.K; q+=2u) {
        var u:vec4<f32>; var v:vec4<f32>; var s:vec4<f32>; var t:vec4<f32>;
        if (ROWS_FIRST) {
            let i=(q*p.lda+row)/2u;
            let ii=i+p.lda/2u;
            u=vec4<f32>(unpack_pair(a[i]),unpack_pair(a[i+1u]));
            s=vec4<f32>(unpack_pair(a[ii]),unpack_pair(a[ii+1u]));
        } else {
            let i=(row*p.lda+q)/2u;
            let da=p.lda/2u;
            let a0=unpack_pair(a[i]);
            let a1=unpack_pair(a[i+da]);
            let a2=unpack_pair(a[i+2u*da]);
            let a3=unpack_pair(a[i+3u*da]);
            u=vec4<f32>(a0.x,a1.x,a2.x,a3.x);
            s=vec4<f32>(a0.y,a1.y,a2.y,a3.y);
        }
        if (COLS_FIRST) {
            let j=(q*p.ldb+col)/2u;
            let jj=j+p.ldb/2u;
            v=vec4<f32>(unpack_pair(b[j]),unpack_pair(b[j+1u]));
            t=vec4<f32>(unpack_pair(b[jj]),unpack_pair(b[jj+1u]));
        } else {
            let j=(col*p.ldb+q)/2u;
            let db=p.ldb/2u;
            let b0=unpack_pair(b[j]);
            let b1=unpack_pair(b[j+db]);
            let b2=unpack_pair(b[j+2u*db]);
            let b3=unpack_pair(b[j+3u*db]);
            v=vec4<f32>(b0.x,b1.x,b2.x,b3.x);
            t=vec4<f32>(b0.y,b1.y,b2.y,b3.y);
        }
        x0=(x0+u.x*v)+s.x*t;
        x1=(x1+u.y*v)+s.y*t;
        x2=(x2+u.z*v)+s.z*t;
        x3=(x3+u.w*v)+s.w*t;
    }
    let out=row*p.ldc+col;
    store4(out,x0);
    store4(out+p.ldc,x1);
    store4(out+2u*p.ldc,x2);
    store4(out+3u*p.ldc,x3);
}
