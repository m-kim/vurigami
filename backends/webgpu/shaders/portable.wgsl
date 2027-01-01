// Baseline WebGPU. TM/TN are row-major tile extents after swapping A and B.
// Each invocation owns four adjacent columns in four rows.
struct Shape { M:u32,N:u32,K:u32,lda:u32,ldb:u32,ldc:u32,tm:u32,tn:u32,tk:u32,mode:u32,parts:u32,groups:u32,slots:u32,pad0:u32,pad1:u32,pad2:u32 }
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;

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
                if (TRANSPOSE) {
                    let v = unpack2x16float(a[((k+i/TM)*p.lda+bm+i%TM)/2u]);
                    sa[i]=v.x; sa[i+1u]=v.y;
                } else {
                    let v = unpack2x16float(a[((bm+i/16u)*p.lda+k+i%16u)/2u]);
                    let j = (i%16u)*TM+i/16u;
                    sa[j]=v.x; sa[j+TM]=v.y;
                }
            }
            for (var i=lane*2u; i<TN*16u; i+=THREADS*2u) {
                if (TRANSPOSE) {
                    let v = unpack2x16float(b[((k+i/TN)*p.ldb+bn+i%TN)/2u]);
                    sb[i]=v.x; sb[i+1u]=v.y;
                } else {
                    let v = unpack2x16float(b[((bn+i/16u)*p.ldb+k+i%16u)/2u]);
                    let j = (i%16u)*TN+i/16u;
                    sb[j]=v.x; sb[j+TN]=v.y;
                }
            }
            workgroupBarrier();
            for (var q=0u; q<16u; q++) {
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
