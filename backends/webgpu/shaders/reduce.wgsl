// MIT; Stream-K reduction ported from Vurigami.
struct Shape { M:u32,N:u32,K:u32,lda:u32,ldb:u32,ldc:u32,tm:u32,tn:u32,tk:u32,mode:u32,parts:u32,groups:u32,slots:u32,pad0:u32,pad1:u32,pad2:u32 }
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
@group(0) @binding(4) var<uniform> p:Shape;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global:vec3<u32>) {
 let index=global.x;if(index>=p.M*p.N){return;}
 let row=index/p.N;let col=index%p.N;let tile=(row/p.tm)*(p.N/p.tn)+col/p.tn;
 let L=p.K/p.tk;let T=(p.M/p.tm)*(p.N/p.tn);let W=T*L;
 let first=((tile*L+1u)*p.groups-1u)/W;let last=(((tile+1u)*L)*p.groups-1u)/W;
 if(first==last){return;}
 let count=last-first+1u;let offset=(row%p.tm)*p.tn+col%p.tn;var value=0.0;
 for(var i=0u;i<count;i++){value+=scratch[(tile*p.slots+i)*p.tm*p.tn+offset];}
 c[row*p.ldc+col]=value;
}
