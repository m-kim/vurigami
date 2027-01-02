"""Independent, integer-only contract oracles; no C++ bindings/imports."""
import math

def catalog():
    # Public column-major axes, reviewed separately from backend traversal axes.
    small=[(32,16,1,1),(16,32,1,1),(64,32,2,1),(64,64,2,2)]
    large=[(128,64,2,2),(64,128,2,2),(128,128,2,2),(128,128,4,2),
           (256,64,4,2),(64,256,2,4),(256,128,4,2),(128,256,2,4),(256,256,4,4)]
    out=[]
    for orientation in ['TN','NT']:
        for sizes,depths in [(small,[64,128]),(large,[32,64])]:
            for m,n,wm,wn in sizes:
                for du in depths:
                    shared=2*(m+n)*(du+8) if orientation=='TN' else 2*du*(m+n+16)
                    if shared<=49152:
                        out.append(dict(id=f'{orientation}_m{m}n{n}k{du}_w{wm}x{wn}',m=m,n=n,depth_u=du,
                                        wave_m=wm,wave_n=wn,threads=32*wm*wn,shared_bytes=shared))
    return out

def enumeration_catalog():
    out=catalog()
    for o in ['TN','NT']:
        for m in [16,32,64]:
            for n in [16,32,64]:
                out.append(dict(id=f'portable_{o}_m{m}n{n}k16_w1x1',m=m,n=n,depth_u=16,
                                wave_m=1,wave_n=1,threads=m*n//16,shared_bytes=(m+n)*64))
    return out

def extents(problem):
    m,n,k=(problem[x] for x in ['m','n','k']);tn=problem.get('orientation','TN')=='TN'
    lda=problem.get('lda',k if tn else m);ldb=problem.get('ldb',k if tn else n);ldc=problem.get('ldc',m)
    return dict(a_bytes=4*(((m if tn else k)*lda+1)//2),b_bytes=4*(((n if tn else k)*ldb+1)//2),c_bytes=4*n*ldc)

def fragments(tiles,iterations,groups):
    """Intersect each worker's half-open interval with tiles; never copy shader fixup formulas."""
    total=tiles*iterations;counts=[0]*tiles;previous=0
    for worker in range(groups):
        start,end=total*worker//groups,total*(worker+1)//groups
        assert start==previous and start<end
        previous=end
        for tile in range(start//iterations,(end-1)//iterations+1):
            assert max(start,tile*iterations)<min(end,(tile+1)*iterations)
            counts[tile]+=1
    assert previous==total and all(counts)
    return counts

def check_plan(problem,plan):
    m,n,k=(problem[x] for x in ['m','n','k']);kernel=plan['kernel']
    tm,tn,du=(kernel[x] for x in ['m','n','depth_u'])
    assert m%tm==n%tn==k%du==0
    assert plan['tiles']==(m//tm)*(n//tn)
    assert plan['iterations']==k//du
    assert 0<plan['groups']<=min(65535,plan['tiles']*plan['iterations'])
    counts=fragments(plan['tiles'],plan['iterations'],plan['groups'])
    split=[c for c in counts if c>1]
    assert plan['split_tiles']==len(split)
    assert plan['partial_segments']==sum(split)
    assert plan['slots']>=max(counts)
    expected=plan['tiles']*plan['slots']*tm*tn*4 if split else 0
    assert plan['workspace_bytes']==expected<=32*1024*1024
    if plan['groups']==plan['tiles']:assert not split and plan['slots']==1
    if 'score' in plan:assert math.isfinite(plan['score']) and plan['score']>=0

def f16(bits):
    import struct
    return struct.unpack('<e',struct.pack('<H',bits))[0]

def dense_reference(problem,a,b):
    """Column-major mathematical GEMM using rounded FP16 operands and accurate summation."""
    m,n,k=(problem[x] for x in ['m','n','k']);tn=problem.get('orientation','TN')=='TN'
    lda=problem.get('lda',k if tn else m);ldb=problem.get('ldb',k if tn else n)
    return [math.fsum(f16(a[row*lda+q] if tn else a[q*lda+row]) *
                      f16(b[col*ldb+q] if tn else b[q*ldb+col]) for q in range(k))
            for col in range(n) for row in range(m)]
