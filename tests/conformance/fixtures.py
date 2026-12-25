"""Seeded property requests supplement the reviewed JSON fixture corpus."""
import random

def generated():
    rng=random.Random(0x56555249)
    for orientation in ['TN','NT']:
        for index in range(40):
            m=16*rng.randint(1,24);n=16*rng.randint(1,24);k=rng.choice([32,64,128,192,640,1024,8192])
            p=dict(m=m,n=n,k=k,orientation=orientation)
            if index%2:p.update(lda=(k if orientation=='TN' else m)+8,ldb=(k if orientation=='TN' else n)+16,ldc=m+7)
            yield dict(name=f'property/enumeration/{orientation}/{index}',request=dict(op='enumerate',problem=p,warm_cache=bool(index%3)),expect=dict(status='ok'),property='enumeration')
        for index in range(12):
            p=dict(m=16*rng.randint(2,20),n=32*rng.randint(1,8),k=rng.choice([64,128,640,8192]),orientation=orientation)
            yield dict(name=f'property/selection/{orientation}/{index}',request=dict(op='plan',problem=p,workspace_limit=0 if index%2 else 33554432),expect=dict(status='ok'),property='selection')
    from spec import catalog
    for item in catalog():
        orientation=item['id'][:2]
        p=dict(m=item['m']*2,n=item['n'],k=item['depth_u']*7,orientation=orientation)
        for groups in [0,2,3,5,14,15,65536]:
            yield dict(name=f'property/partition/{item["id"]}/{groups}',request=dict(op='make_plan',problem=p,kernel_id=item['id'],groups=groups),
                       expect=dict(status='ok',result=dict(legal=groups in [2,3,5,14])),property='partition')
    for orientation in ['TN','NT']:
        ident=f'{orientation}_m32n16k64_w1x1'
        base=dict(op='make_plan',problem=dict(m=64,n=32,k=640,orientation=orientation),kernel_id=ident,groups=3)
        for key,value in [('m',0),('n',0),('depth_u',0),('wave_m',0),('wave_n',0),('m',272),('n',272),('depth_u',144),('wave_m',9),('wave_n',9),('m',17),('n',17),('depth_u',17)]:
            yield dict(name=f'property/illegal-kernel/{orientation}/{key}/{value}',request=dict(base,kernel={key:value}),expect=dict(status='ok',result=dict(legal=False)))
        for profile in [dict(compute_units=0),dict(shared_workgroup=0)]:
            yield dict(name=f'property/illegal-profile/{orientation}/{next(iter(profile))}',request=dict(base,profile=profile),expect=dict(status='ok',result=dict(legal=False)))
    # Exhaust the small scheduling domain: exact tile boundaries, workers that
    # span tiles, multiple contributors per tile, and one-iteration partitions.
    for orientation in ['TN','NT']:
        for tiles in range(1,7):
            for iterations in range(1,7):
                for groups in range(1,min(tiles*iterations,8)+1):
                    p=dict(m=32*tiles,n=16,k=64*iterations,orientation=orientation)
                    yield dict(name=f'property/boundary/{orientation}/t{tiles}/l{iterations}/g{groups}',
                               request=dict(op='make_plan',problem=p,kernel_id=f'{orientation}_m32n16k64_w1x1',groups=groups),
                               expect=dict(status='ok',result=dict(legal=True)),property='partition')
