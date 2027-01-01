#!/usr/bin/env python3
"""Check independent mathematical oracles and the adapter's wire boundary."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'conformance'))
import spec

ADAPTER=sys.argv.pop(1)
class OracleTests(unittest.TestCase):
    def test_hand_computed_layouts(self):
        # A=[[1,2],[3,4]], B^T=[[5,7,9],[6,8,10]], padded physical storage.
        for orientation,a,b,lda,ldb in [
            ('TN',[1,2,None,3,4,None],[5,6,None,7,8,None,9,10,None],3,3),
            ('NT',[1,3,None,2,4,None],[5,7,9,None,6,8,10,None],3,4)]:
            encode=lambda values:[0x7e00 if x is None else struct.unpack('<H',struct.pack('<e',x))[0] for x in values]
            result=spec.dense_reference(dict(m=2,n=3,k=2,lda=lda,ldb=ldb,ldc=3,orientation=orientation),encode(a),encode(b))
            self.assertEqual(result,[17,39,23,53,29,67])
    def test_hand_computed_partitions(self):
        for inputs,expected in [((2,5,3),[2,2]),((4,5,3),[1,2,2,1]),((4,5,4),[1,1,1,1]),((1,5,5),[5])]:
            self.assertEqual(spec.fragments(*inputs),expected)
    def test_catalog_geometry(self):
        kernels=spec.catalog();self.assertEqual(len(kernels),46)
        for orientation in ['TN','NT']:
            group=[k for k in kernels if k['id'].startswith(orientation)]
            self.assertEqual(len(group),23);self.assertEqual(len({(k['m'],k['n']) for k in group}),12)

class ProtocolTests(unittest.TestCase):
    def exchange(self,lines):
        result=subprocess.run([ADAPTER],input=''.join(line+'\n' for line in lines),capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        return [json.loads(x) for x in result.stdout.splitlines()]
    def test_matrix8_fragments(self):
        for orientation in ('TN','NT'):
            for size in (8,16):
                caps=dict(matrix_m=size,matrix_n=size,matrix_k=size)
                request=dict(protocol=1,id='fragments',op='record',allow_extrapolated_profile=True,
                             problem=dict(m=32,n=32,k=1024,orientation=orientation),
                             environment=dict(caps=caps,capture_shader=True))
                reply=self.exchange([json.dumps(request)])[0]
                self.assertEqual(reply['status'],'ok',reply)
                plan=reply['result']['plan']
                self.assertEqual(plan['family']=='matrix8-wgsl',size==8)
                self.assertEqual(plan['kernel'].startswith('matrix8_'),size==8)
                source=[e['source'] for e in reply['audit']['events'] if e['kind']=='shader'][-1]
                self.assertIn(f'subgroup_matrix_left<f16,{size},{size}>',source)
                self.assertIn(f'subgroup_matrix_right<f16,{size},{size}>',source)
                wm,wn=map(int,plan['kernel'].split('_w')[-1].split('x'))
                fragments=plan['m']*plan['n']//(wm*wn*size*size)
                self.assertEqual(source.count(f'subgroup_matrix_result<f32,{size},{size}>'),fragments)
                self.assertEqual(source.count('subgroupMatrixMultiplyAccumulate('),fragments*plan['depth_u']//size)
                for buffer in ('c','scratch'):
                    self.assertEqual(source.count('subgroupMatrixStore<row_major>(&'+buffer+','),fragments)
                self.assertEqual(reply['audit']['live'],0)

    def test_matrix_subgroup_control(self):
        cases=[
            ({}, {}, True),
            ({'size_control':False}, {}, False),
            ({}, {'size_control':False}, False),
            ({'matrix_min':64,'matrix_max':64}, {}, False),
            ({'matrix_m':8}, {}, False),
            ({'subgroup_min':64}, {}, False),
        ]
        requests=[]
        for i,(caps,enabled,_) in enumerate(cases):
            request=dict(protocol=1,id=i,op='record',problem=dict(m=192,n=32,k=576,orientation='TN'),
                         environment=dict(caps=dict({'subgroup_min':32,'subgroup_size':64},**caps),enabled=enabled))
            requests.append(json.dumps(request))
        responses=self.exchange(requests)
        self.assertEqual(len(responses),len(cases))
        for response,(_,_,matrix) in zip(responses,cases):
            self.assertEqual(response['status'],'ok',response)
            self.assertEqual(response['result']['plan']['kernel'].startswith('portable_'),not matrix)
            self.assertEqual(response['audit']['live'],0)

    def test_missing_matrix_bounds_require_probe(self):
        cases=[(0,0,False,False),(0,0,True,True),(64,64,True,False)]
        requests=[]
        for i,(low,high,probe,_) in enumerate(cases):
            caps=dict(subgroup_min=32,subgroup_size=64,matrix_min=low,matrix_max=high)
            requests.append(json.dumps(dict(protocol=1,id=i,op='record',probe_matrix=probe,
                problem=dict(m=32,n=32,k=1024,orientation='TN'),environment=dict(caps=caps))))
        replies=self.exchange(requests)
        self.assertEqual(len(replies),len(cases))
        for reply,(_,_,_,matrix) in zip(replies,cases):
            self.assertEqual(reply['status'],'ok',reply)
            self.assertEqual(reply['result']['plan']['kernel'].startswith('portable_'),not matrix)

    def test_portable_stream_k(self):
        for orientation in ['TN','NT']:
            for budget in [0,33554432]:
                request=dict(protocol=1,id='portable',op='record',workspace_limit=budget,
                             problem=dict(m=32,n=32,k=1024,orientation=orientation),
                             environment=dict(caps=dict(vendor_id=0,device_id=0,subgroup_size=0,
                                                        shader_f16=False,subgroups=False,subgroup_matrix=False),
                                              limits=dict(max_shared=16384,max_invocations=256,max_workgroup_x=256)))
                response=self.exchange([json.dumps(request)])[0]
                self.assertEqual(response['status'],'ok')
                plan=response['result']['plan']
                self.assertTrue(plan['kernel'].startswith('portable_'+orientation))
                self.assertEqual(plan['depth_u'],16)
                self.assertLessEqual(plan['workspace_bytes'],budget)
                self.assertEqual(bool(plan['split_tiles']),bool(budget))
                dispatches=[e for e in response['audit']['events'] if e['kind']=='dispatch']
                self.assertEqual(len(dispatches),2 if budget else 1)
                self.assertEqual(response['audit']['live'],0)
    def test_exact_request_ids(self):
        ids=['with spaces','with\nnewline','quote"slash\\','\u03bb\U0001f4d0',18446744073709551615]
        replies=self.exchange([json.dumps(dict(protocol=1,id=x,op='empty',method='info')) for x in ids])
        self.assertEqual([r['id'] for r in replies],ids)
        self.assertTrue(all(r['status']=='invalid_argument' and r['audit']['live']==0 for r in replies))
    def test_heap_transport_for_large_request(self):
        request=dict(protocol=1,id='large-wire',op='empty',method='info',padding='x'*200000)
        response=self.exchange([json.dumps(request)])[0]
        self.assertEqual(response['status'],'invalid_argument')
        self.assertEqual(response['id'],'large-wire')
    def test_bad_json_and_versions(self):
        lines=['{','null','{"protocol":1,"protocol":1}',
               '{"protocol":1,"id":18446744073709551616}',
               '{"protocol":1,"id":"\\ud800"}',
               '{"protocol":1,"id":01}',
               json.dumps(dict(protocol=2,id='future',op='empty',method='info')),
               json.dumps(dict(id='no-version',op='empty',method='info'))]
        replies=self.exchange(lines);self.assertEqual(len(replies),len(lines))
        self.assertTrue(all(r['status']=='adapter_error' for r in replies))
    def test_recovery_after_malformed_request(self):
        replies=self.exchange(['{',json.dumps(dict(protocol=1,id='recovered',op='capabilities'))])
        self.assertEqual(replies[0]['status'],'adapter_error');self.assertEqual(replies[1]['status'],'ok')
        self.assertTrue(replies[1]['result']['supported'])
    def test_out_of_range_dimensions(self):
        for dimension in [-1,4294967296,1.5]:
            request=dict(protocol=1,id='invalid',op='plan',problem=dict(m=dimension,n=32,k=64))
            self.assertEqual(self.exchange([json.dumps(request)])[0]['status'],'adapter_error')

if __name__=='__main__':unittest.main(verbosity=2)
