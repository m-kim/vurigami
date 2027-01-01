#!/usr/bin/env python3
"""Check independent mathematical oracles and the adapter's wire boundary."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest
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
    def matrix_request(self,caps,**options):
        request=dict(protocol=1,id='matrix',op='capabilities',environment=dict(caps=caps))
        request.update(options)
        return self.exchange([json.dumps(request)])[0]

    def test_matrix_selection(self):
        small=dict(matrix_m=8,matrix_n=8,matrix_k=8)
        self.assertEqual(self.matrix_request(dict(small,also_16=True))['result']['matrix_size'],16)
        for invalid in [dict(matrix_a=1,matrix_b=1),dict(matrix_c=0,matrix_result=0),
                        dict(matrix_stages=0),dict(matrix_k=16),dict(saturating=True)]:
            caps=self.matrix_request(dict(small,**invalid))['result']
            self.assertTrue(caps['supported'])
            self.assertEqual(caps['matrix_size'],4)

    def test_matrix_pipelines(self):
        for orientation in ['TN','NT']:
            for size in [8,16]:
                caps=dict(matrix_m=size,matrix_n=size,matrix_k=size,vendor_id=4098,
                          subgroup_size=64,subgroup_size_control=True)
                for budget in [0,33554432]:
                    g=dict(m=32,n=32,k=8192,orientation=orientation)
                    r=self.matrix_request(caps,op='record',problem=g,workspace_limit=budget,
                                          enabled=dict(subgroup_size_control=True))
                    self.assertEqual(r['status'],'ok',r)
                    plan=r['result']['plan']
                    self.assertEqual(plan['matrix_size'],size)
                    self.assertTrue(plan['extrapolated'])
                    self.assertEqual(bool(plan['split_tiles']),bool(budget))
                    reduce,gemm=[e for e in r['audit']['events'] if e['kind']=='pipeline']
                    self.assertEqual(reduce['required_size'],0)
                    self.assertEqual(gemm['required_size'],32)
                    self.assertEqual(gemm['specialization'][8],size)
                    self.assertEqual(gemm['shader'],orientation)

    def test_native_32_lane_small_device(self):
        caps=dict(matrix_m=8,matrix_n=8,matrix_k=8)
        g=dict(m=32,n=32,k=8192,orientation='TN')
        environment=dict(caps=caps,limits=dict(max_invocations=128))
        r=self.matrix_request(caps,op='record',problem=g,environment=environment)
        self.assertEqual(r['status'],'ok',r)
        self.assertEqual(r['result']['plan']['split_tiles'],0)
        gemm,=[e for e in r['audit']['events'] if e['kind']=='pipeline']
        self.assertEqual(gemm['required_size'],0)
        self.assertEqual(gemm['specialization'][8],8)

    def test_variable_subgroup_requirements(self):
        caps=dict(subgroup_size=64,subgroup_size_control=True)
        for invalid in [dict(min_subgroup_size=64),dict(required_size_stages=0)]:
            self.assertEqual(self.matrix_request(dict(caps,**invalid))['result']['matrix_size'],4)
        g=dict(m=32,n=32,k=8192,orientation='TN')
        self.assertEqual(self.matrix_request(caps,op='plan',problem=g)['result']['matrix_size'],4)
        self.assertTrue(self.matrix_request(caps)['result']['requires_subgroup_size_control'])

    def test_portable_fallback(self):
        for orientation in ['TN','NT']:
            for caps,k in [({'cooperative_matrix_extension':False},576),({},16)]:
                # The second case has matrix support but no legal matrix tile.
                g=dict(m=192,n=32,k=k,orientation=orientation)
                r=self.matrix_request(caps,op='record',problem=g)
                self.assertEqual(r['status'],'ok',r)
                plan=r['result']['plan']
                self.assertEqual(plan['matrix_size'],4)
                self.assertEqual(plan['family'],'portable-vulkan')
                self.assertEqual(bool(plan['split_tiles']),k==576)
                gemm=[e for e in r['audit']['events'] if e['kind']=='pipeline'][-1]
                self.assertEqual(gemm['shader'],'portable')
                self.assertFalse(gemm['full_subgroups'])
                self.assertEqual(gemm['required_size'],0)
                self.assertEqual(gemm['specialization'][6:],[plan['m']*plan['n']//16,int(orientation=='NT'),4])

    def test_exact_request_ids(self):
        ids=['with spaces','with\nnewline','quote"slash\\','\u03bb\U0001f4d0',18446744073709551615]
        replies=self.exchange([json.dumps(dict(protocol=1,id=x,op='empty',method='info')) for x in ids])
        self.assertEqual([r['id'] for r in replies],ids)
        self.assertTrue(all(r['status']=='invalid_argument' and r['audit']['live']==0 for r in replies))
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
