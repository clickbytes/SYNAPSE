import unittest
from simulations.blocked_attention import (group,group_explicit,groups,block_footprint,
                                           blocked_prefill,checks)
from simulations.cost_engine import Design,prefill,LAYERS,KV_BYTES
from dataclasses import replace

class Blocked(unittest.TestCase):
    def test_micro(self):
        for h in (0,1,3,7,11,43):
            for g in (1,2,3,4,8):
                for b in (8,12,32):
                    for r in (1,4):
                        for near in (False,True):
                            for buffers in (1,2):
                                self.assertEqual(group(h,g,b,near,r,buffers),group_explicit(h,g,b,near,r,buffers))
        with self.assertRaises(ValueError): group(-1,4,8,True,1)
        with self.assertRaises(ValueError): group(0,0,8,True,1)

    def test_tail_and_capacity(self):
        self.assertEqual(list(groups(19,8,4)),[(0,4),(4,4),(8,4),(12,4),(16,3)])
        d=Design(8,1,tile=8)
        self.assertTrue(block_footprint(d,8,False)["legal"])
        self.assertFalse(block_footprint(d,8,True)["legal"])
        with self.assertRaises(ValueError): blocked_prefill(d,17,8,True)
        with self.assertRaises(ValueError): blocked_prefill(d,17,16,False)

    def test_group_one_and_work(self):
        for near in (False,True):
            d=Design(12,1,"CN" if near else "CC",tile=8)
            base=prefill(d,19)
            a=blocked_prefill(d,19,1)
            b=blocked_prefill(d,19,8)
            self.assertTrue(all(a[k]==v for k,v in base.items()))
            self.assertEqual(b["kv_read"],LAYERS*KV_BYTES*(8+16+19))
            self.assertEqual(b["logical_kv_operand_bytes"],LAYERS*KV_BYTES*19*20//2)
            self.assertLess(b["kv_read"],a["kv_read"])
            self.assertEqual(a["model"],b["model"])
            self.assertEqual(a["macs"],b["macs"])
            self.assertEqual(a["kv_write"],b["kv_write"])
if __name__=="__main__":
    unittest.main()
