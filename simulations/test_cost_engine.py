import unittest
from dataclasses import replace
from simulations.cost_engine import (Design, attention, decode, prefill, footprint,
                                     backing, BACKING_CAPACITY, MODEL, geometry,
                                     validate_known, matrix, LAYERS, KV_BYTES)

class CostEngine(unittest.TestCase):
    def test_known(self):
        r=validate_known()
        self.assertEqual(r["prior_decode"],36)
        self.assertEqual(r["prior_matrix"],3)
        self.assertGreater(r["attention"],500)
        self.assertGreater(r["matrix"],1000)

    def test_capacity(self):
        self.assertEqual(geometry()["body_slots"],159744)
        self.assertTrue(footprint(Design(8,1,rows=32),True)["legal"])
        self.assertFalse(footprint(Design(8,1,rows=64),True)["legal"])
        self.assertLess(backing(8192,3),BACKING_CAPACITY)
        self.assertGreater(backing(40960,3),BACKING_CAPACITY)
        for d in (Design(8,1,rows=64),Design(8,1,tile=2)):
            with self.assertRaises(ValueError):
                decode(d,7)
        with self.assertRaises(ValueError):
            decode(Design(8,1),40960)

    def test_causal(self):
        d=Design(12,1,rows=8,tile=4)
        p=7
        a=prefill(d,p)
        b=prefill(replace(d,placement="NN"),p)
        self.assertEqual(a["model"],b["model"])
        self.assertEqual(a["kv_read"],b["kv_read"])
        self.assertEqual(a["kv_read"],LAYERS*KV_BYTES*p*(p+1)//2)
        self.assertEqual(a["kv_write"],LAYERS*KV_BYTES*p)
        self.assertEqual(a["macs"],b["macs"])
        self.assertEqual(a["matrices"],252*p+1)
        self.assertEqual(prefill(d,p,True)["matrices"],253*p)
        self.assertLess(b["link"],a["link"])
        with self.assertRaises(ValueError):
            prefill(d,0)

    def test_shared_cost(self):
        d=Design(8,4)
        c=decode(d,128)
        s=decode(replace(d,placement="CS",switch=64),128)
        self.assertEqual(s["cycles"]-c["cycles"],2*64*LAYERS*3)
        self.assertEqual(c["model"],s["model"])
        self.assertEqual(c["link"],s["link"])
        with self.assertRaises(ValueError):
            Design(8,4,"CS")
        with self.assertRaises(ValueError):
            Design(8,4,"CC",workers=16)

    def test_near_packet(self):
        c=Design(8,1,tile=4)
        n=replace(c,placement="NC")
        a=matrix(c,(7,256,144),3)
        b=matrix(n,(7,256,144),3)
        self.assertEqual(a["model"],b["model"])
        self.assertEqual(a["macs"],b["macs"])
        self.assertEqual(b["matrix_endpoint"],4*3*(7+256))
        self.assertEqual(b["link"],b["matrix_endpoint"])
        with self.assertRaises(ValueError):
            matrix(c,(7,256,144),5)

if __name__=="__main__":
    unittest.main()
