# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration verification tests for VQCC circuits (GF(2^12), DQI, invsqrt)."""

from __future__ import annotations

import math
import unittest

import kickmix as km
import numpy as np

from dqi_opt import _emit_forney_phase_at_pos
from dqi_v5 import build_dqi_v5
from dqi_v6 import build_dqi_v6
from dqi_v7 import build_dqi_v7
from gf2_12_42 import (
    FROM_42,
    GF12_TERMS_42,
    TO_42,
    emit_gf12_42_inv_and_clear,
    gf12_42_inv,
    gf12_42_mul,
)
from gf2_12_hybrid import (
    emit_gf12_hybrid_inv_and_clear,
    emit_zero_ab_forney_phase_tower,
)
from gf2_12_opt import (
    GF12_TERMS,
    TO_STD,
    TO_TOWER,
    _apply_mat_vec,
    emit_bilinear_xor,
    emit_gf12_inv_and_clear,
    gf12_inv,
    gf12_mul,
)
from invsqrt_final import build_invsqrt_final
from invsqrt_v20 import build_invsqrt_v20_sep_x21
from verifiers import FieldTables, _values_to_bool_matrix


class TestGF212(unittest.TestCase):
    def test_tower_54_mul_and_inv(self) -> None:
        field = km.GF2Field(12)
        rng = np.random.default_rng(7)
        av = rng.integers(0, 4096, 256, dtype=np.uint64)
        xv = rng.integers(0, 4096, 256, dtype=np.uint64)
        yv = rng.integers(0, 4096, 256, dtype=np.uint64)
        for a, x in zip(av[:64], xv[:64]):
            ta = _apply_mat_vec(TO_TOWER, int(a), 12)
            tx = _apply_mat_vec(TO_TOWER, int(x), 12)
            self.assertEqual(_apply_mat_vec(TO_STD, ta, 12), int(a))
            self.assertEqual(_apply_mat_vec(TO_STD, gf12_mul(ta, tx), 12), field.mul(int(a), int(x)))
            if int(a):
                self.assertEqual(_apply_mat_vec(TO_STD, gf12_inv(ta), 12), field.invert(int(a)))

        b = km.CircuitBuilder()
        qa = list(b.create_quantum_register(12, "a"))
        qx = list(b.create_quantum_register(12, "x"))
        qy = list(b.create_quantum_register(12, "y"))
        tmp = b.alloc_qubits(1)[0]
        emit_bilinear_xor(b, qa, qx, qy, GF12_TERMS, tmp)
        b.free(tmp)
        cm = b.finish_circuit()
        self.assertEqual(cm.num_qubits, 37)
        self.assertEqual(cm.operation_statistics().num_toffoli_like, 54)
        sim = km.Simulator(batch_size=256, seed=1)
        sh = np.arange(12, dtype=np.uint64)[:, None]
        sim.write_across_shots(km.array(qa), ((av[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(qx), ((xv[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(qy), ((yv[None, :] >> sh) & 1).astype(bool))
        sim.do(cm)
        oy = sum((sim.read_across_shots(qy[i]).astype(np.uint64) << i) for i in range(12))
        ey = np.array([int(yv[i]) ^ gf12_mul(int(av[i]), int(xv[i])) for i in range(256)], dtype=np.uint64)
        self.assertTrue(np.array_equal(oy, ey))
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))

    def test_toom4_42_mul_and_inv(self) -> None:
        field = km.GF2Field(12)
        self.assertEqual(len(GF12_TERMS_42), 42)
        rng = np.random.default_rng(13)
        av = rng.integers(0, 4096, 256, dtype=np.uint64)
        xv = rng.integers(0, 4096, 256, dtype=np.uint64)
        yv = rng.integers(0, 4096, 256, dtype=np.uint64)
        for a, x in zip(av[:64], xv[:64]):
            ta = _apply_mat_vec(TO_42, int(a), 12)
            tx = _apply_mat_vec(TO_42, int(x), 12)
            self.assertEqual(_apply_mat_vec(FROM_42, ta, 12), int(a))
            self.assertEqual(_apply_mat_vec(FROM_42, gf12_42_mul(ta, tx), 12), field.mul(int(a), int(x)))
            if int(a):
                self.assertEqual(_apply_mat_vec(FROM_42, gf12_42_inv(ta), 12), field.invert(int(a)))

        b = km.CircuitBuilder()
        qa = list(b.create_quantum_register(12, "a"))
        qx = list(b.create_quantum_register(12, "x"))
        qy = list(b.create_quantum_register(12, "y"))
        tmp = b.alloc_qubits(1)[0]
        emit_bilinear_xor(b, qa, qx, qy, GF12_TERMS_42, tmp)
        b.free(tmp)
        cm = b.finish_circuit()
        self.assertEqual(cm.num_qubits, 37)
        self.assertEqual(cm.operation_statistics().num_toffoli_like, 42)

        b2 = km.CircuitBuilder()
        qi = list(b2.create_quantum_register(12, "a"))
        qo = list(b2.create_quantum_register(12, "o"))
        sc = list(b2.alloc_qubits(18))
        tmp2 = b2.alloc_qubits(1)[0]
        emit_gf12_42_inv_and_clear(b2, qi, qo, sc, tmp2, uncompute=False)
        emit_gf12_42_inv_and_clear(b2, qi, qo, sc, tmp2, uncompute=True)
        b2.free(km.array(sc))
        b2.free(tmp2)
        ci = b2.finish_circuit()
        self.assertEqual(ci.operation_statistics().num_toffoli_like, 150)

        sh = np.arange(12, dtype=np.uint64)[:, None]
        sim = km.Simulator(batch_size=256, seed=3)
        sim.write_across_shots(km.array(qa), ((av[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(qx), ((xv[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(qy), ((yv[None, :] >> sh) & 1).astype(bool))
        sim.do(cm)
        oy = sum((sim.read_across_shots(qy[i]).astype(np.uint64) << i) for i in range(12))
        ey = np.array([int(yv[i]) ^ gf12_42_mul(int(av[i]), int(xv[i])) for i in range(256)], dtype=np.uint64)
        self.assertTrue(np.array_equal(oy, ey))
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))

        sim2 = km.Simulator(batch_size=256, seed=5)
        sim2.write_across_shots(km.array(qi), ((av[None, :] >> sh) & 1).astype(bool))
        sim2.do(ci)
        oa = sum((sim2.read_across_shots(qi[i]).astype(np.uint64) << i) for i in range(12))
        oo = sum((sim2.read_across_shots(qo[i]).astype(np.uint64) << i) for i in range(12))
        self.assertTrue(np.array_equal(oa, av))
        self.assertFalse(np.any(oo))
        self.assertFalse(np.any(sim2.read_phase_flipped_across_shots()))

    def test_hybrid_66_inv_and_zero_ab_forney(self) -> None:
        rng = np.random.default_rng(29)
        av = rng.integers(0, 4096, 256, dtype=np.uint64)
        ov = rng.integers(0, 4096, 256, dtype=np.uint64)
        fv = rng.integers(0, 2, 256, dtype=np.uint64)
        ev = rng.integers(0, 4096, 256, dtype=np.uint64)
        sh = np.arange(12, dtype=np.uint64)[:, None]

        b = km.CircuitBuilder()
        qi = list(b.create_quantum_register(12, "a"))
        qo = list(b.create_quantum_register(12, "o"))
        sc = list(b.alloc_qubits(18))
        tmp = b.alloc_qubits(1)[0]
        emit_gf12_hybrid_inv_and_clear(b, qi, qo, sc, tmp, uncompute=False)
        cf = b.finish_circuit()
        self.assertEqual(cf.operation_statistics().num_toffoli_like, 66)
        sim = km.Simulator(batch_size=256, seed=31)
        sim.write_across_shots(km.array(qi), ((av[None, :] >> sh) & 1).astype(bool))
        sim.do(cf)
        oo = sum((sim.read_across_shots(qo[i]).astype(np.uint64) << i) for i in range(12))
        eo = np.array([gf12_inv(int(x)) for x in av], dtype=np.uint64)
        self.assertTrue(np.array_equal(oo, eo))

        b2 = km.CircuitBuilder()
        qi2 = list(b2.create_quantum_register(12, "a"))
        qo2 = list(b2.create_quantum_register(12, "o"))
        sc2 = list(b2.alloc_qubits(18))
        tmp2 = b2.alloc_qubits(1)[0]
        emit_gf12_hybrid_inv_and_clear(b2, qi2, qo2, sc2, tmp2, uncompute=False)
        emit_gf12_hybrid_inv_and_clear(b2, qi2, qo2, sc2, tmp2, uncompute=True)
        cu = b2.finish_circuit()
        self.assertEqual(cu.operation_statistics().num_toffoli_like, 132)
        sim2 = km.Simulator(batch_size=256, seed=37)
        sim2.write_across_shots(km.array(qi2), ((av[None, :] >> sh) & 1).astype(bool))
        sim2.do(cu)
        self.assertTrue(np.array_equal(sum((sim2.read_across_shots(qi2[i]).astype(np.uint64) << i) for i in range(12)), av))
        self.assertFalse(np.any(sim2.read_across_shots(km.array(qo2 + sc2 + [tmp2]), out=int)))
        self.assertFalse(np.any(sim2.read_phase_flipped_across_shots()))

        b3 = km.CircuitBuilder()
        fl = b3.create_quantum_register(1, "f")[0]
        om = list(b3.create_quantum_register(12, "om"))
        dn = list(b3.create_quantum_register(12, "dn"))
        eb = list(b3.create_classical_register(12, "E"))
        sc60 = list(b3.alloc_qubits(60))
        tmp3 = b3.alloc_qubits(1)[0]
        emit_zero_ab_forney_phase_tower(b3, fl, om, dn, eb, sc60, tmp3)
        b3.free(tmp3)
        b3.free(km.array(sc60))
        cfp = b3.finish_circuit()
        self.assertEqual(cfp.operation_statistics().num_toffoli_like, 72)
        sim3 = km.Simulator(batch_size=256, seed=41)
        sim3.write_across_shots(fl, fv.astype(bool))
        sim3.write_across_shots(km.array(om), ((ov[None, :] >> sh) & 1).astype(bool))
        sim3.write_across_shots(km.array(dn), ((av[None, :] >> sh) & 1).astype(bool))
        sim3.write_across_shots(km.array(eb), ((ev[None, :] >> sh) & 1).astype(bool))
        sim3.do(cfp)
        self.assertFalse(np.any(sim3.read_across_shots(km.array(sc60 + [tmp3]), out=int)))
        pf = sim3.read_phase_flipped_across_shots()
        exp = np.array([
            bool(int(fv[i]) and ((int(ev[i]) & _apply_mat_vec(TO_STD, gf12_mul(int(ov[i]), gf12_inv(int(av[i]))), 12)).bit_count() & 1))
            for i in range(256)
        ])
        self.assertTrue(np.array_equal(pf, exp))


class TestForneyAndDQI(unittest.TestCase):
    def test_forney_phase_12_toffoli(self) -> None:
        b = km.CircuitBuilder()
        flag = b.create_quantum_register(1, "f")[0]
        om = list(b.create_quantum_register(12, "om"))
        psi = list(b.create_quantum_register(12, "psi"))
        e_bits = list(b.create_classical_register(12, "E"))
        cb = list(b.alloc_bits(12))
        tmp = b.alloc_qubits(1)[0]
        _emit_forney_phase_at_pos(b, flag, om, psi, e_bits, cb, tmp)
        b.free(tmp)
        b.free(km.array(cb))
        c = b.finish_circuit()
        self.assertEqual(c.operation_statistics().num_toffoli_like, 12)
        rng = np.random.default_rng(11)
        fv = rng.integers(0, 2, 256, dtype=np.uint64)
        ov = rng.integers(0, 4096, 256, dtype=np.uint64)
        pv = rng.integers(0, 4096, 256, dtype=np.uint64)
        ev = rng.integers(0, 4096, 256, dtype=np.uint64)
        sh = np.arange(12, dtype=np.uint64)[:, None]
        sim = km.Simulator(batch_size=256, seed=11)
        sim.write_across_shots(flag, fv.astype(bool))
        sim.write_across_shots(km.array(om), ((ov[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(psi), ((pv[None, :] >> sh) & 1).astype(bool))
        sim.write_across_shots(km.array(e_bits), ((ev[None, :] >> sh) & 1).astype(bool))
        sim.do(c)
        pf = sim.read_phase_flipped_across_shots()
        exp = np.array([
            bool(int(fv[i]) and (((int(ev[i]) & _apply_mat_vec(TO_STD, gf12_mul(int(ov[i]), int(pv[i])), 12)).bit_count()) & 1))
            for i in range(256)
        ])
        self.assertTrue(np.array_equal(pf, exp))

    def test_dqi_v5_small_and_medium(self) -> None:
        field = km.GF2Field(12)
        tables = FieldTables(field)
        for m, n, ell, margin in [(15, 6, 3, None), (63, 14, 7, 1)]:
            c = build_dqi_v5(m=m, n=n, ell=ell, adaptive_margin=margin, tau_extra=1, stack_depth=2)
            rng = np.random.default_rng(100 + m)
            bs = 256
            syn = np.zeros((bs, n), dtype=np.int32)
            mbuc = rng.integers(0, 4096, size=(bs, m), dtype=np.int32)
            exp_ph = np.zeros(bs, dtype=bool)
            for sh in range(bs):
                w = int(rng.integers(0, ell + 1))
                if w == 0:
                    continue
                pos = rng.choice(m, size=w, replace=False)
                vals = rng.integers(1, 4096, size=w, dtype=np.int32)
                p = 0
                for pi, vi in zip(pos, vals):
                    p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
                    lv = int(tables.log[int(vi)])
                    for si in range(n):
                        syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
                exp_ph[sh] = bool(p)
            sim = km.Simulator(batch_size=bs, seed=200 + m)
            regs = dict(c.register_data)
            for i in range(n):
                sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
            for j in range(m):
                sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
            sim.do(c)
            syn_ids = set()
            for i in range(n):
                self.assertTrue(np.array_equal(sim.read_across_shots(regs[f"S{i}"]), _values_to_bool_matrix(syn[:, i], 12)))
                for q in regs[f"S{i}"]:
                    syn_ids.add(int(str(q)[1:]))
            scratch = [km.q(q) for q in range(c.num_qubits) if q not in syn_ids]
            self.assertFalse(any(sim.read_across_shots(km.array(scratch), out=int)))
            self.assertFalse(np.any(sim.read_phase_flipped_across_shots() ^ exp_ph))

    def test_dqi_v6_and_v7_small(self) -> None:
        field = km.GF2Field(12)
        tables = FieldTables(field)
        m, n, ell = 15, 6, 3
        rng = np.random.default_rng(303)
        bs = 256
        syn = np.zeros((bs, n), dtype=np.int32)
        mbuc = rng.integers(0, 4096, size=(bs, m), dtype=np.int32)
        exp_ph = np.zeros(bs, dtype=bool)
        for sh in range(bs):
            w = int(rng.integers(0, ell + 1))
            if w == 0:
                continue
            pos = rng.choice(m, size=w, replace=False)
            vals = rng.integers(1, 4096, size=w, dtype=np.int32)
            p = 0
            for pi, vi in zip(pos, vals):
                p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
                lv = int(tables.log[int(vi)])
                for si in range(n):
                    syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
            exp_ph[sh] = bool(p)

        for label, circ in [
            ("v6", build_dqi_v6(m=m, n=n, ell=ell, adaptive_margin=1, tau_extra=1, stack_depth=2)),
            ("v7_noc", build_dqi_v7(m=m, n=n, ell=ell, adaptive_margin=1, tau_extra=1, stack_depth=2, compress_rep=False)),
            ("v7_cr", build_dqi_v7(m=m, n=n, ell=ell, adaptive_margin=1, tau_extra=1, stack_depth=2, compress_rep=True, d_zero=4, max_flush=1)),
        ]:
            sim = km.Simulator(batch_size=bs, seed=404)
            regs = dict(circ.register_data)
            for i in range(n):
                sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
            for j in range(m):
                sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
            sim.do(circ)
            syn_ids = set()
            for i in range(n):
                self.assertTrue(np.array_equal(sim.read_across_shots(regs[f"S{i}"]), _values_to_bool_matrix(syn[:, i], 12)), label)
                for q in regs[f"S{i}"]:
                    syn_ids.add(int(str(q)[1:]))
            scratch = [km.q(q) for q in range(circ.num_qubits) if q not in syn_ids]
            self.assertFalse(any(sim.read_across_shots(km.array(scratch), out=int)), label)
            self.assertFalse(np.any(sim.read_phase_flipped_across_shots() ^ exp_ph), label)


class TestInvSqrt(unittest.TestCase):
    def test_invsqrt_final_edges_and_sample(self) -> None:
        c, opt = build_invsqrt_final(
            m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12,
            drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and",
        )
        self.assertLess(opt["ratio"], 1.0)
        max_x = 3 * ((1 << 10) - 2) ** 2
        rng = np.random.default_rng(99)
        xs = np.concatenate([
            np.array([1, 2, 3, 4, 7, 13, 15, 16, 1023, 1024, 901183, 2588411, max_x - 1, max_x], dtype=np.uint32),
            rng.integers(1, max_x + 1, size=242, dtype=np.uint32),
        ])
        bs = len(xs)
        sim = km.Simulator(batch_size=bs, seed=42)
        regs = dict(c.register_data)
        sim.write_across_shots(regs["x"], _values_to_bool_matrix(xs, 22))
        sim.do(c)
        self.assertTrue(np.array_equal(sim.read_across_shots(regs["x"]), _values_to_bool_matrix(xs, 22)))
        x_ids = {int(str(q)[1:]) for q in regs["x"]}
        scratch = [km.q(q) for q in range(c.num_qubits) if q not in x_ids]
        self.assertFalse(any(sim.read_across_shots(km.array(scratch), out=int)))
        for i, xv in enumerate(xs):
            got_turns = sim.read_shot_phase(i) * 0.5
            exact = 1.0 / math.sqrt(int(xv))
            diff = abs(got_turns - (exact % 1.0))
            diff = min(diff, 1.0 - diff)
            tol = (2.0 ** -24) * exact
            self.assertLess(diff, tol, f"x={xv}: err/tol={diff / tol:.4f}")

    def test_invsqrt_v20_edges_and_sample(self) -> None:
        c, opt = build_invsqrt_v20_sep_x21(
            m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12,
            drop0=0, drop1=1, q_cap=74,
        )
        self.assertEqual(c.num_qubits, 72)
        self.assertLess(opt["ratio"], 1.0)
        max_x = 3 * ((1 << 10) - 2) ** 2
        rng = np.random.default_rng(123)
        xs = np.concatenate([
            np.array([1, 2, 3, 4, 7, 13, 15, 16, 1023, 1024, 901183, 2588411, max_x - 1, max_x], dtype=np.uint32),
            rng.integers(1, max_x + 1, size=242, dtype=np.uint32),
        ])
        bs = len(xs)
        sim = km.Simulator(batch_size=bs, seed=42)
        regs = dict(c.register_data)
        sim.write_across_shots(regs["x"], _values_to_bool_matrix(xs, 22))
        sim.do(c)
        self.assertTrue(np.array_equal(sim.read_across_shots(regs["x"]), _values_to_bool_matrix(xs, 22)))
        x_ids = {int(str(q)[1:]) for q in regs["x"]}
        scratch = [km.q(q) for q in range(c.num_qubits) if q not in x_ids]
        self.assertFalse(any(sim.read_across_shots(km.array(scratch), out=int)))
        for i, xv in enumerate(xs):
            got_turns = sim.read_shot_phase(i) * 0.5
            exact = 1.0 / math.sqrt(int(xv))
            diff = abs(got_turns - (exact % 1.0))
            diff = min(diff, 1.0 - diff)
            tol = (2.0 ** -24) * exact
            self.assertLess(diff, tol, f"x={xv}: err/tol={diff / tol:.4f}")


if __name__ == "__main__":
    unittest.main()
