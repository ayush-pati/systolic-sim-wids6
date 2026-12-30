"""Week 2 — the 2D weight-stationary systolic array.

Two timing paths:
  * step() / run_tile_accurate() / run_gemm_accurate(): cycle-accurate,
    every PE updated every clock. Slow, but it is the hardware.
  * run_gemm(): closed-form cycle count per tile (§2a). Fast; used for the
    experiments. Trusted only because it agrees with the accurate path.
"""

import math

import numpy as np

from stats import Stats, BYTES_ACT, BYTES_PSUM


class PE2D:
    """Weight-stationary PE with a left and a top neighbour.
    Both outputs are registered."""

    __slots__ = ("weight", "act_out", "psum_out")

    def __init__(self, weight=0):
        self.weight = weight
        self.act_out = 0
        self.psum_out = 0

    def compute(self, act_in, psum_in):
        """Pure. Returns (act_out, psum_out). Does not touch self."""
        return act_in, psum_in + self.weight * act_in

    def commit(self, act_out, psum_out):
        self.act_out = act_out
        self.psum_out = psum_out


class SystolicArray:
    """An R x C weight-stationary array.

    act  flows LEFT -> RIGHT across columns, psum flows TOP -> BOTTOM down
    columns, weights sit still. PE[r][c] reads PE[r][c-1].act_out (left edge
    when c == 0) and PE[r-1][c].psum_out (zero when r == 0), both one cycle old.
    """

    def __init__(self, rows, cols, double_buffer_weights=False):
        self.rows = rows
        self.cols = cols
        self.double_buffer_weights = double_buffer_weights
        self.pes = [[PE2D() for _ in range(cols)] for _ in range(rows)]
        self.cycle = 0
        self.stats = Stats()

    # ------------------------------------------------------------------
    # cycle-accurate path
    # ------------------------------------------------------------------

    def load_tile(self, weight_tile):
        """Load an (r_valid, c_valid) tile, zero-padding the rest of the
        array. Returns the cycle cost: `self.rows`."""
        w = np.asarray(weight_tile)
        if w.ndim != 2:
            raise ValueError("weight tile must be 2D")
        rv, cv = w.shape
        if rv > self.rows or cv > self.cols:
            raise ValueError(
                f"tile {w.shape} does not fit a {self.rows}x{self.cols} array")
        for r in range(self.rows):
            for c in range(self.cols):
                self.pes[r][c].weight = int(w[r, c]) if (r < rv and c < cv) else 0
        return self.rows

    def step(self, act_left):
        """Advance exactly one cycle. Returns the psum leaving the bottom of
        each column (what the bottom row has just latched)."""
        if len(act_left) != self.rows:
            raise ValueError(
                f"expected {self.rows} activations, got {len(act_left)}")
        R, C, pes = self.rows, self.cols, self.pes

        # 1. Snapshot every input from the OLD registers.
        act_in = [[act_left[r] if c == 0 else pes[r][c - 1].act_out
                   for c in range(C)] for r in range(R)]
        psum_in = [[0 if r == 0 else pes[r - 1][c].psum_out
                    for c in range(C)] for r in range(R)]

        # 2. Compute every PE from old values only.
        nxt = [[pes[r][c].compute(act_in[r][c], psum_in[r][c])
                for c in range(C)] for r in range(R)]

        # 3. Commit everything (the clock edge).
        for r in range(R):
            for c in range(C):
                pes[r][c].commit(*nxt[r][c])

        self.cycle += 1
        return [pes[R - 1][c].psum_out for c in range(C)]

    def reset_registers(self):
        for row in self.pes:
            for pe in row:
                pe.act_out = 0
                pe.psum_out = 0

    def run_tile_accurate(self, a_tile, b_tile):
        """One tile pass, stepped cycle by cycle. Returns (result, stream_cycles).

            A[m][r]      enters row r          at cycle m + r
            output[m][c] leaves column c       at end of cycle m + c + R - 1
            stream_cycles = M + R + C - 2
        """
        a = np.asarray(a_tile)
        b = np.asarray(b_tile)
        m, k = a.shape
        kb, n = b.shape
        if k != kb:
            raise ValueError(f"inner dimensions differ: {k} vs {kb}")

        self.load_tile(b)
        self.reset_registers()
        R = self.rows
        out = np.zeros((m, n), dtype=np.int64)
        cycles = self.tile_stream_cycles(m, self.rows, self.cols)

        for cyc in range(cycles):
            act_left = [int(a[cyc - r, r]) if (r < k and 0 <= cyc - r < m) else 0
                        for r in range(R)]
            bottom = self.step(act_left)
            for c in range(n):
                mm = cyc - c - (R - 1)          # which A row this output is
                if 0 <= mm < m:
                    out[mm, c] = bottom[c]
        return out, cycles

    def run_gemm_accurate(self, a, b):
        """Full tiled GEMM through the cycle-accurate path, same tile order
        and weight-load rule as run_gemm(). Returns (result, total_cycles).
        Slow: only for validating run_gemm() on small cases."""
        a = np.asarray(a)
        b = np.asarray(b)
        m, k = a.shape
        _, n = b.shape
        R, C = self.rows, self.cols
        out = np.zeros((m, n), dtype=np.int64)
        total = 0
        first = True
        for kt in range(math.ceil(k / R)):
            k0, k1 = kt * R, min(k, (kt + 1) * R)
            for nt in range(math.ceil(n / C)):
                n0, n1 = nt * C, min(n, (nt + 1) * C)
                part, stream = self.run_tile_accurate(a[:, k0:k1], b[k0:k1, n0:n1])
                load = R if (first or not self.double_buffer_weights) else 0
                first = False
                out[:, n0:n1] += part
                total += load + stream
        return out, total

    # ------------------------------------------------------------------
    # closed-form path
    # ------------------------------------------------------------------

    @staticmethod
    def tile_stream_cycles(m_rows, rows, cols):
        """Streaming cycles for one tile pass, fill and drain included.

        The last A row (m = M-1) enters at cycle M-1 and its output leaves the
        last column at the end of cycle (M-1) + (C-1) + (R-1).
        """
        return m_rows + rows + cols - 2

    def run_gemm(self, m, k, n, a=None, b=None, compute_result=True):
        """Tiled GEMM: k_tile outer, n_tile inner, tiles strictly sequential.
        Returns (result_or_None, stats)."""
        R, C = self.rows, self.cols
        st = Stats()
        self.stats = st

        want = compute_result and a is not None and b is not None
        if want:
            a = np.asarray(a)
            b = np.asarray(b)
            if a.shape != (m, k) or b.shape != (k, n):
                raise ValueError("a/b shapes do not match (m, k, n)")
            out = np.zeros((m, n), dtype=np.int64)

        stream = self.tile_stream_cycles(m, R, C)
        for kt in range(math.ceil(k / R)):
            k0 = kt * R
            rv = min(R, k - k0)
            for nt in range(math.ceil(n / C)):
                n0 = nt * C
                cv = min(C, n - n0)

                # Weight load: R cycles, hidden for every tile but the first
                # when double-buffered.
                load = R if (st.tiles == 0 or not self.double_buffer_weights) else 0
                tile_cycles = load + stream
                useful = m * rv * cv

                st.weight_load_cycles += load
                st.compute_cycles += stream
                st.total_cycles += tile_cycles
                st.pe_cycles_available += R * C * tile_cycles
                st.useful_macs += useful

                st.load_idle_pe_cycles += R * C * load
                st.fill_drain_idle_pe_cycles += R * C * (stream - m)
                st.edge_idle_pe_cycles += (R * C - rv * cv) * m

                st.filter_bytes += rv * cv * BYTES_ACT
                st.ifmap_bytes += m * rv * BYTES_ACT
                st.ofmap_write_bytes += m * cv * BYTES_PSUM
                if kt > 0:
                    st.ofmap_read_bytes += m * cv * BYTES_PSUM

                st.tiles += 1
                st.per_tile.append({
                    "k_tile": kt, "n_tile": nt, "r_valid": rv, "c_valid": cv,
                    "load_cycles": load, "stream_cycles": stream,
                    "useful_macs": useful,
                })

                if want:
                    out[:, n0:n0 + cv] += a[:, k0:k0 + rv] @ b[k0:k0 + rv, n0:n0 + cv]

        self.cycle += st.total_cycles
        return (out if want else None), st
