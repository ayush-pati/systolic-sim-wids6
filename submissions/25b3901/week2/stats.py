"""Week 2 — the counters.

Byte widths are fixed by the timing contract (week2/README.md §2a):
activations and weights are INT8, partial sums are INT32. Count BYTES.
"""

from dataclasses import dataclass, field

BYTES_ACT = 1     # INT8 activations and weights
BYTES_PSUM = 4    # INT32 accumulators


@dataclass
class Stats:
    # --- timing ---
    total_cycles: int = 0           # weight_load_cycles + compute_cycles
    compute_cycles: int = 0         # streaming cycles, summed over tiles
    weight_load_cycles: int = 0     # R per tile naive, R once if double-buffered

    # --- work ---
    useful_macs: int = 0            # multiplies that touched real data
    pe_cycles_available: int = 0    # rows * cols * total_cycles

    # --- where the idle PE-cycles went (sums to pe_cycles_available - useful) ---
    load_idle_pe_cycles: int = 0        # whole array idle while weights load
    fill_drain_idle_pe_cycles: int = 0  # the M+R+C-2 stream minus its M steady cycles
    edge_idle_pe_cycles: int = 0        # padded PEs of partial tiles, during the M steady cycles

    # --- traffic, in bytes ---
    ifmap_bytes: int = 0
    filter_bytes: int = 0
    ofmap_write_bytes: int = 0
    ofmap_read_bytes: int = 0       # accumulator read-back, k_tile > 0 only

    # --- bookkeeping ---
    tiles: int = 0
    per_tile: list = field(default_factory=list)

    @property
    def utilization(self):
        """useful_macs / pe_cycles_available."""
        if self.pe_cycles_available == 0:
            return 0.0
        return self.useful_macs / self.pe_cycles_available

    @property
    def total_bytes(self):
        """All four traffic counters summed."""
        return (self.ifmap_bytes + self.filter_bytes
                + self.ofmap_write_bytes + self.ofmap_read_bytes)

    def loss_breakdown(self):
        """Fraction of all PE-cycles: useful, and each cause of idling.

        The four fractions sum to 1.
        """
        total = self.pe_cycles_available or 1
        return {
            "useful": self.useful_macs / total,
            "weight_load": self.load_idle_pe_cycles / total,
            "fill_drain": self.fill_drain_idle_pe_cycles / total,
            "partial_tile": self.edge_idle_pe_cycles / total,
        }

    def as_dict(self):
        """Flat dict for writing results CSVs. Round utilization to 6 dp so
        your numbers are comparable with other people's."""
        return {
            "total_cycles": self.total_cycles,
            "compute_cycles": self.compute_cycles,
            "weight_load_cycles": self.weight_load_cycles,
            "useful_macs": self.useful_macs,
            "pe_cycles_available": self.pe_cycles_available,
            "utilization": round(self.utilization, 6),
            "ifmap_bytes": self.ifmap_bytes,
            "filter_bytes": self.filter_bytes,
            "ofmap_write_bytes": self.ofmap_write_bytes,
            "ofmap_read_bytes": self.ofmap_read_bytes,
            "total_bytes": self.total_bytes,
            "tiles": self.tiles,
        }
