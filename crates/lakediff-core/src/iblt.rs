//! Invertible Bloom Lookup Table (IBLT) for bounded-memory `--keyless` multiset diff.
//!
//! Uses `M = 2048` cells of 40 bytes each (80 KiB total) and `k = 3` distinct cell indices per
//! 128-bit row key. Supports insertion, removal, subtraction, and deterministic ascending-index
//! peeling with global count and fingerprint verification.

use crate::spill::RowLoc;

/// Number of cells in the fixed-size IBLT (`2048 * 40 B = 80 KiB`).
const IBLT_CELLS: usize = 2048;

/// Number of distinct cell indices per key (`k = 3`).
const IBLT_K: usize = 3;

/// Maximum symmetric-difference cardinality calibrated for `>= 99.9%` peeling success at
/// `M = 2048`, `k = 3`.
pub const IBLT_D_MAX: usize = 1520;

/// Single 40-byte IBLT cell.
///
/// `key_sum` is stored as two `u64` limbs (`lo`, `hi`) so the struct has 8-byte alignment and an
/// exact 40-byte footprint (`2048 * 40 = 81920` bytes = 80 KiB).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IbltCell {
    count: i64,
    key_sum_lo: u64,
    key_sum_hi: u64,
    check_sum: u64,
    loc_xor: u64,
}

const _: () = assert!(std::mem::size_of::<IbltCell>() == 40);

impl IbltCell {
    #[inline]
    #[must_use]
    const fn key_sum(self) -> u128 {
        ((self.key_sum_hi as u128) << 64) | (self.key_sum_lo as u128)
    }

    #[inline]
    fn xor_key(&mut self, key: u128) {
        self.key_sum_lo ^= key as u64;
        self.key_sum_hi ^= (key >> 64) as u64;
    }

    #[inline]
    #[must_use]
    const fn is_zero(self) -> bool {
        self.count == 0 && self.key_sum_lo == 0 && self.key_sum_hi == 0 && self.check_sum == 0
    }
}

/// Decoded item from an IBLT symmetric difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IbltItem {
    /// Canonical 128-bit row hash.
    pub key: u128,
    /// Packed physical row location recovered from `loc_xor`.
    pub loc: RowLoc,
}

/// Result of peeling an IBLT difference sketch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IbltDecode {
    /// All cells peeled cleanly and global `(g_count, g_fp)` verified.
    Decoded {
        left_only: Vec<IbltItem>,
        right_only: Vec<IbltItem>,
    },
    /// Peeling stalled, exceeded `4 * M` steps, or failed global `(g_count, g_fp)` verification.
    Overflow,
}

#[inline]
#[must_use]
const fn pack_row_loc(loc: RowLoc) -> u64 {
    ((loc.file_idx as u64) << 32) | (loc.row_offset as u64)
}

#[inline]
#[must_use]
const fn unpack_row_loc(packed: u64) -> RowLoc {
    RowLoc {
        file_idx: (packed >> 32) as u32,
        row_offset: (packed & 0xFFFF_FFFF) as u32,
    }
}

#[inline]
#[must_use]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
#[must_use]
const fn cell_checksum(key: u128) -> u64 {
    let lo = key as u64;
    let hi = (key >> 64) as u64;
    splitmix64(lo ^ splitmix64(hi ^ 0xA076_1D64_78BD_642F))
}

#[inline]
#[must_use]
const fn global_fingerprint(key: u128) -> u128 {
    let lo = key as u64;
    let hi = (key >> 64) as u64;
    let fp_lo = splitmix64(lo ^ 0xE703_7ED1_A0B4_28DB) ^ splitmix64(hi ^ 0x8EBC_6AF0_9C88_C6E3);
    let fp_hi = splitmix64(hi ^ 0x5899_65CC_7537_4CC3) ^ splitmix64(lo ^ 0x1D8E_4E27_C47D_124F);
    ((fp_hi as u128) << 64) | (fp_lo as u128)
}

#[inline]
#[must_use]
const fn key_cell_indices(key: u128) -> [usize; IBLT_K] {
    let lo = key as u64;
    let hi = (key >> 64) as u64;
    let h0 = splitmix64(lo ^ splitmix64(hi ^ 0x243F_6A88_85A3_08D3));
    let h1 = splitmix64(h0 ^ 0x1319_8A2E_0370_7344);
    let h2 = splitmix64(h1 ^ 0xA409_3822_299F_31D0);

    let i0 = (h0 % (IBLT_CELLS as u64)) as usize;

    let r1 = (h1 % ((IBLT_CELLS - 1) as u64)) as usize;
    let i1 = if r1 >= i0 { r1 + 1 } else { r1 };

    let (min01, max01) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
    let r2 = (h2 % ((IBLT_CELLS - 2) as u64)) as usize;
    let i2 = if r2 < min01 {
        r2
    } else if r2 + 1 < max01 {
        r2 + 1
    } else {
        r2 + 2
    };

    [i0, i1, i2]
}

/// Invertible Bloom Lookup Table with `M = 2048` 40-byte cells (`80 KiB`).
#[derive(Clone, Debug)]
pub struct Iblt {
    cells: Vec<IbltCell>,
    g_count: i64,
    g_fp: u128,
}

impl Default for Iblt {
    fn default() -> Self {
        Self::new()
    }
}

impl Iblt {
    /// Allocate a zeroed 80 KiB IBLT.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cells: vec![IbltCell::default(); IBLT_CELLS],
            g_count: 0,
            g_fp: 0,
        }
    }

    /// Insert a key and its row location (`dir = +1`).
    pub fn insert(&mut self, key: u128, loc: RowLoc) {
        self.apply_delta(key, pack_row_loc(loc), 1);
    }

    /// Remove a key and its row location (`dir = -1`).
    pub fn remove(&mut self, key: u128, loc: RowLoc) {
        self.apply_delta(key, pack_row_loc(loc), -1);
    }

    /// Subtract `other` from `self` in place (`self = self - other`).
    pub fn subtract(&mut self, other: &Self) {
        for (dst, src) in self.cells.iter_mut().zip(other.cells.iter()) {
            dst.count = dst.count.wrapping_sub(src.count);
            dst.key_sum_lo ^= src.key_sum_lo;
            dst.key_sum_hi ^= src.key_sum_hi;
            dst.check_sum = dst.check_sum.wrapping_sub(src.check_sum);
            dst.loc_xor ^= src.loc_xor;
        }
        self.g_count = self.g_count.wrapping_sub(other.g_count);
        self.g_fp = self.g_fp.wrapping_sub(other.g_fp);
    }

    /// Return a new IBLT representing `left - right`.
    #[must_use]
    pub fn difference(left: &Self, right: &Self) -> Self {
        let mut out = left.clone();
        out.subtract(right);
        out
    }

    #[inline]
    fn apply_delta(&mut self, key: u128, loc_packed: u64, dir: i64) {
        debug_assert!(dir == 1 || dir == -1);
        let c = cell_checksum(key);
        let fp = global_fingerprint(key);
        let idxs = key_cell_indices(key);
        for idx in idxs {
            let cell = &mut self.cells[idx];
            cell.count = cell.count.wrapping_add(dir);
            cell.xor_key(key);
            if dir == 1 {
                cell.check_sum = cell.check_sum.wrapping_add(c);
            } else {
                cell.check_sum = cell.check_sum.wrapping_sub(c);
            }
            cell.loc_xor ^= loc_packed;
        }
        self.g_count = self.g_count.wrapping_add(dir);
        if dir == 1 {
            self.g_fp = self.g_fp.wrapping_add(fp);
        } else {
            self.g_fp = self.g_fp.wrapping_sub(fp);
        }
    }

    #[inline]
    fn is_pure_cell(cell: &IbltCell, cell_idx: usize) -> Option<(u128, i64, u64)> {
        if cell.count != 1 && cell.count != -1 {
            return None;
        }
        let key = cell.key_sum();
        let expected_chk = if cell.count == 1 {
            cell_checksum(key)
        } else {
            0u64.wrapping_sub(cell_checksum(key))
        };
        if cell.check_sum != expected_chk {
            return None;
        }
        let idxs = key_cell_indices(key);
        if !idxs.contains(&cell_idx) {
            return None;
        }
        Some((key, cell.count, cell.loc_xor))
    }

    /// Peel the IBLT in ascending cell-index order (capped at `4 * M` steps).
    ///
    /// Returns [`IbltDecode::Decoded`] if and only if all cells reach zero AND the recovered
    /// items reproduce `(self.g_count, self.g_fp)`. Otherwise returns [`IbltDecode::Overflow`].
    #[must_use]
    pub fn decode(&self) -> IbltDecode {
        let mut work = self.clone();
        let mut left_only = Vec::new();
        let mut right_only = Vec::new();
        let mut peeled_g_count: i64 = 0;
        let mut peeled_g_fp: u128 = 0;

        let max_steps = 4 * IBLT_CELLS;
        let mut steps = 0usize;
        let mut scan_idx = 0usize;

        while scan_idx < IBLT_CELLS {
            if let Some((key, dir, loc_packed)) =
                Self::is_pure_cell(&work.cells[scan_idx], scan_idx)
            {
                steps += 1;
                if steps > max_steps {
                    return IbltDecode::Overflow;
                }

                work.apply_delta(key, loc_packed, -dir);

                let item = IbltItem {
                    key,
                    loc: unpack_row_loc(loc_packed),
                };
                if dir == 1 {
                    left_only.push(item);
                } else {
                    right_only.push(item);
                }

                peeled_g_count = peeled_g_count.wrapping_add(dir);
                let fp = global_fingerprint(key);
                if dir == 1 {
                    peeled_g_fp = peeled_g_fp.wrapping_add(fp);
                } else {
                    peeled_g_fp = peeled_g_fp.wrapping_sub(fp);
                }

                let idxs = key_cell_indices(key);
                let min_affected = idxs[0].min(idxs[1]).min(idxs[2]);
                scan_idx = scan_idx.min(min_affected);
            } else {
                scan_idx += 1;
            }
        }

        if work.cells.iter().any(|c| !c.is_zero()) {
            return IbltDecode::Overflow;
        }
        if peeled_g_count != self.g_count || peeled_g_fp != self.g_fp {
            return IbltDecode::Overflow;
        }

        IbltDecode::Decoded {
            left_only,
            right_only,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    fn make_key(seed: u64, idx: u64) -> u128 {
        let lo = splitmix64(seed ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let hi = splitmix64(lo ^ idx.wrapping_add(0xBF58_476D_1CE4_E5B9));
        ((hi as u128) << 64) | (lo as u128)
    }

    #[test]
    fn cell_size_is_40_bytes_and_table_is_80_kib() {
        assert_eq!(std::mem::size_of::<IbltCell>(), 40);
        assert_eq!(IBLT_CELLS * std::mem::size_of::<IbltCell>(), 80 * 1024);
    }

    #[test]
    fn indices_are_distinct_and_in_bounds() {
        for i in 0..1000u64 {
            let k = make_key(42, i);
            let idxs = key_cell_indices(k);
            assert!(idxs[0] < IBLT_CELLS);
            assert!(idxs[1] < IBLT_CELLS);
            assert!(idxs[2] < IBLT_CELLS);
            assert_ne!(idxs[0], idxs[1]);
            assert_ne!(idxs[0], idxs[2]);
            assert_ne!(idxs[1], idxs[2]);
        }
    }

    #[test]
    fn net_multiplicity_two_never_false_decodes() {
        let mut left = Iblt::new();
        let key = make_key(777, 1);
        let loc1 = RowLoc {
            file_idx: 0,
            row_offset: 10,
        };
        let loc2 = RowLoc {
            file_idx: 0,
            row_offset: 20,
        };
        left.insert(key, loc1);
        left.insert(key, loc2);

        let right = Iblt::new();
        let diff_pos2 = Iblt::difference(&left, &right);
        assert_eq!(diff_pos2.decode(), IbltDecode::Overflow);

        let diff_neg2 = Iblt::difference(&right, &left);
        assert_eq!(diff_neg2.decode(), IbltDecode::Overflow);

        let mut left2 = left.clone();
        let other = make_key(777, 2);
        left2.insert(
            other,
            RowLoc {
                file_idx: 1,
                row_offset: 3,
            },
        );
        let diff_mixed = Iblt::difference(&left2, &right);
        assert_eq!(diff_mixed.decode(), IbltDecode::Overflow);
    }

    #[test]
    fn identical_key_at_different_row_locs_cancels_cleanly() {
        let mut left = Iblt::new();
        let mut right = Iblt::new();
        let key = make_key(999, 42);
        left.insert(
            key,
            RowLoc {
                file_idx: 0,
                row_offset: 10,
            },
        );
        right.insert(
            key,
            RowLoc {
                file_idx: 3,
                row_offset: 777,
            },
        );

        let diff = Iblt::difference(&left, &right);
        assert_eq!(
            diff.decode(),
            IbltDecode::Decoded {
                left_only: Vec::new(),
                right_only: Vec::new(),
            }
        );
    }

    #[test]
    fn calibrate_d_max_10k_seeds_ge_99_9_percent() {
        let seeds = 10_000u64;
        let mut successes = 0u64;
        for seed in 0..seeds {
            let mut diff = Iblt::new();
            let half = IBLT_D_MAX / 2;
            for i in 0..IBLT_D_MAX {
                let k = make_key(seed.wrapping_add(1), i as u64);
                let loc = RowLoc {
                    file_idx: (i >> 8) as u32,
                    row_offset: i as u32,
                };
                if i < half {
                    diff.insert(k, loc);
                } else {
                    diff.remove(k, loc);
                }
            }
            if matches!(diff.decode(), IbltDecode::Decoded { .. }) {
                successes += 1;
            }
        }
        assert!(
            successes >= 9_990,
            "expected >= 99.9% (>= 9990/10000) decode success at D_MAX={IBLT_D_MAX}, got {successes}/10000"
        );
    }

    proptest! {
        #[test]
        fn prop_iblt_decodes_exact_diff_across_cardinalities(
            d in prop_oneof![Just(0usize), Just(1), Just(10), Just(500), Just(1500)],
            seed in 1u64..100_000,
        ) {
            let mut left = Iblt::new();
            let mut right = Iblt::new();

            for i in 0..200u64 {
                let k = make_key(seed, i);
                let loc = RowLoc { file_idx: 0, row_offset: i as u32 };
                left.insert(k, loc);
                right.insert(k, loc);
            }

            let mut expected_left = BTreeSet::new();
            let mut expected_right = BTreeSet::new();
            for i in 0..d {
                let k = make_key(seed.wrapping_add(1_000_000), i as u64);
                let loc = RowLoc { file_idx: 1, row_offset: i as u32 };
                if i % 2 == 0 {
                    left.insert(k, loc);
                    expected_left.insert((k, pack_row_loc(loc)));
                } else {
                    right.insert(k, loc);
                    expected_right.insert((k, pack_row_loc(loc)));
                }
            }

            let diff = Iblt::difference(&left, &right);
            match diff.decode() {
                IbltDecode::Decoded { left_only, right_only } => {
                    let got_left: BTreeSet<(u128, u64)> = left_only
                        .into_iter()
                        .map(|it| (it.key, pack_row_loc(it.loc)))
                        .collect();
                    let got_right: BTreeSet<(u128, u64)> = right_only
                        .into_iter()
                        .map(|it| (it.key, pack_row_loc(it.loc)))
                        .collect();
                    prop_assert_eq!(got_left, expected_left);
                    prop_assert_eq!(got_right, expected_right);
                }
                IbltDecode::Overflow => {
                    prop_assert!(d >= 1500, "unexpected overflow at d={d}");
                }
            }
        }
    }
}
