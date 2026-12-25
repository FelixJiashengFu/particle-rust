//! Parallel sums that do not depend on the number of threads or on their timing.
//!
//! Floating-point addition is not associative, and Rayon's own `sum` and `reduce` split the work
//! according to which threads happen to be idle. Here the order of the additions follows from the
//! number of items alone, so that a run can be repeated bit for bit on any machine.

use std::ops::Range;

/// Items that are added up one after the other.
const LEAF: usize = 256;

/// Adds up `term(state, i)` over `range`. Every leaf starts from a fresh `state`.
pub(super) fn ordered_sum<S, const K: usize>(
    range: Range<usize>,
    state: &(impl Fn() -> S + Sync),
    term: &(impl Fn(&mut S, usize) -> [f64; K] + Sync),
) -> [f64; K] {
    if range.len() <= LEAF {
        let mut state = state();
        return range.fold([0.0; K], |sum, i| add(sum, term(&mut state, i)));
    }
    let mid = range.start + range.len() / 2;
    let (left, right) = rayon::join(
        || ordered_sum(range.start..mid, state, term),
        || ordered_sum(mid..range.end, state, term),
    );
    add(left, right)
}

/// Fills every slot of `out` with `fill(index, slot)` and adds up what the calls return.
pub(super) fn fill_and_sum<T: Send>(
    out: &mut [T],
    fill: &(impl Fn(usize, &mut T) -> f64 + Sync),
) -> f64 {
    fill_from(0, out, fill)
}

fn fill_from<T: Send>(
    first: usize,
    out: &mut [T],
    fill: &(impl Fn(usize, &mut T) -> f64 + Sync),
) -> f64 {
    if out.len() <= LEAF {
        let slots = out.iter_mut().enumerate();
        return slots.fold(0.0, |sum, (i, slot)| sum + fill(first + i, slot));
    }
    let mid = out.len() / 2;
    let (left, right) = out.split_at_mut(mid);
    let (a, b) = rayon::join(
        || fill_from(first, left, fill),
        || fill_from(first + mid, right, fill),
    );
    a + b
}

fn add<const K: usize>(a: [f64; K], b: [f64; K]) -> [f64; K] {
    std::array::from_fn(|k| a[k] + b[k])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Terms of very different size, so that another order gives another result.
    fn term(i: usize) -> f64 {
        let x = (i as f64 * 12.9898).sin() * 43_758.545_3;
        (x - x.floor()) * 10f64.powi((i % 23) as i32 - 11)
    }

    #[test]
    fn sums_do_not_depend_on_the_number_of_threads() {
        let sums = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            pool.expect("thread pool").install(|| {
                let [sum] = ordered_sum(0..10_007, &|| (), &|(), i| [term(i)]);
                let mut slots = vec![0.0; 10_007];
                let filled = fill_and_sum(&mut slots, &|i, slot| {
                    *slot = term(i);
                    *slot
                });
                assert_eq!(slots[9_999], term(9_999));
                (sum.to_bits(), filled.to_bits())
            })
        };
        let serial = sums(1);
        assert_eq!(serial.0, serial.1);
        for threads in [2, 3, 8] {
            for _ in 0..20 {
                assert_eq!(sums(threads), serial, "{threads} threads");
            }
        }
        let exact: f64 = (0..10_007).map(term).sum();
        assert!((f64::from_bits(serial.0) - exact).abs() < 1e-9 * exact);
    }

    #[test]
    fn empty_ranges_sum_to_zero() {
        assert_eq!(ordered_sum(3..3, &|| (), &|(), _| [1.0, 2.0]), [0.0, 0.0]);
        assert_eq!(fill_and_sum::<f64>(&mut [], &|_, _| 1.0), 0.0);
    }
}
