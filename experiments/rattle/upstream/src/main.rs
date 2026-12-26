//! Rattle Rust dialect. The RNG crate and this benchmark are unproved.
use parallel::Pool;
use rattle_rand::{SplitMix64, Xoshiro256StarStar};
use std::time::Instant;

mod kernel;
use kernel::{emit, replica, Batch};

fn splitmix(x: u64) -> u64 {
    SplitMix64::new(x).next_u64()
}

fn main() {
    let batch = Batch::read();
    let pool = Pool::with_min_len(batch.workers, 1);
    assert_eq!(pool.threads(), batch.workers);
    if batch.workers > 1 && batch.count > 1 {
        assert!(pool.partitions(batch.count) > 1);
    }
    let start = Instant::now();
    let rows = pool.map_range(0..batch.count, |i| replica(&batch, i));
    let elapsed = start.elapsed().as_nanos();
    emit(pool.threads(), elapsed, &rows);
}
