//! Small rewrites of hot spots in the title's code, one bit each in
//! `LARP_TITLE_CUTS` (all by default, 0 = off; hex with `0x`):
//!
//! - `0x01` `31e30`, the frame memory every render job allocates from: one
//!   shared word, moved with a CAS. The title works out the least common
//!   multiple of alignment and stride with a loop of 64-bit divisions, reads
//!   the word (shared), divides again, then swaps it (a second trip for the
//!   same line). Here: no division for powers of two, and the first read
//!   already takes the line for writing. Same results; what does not fit the
//!   quick way (heap full included) runs the title's own code. With
//!   `LARP_FRAME_BLOCKS=<KB>` (16; 0 is off) each thread gives out of a block
//!   of its own: 4.0 -> 1.0 ms a frame.
//! - `0x02` `4d9edf0`, marks an asset as used this frame: no locked write
//!   when the mark is there already.
//! - `0x04` `4f2ad75`, the same for a draw's visible bit.
//! - `0x08` `4e530b0`, world cell of a packed position: the title writes two
//!   16-bit halves and reads them back as one word, which stalls on every
//!   call. Here it stays in registers.
//! - `0x10` `227a517`, `0x20` `4f2ac90`: loops over arrays of object pointers
//!   ask for the lines of objects further on. A hint only; no pointer is
//!   followed before the title does. (The same in the job loop `4eeaa14`,
//!   once `0x40`, cost more than it saved: 1.1 to 1.6 ms a frame.)
//! - `0x80` `4e51f40`, reads an asset's mark: without its frame and call.
//! - `0x100` `4e54033` and `4e53ad0`, the job graph's counters (4352 of 7
//!   bits, as planes of bits) one up and one down for the bits set in a
//!   row: 32 bytes at a time in place of 16, and where the row is empty the
//!   planes are only read.
//! - `0x200` `4eea9a0`, the loop in which up to 13 threads run the frame's
//!   list of jobs: takes several from the shared counter at once, fewer
//!   towards the end so that no thread is left waiting for one with many,
//!   and asks for the lines of its own next jobs meanwhile.
//! - `0x400` `550cdf7`, inside `550c7c0`, which sorts the spot lights into a
//!   grid of 30 x 30 x 15 cells: how much of a light reaches a cell, the most
//!   at seven points of it. The title goes from point to point until one gets
//!   over 0.8; here all seven are worked out at once, in the same steps, and
//!   the same one is taken: the same bits.
//! - `0x800` `4da0750`, which blends by where points lie in one mesh of
//!   triangles: the title looks each point up on its own (`4da09d0`), going
//!   through all triangles, unless it is given the answers. Here they are
//!   given: each triangle is held against eight points at once, in the same
//!   steps.
//! - `0x1000` `4e333f0`, the matrices of a skeleton's bones: eight bones at
//!   once (see `skin`).
//! - `0x2000` `50a1190`, which puts together what a list has twice, by holding
//!   each entry against all after it: their keys are first put side by side,
//!   and a key's thing is looked at only once it is found again.
//! - `0x4000` `2363235`, inside `2363100`, which for each entry of a list goes
//!   through a whole hash table, place by place, for things with one number:
//!   sixteen places' marks at once, and on to the next with that number.
//! - `0x8000` `4de9760`, triangles that hide things: which face away, for
//!   eight at once (see `occluders`).
//! - `0x40000` `47dc0`, `0x80000` `54c03e0`, `0x100000` `55ae100`: a key's
//!   place in a table, spheres near a point, a table emptied (see `lookups`).
//! - `0x200000` `555e800`, a mesh drawn by a record of how many groups it has:
//!   95 of 100 such records have none, some 1,700 a frame on a fast drive. The
//!   title fills the draw's tables and sends it all the same; here such a draw
//!   ends before its first step. What it would have set stays marked as
//!   changed, for the next draw to set.
//! - `0x400000` `1d7580`, whether a set of shaders has a parameter, as larp-more-better has it (see `borrowed`).
//!
//! Found by processor counters on the fast drive (12/23): these are where
//! the title's own threads wait most for memory. What each saves in the
//! game: `victory-cache/scripts/func_compare.py` on two sampled runs.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use super::verify_image_spans;

const ALLOC: u32 = 0x01;
const MARK: u32 = 0x02;
const VISIBLE: u32 = 0x04;
const CELL: u32 = 0x08;
const AHEAD_CELLS: u32 = 0x10;
const AHEAD_DRAWS: u32 = 0x20;
const MARKED: u32 = 0x80;
const COUNTERS: u32 = 0x100;
const JOBS: u32 = 0x200;
const LIGHTS: u32 = 0x400;
const TRIANGLES: u32 = 0x800;
const SKIN: u32 = 0x1000;
const TWICE: u32 = 0x2000;
const WALK: u32 = 0x4000;
const OCCLUDERS: u32 = 0x8000;
const FILTERS: u32 = 0x1_0000;
const FIND: u32 = 0x2_0000;
const PLACE: u32 = 0x4_0000;
const NEAR: u32 = 0x8_0000;
const EMPTY: u32 = 0x10_0000;
const NO_GROUPS: u32 = 0x20_0000;
const BORROWED: u32 = 0x40_0000;

static BASE: AtomicUsize = AtomicUsize::new(0);
static ALLOC_AS_WAS: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
pub(super) fn at(rva: usize) -> usize {
    BASE.load(Ordering::Relaxed) + rva
}

// 31e30 ---------------------------------------------------------------------

const ALIGNMENTS: usize = 0x062085c0;
const HEAP_BASES: usize = 0x077ae310;
const HEAP_OFFSETS: usize = 0x077ae2a0;
const HEAP_ORIGINS: usize = 0x077ae1d0;
const HEAP_WORDS: usize = 0x077ae340;

type Alloc = unsafe extern "win64" fn(u64, u8, u32, u64, u32) -> u64;

/// Reads `word` and takes its line for writing, as the CAS after it needs.
#[inline(always)]
unsafe fn read_to_write(word: *mut u64) -> u64 {
    let mut value = 0u64;
    // SAFETY: the caller's aligned, writable word; adding 0 changes nothing.
    // (An atomic `fetch_add(0)` is compiled to a fence and a plain load.)
    unsafe {
        std::arch::asm!("lock xadd qword ptr [{0}], {1}", in(reg) word, inout(reg) value, options(nostack));
    }
    value
}

/// Where a block of `size` goes in a heap whose free part is `low..high`
/// (the halves of `word`), counted from the heap's start, and the word after
/// it. None: not the quick way.
#[inline(always)]
fn room(word: u64, size: u32, top: bool, base: u64, lcm_mask: u64) -> Option<(u32, u64)> {
    let (low, high) = (word as u32, (word >> 32) as u32);
    if low > i32::MAX as u32 {
        return None;
    }
    if top {
        let from = high.wrapping_sub(size) & !0x7f;
        let start = from.wrapping_sub((base.wrapping_add(from.into()) & lcm_mask) as u32);
        (low as i32 <= start as i32).then_some((start, u64::from(start) << 32 | u64::from(low)))
    } else {
        let past = base.wrapping_add(low.into()) & lcm_mask;
        let start = if past == 0 { u64::from(low) } else { u64::from(low) + lcm_mask + 1 - past } as u32;
        let end = start.wrapping_add(size);
        if end > i32::MAX as u32 || end as i32 > high as i32 {
            return None;
        }
        Some((start, word & 0xffff_ffff_0000_0000 | u64::from(end)))
    }
}

unsafe extern "win64" fn alloc(size: u64, top: u8, alignment: u32, stride: u64, heap: u32) -> u64 {
    // SAFETY: the title's own tables, as its code reads them; `word` is an
    // aligned word only ever changed by CAS.
    unsafe {
        let align = *(at(ALIGNMENTS) as *const u64).add(alignment as usize);
        // Powers of two (0 would not be one): their least common multiple is the larger.
        if align.is_power_of_two() && stride.is_power_of_two() {
            let h = heap as usize;
            let start = *(at(HEAP_BASES) as *const u64).add(h);
            let base = u64::from(*(at(HEAP_OFFSETS) as *const u32).add(h))
                .wrapping_add(start)
                .wrapping_sub(*(at(HEAP_ORIGINS) as *const u64).add(3 * h));
            let mask = align.max(stride) - 1;
            let word = (at(HEAP_WORDS) as *mut u64).add(h);
            let mut old = read_to_write(word);
            while let Some((from, new)) = room(old, size as u32, top != 0, base, mask) {
                match AtomicU64::from_ptr(word).compare_exchange(old, new, Ordering::SeqCst, Ordering::Relaxed) {
                    Ok(_) => return start.wrapping_add(from.into()),
                    Err(now) => old = now,
                }
            }
        }
        let title: Alloc = std::mem::transmute(ALLOC_AS_WAS.load(Ordering::Relaxed));
        title(size, top, alignment, stride, heap)
    }
}

// The same frame memory, each thread from a block of its own -----------------
//
// Every worker moves the one shared word for each piece it takes, several a
// draw: the line goes from core to core, 3.9 ms a frame on a fast drive
// (12/26). Here a thread takes 16 KB at once and gives out of that. Each heap
// has a few buffers in turn; `26784b0` goes on to the next at a frame's start
// and sets the words, and all blocks end there (`cc8170` makes the heaps, once).
//
// Only what is given out from a heap's top (three quarters of it: what the
// draws are built from, for the processor alone). What is given out from the
// bottom goes to the card in two parts, up to where the heap was used when a
// job wrote it back (`2678250`) and from there on (`heap_events`' flip): a
// piece of a block taken before that job would be in neither.

/// `LARP_FRAME_BLOCKS`: bytes a thread takes at once, in KB (16; 0: off).
fn block_bytes() -> u32 {
    static KB: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *KB.get_or_init(|| std::env::var("LARP_FRAME_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16).min(256)) * 1024
}

/// Heaps there are.
const HEAPS: usize = 6;
/// Blocks are taken only while a heap has room for this many more.
const SPARE: u32 = 64;

/// Moves when the words are set anew; 0 until they were first. (Alone on its
/// lines: every piece given out reads it.)
#[repr(align(128))]
struct Epoch(AtomicU32);
static EPOCH: Epoch = Epoch(AtomicU32::new(0));

/// What is left of a thread's block, as [`room`] has a heap, and where the
/// heap was when it was taken.
#[derive(Clone, Copy)]
struct Block {
    epoch: u32,
    word: u64,
    start: u64,
    base: u64,
}

thread_local! {
    static BLOCKS: std::cell::UnsafeCell<[Block; HEAPS]> =
        const { std::cell::UnsafeCell::new([Block { epoch: 0, word: 0, start: 0, base: 0 }; HEAPS]) };
}

/// Takes `size` bytes on 128 from the heap's top for a thread.
///
/// # Safety
/// `word` is the heap's; `base` as in [`alloc`].
#[cold]
#[inline(never)]
unsafe fn take_block(word: *mut u64, size: u32, base: u64) -> Option<u64> {
    // SAFETY: the caller's.
    unsafe {
        let mut old = read_to_write(word);
        loop {
            let left = ((old >> 32) as u32).checked_sub(old as u32)?;
            if left / SPARE < size {
                return None;
            }
            let (from, new) = room(old, size, true, base, 127)?;
            match AtomicU64::from_ptr(word).compare_exchange(old, new, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_) => return Some(u64::from(from + size) << 32 | u64::from(from)),
                Err(now) => old = now,
            }
        }
    }
}

unsafe extern "win64" fn alloc_own(size: u64, top: u8, alignment: u32, stride: u64, heap: u32) -> u64 {
    // SAFETY: as `alloc`; the thread's blocks are used by nothing below this.
    unsafe {
        let epoch = EPOCH.0.load(Ordering::Acquire);
        let h = heap as usize;
        let whole = block_bytes();
        let align = *(at(ALIGNMENTS) as *const u64).add(alignment as usize);
        let mask = align.max(stride).wrapping_sub(1);
        // (`size` is 32 bits to the title too.)
        if epoch != 0 && top != 0 && h < HEAPS && size as u32 <= whole / 4 && mask < 1024 && align.is_power_of_two() && stride.is_power_of_two() {
            let own = BLOCKS.with(|b| b.get().cast::<Block>().add(h));
            for _ in 0..2 {
                let block = &mut *own;
                if block.epoch == epoch
                    && let Some((from, left)) = room(block.word, size as u32, true, block.base, mask)
                {
                    block.word = left;
                    return block.start.wrapping_add(from.into());
                }
                let start = *(at(HEAP_BASES) as *const u64).add(h);
                let base = u64::from(*(at(HEAP_OFFSETS) as *const u32).add(h))
                    .wrapping_add(start)
                    .wrapping_sub(*(at(HEAP_ORIGINS) as *const u64).add(3 * h));
                let Some(word) = take_block((at(HEAP_WORDS) as *mut u64).add(h), whole, base) else { break };
                *own = Block { epoch, word, start, base };
            }
        }
        alloc(size, top, alignment, stride, heap)
    }
}

/// Around the title's `26784b0`, where each heap goes on to its next buffer,
/// all of it free (`heap_events` has that function's hook): blocks end before
/// it and after, as one taken in between is of neither frame. Without that
/// hook no block is ever given out.
pub(crate) fn frame_heaps_flip<R>(flip: impl FnOnce() -> R) -> R {
    // The least room any frame left in each heap: full, the title stops.
    static LEAST: [AtomicU32; HEAPS] = [const { AtomicU32::new(u32::MAX) }; HEAPS];
    static FRAMES: AtomicU32 = AtomicU32::new(0);
    let next = || {
        if EPOCH.0.fetch_add(1, Ordering::SeqCst) == u32::MAX {
            EPOCH.0.fetch_add(1, Ordering::SeqCst);
        }
    };
    if BASE.load(Ordering::Acquire) != 0 {
        for (h, least) in LEAST.iter().enumerate() {
            // SAFETY: the title's word, aligned, as `alloc` uses it.
            let word = unsafe { AtomicU64::from_ptr((at(HEAP_WORDS) as *mut u64).add(h)) }.load(Ordering::Relaxed);
            let left = ((word >> 32) as u32).saturating_sub(word as u32);
            if word != 0 && left < least.load(Ordering::Relaxed) {
                least.store(left, Ordering::Relaxed);
                if left < 512 << 10 && h < 4 {
                    tracing::info!(heap = h, left_kb = left / 1024, bottom_kb = word as u32 / 1024, top_from_kb = (word >> 32) / 1024, "a frame memory heap was nearly full");
                }
            }
        }
        let frames = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        if frames == 100 || frames.is_multiple_of(1000) {
            let least = LEAST.each_ref().map(|l| l.load(Ordering::Relaxed) / 1024);
            tracing::info!(frames, blocks_kb = block_bytes() / 1024, least_left_kb = ?least, "frame memory (LARP_FRAME_BLOCKS)");
        }
    }
    next();
    let out = flip();
    next();
    out
}

// 4d9edf0 and 4e51f40 -------------------------------------------------------

/// Asset handle → (pool's offset, word, bit), with the title's arithmetic.
#[inline(always)]
fn mark_at(handle: u32) -> (usize, usize, u32) {
    let p = u64::from(handle) * 0x1049_49cd;
    let bit = (p >> 37) as u32;
    let pool = handle.wrapping_sub(bit.wrapping_mul(0x1f7));
    (pool as usize * 160, (p >> 42) as usize, bit & 31)
}

unsafe extern "win64" fn mark(pools: *const u8, handle: u32) {
    let handle = handle & 0x0fff_ffff;
    // SAFETY: as the title's code: `pools` and what it points to are its.
    unsafe {
        let (word, bit) = if handle == 0x0fff_ffff {
            (pools.add(0x7678).cast::<*mut u8>().read().add(0x104948).cast::<u32>(), 0x4000)
        } else {
            let (pool, word, bit) = mark_at(handle);
            (pools.add(pool + 0x58).cast::<*mut u32>().read().add(word), 1 << bit)
        };
        let word = AtomicU32::from_ptr(word);
        if word.load(Ordering::Relaxed) & bit == 0 {
            word.fetch_or(bit, Ordering::SeqCst);
        }
    }
}

const POOLS: usize = 0x0764_b240;

unsafe extern "win64" fn marked(handle: u32) -> bool {
    let handle = handle & 0x0fff_ffff;
    // SAFETY: as `mark`.
    unsafe {
        let pools = (at(POOLS) as *const *const u8).read_volatile();
        if handle == 0x0fff_ffff {
            let word = pools.add(0x7688).cast::<*const u8>().read().add(0x104948).cast::<u32>();
            return word.read_volatile() & 0x4000 != 0;
        }
        let (pool, word, bit) = mark_at(handle);
        pools.add(pool + 0x68).cast::<*const u32>().read().add(word).read_volatile() >> bit & 1 != 0
    }
}

// 4e530b0 -------------------------------------------------------------------

const CENTRE: usize = 0x0a14_bfe0;
const CELLS: usize = 0x0a04_ec30;

unsafe extern "win64" fn cell(packed: u32) -> u64 {
    if packed & 1 == 0 {
        return 0;
    }
    // SAFETY: the title's word.
    let centre = unsafe { (at(CENTRE) as *const u32).read_volatile() };
    let x = ((packed >> 1) as u16).wrapping_sub((centre >> 1) as u16) as i16;
    let y = ((packed >> 17) as u16).wrapping_sub((centre >> 17) as u16) as i16;
    if x.wrapping_abs() < 11 && y.wrapping_abs() < 11 {
        (at(CELLS) as i64 + i64::from(x) * 0x2a0 + i64::from(y) * 0x20 + 0x1b80) as u64
    } else {
        0
    }
}

// 4e53ad0 and 4e54033 -------------------------------------------------------

/// Bytes in a row, and from one plane to the next.
const ROW: usize = 0x220;
const PLANES: usize = 0x310;
/// Where the planes' OR is kept: the counters that are not 0.
const ANY: usize = 0x11f0;

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn counters_down_avx2(graph: *mut u8, row: i16) {
    use std::arch::x86_64::*;
    // SAFETY: the title's graph and its table of rows, as its code reads them.
    unsafe {
        let rows = graph.add(0x1aa0).cast::<*const u8>().read();
        let row = rows.add(i32::from(row) as u32 as usize * ROW);
        for at in (0..ROW).step_by(32) {
            let less = _mm256_loadu_si256(row.add(at).cast());
            let plane = |n: usize| graph.add(PLANES + n * ROW + at).cast::<__m256i>();
            let mut any = _mm256_setzero_si256();
            if _mm256_testz_si256(less, less) != 0 {
                for n in 0..7 {
                    any = _mm256_or_si256(any, _mm256_loadu_si256(plane(n)));
                }
            } else {
                // Down by one is up by all ones: a bit stays only where the ones below it borrow nothing.
                let mut borrow = less;
                for n in 0..7 {
                    let was = _mm256_loadu_si256(plane(n));
                    let now = _mm256_xor_si256(was, borrow);
                    borrow = _mm256_andnot_si256(was, borrow);
                    _mm256_storeu_si256(plane(n), now);
                    any = _mm256_or_si256(any, now);
                }
            }
            _mm256_storeu_si256(graph.add(ANY + at).cast(), any);
        }
        graph.add(0x1850).write(1);
    }
}

/// The same count, 64 bytes at a time where the processor has AVX-512.
/// The operations are per bit, so the result is the title's own to the bit whatever the width:
/// a bit stays exactly where the ones below it borrow nothing. ROW is 544 bytes: eight 64-byte
/// pieces and one 32-byte piece over the AVX2 code above, which is also the fallback whole.
#[target_feature(enable = "avx512f,avx2")]
unsafe extern "win64" fn counters_down_avx512(graph: *mut u8, row: i16) {
    use std::arch::x86_64::*;
    // SAFETY: the title's graph and its table of rows, as its code reads them; the processor was
    // asked for AVX-512 (and the operating system for its registers) before this is called.
    unsafe {
        let rows = graph.add(0x1aa0).cast::<*const u8>().read();
        let row = rows.add(i32::from(row) as u32 as usize * ROW);
        for at in (0..ROW - 32).step_by(64) {
            let less = _mm512_loadu_si512(row.add(at).cast::<__m512i>());
            let plane = |n: usize| graph.add(PLANES + n * ROW + at).cast::<__m512i>();
            let mut any = _mm512_setzero_si512();
            if _mm512_cmpeq_epi64_mask(less, _mm512_setzero_si512()) == 0xff {
                for n in 0..7 {
                    any = _mm512_or_si512(any, _mm512_loadu_si512(plane(n)));
                }
            } else {
                // Down by one is up by all ones: a bit stays only where the ones below it borrow nothing.
                let mut borrow = less;
                for n in 0..7 {
                    let was = _mm512_loadu_si512(plane(n));
                    let now = _mm512_xor_si512(was, borrow);
                    borrow = _mm512_andnot_si512(was, borrow);
                    _mm512_storeu_si512(plane(n), now);
                    any = _mm512_or_si512(any, now);
                }
            }
            _mm512_storeu_si512(graph.add(ANY + at).cast::<__m512i>(), any);
        }
        // The last 32 bytes, as in the AVX2 version.
        let at = ROW - 32;
        let less = _mm256_loadu_si256(row.add(at).cast());
        let plane = |n: usize| graph.add(PLANES + n * ROW + at).cast::<__m256i>();
        let mut any = _mm256_setzero_si256();
        if _mm256_testz_si256(less, less) != 0 {
            for n in 0..7 {
                any = _mm256_or_si256(any, _mm256_loadu_si256(plane(n)));
            }
        } else {
            let mut borrow = less;
            for n in 0..7 {
                let was = _mm256_loadu_si256(plane(n));
                let now = _mm256_xor_si256(was, borrow);
                borrow = _mm256_andnot_si256(was, borrow);
                _mm256_storeu_si256(plane(n), now);
                any = _mm256_or_si256(any, now);
            }
        }
        _mm256_storeu_si256(graph.add(ANY + at).cast(), any);
        graph.add(0x1850).write(1);
    }
}

/// Which of the two the processor has. Asked once, as in `safecopy`: the detection also asks the
/// operating system whether the wide registers are usable, which a feature bit alone does not say.
unsafe extern "win64" fn counters_down(graph: *mut u8, row: i16) {
    use std::sync::OnceLock;
    static WIDE: OnceLock<bool> = OnceLock::new();
    let wide = *WIDE.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"));
    // SAFETY: the AVX2 form is called only where the install gate found AVX2 and FMA, the wide
    // form only where AVX-512 was detected above; both read the title's graph as its code does.
    unsafe {
        if wide {
            counters_down_avx512(graph, row)
        } else {
            counters_down_avx2(graph, row)
        }
    }
}

// 4da0750 -------------------------------------------------------------------

static MESH_DRAW_AS_WAS: AtomicUsize = AtomicUsize::new(0);

/// In place of `555e800(context, record)`.
///
/// # Safety
/// As the title calls it.
unsafe extern "win64" fn mesh_draw(context: usize, record: usize) -> u64 {
    if larp_hle::heapfeed::empty_mesh(record as u64) {
        return 0;
    }
    // SAFETY: the function as it was, with what it was called with.
    unsafe {
        let was: unsafe extern "win64" fn(usize, usize) -> u64 = std::mem::transmute(MESH_DRAW_AS_WAS.load(Ordering::Relaxed));
        was(context, record)
    }
}

static PART_AS_WAS: AtomicUsize = AtomicUsize::new(0);

/// In place of `6b210(part, draw, _, _)`, which draws one part of a model: its
/// constants, its state and its mesh record ([`mesh_draw`]). A part whose
/// record asks for no group leaves as one does while the title draws nothing
/// (`6b8d0`), with none of that made.
///
/// # Safety
/// As the title calls it.
unsafe extern "win64" fn model_part(part: usize, draw: usize, c: usize, d: usize) {
    // SAFETY: the title's part and draw, which the function reads the same
    // fields of; and the function as it was.
    unsafe {
        if let Some(record) = record_of(part, draw)
            && larp_hle::heapfeed::empty_mesh(record as u64)
        {
            // (Only a part drawn by mesh shaders has such a record.)
            let kind: unsafe extern "win64" fn(usize) -> u32 = std::mem::transmute(at(0x4e34030));
            if kind(part) == 2 {
                return;
            }
        }
        let was: unsafe extern "win64" fn(usize, usize, usize, usize) = std::mem::transmute(PART_AS_WAS.load(Ordering::Relaxed));
        was(part, draw, c, d);
    }
}

/// Where the mesh record of a part drawn lies, as `6b2e4`..`6b7cc` works it
/// out; `None` where it draws without one.
///
/// # Safety
/// As [`model_part`].
#[inline]
unsafe fn record_of(part: usize, draw: usize) -> Option<usize> {
    // SAFETY: as the caller's.
    unsafe {
        let word = |at: usize| (at as *const u32).read_unaligned();
        let long = |at: usize| (at as *const usize).read_unaligned();
        if long(part + 8) == 0 {
            return None;
        }
        let held = long(draw);
        let kind = long(held);
        if word(kind + 0x88) & 2 == 0 || word(held + 0xa0) & 0x40_0000 == 0 {
            return None;
        }
        let level = word(draw + 8) as i32 as isize;
        let index = word(draw + 0x10)
            .wrapping_mul(word(kind + 0x40))
            .wrapping_add(word((kind + 0x50).wrapping_add_signed(4 * level)))
            .wrapping_add(word(draw + 0x14))
            .wrapping_add(word(draw + 0x18));
        let records = if word(held + 0xa4) & 4 != 0 {
            long(held + 0x88)
        } else {
            let set = long(held + 0x80);
            if set == 0 {
                return None;
            }
            long(set + 0x38).wrapping_add(16 * word(held + 0x74) as usize)
        };
        (records != 0).then(|| records.wrapping_add(16 * index as usize))
    }
}

static BLEND_AS_WAS: AtomicUsize = AtomicUsize::new(0);

/// Kind, points and how many, the mesh (from 0x24 on: how many triangles, and
/// their rows, whose products with a point are its weights), what is added
/// to; and, if both are there, each point's triangle and weights.
type Blend = unsafe extern "win64" fn(u32, *const [f32; 4], *const f32, u32, *const u8, *mut f32, *const u32, *const Weights);

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Weights([f32; 4]);

unsafe extern "win64" fn blend(
    kind: u32,
    points: *const [f32; 4],
    scales: *const f32,
    count: u32,
    mesh: *const u8,
    out: *mut f32,
    triangles: *const u32,
    weights: *const Weights,
) {
    /// Points whose answers go on the stack.
    const FEW: usize = 64;
    // SAFETY: the title's arguments, and its own code with what it asks for.
    unsafe {
        let was: Blend = std::mem::transmute(BLEND_AS_WAS.load(Ordering::Relaxed));
        if kind & !2 != 0 || count < 2 || !triangles.is_null() && !weights.is_null() {
            return was(kind, points, scales, count, mesh, out, triangles, weights);
        }
        let n = count as usize;
        let mut few = std::mem::MaybeUninit::<([u32; FEW], [Weights; FEW])>::uninit();
        let mut many = (Vec::new(), Vec::new());
        let (triangles, weights): (*mut u32, *mut Weights) = if n <= FEW {
            (&raw mut (*few.as_mut_ptr()).0 as _, &raw mut (*few.as_mut_ptr()).1 as _)
        } else {
            many.0.reserve_exact(n);
            many.1.reserve_exact(n);
            (many.0.as_mut_ptr(), many.1.as_mut_ptr())
        };
        let of = mesh.add(0x24).cast::<i32>().read().max(0) as usize;
        let rows = mesh.add(0x28).cast::<*const [[f32; 4]; 3]>().read_unaligned();
        for first in (0..n).step_by(8) {
            if !find_eight(points.add(first), (n - first).min(8), rows, of, triangles.add(first), weights.add(first)) {
                return was(kind, points, scales, count, mesh, out, std::ptr::null(), std::ptr::null());
            }
        }
        was(kind, points, scales, count, mesh, out, triangles, weights);
    }
}

/// For each of up to eight points three times the number of the triangle it
/// is in, and its weights there; the nearest where it is in none: that of the
/// greatest least weight, if no more weights are below 0 than of the one
/// before. False if a point is nowhere.
///
/// # Safety
/// `n` points, room for their answers, `count` triangles. (AVX2 and FMA are
/// there: `install`.)
#[target_feature(enable = "avx2,fma")]
unsafe fn find_eight(
    points: *const [f32; 4],
    n: usize,
    rows: *const [[f32; 4]; 3],
    count: usize,
    found: *mut u32,
    weights: *mut Weights,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: the caller's promise; the rest is on the stack.
    unsafe {
        let mut turned = [[0f32; 8]; 3];
        for i in 0..n {
            let point = &*points.add(i);
            for axis in 0..3 {
                turned[axis][i] = point[axis];
            }
        }
        let (px, py, pz) =
            (_mm256_loadu_ps(turned[0].as_ptr()), _mm256_loadu_ps(turned[1].as_ptr()), _mm256_loadu_ps(turned[2].as_ptr()));
        let zero = _mm256_setzero_ps();
        // Times 0 is 0 (with some sign, wanted below) unless one is nowhere.
        let fourth = _mm256_fmadd_ps(zero, pz, _mm256_fmadd_ps(zero, py, _mm256_mul_ps(zero, px)));
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(fourth, fourth)) != 0 {
            return false;
        }
        let mut best = _mm256_set1_ps(f32::MIN);
        // Weights below 0, counted down: -3 is three.
        let mut below = _mm256_set1_epi32(-3);
        let mut which = _mm256_set1_epi32(-1);
        let (mut ka, mut kb, mut kc) = (zero, zero, zero);
        for t in 0..count {
            let row = rows.add(t).cast::<f32>();
            let a = _mm256_mul_ps(_mm256_broadcast_ss(&*row), px);
            let b = _mm256_mul_ps(_mm256_broadcast_ss(&*row.add(4)), px);
            let c = _mm256_mul_ps(_mm256_broadcast_ss(&*row.add(8)), px);
            let a = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(1)), py, a);
            let b = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(5)), py, b);
            let c = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(9)), py, c);
            let a = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(2)), pz, a);
            let b = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(6)), pz, b);
            let c = _mm256_fmadd_ps(_mm256_broadcast_ss(&*row.add(10)), pz, c);
            let least = _mm256_min_ps(_mm256_min_ps(a, b), c);
            let better = _mm256_cmp_ps::<_CMP_LT_OQ>(best, least);
            // (What is not a number counts by its sign, as in the title.)
            let na = _mm256_srai_epi32::<31>(_mm256_castps_si256(_mm256_and_ps(a, _mm256_cmp_ps::<_CMP_NEQ_UQ>(a, zero))));
            let nb = _mm256_srai_epi32::<31>(_mm256_castps_si256(_mm256_and_ps(b, _mm256_cmp_ps::<_CMP_NEQ_UQ>(b, zero))));
            let nc = _mm256_srai_epi32::<31>(_mm256_castps_si256(_mm256_and_ps(c, _mm256_cmp_ps::<_CMP_NEQ_UQ>(c, zero))));
            let minus = _mm256_add_epi32(_mm256_add_epi32(na, nb), nc);
            let take = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(below, minus)), better);
            best = _mm256_blendv_ps(best, least, take);
            below = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(below), _mm256_castsi256_ps(minus), take));
            which = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(which),
                _mm256_castsi256_ps(_mm256_set1_epi32(3 * t as i32)),
                take,
            ));
            ka = _mm256_blendv_ps(ka, a, take);
            kb = _mm256_blendv_ps(kb, b, take);
            kc = _mm256_blendv_ps(kc, c, take);
        }
        let mut numbers = [0u32; 8];
        let mut kept = [[0f32; 8]; 4];
        _mm256_storeu_si256(numbers.as_mut_ptr().cast(), which);
        for (kept, v) in kept.iter_mut().zip([ka, kb, kc, fourth]) {
            _mm256_storeu_ps(kept.as_mut_ptr(), v);
        }
        for i in 0..n {
            found.add(i).write(numbers[i]);
            weights.add(i).write(Weights([kept[0][i], kept[1][i], kept[2][i], kept[3][i]]));
        }
        true
    }
}

// 50a1190 -------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct Use {
    _0: u64,
    /// The thing used; at 0x14 of it a word, below 0 where uses may be joined.
    key: *const u8,
    _10: u16,
    a: u16,
    b: u32,
    _18: u32,
    c: u16,
    d: u16,
}

/// Joins to each use the later ones of the same thing, whose keys become 0.
/// (AVX2 is there: `install`.)
#[target_feature(enable = "avx2")]
unsafe extern "win64" fn put_together_avx2(list: *const u8) {
    use std::arch::x86_64::*;
    const FEW: usize = 256;
    // SAFETY: the title's argument: how many uses at 0x24, where at 0x28.
    unsafe {
        let n = list.add(0x24).cast::<u32>().read() as usize;
        let uses = list.add(0x28).cast::<*mut Use>().read_unaligned();
        if n < 2 {
            return;
        }
        // Three more, for the last read of four.
        let mut few = std::mem::MaybeUninit::<[u64; FEW + 4]>::uninit();
        let mut many = Vec::new();
        let keys: *mut u64 = if n <= FEW {
            few.as_mut_ptr().cast()
        } else {
            many.reserve_exact(n + 4);
            many.as_mut_ptr()
        };
        for i in 0..n {
            keys.add(i).write((*uses.add(i)).key as u64);
        }
        for i in n..n + 4 {
            keys.add(i).write(0);
        }
        for i in 0..n - 1 {
            let key = keys.add(i).read();
            if key == 0 {
                continue;
            }
            let wanted = _mm256_set1_epi64x(key as i64);
            let mut from = i + 1;
            while from < n {
                let same = _mm256_cmpeq_epi64(_mm256_loadu_si256(keys.add(from).cast()), wanted);
                let mut same = _mm256_movemask_pd(_mm256_castsi256_pd(same));
                if same != 0 {
                    if (key as *const u8).add(0x14).cast::<i16>().read() >= 0 {
                        break;
                    }
                    let to = &mut *uses.add(i);
                    while same != 0 {
                        let j = from + same.trailing_zeros() as usize;
                        same &= same - 1;
                        let other = &mut *uses.add(j);
                        to.a |= other.a;
                        to.b |= other.b;
                        to.c |= other.c;
                        to.d |= other.d & 0x1f;
                        other.key = std::ptr::null();
                        keys.add(j).write(0);
                    }
                }
                from += 4;
            }
        }
    }
}

/// The same joining, eight keys at a time where the processor has AVX-512. Integer equality per
/// lane, so the joins happen in the same order and to the same fields as the AVX2 form; the keys
/// buffer carries eight zeroes of padding for the last read, as it carried four.
#[target_feature(enable = "avx512f,avx2")]
unsafe extern "win64" fn put_together_avx512(list: *const u8) {
    use std::arch::x86_64::*;
    const FEW: usize = 256;
    // SAFETY: the title's argument: how many uses at 0x24, where at 0x28.
    unsafe {
        let n = list.add(0x24).cast::<u32>().read() as usize;
        let uses = list.add(0x28).cast::<*mut Use>().read_unaligned();
        if n < 2 {
            return;
        }
        // Eight more, for the last read of eight.
        let mut few = std::mem::MaybeUninit::<[u64; FEW + 8]>::uninit();
        let mut many = Vec::new();
        let keys: *mut u64 = if n <= FEW {
            few.as_mut_ptr().cast()
        } else {
            many.reserve_exact(n + 8);
            many.as_mut_ptr()
        };
        for i in 0..n {
            keys.add(i).write((*uses.add(i)).key as u64);
        }
        for i in n..n + 8 {
            keys.add(i).write(0);
        }
        for i in 0..n - 1 {
            let key = keys.add(i).read();
            if key == 0 {
                continue;
            }
            let wanted = _mm512_set1_epi64(key as i64);
            let mut from = i + 1;
            while from < n {
                let mut same = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(keys.add(from).cast::<__m512i>()), wanted) as u32;
                if same != 0 {
                    if (key as *const u8).add(0x14).cast::<i16>().read() >= 0 {
                        break;
                    }
                    let to = &mut *uses.add(i);
                    while same != 0 {
                        let j = from + same.trailing_zeros() as usize;
                        same &= same - 1;
                        let other = &mut *uses.add(j);
                        to.a |= other.a;
                        to.b |= other.b;
                        to.c |= other.c;
                        to.d |= other.d & 0x1f;
                        other.key = std::ptr::null();
                        keys.add(j).write(0);
                    }
                }
                from += 8;
            }
        }
    }
}

/// Which of the two the processor has. Asked once, as in `safecopy`: the detection also asks the
/// operating system whether the wide registers are usable, which a feature bit alone does not say.
unsafe extern "win64" fn put_together(list: *const u8) {
    use std::sync::OnceLock;
    static WIDE: OnceLock<bool> = OnceLock::new();
    let wide = *WIDE.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"));
    // SAFETY: the AVX2 form is called only where the install gate found AVX2 and FMA, the wide
    // form only where AVX-512 was detected above; both read the title's list as its code does.
    unsafe {
        if wide {
            put_together_avx512(list)
        } else {
            put_together_avx2(list)
        }
    }
}

// 4eea9a0 -------------------------------------------------------------------

/// The frame's jobs, 32 bytes each: an object (if bit 0 of the word at 12 is
/// set), and at 16 what the job is told in its upper 56 bits.
const JOB_LIST: usize = 0x077a_e168;
const JOB_FRAME: usize = 0x077a_e494;

type Job = unsafe extern "win64" fn(*mut *const usize, *mut u8, u32, u64);

/// `queue`: the number of the next job, and how many there are.
unsafe extern "win64" fn run_jobs(queue: *mut u32) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    // SAFETY: the title's queue and list, as its code reads them; an object
    // is only followed where the title's code would, for a job taken here.
    unsafe {
        let frame = *(at(JOB_FRAME) as *const u32);
        let list = *(at(JOB_LIST) as *const *const u8);
        let next = AtomicU32::from_ptr(queue);
        let count = || queue.add(1).read_volatile();
        let object = |i: u32| {
            let job = list.add(i as usize * 32);
            if job.add(12).read() & 1 != 0 { job.cast::<*mut u8>().read() } else { std::ptr::null_mut() }
        };
        loop {
            let left = count().saturating_sub(next.load(Ordering::Relaxed));
            let take = (left / 64).clamp(1, 8);
            let first = next.fetch_add(take, Ordering::SeqCst);
            for i in first + 1..(first + take).min(count()) {
                let object = object(i);
                _mm_prefetch::<_MM_HINT_T0>(object.wrapping_add(0x28).cast());
                _mm_prefetch::<_MM_HINT_T0>(object.wrapping_add(0x90).cast());
            }
            for i in first..first + take {
                let count = count();
                if i >= count {
                    return;
                }
                if i + 1 < (first + take).min(count) {
                    let object = object(i + 1);
                    if !object.is_null() {
                        let model = object.add(0x28).cast::<*const i8>().read();
                        _mm_prefetch::<_MM_HINT_T0>(model);
                        _mm_prefetch::<_MM_HINT_T0>(model.wrapping_add(0x121));
                        _mm_prefetch::<_MM_HINT_T0>(model.wrapping_add(0x33d));
                    }
                }
                let object = object(i);
                let model = object.wrapping_add(0x28).cast::<*mut *const usize>().read();
                let told = list.add(i as usize * 32 + 16).cast::<u64>().read() >> 8;
                let run: Job = std::mem::transmute((*model).add(2).read());
                run(model, object, frame, told);
            }
        }
    }
}

// The stubs inside loops ----------------------------------------------------
//
// Each replaces whole instructions with a call to itself, runs them, and
// leaves every register and the flags the title still reads as they would
// have been. The scratch registers are ones the title writes before it reads
// them on every way on from there.
core::arch::global_asm!(
    r"
    .text
    .globl larp_cut_visible
    .globl larp_cut_visible_end
larp_cut_visible:
    test dword ptr [rcx + 4*rax], edx
    jne 2f
    lock or dword ptr [rcx + 4*rax], edx
2:  mov rcx, [rbp + r14 + 0x18]
    ret
larp_cut_visible_end:

    .globl larp_cut_cells
    .globl larp_cut_cells_end
larp_cut_cells:
    inc r13
    cmp ebx, 6
    jb 2f
    mov rax, [rsi + 0x4d0]
    mov rax, [rax + 8*r13 + 32]
    prefetcht0 [rax + 0x30]
    prefetcht0 [rax + 0xb4]
    prefetcht0 [rax + 0xc8]
2:  dec ebx
    ret
larp_cut_cells_end:

    .globl larp_cut_draws
    .globl larp_cut_draws_end
larp_cut_draws:
    add r14, 0x20
    lea rax, [r14 + 0xa0]
    cmp rax, r13
    jae 2f
    mov rax, [rbp + rax]
    prefetcht0 [rax + 0x90]
2:  cmp r13, r14
    ret
larp_cut_draws_end:

    // In: xmm2 the cell's middle, xmm3 the light, xmm5 what is enough (0.8),
    // r12 the light's data (direction, cosine, scale). Out: xmm15. Like the
    // title's loop it leaves xmm2, 3, 5, 8, 9, 12, 13 and rax alone.
    .globl larp_cut_lights
    .globl larp_cut_lights_end
larp_cut_lights:
    vbroadcastss ymm0, xmm2
    vmovshdup xmm1, xmm2
    vbroadcastss ymm1, xmm1
    vpermilps xmm4, xmm2, 0xaa
    vbroadcastss ymm4, xmm4
    vaddps ymm0, ymm0, [rip + 10f]
    vaddps ymm1, ymm1, [rip + 11f]
    vaddps ymm4, ymm4, [rip + 12f]
    vbroadcastss ymm6, xmm3
    vsubps ymm0, ymm6, ymm0
    vmovshdup xmm6, xmm3
    vbroadcastss ymm6, xmm6
    vsubps ymm1, ymm6, ymm1
    vpermilps xmm6, xmm3, 0xaa
    vbroadcastss ymm6, xmm6
    vsubps ymm4, ymm6, ymm4
    // The way to the light, made as long as 1 (one step of Newton's).
    vmulps ymm10, ymm0, ymm0
    vmulps ymm6, ymm1, ymm1
    vaddps ymm10, ymm10, ymm6
    vmulps ymm6, ymm4, ymm4
    vaddps ymm10, ymm10, ymm6
    vrsqrtps ymm6, ymm10
    vmulps ymm7, ymm6, ymm6
    vmulps ymm7, ymm10, ymm7
    vbroadcastss ymm11, [rip + 13f]
    vfmsub213ps ymm7, ymm11, ymm11
    vfnmsub132ps ymm7, ymm6, ymm6
    vxorps xmm15, xmm15, xmm15
    vcmpltps ymm6, ymm15, ymm10
    vbroadcastss ymm11, [rip + 14f]
    vmulps ymm0, ymm7, ymm0
    vmulps ymm1, ymm7, ymm1
    vmulps ymm4, ymm7, ymm4
    vblendvps ymm0, ymm11, ymm0, ymm6
    vblendvps ymm1, ymm11, ymm1, ymm6
    vblendvps ymm4, ymm11, ymm4, ymm6
    // Along the light's direction, between 0 and 1.
    vbroadcastss ymm6, [r12 + 0x10]
    vmulps ymm0, ymm6, ymm0
    vbroadcastss ymm6, [r12 + 0x14]
    vmulps ymm1, ymm6, ymm1
    vbroadcastss ymm6, [r12 + 0x18]
    vmulps ymm4, ymm6, ymm4
    vaddps ymm0, ymm0, ymm1
    vaddps ymm4, ymm4, ymm15
    vaddps ymm0, ymm0, ymm4
    vbroadcastss ymm11, [rip + 15f]
    vcmpltps ymm6, ymm0, ymm15
    vminps ymm0, ymm11, ymm0
    vandnps ymm0, ymm6, ymm0
    // Between the light's edge and its middle, smoothed.
    vbroadcastss ymm1, [r12 + 0x2c]
    vbroadcastss ymm14, [r12 + 0x34]
    vsubps ymm0, ymm0, ymm1
    vmulps ymm0, ymm14, ymm0
    vminps ymm6, ymm11, ymm0
    vcmpltps ymm4, ymm0, ymm15
    vandnps ymm0, ymm4, ymm6
    vmulps ymm6, ymm0, ymm0
    vbroadcastss ymm10, [rip + 16f]
    vbroadcastss ymm1, [rip + 17f]
    vfmadd213ps ymm10, ymm6, ymm1
    vmulps ymm7, ymm6, ymm6
    vmulps ymm7, ymm10, ymm7
    vsubps ymm0, ymm0, ymm7
    vfmadd213ps ymm0, ymm6, ymm7
    vcmpunordps ymm4, ymm0, ymm0
    vbroadcastss ymm1, xmm5
    vcmpltps ymm1, ymm1, ymm0
    vmovmskps esi, ymm4
    vmovmskps r10d, ymm1
    test esi, esi
    jne 3f
    test r10d, r10d
    jne 2f
    vextractf128 xmm4, ymm0, 1
    vmaxps xmm0, xmm0, xmm4
    vmovshdup xmm4, xmm0
    vmaxps xmm0, xmm0, xmm4
    vmovhlps xmm4, xmm0, xmm0
    vmaxss xmm0, xmm0, xmm4
    vmaxss xmm15, xmm15, xmm0
    ret
    // The first point that is enough: those before it are less.
2:  tzcnt r10d, r10d
    vmovd xmm4, r10d
    vpermps ymm0, ymm4, ymm0
    vmovaps xmm15, xmm0
    ret
    // Something is not a number: point by point, as the title does.
3:  sub rsp, 0x28
    vmovups [rsp], ymm0
    xor esi, esi
4:  vmaxss xmm15, xmm15, [rsp + 4*rsi]
    vucomiss xmm15, xmm5
    ja 5f
    inc esi
    cmp esi, 7
    jb 4b
5:  add rsp, 0x28
    ret
10: .float -8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
11: .float 0.0, 0.0, -8.0, 0.0, 8.0, 0.0, 0.0, 0.0
12: .float 0.0, 0.0, 0.0, 0.0, 0.0, -8.0, 8.0, 8.0
13: .float -0.5
14: .long 0x80000000
15: .float 1.0
16: .float -2.0
17: .float 3.0
larp_cut_lights_end:

    // esi: the place left, r14d: how many (sixteen to a group), r12: the
    // groups, ebx: the number wanted, ebp: which bits of it count. The place
    // to look at next to eax: the next used one with that number, or r14d.
    .globl larp_cut_walk
    .globl larp_cut_walk_end
larp_cut_walk:
    mov eax, 0x80808080
    vmovd xmm1, eax
    vpbroadcastd xmm1, xmm1
    mov eax, r14d
    cmp esi, r14d
    je 5f
    inc esi
2:  cmp esi, r14d
    jae 5f
    mov ecx, esi
    shr ecx, 4
    imul rcx, rcx, 0x190
    add rcx, r12
    vpcmpeqb xmm0, xmm1, [rcx + 0x10]
    vpmovmskb r8d, xmm0
    xor r8d, 0xffff
    mov edx, esi
    and edx, 15
    shrx r8d, r8d, edx
    shlx r8d, r8d, edx
    and esi, -16
3:  test r8d, r8d
    je 4f
    tzcnt edx, r8d
    blsr r8d, r8d
    lea r9d, [rdx + 2*rdx]
    mov r9d, [rcx + 8*r9 + 0x2c]
    xor r9d, ebx
    test r9d, ebp
    jne 3b
    lea eax, [rsi + rdx]
    ret
4:  add esi, 16
    jmp 2b
5:  ret
larp_cut_walk_end:

    .globl larp_cut_up
    .globl larp_cut_up_end
larp_cut_up:
    xor r11d, r11d
1:  vmovdqu ymm0, [r10 + r11]
    vptest ymm0, ymm0
    je 3f
    vmovdqu ymm1, [rcx + r11 + 0x310]
    vpxor ymm2, ymm1, ymm0
    vpand ymm0, ymm1, ymm0
    vmovdqu [rcx + r11 + 0x310], ymm2
    vmovdqu ymm1, [rcx + r11 + 0x530]
    vpxor ymm3, ymm1, ymm0
    vpand ymm0, ymm1, ymm0
    vmovdqu [rcx + r11 + 0x530], ymm3
    vpor ymm1, ymm3, ymm2
    vmovdqu ymm2, [rcx + r11 + 0x750]
    vpxor ymm3, ymm2, ymm0
    vpand ymm0, ymm2, ymm0
    vmovdqu [rcx + r11 + 0x750], ymm3
    vpor ymm1, ymm3, ymm1
    vmovdqu ymm2, [rcx + r11 + 0x970]
    vpxor ymm3, ymm2, ymm0
    vpand ymm0, ymm2, ymm0
    vmovdqu [rcx + r11 + 0x970], ymm3
    vpor ymm1, ymm3, ymm1
    vmovdqu ymm2, [rcx + r11 + 0xb90]
    vpxor ymm3, ymm2, ymm0
    vpand ymm0, ymm2, ymm0
    vmovdqu [rcx + r11 + 0xb90], ymm3
    vpor ymm1, ymm3, ymm1
    vmovdqu ymm2, [rcx + r11 + 0xdb0]
    vpxor ymm3, ymm2, ymm0
    vpand ymm0, ymm2, ymm0
    vmovdqu [rcx + r11 + 0xdb0], ymm3
    vpor ymm1, ymm3, ymm1
    vpxor ymm0, ymm0, [rcx + r11 + 0xfd0]
    vpor ymm1, ymm0, ymm1
    vmovdqu [rcx + r11 + 0xfd0], ymm0
2:  vmovdqu [rcx + r11 + 0x11f0], ymm1
    add r11, 32
    cmp r11, 0x220
    jne 1b
    vzeroupper
    ret
3:  vmovdqu ymm1, [rcx + r11 + 0x310]
    vpor ymm1, ymm1, [rcx + r11 + 0x530]
    vpor ymm1, ymm1, [rcx + r11 + 0x750]
    vpor ymm1, ymm1, [rcx + r11 + 0x970]
    vpor ymm1, ymm1, [rcx + r11 + 0xb90]
    vpor ymm1, ymm1, [rcx + r11 + 0xdb0]
    vpor ymm1, ymm1, [rcx + r11 + 0xfd0]
    jmp 2b
larp_cut_up_end:
    "
);

unsafe extern "C" {
    static larp_cut_visible: u8;
    static larp_cut_visible_end: u8;
    static larp_cut_cells: u8;
    static larp_cut_cells_end: u8;
    static larp_cut_draws: u8;
    static larp_cut_draws_end: u8;
    static larp_cut_walk: u8;
    static larp_cut_walk_end: u8;
    static larp_cut_up: u8;
    static larp_cut_up_end: u8;
    static larp_cut_lights: u8;
    static larp_cut_lights_end: u8;
}

struct Site {
    bit: u32,
    name: &'static str,
    rva: usize,
    /// Whole instructions there now.
    old: &'static [u8],
    new: New,
}

enum New {
    /// The function's own code is never run again.
    Instead(usize),
    /// The function's own code stays reachable through the word.
    Around(usize, &'static AtomicUsize),
    /// A call to a copy of this code.
    Stub(*const u8, *const u8),
    /// The same in place of a whole loop: the title goes on at this address.
    Loop(*const u8, *const u8, usize),
}

fn sites() -> [Site; 25] {
    let s = |bit, name, rva, old, new| Site { bit, name, rva, old, new };
    [
        // push r15; push r14; push r13; push r12; push rsi; push rdi
        s(ALLOC, "frame memory", 0x31e30, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57],
            New::Around(if block_bytes() != 0 { alloc_own as *const () } else { alloc as *const () } as usize, &ALLOC_AS_WAS)),
        // and edx, 0xfffffff; cmp edx, 0xfffffff; je
        s(MARK, "mark", 0x4d9edf0,
            &[0x81, 0xe2, 0xff, 0xff, 0xff, 0x0f, 0x81, 0xfa, 0xff, 0xff, 0xff, 0x0f, 0x74, 0x3c],
            New::Instead(mark as *const () as usize)),
        // lock or [rcx + 4*rax], edx; mov rcx, [rbp + r14 + 0x18]
        s(VISIBLE, "visible", 0x4f2ad75, &[0xf0, 0x09, 0x14, 0x81, 0x4a, 0x8b, 0x4c, 0x35, 0x18],
            New::Stub(&raw const larp_cut_visible, &raw const larp_cut_visible_end)),
        // sub rsp, 0x28; mov edx, ecx; test dl, 1; je; lea rcx, [rsp + 0x24]
        s(CELL, "cell", 0x4e530b0,
            &[0x48, 0x83, 0xec, 0x28, 0x89, 0xca, 0xf6, 0xc2, 0x01, 0x74, 0x17, 0x48, 0x8d, 0x4c, 0x24, 0x24],
            New::Instead(cell as *const () as usize)),
        // inc r13; dec ebx
        s(AHEAD_CELLS, "cells ahead", 0x227a517, &[0x49, 0xff, 0xc5, 0xff, 0xcb],
            New::Stub(&raw const larp_cut_cells, &raw const larp_cut_cells_end)),
        // add r14, 0x20; cmp r13, r14
        s(AHEAD_DRAWS, "draws ahead", 0x4f2ac90, &[0x49, 0x83, 0xc6, 0x20, 0x4d, 0x39, 0xf5],
            New::Stub(&raw const larp_cut_draws, &raw const larp_cut_draws_end)),
        // push rsi; sub rsp, 0x20; mov esi, ecx; call; and esi, 0xfffffff (cut short)
        s(MARKED, "marked", 0x4e51f40,
            &[0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0xe8, 0x54, 0xce, 0xf4, 0xff, 0x81, 0xe6, 0xff, 0xff, 0xff, 0x0f],
            New::Instead(marked as *const () as usize)),
        // push r15; push r14; push r12; push rsi; push rdi; push rbx; sub rsp, 0x28; mov eax, 1 (cut short)
        s(JOBS, "jobs", 0x4eea9a0,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0xb8, 0x01, 0x00, 0x00, 0x00],
            New::Instead(run_jobs as *const () as usize)),
        // vmovaps xmm1, [rip + ..]; vmovaps [rbp - 0x40], xmm1
        s(LIGHTS, "lights", 0x550cdf7,
            &[0xc5, 0xf8, 0x28, 0x0d, 0xb1, 0x19, 0xc6, 0x00, 0xc5, 0xf8, 0x29, 0x4d, 0xc0],
            New::Loop(&raw const larp_cut_lights, &raw const larp_cut_lights_end, 0x550cf4a)),
        // push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx
        s(TRIANGLES, "points in triangles", 0x4da0750,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
            New::Around(blend as *const () as usize, &BLEND_AS_WAS)),
        // the same
        s(SKIN, "skin", 0x4e333f0,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
            New::Around(super::skin::skin as *const () as usize, &super::skin::AS_WAS)),
        // push rsi; push rdi; push rbx; mov r9d, [rcx + 0x24]; cmp r9d, 2; jb
        s(TWICE, "twice in a list", 0x50a1190,
            &[0x56, 0x57, 0x53, 0x44, 0x8b, 0x49, 0x24, 0x41, 0x83, 0xf9, 0x02, 0x0f, 0x82, 0xba, 0x00, 0x00, 0x00],
            New::Instead(put_together as *const () as usize)),
        // push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx
        s(OCCLUDERS, "occluders", 0x4de9760,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
            New::Around(super::occluders::occluders as *const () as usize, &super::occluders::AS_WAS)),
        // push r14; push rsi; push rdi; push rbx; sub rsp, 0x28
        s(BORROWED, "shader parameter", 0x1d7580,
            &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28],
            New::Around(super::borrowed::parameter_hook as *const () as usize, &super::borrowed::PARAMETER_AS_WAS)),
        // push rsi; push rdi; sub rsp, 0x68; vmovaps [rsp + 0x50], xmm11
        s(FIND, "point in triangles", 0x4da09d0,
            &[0x56, 0x57, 0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50],
            New::Around(super::triangles::find as *const () as usize, &super::triangles::AS_WAS)),
        // sub rsp, 0x68; vmovaps [rsp + 0x50], xmm11; vmovaps [rsp + 0x40], xmm10
        s(FILTERS, "filter twice", 0x4dccdd0,
            &[0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50, 0xc5, 0x78, 0x29, 0x54, 0x24, 0x40],
            New::Instead(super::filters::twice as *const () as usize)),
        // push rbp; push rsi; push rdi; push rbx; sub rsp, 0x5b8; lea rbp, [rsp + 0x80]
        s(FILTERS, "filter once", 0x4dcd7d0,
            &[0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x05, 0x00, 0x00, 0x48, 0x8d, 0xac, 0x24, 0x80, 0x00, 0x00, 0x00],
            New::Instead(super::filters::once as *const () as usize)),
        // push rsi; cmp [rcx + 0x1c], 0; je; cmp edx, -1; je
        s(PLACE, "place of a key", 0x47dc0,
            &[0x56, 0x83, 0x79, 0x1c, 0x00, 0x74, 0x6a, 0x83, 0xfa, 0xff, 0x0f, 0x84, 0x84, 0x00, 0x00, 0x00],
            New::Instead(super::lookups::place as *const () as usize)),
        // push rsi; push rdi; sub rsp, 0x48; vmovaps [rsp + 0x30], xmm9; vmovaps [rsp + 0x20], xmm8
        s(NEAR, "spheres near", 0x54c03e0,
            &[0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30, 0xc5, 0x78, 0x29, 0x44, 0x24, 0x20],
            New::Instead(super::lookups::near as *const () as usize)),
        // push r15; push r14; push r12; push rsi; push rdi; push rbx; sub rsp, 0x38
        s(NO_GROUPS, "meshes of no groups", 0x555e800,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38],
            New::Around(mesh_draw as *const () as usize, &MESH_DRAW_AS_WAS)),
        // push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x28
        s(NO_GROUPS, "parts of no groups", 0x6b210,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28],
            New::Around(model_part as *const () as usize, &PART_AS_WAS)),
        // push rsi; mov rax, [rcx + 0xf0010]; mov edx, [rax + 8]; test rdx, rdx
        s(EMPTY, "table emptied", 0x55ae100,
            &[0x56, 0x48, 0x8b, 0x81, 0x10, 0x00, 0x0f, 0x00, 0x8b, 0x50, 0x08, 0x48, 0x85, 0xd2],
            New::Instead(super::lookups::empty as *const () as usize)),
        // mov eax, r14d; cmp esi, r14d; je; inc esi
        s(WALK, "table walk", 0x2363235, &[0x44, 0x89, 0xf0, 0x44, 0x39, 0xf6, 0x74, 0x2f, 0xff, 0xc6],
            New::Loop(&raw const larp_cut_walk, &raw const larp_cut_walk_end, 0x236326c)),
        // xor r11d, r11d; nop
        s(COUNTERS, "counters up", 0x4e54033,
            &[0x45, 0x31, 0xdb, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            New::Loop(&raw const larp_cut_up, &raw const larp_cut_up_end, 0x4e54135)),
        // movsx rax, dx; mov rdx, -0x220; mov eax, eax; imul rax, rax, 0x220
        s(COUNTERS, "counters down", 0x4e53ad0,
            &[0x48, 0x0f, 0xbf, 0xc2, 0x48, 0xc7, 0xc2, 0xe0, 0xfd, 0xff, 0xff, 0x89, 0xc0, 0x48, 0x69, 0xc0, 0x20, 0x02, 0x00, 0x00],
            New::Instead(counters_down as *const () as usize)),
    ]
}

/// The switch: all unless `LARP_TITLE_CUTS` says otherwise.
pub(super) fn wanted() -> u32 {
    let Ok(text) = std::env::var("LARP_TITLE_CUTS") else {
        return u32::MAX;
    };
    let text = text.trim();
    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => text.parse(),
    }
    .unwrap_or(0)
}

/// # Safety
/// The title's image is mapped at `base`, its hash checked, none of it running.
unsafe fn put(base: usize, site: &Site) -> Result<(), larp_loader::DetourError> {
    let target = base + site.rva;
    // SAFETY: the caller's promise; the bytes are compared before the write.
    unsafe {
        match site.new {
            New::Around(hook, was) => larp_loader::detour(target, site.old, &[], hook, was),
            New::Stub(from, to) => larp_loader::call_stub(
                target,
                site.old,
                std::slice::from_raw_parts(from, to.addr() - from.addr()),
            ),
            New::Loop(from, to, on) => {
                larp_loader::call_stub(target, site.old, std::slice::from_raw_parts(from, to.addr() - from.addr()))?;
                // Behind the call: on past the loop.
                let mut jump = [0xe9, 0, 0, 0, 0];
                jump[1..].copy_from_slice(&((on - (site.rva + 10)) as u32).to_le_bytes());
                larp_loader::patch(target + 5, &[0x90; 5], &jump)
            }
            New::Instead(hook) => {
                let mut jump = vec![0x90u8; site.old.len()];
                jump[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
                jump[6..14].copy_from_slice(&(hook as u64).to_le_bytes());
                larp_loader::patch(target, site.old, &jump)
            }
        }
    }
}

pub(super) fn install(base: usize, info: &larp_pe::ImageInfo, wanted: u32) {
    let wanted = if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") { wanted } else { wanted & !(COUNTERS | LIGHTS | TRIANGLES | SKIN | TWICE | WALK | OCCLUDERS | NEAR | EMPTY | BORROWED) };
    let sites: Vec<Site> = sites().into_iter().filter(|s| wanted & s.bit != 0).collect();
    let mut spans: Vec<_> = sites.iter().map(|s| (s.rva as u64, (s.rva + s.old.len()) as u64, None)).collect();
    if let Err(e) = verify_image_spans(base, info, &mut spans) {
        tracing::warn!("title cuts skipped: {e}");
        return;
    }
    BASE.store(base, Ordering::Release);
    let mut done = Vec::new();
    for site in &sites {
        // SAFETY: called before the title runs, with the image's hash checked.
        match unsafe { put(base, site) } {
            Ok(()) => done.push(site.name),
            Err(e) => tracing::warn!("title cut \"{}\" skipped: {e}", site.name),
        }
    }
    tracing::info!("title cuts in place (LARP_TITLE_CUTS={wanted:#x}): {}", done.join(", "));
}

#[cfg(test)]
mod tests {
    use super::*;

    // f32 probe(code, middle, light, data): runs the title's loop, or ours,
    // with the registers as they are where it begins.
    core::arch::global_asm!(
        r"
    .text
    .globl larp_test_lights
larp_test_lights:
    push rbp
    push rsi
    push r12
    push r13
    sub rsp, 0x1a8
    vmovups [rsp + 0x100], xmm6
    vmovups [rsp + 0x110], xmm7
    vmovups [rsp + 0x120], xmm8
    vmovups [rsp + 0x130], xmm9
    vmovups [rsp + 0x140], xmm10
    vmovups [rsp + 0x150], xmm11
    vmovups [rsp + 0x160], xmm12
    vmovups [rsp + 0x170], xmm13
    vmovups [rsp + 0x180], xmm14
    vmovups [rsp + 0x190], xmm15
    lea rbp, [rsp + 0x50]
    and rbp, -16
    vmovups xmm2, [rdx]
    vmovups xmm3, [r8]
    mov r12, r9
    lea r9, [rbp - 0x40]
    mov r13, r9
    xor esi, esi
    mov eax, 0x3f800000
    vmovd xmm9, eax
    mov eax, 0xc0000000
    vmovd xmm8, eax
    mov eax, 0x3f4ccccd
    vmovd xmm5, eax
    vxorps xmm12, xmm12, xmm12
    vxorps xmm13, xmm13, xmm13
    vxorps xmm15, xmm15, xmm15
    call rcx
    vmovaps xmm0, xmm15
    vmovups xmm6, [rsp + 0x100]
    vmovups xmm7, [rsp + 0x110]
    vmovups xmm8, [rsp + 0x120]
    vmovups xmm9, [rsp + 0x130]
    vmovups xmm10, [rsp + 0x140]
    vmovups xmm11, [rsp + 0x150]
    vmovups xmm12, [rsp + 0x160]
    vmovups xmm13, [rsp + 0x170]
    vmovups xmm14, [rsp + 0x180]
    vmovups xmm15, [rsp + 0x190]
    vzeroupper
    add rsp, 0x1a8
    pop r13
    pop r12
    pop rsi
    pop rbp
    ret
"
    );
    unsafe extern "win64" {
        fn larp_test_lights(code: usize, middle: *const f32, light: *const f32, data: *const u8) -> f32;
    }

    /// A light near the grid's middle: position, data (direction, cosine,
    /// scale), and a cell, as the title has them.
    fn light(rng: &mut Rng, odd: bool) -> ([f32; 4], [f32; 14], [f32; 4]) {
        let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let pos = [unit() * 240.0, unit() * 240.0, unit() * 120.0, 0.0];
        let mut dir = [unit(), unit(), unit()];
        let long = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
        dir = dir.map(|v| v / long);
        let (outer, more) = (unit() * 0.99, unit().abs() * 0.5 + 0.001);
        let reach = 60.0;
        let grid = |v: f32| (v / 16.0).floor() * 16.0 + 8.0;
        let cell = [grid(pos[0] + unit() * reach), grid(pos[1] + unit() * reach), grid(pos[2] + unit() * reach), 0.0];
        let mut data = [0.0; 14];
        data[4..7].copy_from_slice(&dir);
        data[11] = outer;
        data[13] = 1.0 / more;
        let (mut pos, mut data) = (pos, data);
        if odd {
            let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e30, f32::MIN_POSITIVE, 1.0];
            for _ in 0..1 + rng.below(3) {
                let v = values[rng.below(8) as usize];
                match rng.below(8) {
                    i @ 0..3 => pos[i as usize] = v,
                    i @ 3..6 => data[i as usize + 1] = v,
                    6 => data[11] = v,
                    _ => data[13] = v,
                }
            }
            if rng.below(3) == 0 {
                // On the very point: no way to the light at all.
                pos = cell;
                pos[rng.below(3) as usize] += [0.0, 8.0, -8.0][rng.below(3) as usize];
            }
        }
        (pos, data, cell)
    }

    /// The lights' loop in the mapped image, with a return behind it.
    unsafe fn their_lights() -> usize {
        // SAFETY: a page of the mapped image, of which only this loop is run.
        unsafe {
            open(at(0x550cf4a), 1);
            (at(0x550cf4a) as *mut u8).write(0xc3);
        }
        at(0x550cdf7)
    }

    // u32 walk(code, groups, place, places, number)
    core::arch::global_asm!(
        r"
    .text
    .globl larp_test_walk
larp_test_walk:
    mov rax, [rsp + 0x28]
    push rbx
    push rbp
    push rsi
    push r12
    push r13
    push r14
    sub rsp, 0x28
    mov ebx, eax
    mov ebp, 0x3fffff
    mov r12, rdx
    mov esi, r8d
    xor r13d, r13d
    mov r14d, r9d
    call rcx
    add rsp, 0x28
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rbp
    pop rbx
    ret
"
    );
    unsafe extern "win64" {
        fn larp_test_walk(code: usize, groups: *const u8, place: u32, places: u32, number: u32) -> u32;
    }

    /// The title's loop, asked again until what it finds has the number (what
    /// it does with others is nothing), and ours.
    /// Coefficients of a real filter: low, high or band pass, notch, peak, shelf-like.
    fn coefficients(rng: &mut Rng) -> [f32; 5] {
        let mut unit = || (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let w = std::f64::consts::TAU * 20.0 * (900.0f64).powf(unit()) / 48000.0;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * 0.3 * (40.0f64).powf(unit()));
        let gain = 10.0f64.powf(unit() - 0.5);
        let b = match (unit() * 5.0) as u32 {
            0 => [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
            1 => [(1.0 + cos) / 2.0, -1.0 - cos, (1.0 + cos) / 2.0],
            2 => [alpha, 0.0, -alpha],
            3 => [1.0, -2.0 * cos, 1.0],
            _ => [1.0 + alpha * gain, -2.0 * cos, 1.0 - alpha * gain],
        };
        let a0 = 1.0 + alpha;
        [b[0] / a0, b[1] / a0, b[2] / a0, -2.0 * cos / a0, (1.0 - alpha) / a0].map(|v| v as f32)
    }

    /// The exact answer, near enough: the filter in f64, once or two times.
    fn exact(samples: &[f32], c: [f32; 5], state: [f32; 4], twice: bool) -> Vec<f64> {
        let [b0, b1, b2, a1, a2] = c.map(f64::from);
        let mut s = state.map(f64::from);
        samples
            .iter()
            .map(|&x| {
                let mut x = f64::from(x);
                if twice {
                    for s in s.chunks_mut(2) {
                        let y = b0 * x + s[0];
                        (s[0], s[1]) = (s[1] + b1 * x - a1 * y, b2 * x - a2 * y);
                        x = y;
                    }
                    x
                } else {
                    let y = b0 * x + b1 * s[2] + b2 * s[3] - a1 * s[0] - a2 * s[1];
                    s = [y, s[0], x, s[2]];
                    y
                }
            })
            .collect()
    }

    #[test]
    fn filters_sound_the_same() {
        use super::super::filters::{self, Filter};
        let Some(base) = image() else { return };
        #[repr(align(32))]
        struct Sound([f32; 256]);
        #[repr(align(32))]
        struct State([f32; 4]);
        let mut rng = Rng(0x5eed_f117);
        for (rva, ours, two) in [(0x4dccdd0usize, filters::twice as Filter, true), (0x4dcd7d0, filters::once as Filter, false)] {
            // SAFETY: the title's leaf function, on sounds made for it.
            let theirs: Filter = unsafe { std::mem::transmute(base + rva) };
            let (mut worst, mut sum) = ([0.0f64; 2], [0.0f64; 2]);
            let mut most_worse = 0.0f64;
            for _ in 0..3000 {
                let c = coefficients(&mut rng);
                // Ten blocks one after the other: each goes on from its own state.
                let mut states = [State([0.0; 4]), State([0.0; 4])];
                let (mut whole, mut out) = (Vec::new(), [Vec::new(), Vec::new()]);
                let (kind, tone) = (rng.below(3), rng.below(1000) as f32 / 1000.0);
                for block in 0..10 {
                    let mut sound = Sound([0.0; 256]);
                    for (n, v) in sound.0.iter_mut().enumerate() {
                        let noise = (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                        *v = match kind {
                            0 => noise,
                            1 => ((block * 256 + n) as f32 * tone).sin(),
                            _ => if block == 0 { noise * 0.1 } else { 0.0 },
                        };
                    }
                    whole.extend_from_slice(&sound.0);
                    for (i, f) in [theirs, ours].into_iter().enumerate() {
                        let mut sound = Sound(sound.0);
                        // SAFETY: as above.
                        unsafe { f(sound.0.as_mut_ptr(), c[0], c[1], c[2], c[3], c[4], &mut states[i].0) };
                        out[i].extend_from_slice(&sound.0);
                    }
                }
                let exact = exact(&whole, c, [0.0; 4], two);
                let loud = exact.iter().fold(1e-6f64, |m, v| m.max(v.abs()));
                let off = [0, 1].map(|i| out[i].iter().zip(&exact).fold(0.0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs())) / loud);
                for i in 0..2 {
                    worst[i] = worst[i].max(off[i]);
                    sum[i] += off[i] / 3000.0;
                }
                most_worse = most_worse.max(off[1] / off[0].max(1e-7));
            }
            eprintln!("{rva:x}: furthest from exact, title {:.2e} ours {:.2e}; mean {:.2e} {:.2e}; ours at most {most_worse:.1} times the title's", worst[0], worst[1], sum[0], sum[1]);
            assert!(worst[1] <= worst[0] * 2.0 && sum[1] <= sum[0] * 1.5, "ours is further off");

            // A state put in is taken up as the title takes it, and what is left behind too.
            for _ in 0..2000 {
                let c = coefficients(&mut rng);
                let mut some = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                let start: [f32; 4] = std::array::from_fn(|_| some());
                let sound: [f32; 256] = std::array::from_fn(|_| some());
                let [(a, sa), (b, sb)] = [theirs, ours].map(|f| {
                    let (mut sound, mut state) = (Sound(sound), State(start));
                    // SAFETY: as above.
                    unsafe { f(sound.0.as_mut_ptr(), c[0], c[1], c[2], c[3], c[4], &mut state.0) };
                    (sound.0, state.0)
                });
                let loud = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                let right = exact(&sound, c, start, two);
                assert!(right.iter().zip(&b).all(|(a, b)| (a - f64::from(*b)).abs() < f64::from(loud) * 2e-3), "{c:?} {start:?}");
                // (Of the first time the sound is not seen: by its own numbers.)
                for (sa, sb) in sa.chunks(2).zip(sb.chunks(2)) {
                    let loud = sa.iter().fold(loud, |m, v| m.max(v.abs()));
                    assert!(sa.iter().zip(sb).all(|(a, b)| (a - b).abs() < loud * 3e-2), "{c:?} {sa:?} {sb:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "a measurement"]
    fn filters_cost() {
        use super::super::filters::{self, Filter};
        let Some(base) = image() else { return };
        #[repr(align(32))]
        struct Both([f32; 256], [f32; 4]);
        let mut rng = Rng(77);
        for (rva, ours) in [(0x4dccdd0usize, filters::twice as Filter), (0x4dcd7d0, filters::once as Filter)] {
            // SAFETY: as in `filters_sound_the_same`.
            let theirs: Filter = unsafe { std::mem::transmute(base + rva) };
            let sets: Vec<_> = (0..64).map(|_| coefficients(&mut rng)).collect();
            let noise: [f32; 256] = std::array::from_fn(|_| (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
            let mut b = Both([0.0; 256], [0.0; 4]);
            let mut best = [f64::MAX; 2];
            for _ in 0..200 {
                for (i, f) in [theirs, ours].into_iter().enumerate() {
                    b.1 = [0.0; 4];
                    let t = std::time::Instant::now();
                    for c in &sets {
                        b.0.copy_from_slice(&noise);
                        // SAFETY: as above.
                        unsafe { f(b.0.as_mut_ptr(), c[0], c[1], c[2], c[3], c[4], &mut b.1) };
                    }
                    best[i] = best[i].min(t.elapsed().as_nanos() as f64 / 64.0);
                }
            }
            eprintln!("{rva:x}: title {:.0} ns, ours {:.0} ns a call", best[0], best[1]);
        }
    }

    #[test]
    fn a_point_is_found_in_the_same_triangle() {
        use super::super::triangles::{self, Find};
        let Some(base) = image() else { return };
        // SAFETY: the title's leaf function, with triangles made for it.
        unsafe {
            let theirs: Find = std::mem::transmute(base + 0x4da09d0);
            triangles::AS_WAS.store(base + 0x4da09d0, Ordering::Release);
            #[repr(C, align(16))]
            #[derive(Clone, Copy)]
            struct Row([[f32; 4]; 3]);
            let mut rng = Rng(0xf17d);
            let mut found = 0;
            for round in 0..200_000 {
                let count = rng.below(70) as usize;
                let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                let mut rows: Vec<Row> = (0..count.max(1)).map(|_| {
                    let (a, b) = ([unit() * 4.0, unit() * 4.0, unit()], [unit() * 4.0, unit() * 4.0, unit()]);
                    Row([[a[0], a[1], a[2], unit()], [b[0], b[1], b[2], unit()], [-a[0] - b[0], -a[1] - b[1], 1.0 - a[2] - b[2], unit()]])
                }).collect();
                let mut point = Row([[unit(), unit(), 1.0, unit()]; 3]);
                if round % 2 == 0 {
                    let odd = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::MIN, 1e38];
                    for _ in 0..rng.below(8) {
                        rows[rng.below(count.max(1) as u64) as usize].0[rng.below(3) as usize][rng.below(3) as usize] = odd[rng.below(8) as usize];
                    }
                    if rng.below(12) == 0 {
                        point.0[0][rng.below(3) as usize] = odd[rng.below(8) as usize];
                    }
                    let (i, j) = (rng.below(rows.len() as u64) as usize, rng.below(rows.len() as u64) as usize);
                    rows[i] = rows[j];
                }
                let mut of = [0u64; 2];
                of[0] = (count as u64) << 32;
                of[1] = rows.as_ptr() as u64;
                let kind = rng.below(2) as u32 * 2;
                let [a, b] = [theirs, triangles::find as Find].map(|f| {
                    let mut out = Row([[7.0; 4]; 3]);
                    let which = f(kind, point.0.as_ptr(), of.as_ptr().cast(), out.0.as_mut_ptr());
                    (which, out.0[0].map(|w| if w.is_nan() { 1 } else { w.to_bits() }))
                });
                assert_eq!(a, b, "{count} triangles, round {round}");
                found += u32::from(a.0 != u32::MAX);
            }
            assert!(found > 150_000, "{found}");
            for count in [2usize, 4, 6, 8, 12, 24, 64, 200] {
                let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                let rows: Vec<Row> = (0..count).map(|_| {
                    let (a, b) = ([unit() * 4.0, unit() * 4.0, unit()], [unit() * 4.0, unit() * 4.0, unit()]);
                    Row([[a[0], a[1], a[2], 0.0], [b[0], b[1], b[2], 0.0], [-a[0] - b[0], -a[1] - b[1], 1.0 - a[2] - b[2], 0.0]])
                }).collect();
                let points: Vec<Row> = (0..256).map(|_| Row([[unit(), unit(), 1.0, 0.0]; 3])).collect();
                let of = [(count as u64) << 32, rows.as_ptr() as u64];
                let mut best = [f64::MAX; 2];
                for _ in 0..100 {
                    for (i, f) in [theirs, triangles::find as Find].into_iter().enumerate() {
                        let mut out = Row([[0.0; 4]; 3]);
                        let t = std::time::Instant::now();
                        for p in &points {
                            std::hint::black_box(f(0, p.0.as_ptr(), of.as_ptr().cast(), out.0.as_mut_ptr()));
                        }
                        best[i] = best[i].min(t.elapsed().as_nanos() as f64 / 256.0);
                    }
                }
                println!("one point in {count} triangles: {:.0} -> {:.0} ns a point", best[0], best[1]);
            }
        }
    }

    /// The bytes the sites are found by, in the image itself.
    #[test]
    fn every_site_is_there() {
        let Some(base) = image() else { return };
        for site in sites() {
            // SAFETY: inside the mapped image.
            let there = unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.old.len()) };
            assert_eq!(there, site.old, "{}", site.name);
        }
    }

    #[test]
    fn places_of_keys_are_the_same() {
        use super::super::lookups::{Place, place};
        let Some(base) = image() else { return };
        // SAFETY: the title's leaf function, with tables made for it.
        let theirs: Place = unsafe { std::mem::transmute(base + 0x47dc0) };
        let mut rng = Rng(0x9_1ace);
        let mut found = 0u32;
        for round in 0..300_000 {
            let mut of = [0u64; 16];
            let size = [0u32, 1, 2, 8, 64, 256][rng.below(6) as usize];
            let mut pairs = vec![[u32::MAX, 0xdead_beef]; size.max(1) as usize];
            let mut keys = vec![0, 1, u32::MAX, 0xffff];
            for _ in 0..rng.below(u64::from(size).max(1)) {
                let key = [rng.below(300) as u32, rng.next() as u32][rng.below(2) as usize];
                let mut at = key as usize & (size.max(1) as usize - 1);
                while pairs[at][0] != u32::MAX && pairs[at][0] != key {
                    at = (at + 1) & (pairs.len() - 1);
                }
                pairs[at] = [key, rng.next() as u32];
                keys.push(key);
            }
            // (The title goes round for ever in a table without a free place.)
            if size != 0 && pairs.iter().all(|p| p[0] != u32::MAX) {
                pairs[0][0] = u32::MAX;
            }
            let mut item = [0u32; 8];
            item[7] = [0, 1, 77, u32::MAX][rng.below(4) as usize];
            keys.push(77);
            of[3] = u64::from(size) | u64::from(rng.below(3) != 0) << 32;
            of[4] = pairs.as_ptr() as u64;
            of[5] = item.as_ptr() as u64;
            of[13] = [0u64, 1, 2, 300, 0xffff][rng.below(5) as usize] << 32;
            for _ in 0..4 {
                let key = match rng.below(3) {
                    0 => rng.below(320) as u32,
                    _ => keys[rng.below(keys.len() as u64) as usize],
                };
                let [a, b] = [theirs, place as Place].map(|f| {
                    let mut to = 0x5555_5555u32;
                    // SAFETY: as above.
                    let is = unsafe { f(of.as_ptr().cast(), key, &mut to) } & 0xff;
                    (is, to)
                });
                assert_eq!(a, b, "key {key:#x}, size {size}, round {round}");
                found += a.0;
            }
        }
        assert!(found > 200_000, "{found}");
    }

    #[test]
    fn the_same_spheres_are_near() {
        use super::super::lookups::{Near, near};
        let Some(base) = image() else { return };
        // SAFETY: the title's leaf function, with spheres made for it.
        let theirs: Near = unsafe { std::mem::transmute(base + 0x54c03e0) };
        #[repr(align(32))]
        struct Lanes([f32; 256]);
        let mut rng = Rng(0x5_9e4e);
        let mut found = 0u32;
        for round in 0..100_000 {
            let wide = [0.02f32, 0.3, 1.0, 3.0][rng.below(4) as usize];
            let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::MAX, 0.0];
            let mut lanes = |scale: f32, off: f32| {
                let mut v = Lanes(std::array::from_fn(|_| ((rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale + off));
                if round % 3 == 0 {
                    for _ in 0..4 {
                        v.0[rng.below(256) as usize] = odd[rng.below(6) as usize];
                    }
                }
                v
            };
            let (x, y, z, radii) = (lanes(1.0, 0.0), lanes(1.0, 0.0), lanes(1.0, 0.0), lanes(wide, 0.0));
            let there = rng.below(257);
            let spheres = [there, x.0.as_ptr() as u64, y.0.as_ptr() as u64, z.0.as_ptr() as u64, radii.0.as_ptr() as u64];
            let point: [f32; 3] = std::array::from_fn(|_| rng.below(100) as f32 / 50.0 - 1.0);
            let (first, end, had) = (rng.below(33) as u32, rng.below(33) as u32, rng.below(5) as u32);
            let [a, b] = [theirs, near as Near].map(|f| {
                let (mut n, mut d) = (vec![9u32; 280], vec![9f32; 280]);
                // SAFETY: as above; room for eight behind the last.
                let count = unsafe { f(n.as_mut_ptr(), d.as_mut_ptr(), had, spheres.as_ptr().cast(), first, end, &point) };
                n.truncate(count as usize);
                (count, n, d[..count as usize].iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            });
            assert_eq!(a, b, "round {round}: {first}..{end} of {there}");
            found += a.0;
        }
        assert!(found > 100_000, "{found}");
    }

    #[test]
    fn a_table_is_emptied_the_same() {
        use super::super::lookups::{Empty, empty};
        let Some(base) = image() else { return };
        // SAFETY: the title's leaf function, with a table made for it.
        let theirs: Empty = unsafe { std::mem::transmute(base + 0x55ae100) };
        let mut rng = Rng(0xe_3911);
        let mut owner = vec![0u64; 0xf0020 / 8];
        for round in 0..30_000 {
            let chains = rng.below(100) as usize;
            let count = rng.below(60) as usize;
            // Which chain each node is in; the count is sometimes not theirs.
            let of: Vec<usize> = (0..count).map(|_| rng.below(chains.max(1) as u64) as usize).collect();
            let said = if rng.below(4) == 0 { rng.below(70) as u32 } else if chains == 0 { 0 } else { count as u32 };
            let mut nodes = vec![[0u64; 6]; count];
            let mut heads = vec![0u64; chains.max(1)];
            let mut results = Vec::new();
            for f in [theirs, empty as Empty] {
                heads.fill(0);
                nodes.fill([0x77; 6]);
                for i in 0..if chains == 0 { 0 } else { count } {
                    nodes[i][4] = heads[of[i]];
                    heads[of[i]] = &raw const nodes[i] as u64;
                }
                let mut table = [0u64; 8];
                table[0] = heads.as_ptr() as u64;
                table[1] = chains as u64;
                table[2] = u64::from(said);
                table[5] = 0x1234;
                owner[0xf0010 / 8] = table.as_mut_ptr() as u64;
                owner[0xf0018 / 8] = 0xaaaa_aaaa_bbbb_bbbb;
                // SAFETY: as above.
                let back = unsafe { f(owner.as_mut_ptr().cast()) } as u64;
                assert_eq!(back, table.as_ptr() as u64);
                results.push((table[1..].to_vec(), heads.clone(), nodes.clone(), owner[0xf0018 / 8]));
            }
            assert!(results[0] == results[1], "round {round}: {chains} chains, {count} nodes, {said} said");
        }
    }

    #[test]
    #[ignore = "a measurement"]
    fn lookups_cost() {
        use super::super::lookups::{Empty, Near, Place, empty, near, place};
        let Some(base) = image() else { return };
        let mut rng = Rng(0xc057);
        let best = |mut run: Box<dyn FnMut(usize) + '_>, calls: f64| {
            let mut best = [f64::MAX; 2];
            for _ in 0..300 {
                for (i, best) in best.iter_mut().enumerate() {
                    let t = std::time::Instant::now();
                    run(i);
                    *best = best.min(t.elapsed().as_nanos() as f64 / calls);
                }
            }
            best
        };
        // SAFETY: the title's leaf functions, with what is made for them here.
        unsafe {
            let of: [Place; 2] = [std::mem::transmute::<usize, Place>(base + 0x47dc0), place];
            for size in [256u32, 1 << 20] {
                let mut pairs = vec![[u32::MAX, 0]; size as usize];
                let keys: Vec<u32> = (0..size / 2).map(|i| {
                    let key = rng.next() as u32 >> 1;
                    let mut at = (key & (size - 1)) as usize;
                    while pairs[at][0] != u32::MAX {
                        at = (at + 1) & (size as usize - 1);
                    }
                    pairs[at] = [key, i];
                    key
                }).collect();
                let asked: Vec<u32> = (0..4096).map(|_| if rng.below(4) == 0 { rng.next() as u32 | 1 << 31 } else { keys[rng.below(keys.len() as u64) as usize] }).collect();
                let mut index = [0u64; 16];
                index[3] = u64::from(size) | 1 << 32;
                index[4] = pairs.as_ptr() as u64;
                let b = best(Box::new(|i| for &key in &asked {
                    let mut to = 0;
                    std::hint::black_box((of[i](index.as_ptr().cast(), key, &mut to), to));
                }), 4096.0);
                eprintln!("a key in {size}: {:.1} -> {:.1} ns", b[0], b[1]);
            }
            let of: [Near; 2] = [std::mem::transmute::<usize, Near>(base + 0x54c03e0), near];
            #[repr(align(32))]
            struct Lanes([f32; 4096]);
            for wide in [0.0f32, 0.05, 0.3, 1.0, 3.0] {
                let mut lanes = |scale: f32| Lanes(std::array::from_fn(|_| ((rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale));
                let (x, y, z, mut radii) = (lanes(1.0), lanes(1.0), lanes(1.0), lanes(wide));
                radii.0.iter_mut().for_each(|r| *r = r.abs());
                let spheres = [4096, x.0.as_ptr() as u64, y.0.as_ptr() as u64, z.0.as_ptr() as u64, radii.0.as_ptr() as u64];
                let (mut n, mut d) = (vec![0u32; 4200], vec![0f32; 4200]);
                let hits = near(n.as_mut_ptr(), d.as_mut_ptr(), 0, spheres.as_ptr().cast(), 0, 512, &[0.1, 0.2, 0.3]);
                for step in [1u32, 4, 512] {
                    let b = best(Box::new(|i| {
                        let mut count = 0;
                        for first in (0..512).step_by(step as usize) {
                            count = of[i](n.as_mut_ptr(), d.as_mut_ptr(), count, spheres.as_ptr().cast(), first, first + step, &[0.1, 0.2, 0.3]);
                        }
                        std::hint::black_box(count);
                    }), 512.0);
                    eprintln!("spheres, {:.1}% near, {step} at a time: {:.2} -> {:.2} ns for eight", f64::from(hits) / 40.96, b[0], b[1]);
                }
            }
            let of: [Empty; 2] = [std::mem::transmute::<usize, Empty>(base + 0x55ae100), empty];
            let mut owner = vec![0u64; 0xf0020 / 8];
            for (chains, count) in [(1024usize, 20usize), (1024, 300), (8192, 300)] {
                let mut heads = vec![0u64; chains];
                let mut nodes = vec![[0u64; 6]; count];
                let at: Vec<usize> = (0..count).map(|_| rng.below(chains as u64) as usize).collect();
                let mut spent = [f64::MAX; 2];
                for _ in 0..300 {
                    for i in 0..2 {
                        for (n, &c) in at.iter().enumerate() {
                            nodes[n][4] = heads[c];
                            heads[c] = &raw const nodes[n] as u64;
                        }
                        let mut table = [heads.as_ptr() as u64, chains as u64, count as u64, 0, 0, 0, 0, 0];
                        owner[0xf0010 / 8] = table.as_mut_ptr() as u64;
                        let t = std::time::Instant::now();
                        of[i](owner.as_mut_ptr().cast());
                        spent[i] = spent[i].min(t.elapsed().as_nanos() as f64);
                    }
                }
                eprintln!("{count} in {chains} chains emptied: {:.0} -> {:.0} ns", spent[0], spent[1]);
            }
        }
    }

    #[test]
    fn walks_find_the_same() {
        let Some(base) = image() else { return };
        // SAFETY: the title's loop, copied, with a table made for it.
        unsafe {
            let page = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(), 0x1000, windows_sys::Win32::System::Memory::MEM_COMMIT | windows_sys::Win32::System::Memory::MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE,
            ).cast::<u8>();
            let (from, to) = (0x2363235, 0x236326c);
            std::ptr::copy_nonoverlapping((base + from) as *const u8, page, to - from);
            page.add(to - from).write(0xc3);
            let ours = (&raw const larp_cut_walk) as usize;
            let mut rng = Rng(0xa1b);
            for used in [0, 5, 40, 90, 100] {
                let (mut old, mut new, mut found) = (std::time::Duration::ZERO, std::time::Duration::ZERO, 0);
                for _ in 0..400 {
                    let groups = 1 + rng.below(40) as usize;
                    let mut table: Vec<u8> = (0..groups * 0x190 + 0x10).map(|_| rng.next() as u8).collect();
                    let number = rng.below(4) as u32 * 0x155555;
                    for g in 0..groups {
                        for i in 0..16 {
                            table[g * 0x190 + 0x10 + i] = if rng.below(100) >= used { 0x80 } else { [0, 1, 0x7f, 0x81, 0xfe, 0xff][rng.below(6) as usize] };
                            let id = if rng.below(12) == 0 { number } else { rng.next() as u32 } | (rng.next() as u32) << 22;
                            table[g * 0x190 + 0x2c + 24 * i..][..4].copy_from_slice(&id.to_le_bytes());
                        }
                    }
                    let places = 16 * groups as u32;
                    let id = |i: u32| {
                        let at = (i >> 4) as usize * 0x190 + 0x2c + 24 * (i & 15) as usize;
                        u32::from_le_bytes(table[at..at + 4].try_into().unwrap()) & 0x3fffff
                    };
                    let mut all = |code: usize, spent: &mut std::time::Duration| {
                        let mut list = Vec::new();
                        let start = std::time::Instant::now();
                        let mut at = 0;
                        while at != places {
                            at = larp_test_walk(code, table.as_ptr(), at, places, number);
                            if at != places && id(at) == number {
                                list.push(at);
                            }
                        }
                        *spent += start.elapsed();
                        list
                    };
                    let was = all(page as usize, &mut old);
                    let is = all(ours, &mut new);
                    assert!(was == is, "{used} {was:?} {is:?}");
                    assert!(larp_test_walk(ours, table.as_ptr(), places, places, number) == places);
                    found += is.len();
                }
                println!("walks, {used} % used, {found} found: {} -> {} ns a table", old.as_nanos() / 400, new.as_nanos() / 400);
            }
        }
    }

    /// `borrowed` against the title's own code.
    #[test]
    fn a_shader_parameter_is_found_the_same() {
        use super::super::borrowed::*;
        let Some(base) = image() else { return };
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        BASE.store(base, Ordering::Release);
        let mut rng = Rng(0xb0_77_0e_ed);
        // SAFETY: the title's function, with tables made for it.
        unsafe {
            let was: Parameter = std::mem::transmute(at(0x1d7580));
            let mut found = [0; 2];
            for _ in 0..50_000 {
                let key = rng.below(1 << 30) as u32;
                let n = rng.below(7) as usize;
                let tables: Vec<Vec<u32>> = (0..n)
                    .map(|_| {
                        let pairs = rng.below(40) as usize;
                        let mut t = vec![0u32; 2 + 4 + 2 * pairs];
                        t[2] = (pairs as u32) << 24;
                        t[5] = 16 << 16;
                        for i in 0..pairs {
                            t[6 + 2 * i] = (if rng.below(60) == 0 { key } else { rng.below(1 << 30) as u32 }) << 2 | (rng.below(8) == 0) as u32;
                            t[7 + 2 * i] = if rng.below(6) == 0 { u32::MAX } else { rng.next() as u32 };
                        }
                        t
                    })
                    .collect();
                let things: Vec<Vec<usize>> = tables.iter().map(|t| { let mut o = vec![0; 0xca0 / 8]; o[0xc98 / 8] = t.as_ptr() as usize; o }).collect();
                let slots: Vec<*const u8> = things.iter().map(|o| o.as_ptr().cast()).collect();
                let set: Vec<*const *const u8> = slots.iter().map(|s| std::ptr::from_ref(s)).collect();
                let key = key | (rng.below(4) as u32) << 30;
                let (x, y) = (was(set.as_ptr(), n as u16, key) as u8, parameter_hook(set.as_ptr(), n as u16, key) as u8);
                assert_eq!(x, y);
                found[usize::from(x)] += 1;
            }
            assert!(found.iter().all(|&n| n > 2000), "{found:?}");
        }
    }

    /// Boxes and heaps of triangles, some close to the eye, some with odd
    /// numbers, one after the other into one picture.
    #[test]
    fn occluders_are_the_same() {
        use super::super::occluders::{self, Occluders};
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        const SIZE: usize = 0xa900 + 0x700 * 64 + 0x1000;
        // SAFETY: the title's function, with a picture made for it.
        unsafe {
            let theirs: Occluders = std::mem::transmute(at(0x4de9760));
            occluders::AS_WAS.store(at(0x4de9760), Ordering::Release);
            let mut kept = 0;
            for (corners, odd) in [(36, false), (36, true), (300, false), (300, true), (5, true), (1, false)] {
                let mut rng = Rng(0x0cc1);
                let (mut old, mut new, mut all) = (std::time::Duration::ZERO, std::time::Duration::ZERO, 0);
                for _ in 0..60 {
                    let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    let mut picture = vec![[0u128; 2]; SIZE / 32];
                    let floats = picture.as_mut_ptr().cast::<f32>();
                    // x and y to the picture's 256 x 128 or so, w the distance.
                    let m = [200.0, unit() * 20.0, 0.0, 0.0, unit() * 20.0, 100.0, 0.0, 0.0, 128.0, 64.0, 1.0, 1.0, 0.0, 0.0, 0.1, 0.0];
                    std::ptr::copy_nonoverlapping(m.as_ptr(), floats.add(0x18), 16);
                    floats.add(0x33).write(0.01);
                    floats.add(0x3c).write(if unit() > 0.0 { 0.02 } else { 1e9 });
                    floats.add(0x3d).cast::<u32>().write((unit().abs() * 8.0) as u32 & 7);
                    let mut other = picture.clone();
                    for _ in 0..80 {
                        let points = 3 + rng.below(if corners > 36 { 250 } else { 8 }) as usize;
                        let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                        let (x, y, z) = (unit() * 4.0, unit() * 4.0, 5.0 + unit() * if odd { 3.8 } else { 3.0 });
                        let mut at_: Vec<Weights> = (0..points).map(|_| Weights([x + unit(), y + unit(), z + unit(), unit()])).collect();
                        if odd && rng.below(4) == 0 {
                            at_[rng.below(points as u64) as usize].0[rng.below(3) as usize] = [0.0, -0.0, 1e-30, 3.0][rng.below(4) as usize];
                        }
                        let list: Vec<u8> = (0..corners + 2).map(|_| rng.below(points as u64) as u8).collect();
                        let run = |f: Occluders, to: &mut Vec<[u128; 2]>, spent: &mut std::time::Duration| {
                            let start = std::time::Instant::now();
                            f(to.as_mut_ptr().cast(), at_.as_ptr().cast(), list.as_ptr(), corners, points as i32, 0);
                            *spent += start.elapsed();
                        };
                        run(theirs, &mut picture, &mut old);
                        run(occluders::occluders, &mut other, &mut new);
                        all += corners.div_euclid(3).max(1) as u128;
                    }
                    let bytes = |p: &Vec<[u128; 2]>| std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), SIZE).to_vec();
                    let (a, b) = (bytes(&picture), bytes(&other));
                    assert!(a == b, "{corners} {odd}: at {:x?}", a.iter().zip(&b).position(|(a, b)| a != b));
                    kept += picture.as_ptr().cast::<u8>().add(0xf8).cast::<i32>().read();
                }
                println!("occluders of {corners} corners: {} -> {} ns a triangle, {kept} kept", old.as_nanos() / all, new.as_nanos() / all);
            }
            assert!((5000..1_000_000).contains(&kept));
        }
    }

    #[test]
    fn lists_are_put_together_the_same() {
        let Some(base) = image() else { return };
        // SAFETY: the title's leaf function, with lists made for it.
        unsafe {
            type Join = unsafe extern "win64" fn(*const u8);
            let theirs: Join = std::mem::transmute(base + 0x50a1190);
            for (sizes, twice, n) in [(0..70, 20, 30_000), (250..262, 20, 1000), (3..4, 5, 20_000), (8..9, 5, 20_000), (24..25, 5, 10_000), (80..81, 5, 3000)] {
                let mut rng = Rng(0x7171);
                let things: Vec<[u16; 32]> = (0..600).map(|_| std::array::from_fn(|_| rng.next() as u16)).collect();
                let (mut old, mut new) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
                for _ in 0..n {
                    let count = sizes.start + rng.below((sizes.end - sizes.start) as u64) as usize;
                    let mut uses: Vec<[u64; 4]> = (0..count).map(|_| std::array::from_fn(|_| rng.next())).collect();
                    for i in 0..count {
                        uses[i][1] = match rng.below(100) {
                            0..5 => 0,
                            v if v < 5 + twice && i > 0 => uses[rng.below(i as u64) as usize][1],
                            _ => things[rng.below(600) as usize].as_ptr() as u64,
                        };
                    }
                    let run = |join: Join, uses: &[[u64; 4]], spent: &mut std::time::Duration| {
                        let mut best = std::time::Duration::MAX;
                        let mut mine = Vec::new();
                        for _ in 0..3 {
                            mine = uses.to_vec();
                            let mut list = [0u32; 12];
                            list[9] = count as u32;
                            list.as_mut_ptr().add(10).cast::<u64>().write_unaligned(mine.as_mut_ptr() as u64);
                            let start = std::time::Instant::now();
                            join(list.as_ptr().cast());
                            best = best.min(start.elapsed());
                        }
                        *spent += best;
                        mine
                    };
                    let was = run(theirs, &uses, &mut old);
                    assert!(was == run(put_together, &uses, &mut new));
                }
                println!("lists of {sizes:?}: {} -> {} ns a list", old.as_nanos() / n, new.as_nanos() / n);
            }
        }
    }

    /// Skeletons with some bones posed, some not, some hidden, in one part or
    /// with a second, all bones or a list.
    #[test]
    fn skins_are_the_same() {
        use super::super::skin::{self, Ask, Skin};
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        #[repr(C, align(32))]
        #[derive(Clone, Copy)]
        struct Block([f32; 16]);
        // SAFETY: the title's function, with a skeleton made for it.
        unsafe {
            let theirs: Skin = std::mem::transmute(at(0x4e333f0));
            skin::AS_WAS.store(at(0x4e333f0), Ordering::Release);
            let ask = |skin: Skin, odd: bool, sizes: &[usize], posed: u64, hides: bool, n: usize| {
                let mut rng = Rng(0x5eed);
                let (mut all, mut spent, mut bones) = (Vec::new(), std::time::Duration::ZERO, 0);
                for _ in 0..n {
                    let total = sizes[rng.below(sizes.len() as u64) as usize];
                    let own = if rng.below(3) == 0 { 1 + rng.below(total as u64) as usize } else { total };
                    let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    // A turn from a random quaternion, scaled a little.
                    let mut rest: Vec<Block> = (0..total)
                        .map(|_| {
                            let q = [unit(), unit(), unit(), unit()];
                            let l = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
                            let [x, y, z, w] = q.map(|v| v / l);
                            let k = 1.0 + unit() * 0.1;
                            Block([
                                k * (1.0 - 2.0 * (y * y + z * z)), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w), 0.0,
                                2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w), 0.0,
                                2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y), 0.0,
                                unit(), unit(), unit() * 2.0, 1.0,
                            ])
                        })
                        .collect();
                    let places = total + 2;
                    let mut pose = vec![Block([0.0; 16]); (places * 0x60 + 0x30 + 4 * total + total.div_ceil(32) * 4 + 64).div_ceil(64) + 1];
                    let words = pose.as_mut_ptr().cast::<f32>();
                    for i in 0..places * 24 + 12 {
                        *words.add(i) = unit() * if i % 12 < 4 { 0.7 } else { 1.5 };
                    }
                    if odd {
                        let mut value = || [f32::NAN, f32::INFINITY, 0.0, -0.0, 1e30, -1e-30][rng.below(6) as usize];
                        let (a, b) = (value(), value());
                        rest[rng.below(total as u64) as usize].0[rng.below(16) as usize] = a;
                        *words.add(rng.below(places as u64 * 24) as usize) = b;
                        rest[rng.below(total as u64) as usize] = Block([0.0; 16]);
                    }
                    let tables = pose.as_mut_ptr().cast::<u8>().add(places * 0x60 + 0x30);
                    let (place, by) = (tables.cast::<i16>(), tables.cast::<i16>().add(total));
                    let hidden = tables.add(4 * total).cast::<u32>();
                    let mut parents = Vec::new();
                    for bone in 0..total {
                        let up = if bone == 0 { -1 } else { bone.saturating_sub(1 + rng.below(4) as usize) as i16 };
                        parents.push(up);
                        let is = rng.below(100) < posed;
                        place.add(bone).write(if is { rng.below(places as u64 - 1) as i16 } else { -1 });
                        // The nearest above that is posed.
                        let mut at = up;
                        while at >= 0 && place.add(at as usize).read() == -1 && rng.below(50) != 0 {
                            at = parents[at as usize];
                        }
                        by.add(bone).write(at);
                        if hides && rng.below(6) == 0 {
                            *hidden.add(bone / 32) |= 1 << (bone % 32);
                        }
                    }
                    let mut part = [0u64; 16];
                    part[0x30 / 8] = rest.as_ptr() as u64;
                    part[0x40 / 8] = parents.as_ptr() as u64;
                    part[0x68 / 8] = (own as u64) << 32;
                    let mut skeleton = [0u64; 0x200 / 8];
                    skeleton[0] = pose.as_ptr() as u64;
                    skeleton[2] = 1;
                    skeleton[3] = part.as_ptr() as u64;
                    skeleton[0x198 / 8] = parents.as_ptr().add(own) as u64;
                    skeleton[0x1a0 / 8] = rest.as_ptr().add(own) as u64;
                    skeleton[0x1d0 / 8] = own as u64 | (total as u64) << 32;
                    skeleton[0x1d8 / 8] = places as u64;
                    let list: Vec<u16> = (0..1 + rng.below(total as u64 * 2)).map(|_| rng.below(total as u64) as u16).collect();
                    let listed = hides && rng.below(2) == 0;
                    let zeros = rng.below(4) == 0;
                    let count = if listed { list.len() } else { total };
                    let mut out = vec![Block([7.0; 16]); (count + 2).next_multiple_of(4)];
                    let ask = Ask {
                        skeleton: skeleton.as_ptr().cast(),
                        out: out.as_mut_ptr().cast(),
                        kind: 1,
                        bones: if listed { list.as_ptr() } else { std::ptr::null() },
                        count: list.len() as u16,
                        parts: (hides && rng.below(8) == 0) as u8,
                        zeros: zeros as u8,
                    };
                    // The best of some: the rest is what else the machine does.
                    let mut best = std::time::Duration::MAX;
                    for _ in 0..12 {
                        let start = std::time::Instant::now();
                        for _ in 0..4 {
                            skin(&ask);
                        }
                        best = best.min(start.elapsed() / 4);
                    }
                    spent += best;
                    bones += count;
                    all.push(out.iter().flat_map(|b| b.0).map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect::<Vec<_>>());
                }
                (all, spent.as_nanos() as f64 / bones as f64)
            };
            let any: Vec<usize> = (1..90).collect();
            type Case<'a> = (bool, &'a [usize], u64, bool, usize);
            let cases: [Case; 8] = [
                (false, &any, 50, true, 4000), (true, &any, 50, true, 8000), (false, &[1], 50, false, 5000),
                (false, &[4], 50, false, 3000), (false, &[8], 100, false, 3000), (false, &[60], 100, false, 1000),
                (false, &[60], 50, false, 1000), (false, &[60], 5, false, 1000),
            ];
            for (odd, sizes, posed, hides, n) in cases {
                let (was, old) = ask(theirs, odd, sizes, posed, hides, n);
                let (is, new) = ask(skin::skin, odd, sizes, posed, hides, n);
                let wrong = was.iter().zip(&is).filter(|(a, b)| a != b).count();
                println!("skin of {:?}.. bones, {posed} % posed: {old:.0} -> {new:.0} ns a bone; {wrong} of {n} differ", sizes[0]);
                assert!(wrong == 0);
            }
        }
    }

    /// Points in meshes of random triangles, blended by the title's function
    /// alone and with our answers.
    #[test]
    fn points_blend_the_same() {
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct Row([[f32; 4]; 3]);
        // SAFETY: the title's function, with a mesh made for it.
        unsafe {
            let theirs: Blend = std::mem::transmute(at(0x4da0750));
            BLEND_AS_WAS.store(at(0x4da0750), Ordering::Release);
            let ask = |blend: Blend, odd: bool, meshes: &[usize], many: &[usize], n: usize| {
                let mut rng = Rng(0x7ea5);
                let (mut all, mut spent, mut asked) = (Vec::new(), std::time::Duration::ZERO, 0);
                for _ in 0..n {
                    let count = meshes[rng.below(meshes.len() as u64) as usize];
                    let points = many[rng.below(many.len() as u64) as usize];
                    let mut unit = || (rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    let mut rows: Vec<Row> = (0..count.max(1))
                        .map(|_| {
                            // Weights a, b and 1 - a - b, the third part being the constant's.
                            let (a, b) = ([unit() * 4.0, unit() * 4.0, unit()], [unit() * 4.0, unit() * 4.0, unit()]);
                            Row([[a[0], a[1], a[2], 0.0], [b[0], b[1], b[2], 0.0], [-a[0] - b[0], -a[1] - b[1], 1.0 - a[2] - b[2], 0.0]])
                        })
                        .collect();
                    let mut at_: Vec<Weights> = (0..points).map(|_| Weights([unit(), unit(), 1.0, 0.0])).collect();
                    let scales: Vec<f32> = (0..points).map(|_| unit()).collect();
                    if odd {
                        for _ in 0..rng.below(6) {
                            let i = rng.below(rows.len() as u64) as usize;
                            let v = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::MIN, 1e38][rng.below(8) as usize];
                            rows[i].0[rng.below(3) as usize][rng.below(3) as usize] = v;
                        }
                        if rng.below(9) == 0 {
                            at_[rng.below(points as u64) as usize].0[rng.below(3) as usize] =
                                [f32::NAN, f32::INFINITY, -0.0, 0.0][rng.below(4) as usize];
                        }
                        // The same triangle twice: the first is to be found.
                        let (i, j) = (rng.below(rows.len() as u64) as usize, rng.below(rows.len() as u64) as usize);
                        rows[i] = rows[j];
                    }
                    let corners: Vec<u16> = (0..3 * count.max(1)).map(|_| rng.below(40) as u16).collect();
                    let mut mesh = [0u64; 8];
                    mesh[1] = corners.as_ptr() as u64;
                    mesh[4] = (count as u64) << 32;
                    mesh[5] = rows.as_ptr() as u64;
                    let mut out = [0f32; 40];
                    let scales = if rng.below(5) == 0 { std::ptr::null() } else { scales.as_ptr() };
                    let kind = rng.below(2) as u32 * 2;
                    let start = std::time::Instant::now();
                    blend(kind, at_.as_ptr().cast(), scales, points as u32, mesh.as_ptr().cast(), out.as_mut_ptr(),
                        std::ptr::null(), std::ptr::null());
                    spent += start.elapsed();
                    asked += points;
                    all.push(out.map(|w| if w.is_nan() { 1 } else { w.to_bits() }));
                }
                (all, spent.as_nanos() as f64 / asked as f64)
            };
            let any: Vec<usize> = (0..70).chain([100, 129, 500]).collect();
            let many: Vec<usize> = (1..30).collect();
            type Ask<'a> = (bool, &'a [usize], &'a [usize], usize);
            let asks: [Ask; 10] = [
                (false, &any, &many, 40_000), (true, &any, &many, 80_000), (false, &[2], &[1], 20_000), (false, &[2], &[4], 20_000),
                (false, &[8], &[4], 20_000), (false, &[8], &[16], 20_000), (false, &[24], &[1], 20_000), (false, &[24], &[16], 10_000),
                (false, &[64], &[16], 5000), (false, &[300], &[16], 1000),
            ];
            for (i, (odd, meshes, many, n)) in asks.into_iter().enumerate() {
                let (was, old) = ask(theirs, odd, meshes, many, n);
                let (is, new) = ask(blend, odd, meshes, many, n);
                assert!(was == is, "{meshes:?} {many:?} {odd}");
                assert!(i != 0 || was.iter().filter(|out| out.iter().any(|&v| v != 0)).count() > 30_000);
                println!("{:?}.. points in {:?}.. triangles: {old:.0} -> {new:.0} ns a point", many[0], meshes[0]);
            }
        }
    }

    #[test]
    fn lights_reach_the_same_cells() {
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        let mut rng = Rng(0x0dd_ba11);
        // SAFETY: the title's loop and ours, with data made for them.
        unsafe {
            let (theirs, ours) = (their_lights(), &raw const larp_cut_lights as usize);
            let (mut none, mut enough, mut nan) = (0, 0, 0);
            for i in 0..6_000_000u32 {
                let (pos, data, cell) = light(&mut rng, i % 4 == 0);
                let run = |code| larp_test_lights(code, cell.as_ptr(), pos.as_ptr(), data.as_ptr().cast());
                let (a, b) = (run(theirs), run(ours));
                // (Of zeros, either: the title goes on to the next cell.)
                assert!(a.to_bits() == b.to_bits() || a == 0.0 && b == 0.0 || a.is_nan() && b.is_nan(),
                    "{a} {b} {pos:?} {data:?} {cell:?}");
                none += u32::from(a == 0.0);
                enough += u32::from(a > 0.8);
                nan += u32::from(a.is_nan());
            }
            println!("none {none}, enough {enough}, not a number {nan}");
            assert!(none > 100_000 && enough > 100_000 && nan > 100);
        }
    }

    #[test]
    #[ignore = "a measurement"]
    fn lights_cost() {
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        let mut rng = Rng(77);
        let all: Vec<_> = (0..4096).map(|_| light(&mut rng, false)).collect();
        // SAFETY: as above.
        unsafe {
            for (name, code) in [("title", their_lights()), ("ours", &raw const larp_cut_lights as usize)] {
                let mut best = f64::MAX;
                for _ in 0..40 {
                    let start = std::time::Instant::now();
                    for (pos, data, cell) in &all {
                        std::hint::black_box(larp_test_lights(code, cell.as_ptr(), pos.as_ptr(), data.as_ptr().cast()));
                    }
                    best = best.min(start.elapsed().as_nanos() as f64 / all.len() as f64);
                }
                println!("lights {name}: {best:.1} ns a cell");
            }
        }
    }

    use windows_sys::Win32::System::LibraryLoader::{DONT_RESOLVE_DLL_REFERENCES, LoadLibraryExW};
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The title's image (its path in `LARP_TITLE_IMAGE`), mapped but not started.
    /// The tests that set the title's memory words take turns.
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn image() -> Option<usize> {
        let path: Vec<u16> = std::env::var("LARP_TITLE_IMAGE").ok()?.encode_utf16().chain([0]).collect();
        // SAFETY: maps the file; no code of it runs from this.
        let base = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), DONT_RESOLVE_DLL_REFERENCES) };
        assert!(!base.is_null(), "{}", std::io::Error::last_os_error());
        Some(base as usize)
    }

    unsafe fn open(at: usize, len: usize) {
        let mut old = 0;
        // SAFETY: pages of the mapped image.
        assert_ne!(unsafe { VirtualProtect(at as _, len, PAGE_EXECUTE_READWRITE, &mut old) }, 0);
    }

    /// The rewritten functions against the title's own code, on the title's
    /// own (mapped) data. Skipped without the image.
    #[test]
    fn title_cuts_do_what_the_titles_code_does() {
        let Some(base) = image() else { return };
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        BASE.store(base, Ordering::Release);
        let mut rng = Rng(0x1234_5678_9abc_def1);
        // SAFETY: calls the title's leaf code with data set up for it here.
        unsafe {
            for s in sites() {
                assert_eq!(std::slice::from_raw_parts((base + s.rva) as *const u8, s.old.len()), s.old, "{}", s.name);
            }
            open(at(HEAP_ORIGINS), 0x200);
            open(at(CENTRE), 4);
            open(at(POOLS), 8);

            let theirs: Alloc = std::mem::transmute(at(0x31e30));
            ALLOC_AS_WAS.store(at(0x31e30), Ordering::Release);
            let mut quick = 0;
            for _ in 0..2_000_000 {
                let heap = rng.below(3) as u32;
                let h = heap as usize;
                (at(HEAP_BASES) as *mut u64).add(h).write(0x1_0000_0000 + rng.below(1 << 20) * 16);
                (at(HEAP_OFFSETS) as *mut u32).add(h).write(rng.below(1 << 16) as u32 * 16);
                (at(HEAP_ORIGINS) as *mut u64).add(3 * h).write(rng.below(1 << 24) * 16);
                let low = rng.below(1 << 24);
                let high = low + 0x20_0000 + rng.below(1 << 26);
                let word = high << 32 | low;
                let size = rng.below(1 << 16);
                let stride = if rng.below(4) == 0 { rng.below(300) + 1 } else { 1 << rng.below(10) };
                let (top, alignment) = (rng.below(2) as u8, rng.below(11) as u32);
                let cell = (at(HEAP_WORDS) as *mut u64).add(h);
                cell.write(word);
                let a = theirs(size, top, alignment, stride, heap);
                let after = cell.read();
                cell.write(word);
                let b = alloc(size, top, alignment, stride, heap);
                assert_eq!((a, after), (b, cell.read()), "{size:#x} {top} {alignment} {stride} {word:#x}");
                quick += u32::from(stride.is_power_of_two() && alignment != 9);
            }
            assert!(quick > 1_000_000);

            let theirs: unsafe extern "win64" fn(u32) -> u64 = std::mem::transmute(at(0x4e530b0));
            let mut hits = 0;
            for i in 0..4_000_000u32 {
                let centre = if i % 2 == 0 { rng.next() as u32 } else { 0x7fff_8000 ^ i };
                (at(CENTRE) as *mut u32).write(centre);
                let packed = if i % 3 == 0 {
                    rng.next() as u32
                } else {
                    (centre & 0xfffe_fffe)
                        .wrapping_add((rng.below(30) as u32) << 17)
                        .wrapping_sub(15 << 17)
                        .wrapping_add((rng.below(30) as u32) << 1)
                        .wrapping_sub(15 << 1)
                        | rng.below(8).min(1) as u32
                };
                let (a, b) = (theirs(packed), cell(packed));
                assert_eq!(a, b, "{packed:#x} {centre:#x}");
                hits += u32::from(a != 0);
            }
            assert!(hits > 100_000, "{hits}");

            // The job graph's counters, up by the title's loop (copied out, with
            // a return behind it) and down by its function.
            let page = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                4096,
                windows_sys::Win32::System::Memory::MEM_COMMIT | windows_sys::Win32::System::Memory::MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            let len = 0x4e54135 - 0x4e54033;
            std::ptr::copy_nonoverlapping(at(0x4e54033) as *const u8, page, len);
            page.add(len).write(0xc3);
            let up = |code: usize, graph: *mut u8, row: *const u8| {
                std::arch::asm!("call {0}", in(reg) code, in("rcx") graph, inout("r10") row => _, out("r11") _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _);
            };
            let down_was: unsafe extern "win64" fn(*mut u8, i16) = std::mem::transmute(at(0x4e53ad0));
            #[repr(C, align(16))]
            #[derive(Clone, Copy, PartialEq)]
            struct Graph([u8; 0x1c00]);
            #[repr(C, align(16))]
            struct Rows([[u8; ROW]; 64]);
            let mut rows = Box::new(Rows([[0; ROW]; 64]));
            for (i, row) in rows.0.iter_mut().enumerate() {
                for _ in 0..1 << (i % 11) {
                    row[rng.below(ROW as u64) as usize] |= 1 << rng.below(8);
                }
            }
            let mut a = Box::new(Graph([0; 0x1c00]));
            for b in &mut a.0[PLANES..ANY + ROW] {
                *b = rng.next() as u8;
            }
            a.0[0x1aa0..0x1aa8].copy_from_slice(&(rows.0.as_ptr() as u64).to_le_bytes());
            let mut b = a.clone();
            for i in 0..200_000 {
                let row = rng.below(64) as usize;
                if rng.below(2) == 0 {
                    up(page as usize, a.0.as_mut_ptr(), rows.0[row].as_ptr());
                    up((&raw const larp_cut_up).addr(), b.0.as_mut_ptr(), rows.0[row].as_ptr());
                } else {
                    down_was(a.0.as_mut_ptr(), row as i16);
                    counters_down(b.0.as_mut_ptr(), row as i16);
                }
                assert!(*a == *b, "step {i}, row {row}");
            }

            // The job list, run by 8 threads: every job once, told the same.
            open(at(JOB_LIST), 8);
            open(at(JOB_FRAME), 4);
            static RAN: [AtomicU64; 5000] = [const { AtomicU64::new(0) }; 5000];
            unsafe extern "win64" fn job(model: *mut *const usize, object: *mut u8, frame: u32, told: u64) {
                // SAFETY: the test's objects.
                let i = unsafe { object.cast::<u64>().read() } as usize;
                assert_eq!(model as usize, unsafe { object.add(0x28).cast::<usize>().read() });
                RAN[i].fetch_add(1 << 32 | told << 8 ^ u64::from(frame), Ordering::Relaxed);
            }
            let table = [0usize, 0, job as *const () as usize];
            let models = vec![[table.as_ptr() as usize; 128]; 5000];
            let mut objects = vec![[0u64; 32]; 5000];
            let mut list = vec![[0u64; 4]; 5000];
            for i in 0..5000 {
                objects[i][0] = i as u64;
                objects[i][5] = models[i].as_ptr() as u64;
                list[i] = [objects[i].as_ptr() as u64, 1 << 32, (i as u64 * 7 & 0xffff) << 8 | 0x5a, 0];
            }
            (at(JOB_LIST) as *mut *const [u64; 4]).write(list.as_ptr());
            (at(JOB_FRAME) as *mut u32).write(0x1234);
            let theirs: unsafe extern "win64" fn(*mut u32) = std::mem::transmute(at(0x4eea9a0));
            let mut ran = Vec::new();
            for f in [theirs, run_jobs] {
                for count in [0u32, 1, 2, 63, 64, 65, 500, 5000] {
                    let queue = [AtomicU32::new(0), AtomicU32::new(count)];
                    std::thread::scope(|s| {
                        for _ in 0..8 {
                            s.spawn(|| f(queue.as_ptr() as *mut u32));
                        }
                    });
                    assert!(queue[0].load(Ordering::Relaxed) >= count);
                    ran.push(RAN.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect::<Vec<_>>());
                }
            }
            let (theirs, ours) = ran.split_at(8);
            assert!(theirs == ours);
            assert!(ours[7].iter().all(|r| r >> 32 == 1) && ours[2].iter().filter(|&&r| r != 0).count() == 2);

            // Every pool with room for every mark; two sets, for reading and writing.
            let mut bits = vec![0u32; 0x104948 / 4 + 1];
            let mut pools = vec![0u8; 0x8000];
            for pool in 0..0x1f7usize {
                for field in [0x58, 0x68] {
                    pools.as_mut_ptr().add(pool * 160 + field).cast::<*mut u32>().write_unaligned(bits.as_mut_ptr());
                }
            }
            let mut table = vec![0u64; 0x1f7 * 20 + 0x1000];
            for pool in 0..0x1f7usize {
                table[pool * 20 + 0x58 / 8] = bits.as_mut_ptr() as u64;
                table[pool * 20 + 0x68 / 8] = bits.as_mut_ptr() as u64;
            }
            let mut all = vec![0u32; 0x104948 / 4 + 1];
            // The one for "none" lies between two pools' fields.
            table[0x7678 / 8] = all.as_mut_ptr() as u64;
            table[0x7688 / 8] = all.as_mut_ptr() as u64;
            (at(POOLS) as *mut *const u64).write(table.as_ptr());
            let mark_was: unsafe extern "win64" fn(*const u8, u32) = std::mem::transmute(at(0x4d9edf0));
            let marked_was: unsafe extern "win64" fn(u32) -> u8 = std::mem::transmute(at(0x4e51f40));
            for i in 0..2_000_000u32 {
                let handle = if i % 100 == 0 { u32::MAX } else { rng.next() as u32 };
                let clean = handle & 0x0fff_ffff;
                let (pool, word, bit) = mark_at(clean);
                // Handles whose pool field is the slot for "none".
                if clean != 0x0fff_ffff && [0x58, 0x68].iter().any(|f| [0x7678, 0x7688].contains(&(pool + f))) {
                    continue;
                }
                let (cell, bit) = if clean == 0x0fff_ffff {
                    (all.as_mut_ptr().add(0x104948 / 4), 0x4000)
                } else {
                    assert!(word < bits.len());
                    (bits.as_mut_ptr().add(word), 1 << bit)
                };
                let before = rng.next() as u32;
                cell.write_volatile(before);
                assert_eq!(marked_was(handle) != 0, marked(handle), "{handle:#x}");
                mark_was(table.as_ptr().cast(), handle);
                let after = cell.read_volatile();
                assert_eq!(after, before | bit);
                cell.write_volatile(before);
                mark(table.as_ptr().cast(), handle);
                assert_eq!(cell.read_volatile(), after, "{handle:#x}");
                cell.write_volatile(0);
            }
        }
    }

    /// Pieces from threads' own blocks: aligned as asked, inside the heap,
    /// none over another, none of a frame before; and what one costs.
    #[test]
    fn frame_blocks_never_overlap() {
        let Some(base) = image() else { return };
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        BASE.store(base, Ordering::Release);
        // SAFETY: the title's leaf code with data set up for it here.
        unsafe {
            // (Set before anything reads it; only this test does.)
            std::env::set_var("LARP_FRAME_BLOCKS", "16");
            open(at(HEAP_ORIGINS), 0x200);
            // (The title's own code stops the program where a heap is full.)
            unsafe extern "win64" fn full(_: u64, _: u8, _: u32, _: u64, _: u32) -> u64 {
                0
            }
            ALLOC_AS_WAS.store(full as *const () as usize, Ordering::Release);
            const H: usize = 5;
            const HEAP_SIZES: usize = 0x077ae260;
            const HEAP_BUFFERS: usize = 0x077ae280;
            const HEAP_TURNS: usize = 0x077ae304;
            const FLIP: usize = 0x0267_84b0;
            // (Every heap has a buffer at least: the title divides by that.)
            for h in 0..HEAPS {
                (at(HEAP_BUFFERS) as *mut u32).add(h).write(1);
            }
            let title_flip: unsafe extern "win64" fn() = std::mem::transmute(at(FLIP));
            let frame_begins = || frame_heaps_flip(|| title_flip());
            // Workers that stay, some of them idle for whole rounds of the
            // heap's buffers: what they held of one is not of a later frame.
            for frame in 1..=40u64 {
                // Every third frame the heap is nearly too small.
                let len = if frame % 3 == 0 { 0x18_0000 } else { 0x400_0000u64 };
                for b in 0..3 {
                    (at(HEAP_ORIGINS) as *mut u64).add(3 * H + b).write(0x2_0000_0000 + b as u64 * 0x1000_0000);
                }
                (at(HEAP_OFFSETS) as *mut u32).add(H).write(0x40);
                (at(HEAP_BUFFERS) as *mut u32).add(H).write(3);
                (at(HEAP_SIZES) as *mut u32).add(H).write(len as u32);
                frame_begins();
                let start = (at(HEAP_BASES) as *const u64).add(H).read();
                assert_eq!((start - 0x2_0000_0000) / 0x1000_0000, (at(HEAP_TURNS) as *const u8).add(H).read() as u64);
                let mut all: Vec<(u64, u64)> = std::thread::scope(|s| {
                    let runs: Vec<_> = (0..12u64).map(|t| s.spawn(move || {
                        let (mut rng, mut out) = (Rng(0x9e37_79b9_7f4a_7c15 ^ (frame << 8 | t)), Vec::new());
                        for _ in 0..1500 {
                            let size = if rng.below(50) == 0 { rng.below(0x3000) } else { rng.below(600) } + 1;
                            let (top, alignment, stride) = (rng.below(2) as u8, rng.below(8) as u32, 1u64 << rng.below(8));
                            let a = alloc_own(size, top, alignment, stride, H as u32);
                            if a == 0 { continue; }
                            assert!(a >= start && a + size <= start + len, "{a:#x} of frame {frame}");
                            let align = *(at(ALIGNMENTS) as *const u64).add(alignment as usize);
                            assert_eq!((a - 0x2_0000_0000 + 0x40) % align.max(stride), 0);
                            out.push((a, a + size));
                        }
                        out
                    })).collect();
                    runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
                });
                all.sort_unstable();
                assert!(all.len() > if frame % 3 == 0 { 2000 } else { 17_000 }, "{} in frame {frame}", all.len());
                assert!(all.windows(2).all(|w| w[0].1 <= w[1].0), "two pieces overlap in frame {frame}");
            }
            // This very thread through many frames, taking little: with blocks
            // kept over a round of the three buffers it would get old memory.
            let mut last = [0u64; 3];
            for frame in 0..600usize {
                (at(HEAP_SIZES) as *mut u32).add(H).write(0x400_0000);
                frame_begins();
                if frame % 7 < 3 { continue; }
                let a = alloc_own(256, 1, 0, 16, H as u32);
                let turn = usize::from((at(HEAP_TURNS) as *const u8).add(H).read());
                assert_eq!((a - 0x2_0000_0000) / 0x1000_0000, turn as u64);
                // The first piece of a frame lies at the buffer's very end.
                assert!(last[turn] == 0 || last[turn] == a, "{a:#x} after {:#x}", last[turn]);
                last[turn] = a;
            }
            for (name, f) in [("shared", alloc as Alloc), ("own", alloc_own as Alloc)] {
                (at(HEAP_WORDS) as *mut u64).add(H).write(0x7fff_ff00 << 32);
                EPOCH.0.fetch_add(2, Ordering::SeqCst);
                let (n, t) = (100_000u64, std::time::Instant::now());
                std::thread::scope(|s| (0..12).for_each(|_| { s.spawn(move || (0..n).for_each(|_| { f(64, 1, 0, 16, H as u32); })); }));
                println!("frame memory, {name}: 12 threads, {:.1} ns a piece", t.elapsed().as_nanos() as f64 / n as f64);
            }
        }
    }

    /// What one call costs, the title's way and ours (uncontended).
    #[test]
    #[ignore]
    fn title_cuts_cost() {
        let Some(base) = image() else { return };
        BASE.store(base, Ordering::Release);
        // SAFETY: as the test above.
        unsafe {
            open(at(HEAP_ORIGINS), 0x200);
            ALLOC_AS_WAS.store(at(0x31e30), Ordering::Release);
            let word = at(HEAP_WORDS) as *mut u64;
            for (name, f) in [("title", std::mem::transmute::<usize, Alloc>(at(0x31e30))), ("ours", alloc as Alloc)] {
                for threads in [1, 8, 16] {
                    word.write(0x7fff_ff00 << 32);
                    let n = 200_000u64;
                    let t = std::time::Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..threads {
                            s.spawn(move || {
                                for i in 0..n {
                                    f(64, 0, 0, 16 << (i & 1), 0);
                                }
                            });
                        }
                    });
                    let ns = t.elapsed().as_nanos() as f64 / n as f64;
                    println!("{name}: {threads} threads, {ns:.0} ns a call each");
                }
            }
            let rows = [[0u128; ROW / 16]; 8].map(|mut r| {
                r[5] = 1 << 77;
                r[20] = 3 << 9;
                r
            });
            let mut graph = vec![0u128; 0x1c0];
            graph[0x1aa] = rows.as_ptr() as u64 as u128;
            let down_was: unsafe extern "win64" fn(*mut u8, i16) = std::mem::transmute(at(0x4e53ad0));
            let mut downs: Vec<(&str, unsafe extern "win64" fn(*mut u8, i16))> =
                vec![("title", down_was), ("ours", counters_down), ("avx2", counters_down_avx2)];
            if std::arch::is_x86_feature_detected!("avx512f") {
                downs.push(("avx512", counters_down_avx512));
            }
            for (name, f) in downs {
                let t = std::time::Instant::now();
                for i in 0..5_000_000 {
                    f(graph.as_mut_ptr().cast(), i as i16 & 7);
                }
                println!("counters {name}: {:.1} ns", t.elapsed().as_nanos() as f64 / 5e6);
            }
            let theirs: unsafe extern "win64" fn(u32) -> u64 = std::mem::transmute(at(0x4e530b0));
            for (name, f) in [("title", theirs), ("ours", cell as _)] {
                let t = std::time::Instant::now();
                let mut sum = 0u64;
                for i in 0..100_000_000u32 {
                    sum = sum.wrapping_add(f(i & 0xf_000f | 1));
                }
                println!("cell {name}: {:.2} ns {sum}", t.elapsed().as_nanos() as f64 / 1e8);
            }
        }
    }
}
