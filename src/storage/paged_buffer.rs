use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::Full;

/// Allocator for fixed-size byte slabs backing a [`PagedBuffer`].
pub trait SlabAllocator: core::fmt::Debug + Send + Sync {
    /// Size in bytes of each slab returned by [`alloc`](Self::alloc). Must be greater than zero.
    fn slab_size(&self) -> usize;

    /// Allocate a single slab of length `slab_size()`, or return `None` when memory is exhausted.
    fn alloc(&self) -> Option<Box<[u8]>>;

    /// Return a previously allocated slab to the allocator.
    fn free(&self, slab: Box<[u8]>);
}

/// Slab-backed dynamically sized byte ring buffer for TCP socket storage.
///
/// Allocates slabs lazily from a shared [`SlabAllocator`] as bytes are written, frees consumed
/// slabs as the read cursor advances, and holds zero slabs while idle. Supports adjusting the
/// logical capacity up to `max_capacity` while still allowing in-window out-of-order writes up
/// to `max_capacity`.
#[derive(Debug)]
pub struct PagedBuffer {
    allocator: Arc<dyn SlabAllocator>,
    slab_size: usize,
    read_pos: u64,
    len: usize,
    initial_capacity: usize,
    logical_capacity: usize,
    max_capacity: usize,
    slots: Vec<Option<Box<[u8]>>>,
    base_slab: u64,
    allocated_slabs: usize,
}

impl PagedBuffer {
    /// Create a new slab-backed buffer with an initial logical capacity and hard maximum capacity.
    ///
    /// # Panics
    /// Panics if `allocator.slab_size() == 0`.
    pub fn new(
        allocator: Arc<dyn SlabAllocator>,
        initial_capacity: usize,
        max_capacity: usize,
    ) -> Self {
        let slab_size = allocator.slab_size();
        assert!(slab_size > 0, "slab size must be non-zero");
        let initial_capacity = initial_capacity.min(max_capacity);
        Self {
            allocator,
            slab_size,
            read_pos: 0,
            len: 0,
            initial_capacity,
            logical_capacity: initial_capacity,
            max_capacity,
            slots: Vec::new(),
            base_slab: 0,
            allocated_slabs: 0,
        }
    }

    /// Return the current logical capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.logical_capacity
    }

    /// Return the hard maximum capacity in bytes.
    #[inline]
    pub fn max_capacity(&self) -> usize {
        self.max_capacity
    }

    /// Return the number of contiguous queued bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return whether no contiguous bytes are currently queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return available space under the current logical capacity.
    #[inline]
    pub fn window(&self) -> usize {
        self.logical_capacity.saturating_sub(self.len)
    }

    /// Return available space under the hard maximum capacity.
    #[inline]
    pub fn max_window(&self) -> usize {
        self.max_capacity - self.len
    }

    /// Return whether the logical capacity is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.window() == 0
    }

    /// Return the number of slabs currently held by this buffer.
    #[inline]
    pub fn allocated_slabs(&self) -> usize {
        self.allocated_slabs
    }

    /// Return the total backing bytes currently held by this buffer.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_slabs.saturating_mul(self.slab_size)
    }

    /// Update the logical capacity, clamped to `[0, max_capacity]`.
    #[inline]
    pub fn set_logical_capacity(&mut self, capacity: usize) {
        self.logical_capacity = capacity.min(self.max_capacity);
    }

    /// Clamp the logical capacity to at most `max`.
    #[inline]
    pub fn clamp_logical_capacity(&mut self, max: usize) {
        self.logical_capacity = self.logical_capacity.min(max).min(self.max_capacity);
    }

    /// Clear all queued and out-of-order bytes, release all slabs, and restore initial capacity.
    pub fn clear(&mut self) {
        self.len = 0;
        self.logical_capacity = self.initial_capacity;
        self.release_all();
    }

    /// Release all slabs if no contiguous data is queued. Callers must ensure no out-of-order
    /// segments remain unconsumed before calling this on a receive buffer.
    pub fn release_if_idle(&mut self) {
        if self.len == 0 {
            self.release_all();
        }
    }

    /// Release all slabs holding only unallocated (out-of-order) bytes past the contiguous queue.
    ///
    /// Preserves `logical_capacity` and all queued bytes `[read_pos, read_pos + len)`.
    pub fn drop_unallocated_slabs(&mut self) {
        if self.len == 0 {
            self.release_all();
            return;
        }
        let first_queued_slab = self.read_pos / self.slab_size as u64;
        self.release_below(first_queued_slab);
        let last_queued_slab = (self.read_pos + self.len as u64 - 1) / self.slab_size as u64;
        if !self.slots.is_empty() && self.allocated_slabs > 0 {
            let end = self.base_slab + self.slots.len() as u64;
            for slab_idx in (last_queued_slab + 1)..end {
                if self.has_slab(slab_idx) {
                    self.free_slab(slab_idx);
                }
            }
        }
    }

    fn release_all(&mut self) {
        if self.allocated_slabs > 0 {
            for slot in &mut self.slots {
                if let Some(slab) = slot.take() {
                    self.allocated_slabs -= 1;
                    self.allocator.free(slab);
                }
            }
            debug_assert_eq!(self.allocated_slabs, 0);
        }
        self.read_pos = 0;
        self.base_slab = 0;
        if self.slots.len() > 8 {
            self.slots = Vec::new();
        }
    }

    fn release_below(&mut self, keep_slab: u64) {
        if keep_slab <= self.base_slab {
            return;
        }
        if self.allocated_slabs > 0 && !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let count = (keep_slab - self.base_slab).min(self.slots.len() as u64);
            for offset in 0..count {
                let idx = self.base_slab + offset;
                if let Some(slab) = self.slots[(idx as usize) & mask].take() {
                    self.allocated_slabs -= 1;
                    self.allocator.free(slab);
                }
            }
        }
        self.base_slab = keep_slab;
    }

    fn ensure_directory_for(&mut self, slab_idx: u64) {
        debug_assert!(slab_idx >= self.base_slab);
        let span = (slab_idx - self.base_slab) as usize + 1;
        if span <= self.slots.len() {
            return;
        }
        let new_cap = span.next_power_of_two().max(4);
        let mut new_slots: Vec<Option<Box<[u8]>>> = (0..new_cap).map(|_| None).collect();
        if !self.slots.is_empty() {
            let old_mask = self.slots.len() - 1;
            let new_mask = new_cap - 1;
            for offset in 0..self.slots.len() {
                let idx = self.base_slab + offset as u64;
                if let Some(slab) = self.slots[(idx as usize) & old_mask].take() {
                    new_slots[(idx as usize) & new_mask] = Some(slab);
                }
            }
        }
        self.slots = new_slots;
    }

    fn has_slab(&self, slab_idx: u64) -> bool {
        if slab_idx < self.base_slab || self.slots.is_empty() {
            return false;
        }
        let offset = (slab_idx - self.base_slab) as usize;
        offset < self.slots.len()
            && self.slots[(slab_idx as usize) & (self.slots.len() - 1)].is_some()
    }

    fn allocate_slab(&mut self, slab_idx: u64) -> bool {
        self.ensure_directory_for(slab_idx);
        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        if self.slots[pos].is_some() {
            return true;
        }
        let Some(slab) = self.allocator.alloc() else {
            return false;
        };
        assert_eq!(
            slab.len(),
            self.slab_size,
            "slab allocator returned wrong slab length"
        );
        self.slots[pos] = Some(slab);
        self.allocated_slabs += 1;
        true
    }

    fn free_slab(&mut self, slab_idx: u64) {
        debug_assert!(slab_idx >= self.base_slab && !self.slots.is_empty());
        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        if let Some(slab) = self.slots[pos].take() {
            self.allocated_slabs -= 1;
            self.allocator.free(slab);
        }
    }

    fn slab(&self, slab_idx: u64) -> &[u8] {
        debug_assert!(slab_idx >= self.base_slab && !self.slots.is_empty());
        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        self.slots[pos].as_deref().expect("slab must be allocated")
    }

    fn slab_mut(&mut self, slab_idx: u64) -> &mut [u8] {
        debug_assert!(slab_idx >= self.base_slab && !self.slots.is_empty());
        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        self.slots[pos]
            .as_deref_mut()
            .expect("slab must be allocated")
    }

    /// Call `f` with the largest contiguous slice of writable space inside the current tail slab.
    ///
    /// If the logical capacity is full or the slab allocator returns `None`, `f` receives an
    /// empty slice.
    pub fn enqueue_many_with<'b, R, F>(&'b mut self, f: F) -> (usize, R)
    where
        F: FnOnce(&'b mut [u8]) -> (usize, R),
    {
        if self.len == 0 && self.allocated_slabs == 0 {
            self.read_pos = 0;
            self.base_slab = 0;
        } else {
            self.release_below(self.read_pos / self.slab_size as u64);
        }

        let avail = self.window();
        if avail == 0 {
            let (size, result) = f(&mut []);
            assert_eq!(size, 0);
            return (0, result);
        }

        let write_pos = self.read_pos + self.len as u64;
        let slab_idx = write_pos / self.slab_size as u64;
        let slab_offset = (write_pos % self.slab_size as u64) as usize;
        let max_size = avail.min(self.slab_size - slab_offset);

        if !self.allocate_slab(slab_idx) {
            let (size, result) = f(&mut []);
            assert_eq!(size, 0);
            return (0, result);
        }

        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        let slab = self.slots[pos]
            .as_deref_mut()
            .expect("allocated slab missing");
        let (size, result) = f(&mut slab[slab_offset..slab_offset + max_size]);
        assert!(size <= max_size);
        self.len += size;
        (size, result)
    }

    /// Enqueue as many bytes from `data` as fit under the current logical capacity and allocator
    /// budget, returning the number of bytes written.
    #[must_use]
    pub fn enqueue_slice(&mut self, data: &[u8]) -> usize {
        let limit = data.len().min(self.window());
        if limit == 0 {
            return 0;
        }
        if self.len == 0 && self.allocated_slabs == 0 {
            self.read_pos = 0;
            self.base_slab = 0;
        } else {
            self.release_below(self.read_pos / self.slab_size as u64);
        }

        let mut remaining = &data[..limit];
        let mut written = 0;
        while !remaining.is_empty() {
            let write_pos = self.read_pos + self.len as u64;
            let slab_idx = write_pos / self.slab_size as u64;
            let slab_offset = (write_pos % self.slab_size as u64) as usize;
            let chunk = remaining.len().min(self.slab_size - slab_offset);
            if !self.allocate_slab(slab_idx) {
                break;
            }
            let slab = self.slab_mut(slab_idx);
            slab[slab_offset..slab_offset + chunk].copy_from_slice(&remaining[..chunk]);
            self.len += chunk;
            written += chunk;
            remaining = &remaining[chunk..];
        }
        written
    }

    /// Call `f` with the largest contiguous readable slice inside the current head slab.
    pub fn dequeue_many_with<'b, R, F>(&'b mut self, f: F) -> (usize, R)
    where
        F: FnOnce(&'b mut [u8]) -> (usize, R),
    {
        self.release_below(self.read_pos / self.slab_size as u64);
        if self.len == 0 {
            let (size, result) = f(&mut []);
            assert_eq!(size, 0);
            return (0, result);
        }

        let slab_idx = self.read_pos / self.slab_size as u64;
        let slab_offset = (self.read_pos % self.slab_size as u64) as usize;
        let max_size = self.len.min(self.slab_size - slab_offset);
        let pos = (slab_idx as usize) & (self.slots.len() - 1);
        let slab = self.slots[pos].as_deref_mut().expect("queued slab missing");
        let (size, result) = f(&mut slab[slab_offset..slab_offset + max_size]);
        assert!(size <= max_size);
        self.read_pos += size as u64;
        self.len -= size;
        (size, result)
    }

    /// Dequeue up to `dst.len()` bytes across slab boundaries, releasing fully consumed slabs.
    #[must_use]
    pub fn dequeue_slice(&mut self, mut dst: &mut [u8]) -> usize {
        let total = dst.len().min(self.len);
        if total == 0 {
            return 0;
        }
        dst = &mut dst[..total];
        let mut copied = 0;
        while !dst.is_empty() {
            let slab_idx = self.read_pos / self.slab_size as u64;
            let slab_offset = (self.read_pos % self.slab_size as u64) as usize;
            let chunk = dst.len().min(self.slab_size - slab_offset);
            let slab = self.slab(slab_idx);
            dst[..chunk].copy_from_slice(&slab[slab_offset..slab_offset + chunk]);
            dst = &mut dst[chunk..];
            self.read_pos += chunk as u64;
            self.len -= chunk;
            copied += chunk;
        }
        self.release_below(self.read_pos / self.slab_size as u64);
        copied
    }

    /// Atomically write `data` at `offset` past the end of queued bytes.
    ///
    /// Permits writes up to `max_capacity - len` so segments inside an already-advertised receive
    /// window succeed even if `logical_capacity` was lowered. Rolls back any newly allocated
    /// slabs and returns `Err(Full)` if memory is exhausted or `offset + data.len()` exceeds
    /// `max_window()`.
    pub fn try_write_unallocated(&mut self, offset: usize, data: &[u8]) -> Result<(), Full> {
        if data.is_empty() {
            return Ok(());
        }
        if offset.saturating_add(data.len()) > self.max_window() {
            return Err(Full);
        }
        if self.len == 0 && self.allocated_slabs == 0 {
            self.read_pos = 0;
            self.base_slab = 0;
        } else {
            self.release_below(self.read_pos / self.slab_size as u64);
        }

        let start_pos = self.read_pos + self.len as u64 + offset as u64;
        let end_pos = start_pos + data.len() as u64;
        let first_slab = start_pos / self.slab_size as u64;
        let last_slab = (end_pos - 1) / self.slab_size as u64;

        let mut stack_alloc = [0u64; 8];
        let mut stack_len = 0usize;
        let mut heap_alloc: Option<Vec<u64>> = None;

        for slab_idx in first_slab..=last_slab {
            if !self.has_slab(slab_idx) {
                if !self.allocate_slab(slab_idx) {
                    for &idx in &stack_alloc[..stack_len] {
                        self.free_slab(idx);
                    }
                    if let Some(extra) = heap_alloc {
                        for idx in extra {
                            self.free_slab(idx);
                        }
                    }
                    return Err(Full);
                }
                if stack_len < stack_alloc.len() {
                    stack_alloc[stack_len] = slab_idx;
                    stack_len += 1;
                } else {
                    heap_alloc.get_or_insert_with(Vec::new).push(slab_idx);
                }
            }
        }

        let mut remaining = data;
        let mut pos = start_pos;
        while !remaining.is_empty() {
            let slab_idx = pos / self.slab_size as u64;
            let slab_offset = (pos % self.slab_size as u64) as usize;
            let chunk = remaining.len().min(self.slab_size - slab_offset);
            let slab = self.slab_mut(slab_idx);
            slab[slab_offset..slab_offset + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            pos += chunk as u64;
        }
        Ok(())
    }

    /// Write the longest contiguous prefix of `data` at offset 0 that fits within `max_window()`
    /// and currently available slabs.
    ///
    /// Unlike [`try_write_unallocated`](Self::try_write_unallocated), this retains any slabs
    /// already populated for an in-order prefix so an exact-floor receiver can still make forward
    /// progress on segments larger than a single slab or straddling a slab boundary.
    #[must_use]
    pub fn try_write_unallocated_prefix(&mut self, data: &[u8]) -> usize {
        let limit = data.len().min(self.max_window());
        if limit == 0 {
            return 0;
        }
        if self.len == 0 && self.allocated_slabs == 0 {
            self.read_pos = 0;
            self.base_slab = 0;
        } else {
            self.release_below(self.read_pos / self.slab_size as u64);
        }
        let mut remaining = &data[..limit];
        let mut pos = self.read_pos + self.len as u64;
        let mut written = 0usize;
        while !remaining.is_empty() {
            let slab_idx = pos / self.slab_size as u64;
            let slab_offset = (pos % self.slab_size as u64) as usize;
            if !self.has_slab(slab_idx) && !self.allocate_slab(slab_idx) {
                break;
            }
            let chunk = remaining.len().min(self.slab_size - slab_offset);
            let slab = self.slab_mut(slab_idx);
            slab[slab_offset..slab_offset + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            pos += chunk as u64;
            written += chunk;
        }
        written
    }

    /// Commit `count` contiguous unallocated bytes written at the front of the unallocated region.
    ///
    /// # Panics
    /// Panics if `count > max_window()`.
    pub fn enqueue_unallocated(&mut self, count: usize) {
        assert!(count <= self.max_window());
        self.len += count;
    }

    /// Return the largest contiguous slice of queued bytes starting at `offset`, up to `size`.
    #[must_use]
    pub fn get_allocated(&self, offset: usize, size: usize) -> &[u8] {
        if offset >= self.len || size == 0 {
            return &[];
        }
        let pos = self.read_pos + offset as u64;
        let slab_idx = pos / self.slab_size as u64;
        let slab_offset = (pos % self.slab_size as u64) as usize;
        let max_size = (self.len - offset)
            .min(size)
            .min(self.slab_size - slab_offset);
        let slab = self.slab(slab_idx);
        &slab[slab_offset..slab_offset + max_size]
    }

    /// Copy queued bytes starting at `offset` into `dst`, crossing slab boundaries as needed.
    #[must_use]
    pub fn read_allocated(&self, offset: usize, mut dst: &mut [u8]) -> usize {
        if offset >= self.len || dst.is_empty() {
            return 0;
        }
        let total = (self.len - offset).min(dst.len());
        dst = &mut dst[..total];
        let mut pos = self.read_pos + offset as u64;
        let mut copied = 0;
        while !dst.is_empty() {
            let slab_idx = pos / self.slab_size as u64;
            let slab_offset = (pos % self.slab_size as u64) as usize;
            let chunk = dst.len().min(self.slab_size - slab_offset);
            let slab = self.slab(slab_idx);
            dst[..chunk].copy_from_slice(&slab[slab_offset..slab_offset + chunk]);
            dst = &mut dst[chunk..];
            pos += chunk as u64;
            copied += chunk;
        }
        copied
    }

    /// Discard `count` queued bytes from the front of the buffer, releasing consumed slabs.
    ///
    /// When the buffer becomes empty, all slabs are released immediately (suitable for transmit
    /// buffers which have no out-of-order data).
    ///
    /// # Panics
    /// Panics if `count > len()`.
    pub fn dequeue_allocated(&mut self, count: usize) {
        assert!(count <= self.len);
        self.read_pos += count as u64;
        self.len -= count;
        if self.len == 0 {
            self.release_all();
        } else {
            self.release_below(self.read_pos / self.slab_size as u64);
        }
    }
}

impl Drop for PagedBuffer {
    fn drop(&mut self) {
        self.release_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingAllocator {
        slab_size: usize,
        limit: AtomicUsize,
        live: AtomicUsize,
        allocs: AtomicUsize,
        frees: AtomicUsize,
    }

    impl CountingAllocator {
        fn new(slab_size: usize, limit: usize) -> Arc<Self> {
            Arc::new(Self {
                slab_size,
                limit: AtomicUsize::new(limit),
                live: AtomicUsize::new(0),
                allocs: AtomicUsize::new(0),
                frees: AtomicUsize::new(0),
            })
        }

        fn live(&self) -> usize {
            self.live.load(Ordering::SeqCst)
        }
    }

    impl SlabAllocator for CountingAllocator {
        fn slab_size(&self) -> usize {
            self.slab_size
        }

        fn alloc(&self) -> Option<Box<[u8]>> {
            let mut current = self.live.load(Ordering::SeqCst);
            loop {
                if current >= self.limit.load(Ordering::SeqCst) {
                    return None;
                }
                match self.live.compare_exchange_weak(
                    current,
                    current + 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => {
                        self.allocs.fetch_add(1, Ordering::SeqCst);
                        return Some(vec![0u8; self.slab_size].into_boxed_slice());
                    }
                    Err(observed) => current = observed,
                }
            }
        }

        fn free(&self, slab: Box<[u8]>) {
            assert_eq!(slab.len(), self.slab_size);
            self.live.fetch_sub(1, Ordering::SeqCst);
            self.frees.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn lazy_allocation_cross_slab_io_and_idle_reclamation() {
        let alloc = CountingAllocator::new(16, 64);
        let mut buf = PagedBuffer::new(alloc.clone(), 32, 128);
        assert_eq!(alloc.live(), 0);
        assert_eq!(buf.allocated_slabs(), 0);

        let data: Vec<u8> = (0u8..80).collect();
        assert_eq!(buf.enqueue_slice(&data), 32);
        assert_eq!(buf.len(), 32);
        assert_eq!(alloc.live(), 2);

        buf.set_logical_capacity(96);
        assert_eq!(buf.enqueue_slice(&data[32..]), 48);
        assert_eq!(buf.len(), 80);
        assert_eq!(alloc.live(), 5);

        // Read across slab boundaries via read_allocated.
        let mut peeked = vec![0u8; 30];
        assert_eq!(buf.read_allocated(10, &mut peeked), 30);
        assert_eq!(&peeked[..], &data[10..40]);

        // Drain first 20 bytes -> slab 0 freed, 4 slabs remain.
        let mut out = vec![0u8; 20];
        assert_eq!(buf.dequeue_slice(&mut out), 20);
        assert_eq!(&out[..], &data[..20]);
        assert_eq!(alloc.live(), 4);

        // Drain rest and release idle -> 0 slabs held.
        let mut rest = vec![0u8; 60];
        assert_eq!(buf.dequeue_slice(&mut rest), 60);
        assert_eq!(&rest[..], &data[20..80]);
        buf.release_if_idle();
        assert_eq!(alloc.live(), 0);
        assert_eq!(buf.allocated_slabs(), 0);
    }

    #[test]
    fn try_write_unallocated_rolls_back_on_exhaustion() {
        let alloc = CountingAllocator::new(16, 2);
        let mut buf = PagedBuffer::new(alloc.clone(), 64, 64);

        // Writing 40 bytes needs 3 slabs, exceeding limit 2 -> atomic rollback to 0 slabs.
        let payload = vec![0xAB; 40];
        assert_eq!(buf.try_write_unallocated(0, &payload), Err(Full));
        assert_eq!(alloc.live(), 0);
        assert_eq!(buf.allocated_slabs(), 0);

        // Writing 16 bytes succeeds and holds 1 slab.
        assert_eq!(buf.try_write_unallocated(0, &payload[..16]), Ok(()));
        buf.enqueue_unallocated(16);
        assert_eq!(alloc.live(), 1);

        // Writing 20 more bytes across 2 new slabs exceeds limit 2 -> rolls back newly allocated
        // slab while keeping the first slab intact.
        assert_eq!(buf.try_write_unallocated(0, &payload[..20]), Err(Full));
        assert_eq!(alloc.live(), 1);

        drop(buf);
        assert_eq!(alloc.live(), 0);
        assert_eq!(
            alloc.allocs.load(Ordering::SeqCst),
            alloc.frees.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn shrink_logical_capacity_still_allows_in_window_max_writes_and_pauses_tx() {
        let alloc = CountingAllocator::new(16, 16);
        let mut buf = PagedBuffer::new(alloc.clone(), 64, 128);
        assert_eq!(buf.enqueue_slice(&[1u8; 48]), 48);

        // Shrinking logical_capacity below len makes window() == 0 without losing data.
        buf.set_logical_capacity(32);
        assert_eq!(buf.window(), 0);
        assert!(buf.is_full());
        assert_eq!(buf.enqueue_slice(&[2u8; 8]), 0);
        assert_eq!(buf.len(), 48);

        // In-window unallocated write up to max_capacity still succeeds.
        assert_eq!(buf.try_write_unallocated(0, &[3u8; 32]), Ok(()));
        buf.enqueue_unallocated(32);
        assert_eq!(buf.len(), 80);

        // Dequeue allocated frees all slabs once empty.
        buf.dequeue_allocated(80);
        assert_eq!(alloc.live(), 0);
    }

    #[test]
    fn directory_growth_preserves_existing_slabs_across_wraparound() {
        let alloc = CountingAllocator::new(8, 128);
        let mut buf = PagedBuffer::new(alloc.clone(), 256, 256);

        // Advance read_pos to push base_slab past initial 4-slot directory size.
        for round in 0u8..10 {
            let chunk = [round; 12];
            assert_eq!(buf.enqueue_slice(&chunk), 12);
            let mut out = [0u8; 12];
            assert_eq!(buf.dequeue_slice(&mut out), 12);
            assert_eq!(out, chunk);
        }

        // Now grow from 4 slots to 32 slots while keeping data queued.
        let payload: Vec<u8> = (0..120).map(|i| (i & 0xff) as u8).collect();
        assert_eq!(buf.enqueue_slice(&payload), payload.len());
        let mut out = vec![0u8; payload.len()];
        assert_eq!(buf.dequeue_slice(&mut out), payload.len());
        assert_eq!(out, payload);

        buf.release_if_idle();
        assert_eq!(alloc.live(), 0);
        assert!(buf.slots.is_empty());
    }

    #[test]
    fn drop_unallocated_slabs_and_prefix_write_recover_under_one_slab_floor() {
        let alloc = CountingAllocator::new(16, 1);
        let mut buf = PagedBuffer::new(alloc.clone(), 64, 64);

        // OOO write at offset 32 consumes the sole slab.
        assert_eq!(buf.try_write_unallocated(32, &[0xEE; 8]), Ok(()));
        assert_eq!(alloc.live(), 1);
        assert_eq!(buf.try_write_unallocated(0, &[0x11; 8]), Err(Full));

        // Dropping unallocated slabs frees the OOO slab while preserving logical capacity.
        buf.set_logical_capacity(48);
        buf.drop_unallocated_slabs();
        assert_eq!(alloc.live(), 0);
        assert_eq!(buf.capacity(), 48);

        // Prefix write larger than one slab accepts the first 16 bytes instead of failing.
        let payload: Vec<u8> = (0u8..28).collect();
        assert_eq!(buf.try_write_unallocated_prefix(&payload), 16);
        buf.enqueue_unallocated(16);
        assert_eq!(alloc.live(), 1);

        let mut out = [0u8; 16];
        assert_eq!(buf.dequeue_slice(&mut out), 16);
        assert_eq!(&out, &payload[..16]);
        buf.release_if_idle();
        assert_eq!(alloc.live(), 0);

        // Remaining 12 bytes now fit into the recycled slab.
        assert_eq!(buf.try_write_unallocated_prefix(&payload[16..]), 12);
        buf.enqueue_unallocated(12);
        let mut rest = [0u8; 12];
        assert_eq!(buf.dequeue_slice(&mut rest), 12);
        assert_eq!(&rest, &payload[16..]);
    }
}
