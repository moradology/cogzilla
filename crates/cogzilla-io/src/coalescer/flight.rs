//! One dispatched wire span. Attachment, prefix publication, and the decision
//! to abort the last waiter share one lock. No lock is held over network I/O.
use super::{PendingItem, RangeSliceMode, source_display_uri};
use crate::backend::{CogSource, IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::range_classify::{SpanExtent, SpanProtocol};
use crate::retry::PartialBody;
use bytes::{Bytes, BytesMut};
use futures_util::task::AtomicWaker;
use parking_lot::Mutex;
use std::sync::Arc;
use std::task::{Context, Poll};

pub(super) struct SpanFlight {
    start: u64,
    end: u64,
    pub(super) validator: Option<RemoteValidator>,
    cancellation: AtomicWaker,
    state: Mutex<FlightState>,
}

struct FlightState {
    waiters: Vec<PendingItem>,
    bytes: BytesMut,
    slices: ahash::AHashMap<(u64, u32), Bytes>,
    protocol: SpanProtocol,
}

impl FlightState {
    fn ready_slice(&mut self, start: u64, offset: u64, len: u32) -> Option<Bytes> {
        if !self.protocol.can_publish_slice(offset, u64::from(len)) {
            return None;
        }
        let from = usize::try_from(offset.checked_sub(start)?).ok()?;
        let to = from.checked_add(len as usize)?;
        let data = self.bytes.get(from..to)?;
        Some(
            self.slices
                .entry((offset, len))
                .or_insert_with(|| Bytes::copy_from_slice(data))
                .clone(),
        )
    }
}

impl SpanFlight {
    pub(super) fn new(
        start: u64,
        end: u64,
        validator: Option<RemoteValidator>,
        waiters: Vec<PendingItem>,
    ) -> Self {
        let protocol = SpanProtocol::new(start, validator.as_ref());
        Self {
            start,
            end,
            validator,
            cancellation: Default::default(),
            state: Mutex::new(FlightState {
                waiters,
                bytes: BytesMut::new(),
                slices: ahash::AHashMap::new(),
                protocol,
            }),
        }
    }

    pub(super) fn covers(
        &self,
        offset: u64,
        len: u32,
        validator: Option<&RemoteValidator>,
    ) -> bool {
        self.validator.as_ref() == validator
            && self.start <= offset
            && offset
                .checked_add(u64::from(len))
                .is_some_and(|end| end <= self.end)
    }

    pub(super) fn attach(&self, item: PendingItem) -> Result<(), PendingItem> {
        let mut state = self.state.lock();
        if state.protocol.is_closed() {
            return Err(item);
        }
        if let Some(slice) = state.ready_slice(self.start, item.offset, item.len) {
            if item.tx.send(Ok(slice)).is_ok() {
                state.protocol.mark_prefix_delivered();
            }
        } else {
            state.waiters.push(item);
            self.cancellation.wake();
        }
        Ok(())
    }

    pub(super) fn poll_cancelled(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.cancellation.register(cx.waker());
        let mut state = self.state.lock();
        state
            .waiters
            .retain_mut(|item| item.tx.poll_closed(cx).is_pending());
        if state.waiters.is_empty() {
            state.protocol.close();
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }

    pub(super) fn finish(&self, source: &CogSource, result: Result<RangeResponse, IoError>) {
        let (waiters, mut slices) = {
            let mut state = self.state.lock();
            state.protocol.close();
            (
                std::mem::take(&mut state.waiters),
                std::mem::take(&mut state.slices),
            )
        };
        let result = result.map_err(Arc::new);
        let uri = source_display_uri(source);
        for item in waiters {
            if item.tx.is_closed() {
                continue;
            }
            let slice = result.as_ref().map_err(Arc::clone).and_then(|resp| {
                let req = TileByteReq {
                    slot: 0,
                    offset: item.offset,
                    len: item.len,
                };
                let slice = crate::byte_store::slice_coalesced_span_item(
                    &uri, self.start, self.end, req, resp,
                );
                if item.mode == RangeSliceMode::Exact
                    && !slice.as_ref().is_ok_and(|s| s.len() == item.len as usize)
                {
                    return Err(Arc::new(IoError::Tiff(
                        cogzilla_tiff::TiffError::NeedMoreBytes {
                            required: item.offset.saturating_add(u64::from(item.len)),
                            available: self.start.saturating_add(resp.bytes.len() as u64),
                        },
                    )));
                }
                let slice = slice.map_err(Arc::new)?;
                Ok(if resp.bytes.len() > slice.len().saturating_mul(2) {
                    slices
                        .entry((item.offset, slice.len() as u32))
                        .or_insert_with(|| Bytes::copy_from_slice(&slice))
                        .clone()
                } else {
                    slice
                })
            });
            let _ = item.tx.send(slice);
        }
    }
}

impl PartialBody for SpanFlight {
    fn append(&self, chunk: &Bytes, expected: u64) {
        let mut state = self.state.lock();
        if state.protocol.extent().is_none() {
            state.bytes.reserve(expected.min(1024 * 1024) as usize);
            state.protocol.on_headers(SpanExtent::Partial {
                start: self.start,
                end_exclusive: self.start.saturating_add(expected),
                total: None,
            });
        }
        state.bytes.extend_from_slice(chunk);
        let _ = state.protocol.on_chunk(chunk.len() as u64, "");
        let mut i = 0;
        while i < state.waiters.len() {
            let PendingItem { offset, len, .. } = state.waiters[i];
            if let Some(slice) = state.ready_slice(self.start, offset, len) {
                let item = state.waiters.swap_remove(i);
                if item.tx.send(Ok(slice)).is_ok() {
                    state.protocol.mark_prefix_delivered();
                }
            } else {
                i += 1;
            }
        }
        if state.waiters.is_empty() {
            self.cancellation.wake();
        }
    }

    fn take_bytes(&self) -> Bytes {
        self.state.lock().bytes.split().freeze()
    }

    fn reset_for_retry(&self) -> bool {
        let mut state = self.state.lock();
        if !state.protocol.begin_retry() {
            return false;
        }
        state.bytes.clear();
        state.slices.clear();
        true
    }
}
