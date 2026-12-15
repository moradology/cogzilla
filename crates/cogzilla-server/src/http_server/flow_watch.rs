//! H2 flow control can stop body polls without ever blocking a socket write.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, SizeHint};
use tokio::time::Instant;

const MAX_FRAME: usize = 16 * 1024;

#[derive(Clone, Default)]
pub(super) struct FlowWatch(Arc<Mutex<HashMap<u64, Instant>>>);

impl FlowWatch {
    pub(super) async fn stalled(&self, timeout: Duration) {
        let mut ticks = tokio::time::interval((timeout / 4).max(Duration::from_nanos(1)));
        loop {
            ticks.tick().await;
            let stamps = self.0.lock().unwrap();
            let now = Instant::now();
            if stamps
                .values()
                .any(|&stamp| now.duration_since(stamp) > timeout)
            {
                return;
            }
        }
    }
}

struct Registration {
    watch: FlowWatch,
    id: u64,
}

impl Registration {
    fn pause(&self) {
        self.watch.0.lock().unwrap().remove(&self.id);
    }

    fn progress(&self) {
        self.watch.0.lock().unwrap().insert(self.id, Instant::now());
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.pause();
    }
}

pin_project_lite::pin_project! {
    pub(super) struct FlowWatchedBody<B> {
        #[pin]
        inner: B,
        registration: Option<Registration>,
        carry: Bytes,
    }
}

impl<B> FlowWatchedBody<B> {
    pub(super) fn new(inner: B, watch: Option<FlowWatch>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let registration = watch.map(|watch| Registration {
            watch,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        });
        Self {
            inner,
            registration,
            carry: Bytes::new(),
        }
    }
}

impl<B: Body<Data = Bytes>> Body for FlowWatchedBody<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, B::Error>>> {
        let this = self.project();
        let Some(stream) = this.registration else {
            return this.inner.poll_frame(cx);
        };

        if this.carry.is_empty() {
            // Waiting on the producer is not a flow-control stall.
            stream.pause();
            let Some(frame) = ready!(this.inner.poll_frame(cx)) else {
                return Poll::Ready(None);
            };
            match frame?.into_data() {
                Ok(data) => *this.carry = data,
                Err(other) => return Poll::Ready(Some(Ok(other))),
            }
        }
        // Hyper 1.12 queues a whole frame on one byte of capacity and polls
        // ahead, even for streaming bodies whose last frame is unknown. Keep
        // one real byte for a final capacity check. Empty frames bypass it.
        let len = this.carry.len();
        let chunk = this.carry.split_to(if len > 1 {
            (len - 1).min(MAX_FRAME)
        } else {
            len
        });
        if !chunk.is_empty() {
            stream.progress();
        }
        Poll::Ready(Some(Ok(Frame::data(chunk))))
    }

    fn is_end_stream(&self) -> bool {
        self.carry.is_empty() && self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        let hint = self.inner.size_hint();
        if self.carry.is_empty() {
            return hint;
        }
        let extra = self.carry.len() as u64;
        let mut total = SizeHint::new();
        total.set_lower(hint.lower().saturating_add(extra));
        if let Some(upper) = hint.upper().and_then(|n| n.checked_add(extra)) {
            total.set_upper(upper);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::{BodyExt, Full};

    #[tokio::test]
    async fn h2_carry_counts_toward_size_and_end_of_stream() {
        let watch = FlowWatch::default();
        let data = Bytes::from(vec![42; 2 * MAX_FRAME + 7]);
        let mut body = FlowWatchedBody::new(Full::new(data.clone()), Some(watch.clone()));
        assert!(watch.0.lock().unwrap().is_empty());
        let mut offset = 0;
        for len in [MAX_FRAME, MAX_FRAME, 6, 1] {
            assert!(!body.is_end_stream());
            assert_eq!(body.size_hint().exact(), Some((data.len() - offset) as u64));
            let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
            assert_eq!(frame, data.slice(offset..offset + len));
            assert_eq!(watch.0.lock().unwrap().len(), 1);
            offset += len;
        }
        assert!(body.is_end_stream());
        assert_eq!(body.size_hint().exact(), Some(0));
        drop(body);
        assert!(watch.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn trailers_follow_the_last_chunk() {
        let mut trailers = hyper::HeaderMap::new();
        trailers.insert("x-finished", "yes".parse().unwrap());
        let inner = Full::new(Bytes::from(vec![42; MAX_FRAME + 1]))
            .with_trailers(async move { Some(Ok(trailers)) });
        let body = FlowWatchedBody::new(inner, Some(FlowWatch::default()));
        tokio::pin!(body);
        for len in [MAX_FRAME, 1] {
            let frame = body.frame().await.unwrap().unwrap();
            assert_eq!(frame.into_data().unwrap().len(), len);
        }
        let frame = body.frame().await.unwrap().unwrap();
        assert_eq!(frame.into_trailers().unwrap()["x-finished"], "yes");
    }

    #[tokio::test]
    async fn h1_preserves_large_frames() {
        let data = Bytes::from(vec![42; MAX_FRAME + 1]);
        let mut body = FlowWatchedBody::new(Full::new(data.clone()), None);
        assert_eq!(body.size_hint().exact(), Some(data.len() as u64));
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            data
        );
        assert!(body.is_end_stream());
    }
}
