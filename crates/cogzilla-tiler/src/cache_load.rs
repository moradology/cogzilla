//! Revision-ticket cache singleflight state machine (SM-4: `RevisionTicket`, `VersionedSlot`).
//!
//! Ensures publication, replacement, and leader cancellation compare **both** cache generation
//! and flight identity under the same synchronization boundary, so:
//! - A pre-clear flight finishing after `invalidate()` can never publish stale data.
//! - A cancelled or timed-out old leader's `Drop` can never evict a newer leader flight.

/// Monotonic `(generation, flight_id)` ticket identifying one in-flight cache load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RevisionTicket {
    pub generation: u64,
    pub flight_id: u64,
}

impl RevisionTicket {
    #[inline]
    pub(crate) const fn new(generation: u64, flight_id: u64) -> Self {
        Self {
            generation,
            flight_id,
        }
    }

    /// Returns `true` only when `self` still belongs to `current_generation`.
    #[inline]
    pub(crate) const fn matches_generation(self, current_generation: u64) -> bool {
        self.generation == current_generation
    }
}

/// Explicit state of a versioned cache entry under its synchronization guard.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LoadState<T> {
    Empty,
    InFlight { ticket: RevisionTicket },
    Ready { generation: u64, value: T },
}

/// Synchronized state-transition helper for a single versioned cache slot.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct VersionedSlot<T> {
    state: LoadState<T>,
}

#[cfg(test)]
impl<T> VersionedSlot<T> {
    pub(crate) const fn new() -> Self {
        Self {
            state: LoadState::Empty,
        }
    }

    pub(crate) fn state(&self) -> &LoadState<T> {
        &self.state
    }

    /// Start a leader flight for `current_gen` if the slot is empty or holds a stale generation.
    pub(crate) fn begin_flight(
        &mut self,
        current_gen: u64,
        flight_id: u64,
    ) -> Option<RevisionTicket> {
        match &self.state {
            LoadState::Empty => {
                let ticket = RevisionTicket::new(current_gen, flight_id);
                self.state = LoadState::InFlight { ticket };
                Some(ticket)
            }
            LoadState::Ready { generation, .. } if *generation < current_gen => {
                let ticket = RevisionTicket::new(current_gen, flight_id);
                self.state = LoadState::InFlight { ticket };
                Some(ticket)
            }
            LoadState::InFlight { ticket } if ticket.generation < current_gen => {
                let next = RevisionTicket::new(current_gen, flight_id);
                self.state = LoadState::InFlight { ticket: next };
                Some(next)
            }
            _ => None,
        }
    }

    /// Publish `value` iff `ticket` matches BOTH `current_gen` and the active in-flight ticket.
    pub(crate) fn publish(&mut self, ticket: RevisionTicket, current_gen: u64, value: T) -> bool {
        if !ticket.matches_generation(current_gen) {
            return false;
        }
        match &self.state {
            LoadState::InFlight { ticket: active } if *active == ticket => {
                self.state = LoadState::Ready {
                    generation: current_gen,
                    value,
                };
                true
            }
            _ => false,
        }
    }

    /// Cancel an in-flight load iff the slot is still owned by `ticket` (exact generation + flight).
    pub(crate) fn cancel(&mut self, ticket: RevisionTicket) -> bool {
        match &self.state {
            LoadState::InFlight { ticket: active } if *active == ticket => {
                self.state = LoadState::Empty;
                true
            }
            _ => false,
        }
    }

    /// Invalidate any entry older than `new_gen`.
    pub(crate) fn invalidate(&mut self, new_gen: u64) {
        let stale = match &self.state {
            LoadState::Empty => false,
            LoadState::InFlight { ticket } => ticket.generation < new_gen,
            LoadState::Ready { generation, .. } => *generation < new_gen,
        };
        if stale {
            self.state = LoadState::Empty;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LoadState, VersionedSlot};

    #[test]
    fn stale_leader_cannot_publish_or_cancel_newer_generation_flight() {
        let mut slot = VersionedSlot::<&'static str>::new();

        // Generation 1 leader starts.
        let t1 = slot.begin_flight(1, 100).unwrap();
        assert_eq!(*slot.state(), LoadState::InFlight { ticket: t1 });

        // Cache clears -> generation advances to 2; new leader starts.
        slot.invalidate(2);
        assert_eq!(*slot.state(), LoadState::Empty);
        let t2 = slot.begin_flight(2, 101).unwrap();
        assert_eq!(*slot.state(), LoadState::InFlight { ticket: t2 });

        // Old leader t1 tries to publish stale data -> rejected!
        assert!(!slot.publish(t1, 2, "stale"));
        assert_eq!(*slot.state(), LoadState::InFlight { ticket: t2 });

        // Old leader t1 drops and calls cancel(t1) -> MUST NOT evict new leader t2!
        assert!(!slot.cancel(t1));
        assert_eq!(*slot.state(), LoadState::InFlight { ticket: t2 });

        // New leader t2 publishes cleanly.
        assert!(slot.publish(t2, 2, "fresh"));
        assert_eq!(
            *slot.state(),
            LoadState::Ready {
                generation: 2,
                value: "fresh"
            }
        );

        // Old leader cancel after Ready is also a no-op.
        assert!(!slot.cancel(t1));
        assert_eq!(
            *slot.state(),
            LoadState::Ready {
                generation: 2,
                value: "fresh"
            }
        );
    }
}
