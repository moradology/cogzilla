//! Monotonic revision ticket for singleflight cache loads (SM-4).
//!
//! Pairs the cache generation (`clear_epoch`) with the flight identity so publication and
//! leader cleanup verify both generation and flight ownership under the cache's synchronization
//! boundary.

/// Monotonic `(generation, flight_id)` ticket identifying one in-flight cache load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RevisionTicket {
    pub generation: u64,
    #[allow(dead_code)]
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

#[cfg(test)]
mod tests {
    use super::RevisionTicket;

    #[test]
    fn revision_ticket_discriminates_generation_and_flight_id() {
        let t1 = RevisionTicket::new(1, 100);
        let t2 = RevisionTicket::new(2, 100);
        let t3 = RevisionTicket::new(2, 101);
        assert!(t1.matches_generation(1));
        assert!(!t1.matches_generation(2));
        assert_ne!(t1, t2);
        assert_ne!(t2, t3);
    }
}
