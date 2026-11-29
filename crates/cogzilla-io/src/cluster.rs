//! Content-addressed HTTP/2 (`h2c`) peer block-cache router and client for multi-node
//! `cogzilla` clusters.
//!
//! Uses Rendezvous (Highest Random Weight / HRW) consistent hashing over
//! `(canonical_uri, validator, offset, len)` to route compressed L2 block & Zarr range
//! misses to a single owner peer over persistent pooled HTTP/2 streams with sub-8 ms
//! fail-open fallback to direct S3/HTTP origin reads.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use crate::backend::IoError;
use crate::cache::ContentKey;

type HmacSha256 = Hmac<Sha256>;

pub const PEER_CACHE_PATH: &str = "/_internal/cache";
pub const PEER_HOP_HEADER: &str = "x-cogzilla-peer-hop";
pub const PEER_TS_HEADER: &str = "x-cogzilla-peer-ts";
pub const PEER_SIG_HEADER: &str = "x-cogzilla-peer-sig";

pub const DEFAULT_PEER_TIMEOUT_MS: u64 = 8;
pub const DEFAULT_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
pub const REPLAY_WINDOW_SECS: u64 = 30;
const BREAKER_FAILURE_THRESHOLD: u32 = 3;
const BREAKER_BASE_BACKOFF_MS: u64 = 50;
const BREAKER_MAX_BACKOFF_MS: u64 = 5_000;

/// A node in the `cogzilla` peer block-cache mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerNode {
    pub id: String,
    pub base_url: String,
}

impl PeerNode {
    /// Parse a single peer spec (`id=http://host:port`, `http://host:port`, or `host:port`).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("empty peer entry".to_string());
        }
        let (id, raw_url) = match trimmed.split_once('=') {
            Some((id, url)) => {
                let id = id.trim();
                let url = url.trim();
                if id.is_empty() || url.is_empty() {
                    return Err(format!("invalid peer spec '{trimmed}'"));
                }
                (id.to_string(), url)
            }
            None => (String::new(), trimmed),
        };
        let normalized_url = normalize_peer_base_url(raw_url)?;
        let effective_id = if id.is_empty() {
            normalized_url.clone()
        } else {
            id
        };
        Ok(Self {
            id: effective_id,
            base_url: normalized_url,
        })
    }

    /// Parse a comma-separated peer list (`COGZILLA_CLUSTER_PEERS`).
    pub fn parse_list(raw: &str) -> Result<Vec<Self>, String> {
        let mut peers = Vec::new();
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let node = Self::parse(part)?;
            if peers.iter().any(|p: &PeerNode| p.id == node.id) {
                return Err(format!("duplicate cluster peer id '{}'", node.id));
            }
            peers.push(node);
        }
        Ok(peers)
    }

    /// True if `self` matches `self_id` by peer id, base URL, or `host:port`.
    pub fn matches_self(&self, self_id: &str) -> bool {
        let s = self_id.trim().trim_end_matches('/');
        if s.is_empty() {
            return false;
        }
        if self.id == s || self.base_url == s {
            return true;
        }
        let peer_hp = strip_http_scheme(&self.base_url);
        let self_hp = strip_http_scheme(s);
        peer_hp == self_hp
    }
}

fn strip_http_scheme(s: &str) -> &str {
    s.strip_prefix("http://")
        .or_else(|| s.strip_prefix("https://"))
        .unwrap_or(s)
}

fn normalize_peer_base_url(raw: &str) -> Result<String, String> {
    let with_scheme = if raw.contains("://") {
        raw.to_string()
    } else {
        format!("http://{raw}")
    };
    let parsed = reqwest::Url::parse(&with_scheme)
        .map_err(|e| format!("invalid peer URL '{raw}': {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "unsupported peer URL scheme '{}' (expected http or https)",
            parsed.scheme()
        ));
    }
    if parsed.host_str().is_none() {
        return Err(format!("peer URL '{raw}' missing host"));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.query().is_some() {
        return Err(format!(
            "peer URL '{raw}' must not contain userinfo or query parameters"
        ));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim_matches(['[', ']']);
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    h.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn is_loopback_url(base_url: &str) -> bool {
    reqwest::Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(is_loopback_host))
        .unwrap_or(false)
}

/// Configuration for intra-cluster Rendezvous peer block-cache sharing.
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    pub peers: Vec<PeerNode>,
    pub self_id: String,
    pub bind: Option<SocketAddr>,
    pub secret: String,
    pub scope: String,
    pub peer_timeout: Duration,
    pub max_entry_bytes: usize,
    pub allow_insecure_loopback: bool,
}

impl ClusterConfig {
    /// Validate configuration invariants (non-empty secret unless explicit loopback opt-in).
    pub fn validate(&self) -> Result<(), String> {
        if self.peers.is_empty() {
            return Err("cluster peers list is empty".to_string());
        }
        if self.self_id.trim().is_empty() {
            return Err("COGZILLA_CLUSTER_SELF must be set when COGZILLA_CLUSTER_PEERS is configured".to_string());
        }
        if !self.peers.iter().any(|p| p.matches_self(&self.self_id)) {
            return Err(format!(
                "COGZILLA_CLUSTER_SELF '{}' does not match any entry in COGZILLA_CLUSTER_PEERS",
                self.self_id
            ));
        }
        if self.secret.trim().is_empty() {
            if !self.allow_insecure_loopback {
                return Err(
                    "COGZILLA_CLUSTER_SECRET is required when COGZILLA_CLUSTER_PEERS is set (set COGZILLA_CLUSTER_ALLOW_INSECURE_LOOPBACK=1 only for local loopback dev)"
                        .to_string(),
                );
            }
            if !self.peers.iter().all(|p| is_loopback_url(&p.base_url))
                || self.bind.is_some_and(|b| !b.ip().is_loopback())
            {
                return Err(
                    "COGZILLA_CLUSTER_ALLOW_INSECURE_LOOPBACK=1 requires all peers and bind address to be loopback; refusing non-loopback cluster without COGZILLA_CLUSTER_SECRET"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

/// Deterministic 64-bit SHA-256 Rendezvous (HRW) score for `(peer_id, key)`.
#[inline]
pub fn hrw_score(peer_id: &str, key: &ContentKey) -> u64 {
    let mut h = Sha256::new();
    h.update((peer_id.len() as u64).to_le_bytes());
    h.update(peer_id.as_bytes());
    h.update((key.uri.len() as u64).to_le_bytes());
    h.update(key.uri.as_bytes());
    h.update((key.validator.len() as u64).to_le_bytes());
    h.update(key.validator.as_bytes());
    h.update(key.offset.to_le_bytes());
    h.update(key.len.to_le_bytes());
    let digest = h.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("8-byte prefix"))
}

/// Stateless Rendezvous (Highest Random Weight) consistent-hash router.
#[derive(Debug, Clone)]
pub struct RendezvousRouter {
    peers: Vec<PeerNode>,
}

impl RendezvousRouter {
    pub fn new(peers: Vec<PeerNode>) -> Self {
        Self { peers }
    }

    pub fn peers(&self) -> &[PeerNode] {
        &self.peers
    }

    /// Select the deterministic primary owner peer for `key`.
    pub fn hrw_owner(&self, key: &ContentKey) -> Option<&PeerNode> {
        self.hrw_owner_index(key).map(|idx| &self.peers[idx])
    }

    /// Index of the primary owner peer in `self.peers`.
    pub fn hrw_owner_index(&self, key: &ContentKey) -> Option<usize> {
        if self.peers.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_score = hrw_score(&self.peers[0].id, key);
        for (idx, peer) in self.peers.iter().enumerate().skip(1) {
            let score = hrw_score(&peer.id, key);
            if score > best_score || (score == best_score && peer.id > self.peers[best_idx].id) {
                best_idx = idx;
                best_score = score;
            }
        }
        Some(best_idx)
    }
}

/// Authentication/validation failure on an inbound `/_internal/cache` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerAuthError {
    InvalidHop,
    InvalidTimestamp,
    ExpiredTimestamp,
    InvalidSignature,
}

/// Snapshot of atomic peer cluster telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerClusterStatsSnapshot {
    pub peer_hits: u64,
    pub peer_misses: u64,
    pub peer_timeouts: u64,
    pub peer_errors: u64,
    pub peer_fallbacks: u64,
    pub peer_bytes_rx: u64,
    pub peer_bytes_tx: u64,
}

#[derive(Default)]
pub struct PeerClusterStats {
    pub peer_hits: AtomicU64,
    pub peer_misses: AtomicU64,
    pub peer_timeouts: AtomicU64,
    pub peer_errors: AtomicU64,
    pub peer_fallbacks: AtomicU64,
    pub peer_bytes_rx: AtomicU64,
    pub peer_bytes_tx: AtomicU64,
}

impl PeerClusterStats {
    pub fn snapshot(&self) -> PeerClusterStatsSnapshot {
        PeerClusterStatsSnapshot {
            peer_hits: self.peer_hits.load(Ordering::Relaxed),
            peer_misses: self.peer_misses.load(Ordering::Relaxed),
            peer_timeouts: self.peer_timeouts.load(Ordering::Relaxed),
            peer_errors: self.peer_errors.load(Ordering::Relaxed),
            peer_fallbacks: self.peer_fallbacks.load(Ordering::Relaxed),
            peer_bytes_rx: self.peer_bytes_rx.load(Ordering::Relaxed),
            peer_bytes_tx: self.peer_bytes_tx.load(Ordering::Relaxed),
        }
    }
}

struct PeerBreaker {
    consecutive_failures: AtomicU32,
    open_until_ms: AtomicU64,
}

impl Default for PeerBreaker {
    fn default() -> Self {
        Self {
            consecutive_failures: AtomicU32::new(0),
            open_until_ms: AtomicU64::new(0),
        }
    }
}

impl PeerBreaker {
    #[inline]
    fn is_open(&self, now_ms: u64) -> bool {
        let until = self.open_until_ms.load(Ordering::Acquire);
        until != 0 && now_ms < until
    }

    #[inline]
    fn on_success(&self) {
        if self.consecutive_failures.load(Ordering::Relaxed) != 0 {
            self.consecutive_failures.store(0, Ordering::Release);
            self.open_until_ms.store(0, Ordering::Release);
        }
    }

    #[inline]
    fn on_failure(&self, now_ms: u64) {
        let fails = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        if fails >= BREAKER_FAILURE_THRESHOLD {
            let exp = (fails - BREAKER_FAILURE_THRESHOLD).min(7);
            let backoff = (BREAKER_BASE_BACKOFF_MS << exp).min(BREAKER_MAX_BACKOFF_MS);
            self.open_until_ms
                .store(now_ms.saturating_add(backoff), Ordering::Release);
        }
    }
}

fn credential_domain_fingerprint() -> [u8; 32] {
    let mut h = Sha256::new();
    for var in [
        "GDAL_HTTP_BEARER",
        "GDAL_HTTP_USERPWD",
        "GDAL_HTTP_HEADERS",
        "GDAL_HTTP_HEADER_FILE",
    ] {
        match std::env::var(var) {
            Ok(v) if !v.trim().is_empty() => {
                h.update([1u8]);
                h.update((var.len() as u64).to_le_bytes());
                h.update(var.as_bytes());
                h.update((v.trim().len() as u64).to_le_bytes());
                h.update(v.trim().as_bytes());
            }
            _ => {
                h.update([0u8]);
            }
        }
    }
    h.finalize().into()
}

fn derive_effective_hmac_key(secret: &str, scope: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"cogzilla-peer-hmac-v1\0");
    h.update((secret.len() as u64).to_le_bytes());
    h.update(secret.as_bytes());
    h.update((scope.len() as u64).to_le_bytes());
    h.update(scope.as_bytes());
    h.update(crate::allowlist::policy_fingerprint());
    h.update(credential_domain_fingerprint());
    h.finalize().into()
}

fn canonical_signing_message(ts: u64, hop: &str, key: &ContentKey) -> Vec<u8> {
    let mut msg = Vec::with_capacity(96 + key.uri.len() + key.validator.len());
    msg.extend_from_slice(b"GET\n");
    msg.extend_from_slice(PEER_CACHE_PATH.as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(ts.to_string().as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(hop.as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(key.uri.len().to_string().as_bytes());
    msg.push(b':');
    msg.extend_from_slice(key.uri.as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(key.validator.len().to_string().as_bytes());
    msg.push(b':');
    msg.extend_from_slice(key.validator.as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(key.offset.to_string().as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(key.len.to_string().as_bytes());
    msg
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Percent-encode a query parameter component using RFC 3986 unreserved bytes.
pub fn percent_encode_component(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Decode a percent-encoded query parameter component (rejecting invalid `%` sequences).
pub fn percent_decode_component(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return None;
                }
                let hi = (bytes[i + 1] as char).to_digit(16)?;
                let lo = (bytes[i + 2] as char).to_digit(16)?;
                out.push(((hi << 4) | lo) as u8);
                i += 3;
            }
            b'+' => {
                out.push(b'+');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

/// Parse `/_internal/cache` query string (`uri=...&v=...&offset=...&len=...`) into [`ContentKey`].
pub fn parse_peer_cache_query(query: &str) -> Option<ContentKey> {
    let mut uri: Option<String> = None;
    let mut validator: Option<String> = None;
    let mut offset: Option<u64> = None;
    let mut len: Option<u32> = None;

    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=')?;
        match k {
            "uri" => uri = Some(percent_decode_component(v)?),
            "v" => validator = Some(percent_decode_component(v)?),
            "offset" => offset = Some(v.parse::<u64>().ok()?),
            "len" => len = Some(v.parse::<u32>().ok()?),
            _ => {}
        }
    }

    Some(ContentKey {
        uri: uri?,
        validator: validator.unwrap_or_default(),
        offset: offset?,
        len: len?,
    })
}

/// Cluster-wide Rendezvous HRW peer mesh client & HMAC authenticator.
pub struct PeerCluster {
    router: RendezvousRouter,
    self_idx: Option<usize>,
    self_id: String,
    effective_key: [u8; 32],
    peer_timeout: Duration,
    max_entry_bytes: usize,
    client: reqwest::Client,
    breakers: Vec<PeerBreaker>,
    started_at: Instant,
    pub stats: PeerClusterStats,
}

impl PeerCluster {
    pub fn new(config: ClusterConfig) -> Result<Self, IoError> {
        config.validate().map_err(IoError::InvalidUri)?;
        let self_idx = config
            .peers
            .iter()
            .position(|p| p.matches_self(&config.self_id));
        let peer_timeout = if config.peer_timeout.is_zero() {
            Duration::from_millis(DEFAULT_PEER_TIMEOUT_MS)
        } else {
            config.peer_timeout
        };
        let max_entry_bytes = if config.max_entry_bytes == 0 {
            DEFAULT_MAX_ENTRY_BYTES
        } else {
            config.max_entry_bytes
        };
        let client = reqwest::Client::builder()
            .http2_prior_knowledge()
            .pool_max_idle_per_host(16)
            .tcp_nodelay(true)
            .connect_timeout(peer_timeout)
            .timeout(peer_timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(IoError::Http)?;
        let breakers = (0..config.peers.len())
            .map(|_| PeerBreaker::default())
            .collect();
        let effective_key = derive_effective_hmac_key(&config.secret, &config.scope);
        Ok(Self {
            router: RendezvousRouter::new(config.peers),
            self_idx,
            self_id: config.self_id,
            effective_key,
            peer_timeout,
            max_entry_bytes,
            client,
            breakers,
            started_at: Instant::now(),
            stats: PeerClusterStats::default(),
        })
    }

    pub fn router(&self) -> &RendezvousRouter {
        &self.router
    }

    pub fn self_id(&self) -> &str {
        &self.self_id
    }

    pub fn peer_count(&self) -> usize {
        self.router.peers().len()
    }

    pub fn peer_timeout(&self) -> Duration {
        self.peer_timeout
    }

    pub fn max_entry_bytes(&self) -> usize {
        self.max_entry_bytes
    }

    /// True if `peer_idx`'s circuit breaker is currently open.
    pub fn is_peer_circuit_open(&self, peer_idx: usize) -> bool {
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        self.breakers
            .get(peer_idx)
            .is_some_and(|b| b.is_open(now_ms))
    }

    /// Number of peers whose circuit breaker is currently open.
    pub fn open_circuit_count(&self) -> usize {
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        self.breakers.iter().filter(|b| b.is_open(now_ms)).count()
    }

    /// Whether a compressed block/range of `expected_len` bytes should be queried on peers.
    #[inline]
    pub fn is_eligible_range(&self, expected_len: u32, uncompressed_no_predictor: bool) -> bool {
        !uncompressed_no_predictor
            && expected_len > 0
            && (expected_len as usize) <= self.max_entry_bytes
    }

    /// Compute hex-encoded HMAC-SHA256 signature for an outbound `GET /_internal/cache` request.
    pub fn sign_request(&self, key: &ContentKey, ts: u64) -> String {
        let msg = canonical_signing_message(ts, "1", key);
        let mut mac =
            HmacSha256::new_from_slice(&self.effective_key).expect("HMAC accepts 32-byte key");
        mac.update(&msg);
        hex::encode(mac.finalize().into_bytes())
    }

    /// Verify hop guard, replay-window timestamp (±30 s), and constant-time HMAC-SHA256 signature.
    pub fn verify_request(
        &self,
        hop: Option<&str>,
        ts_hdr: Option<&str>,
        sig_hdr: Option<&str>,
        key: &ContentKey,
    ) -> Result<(), PeerAuthError> {
        self.verify_request_at(hop, ts_hdr, sig_hdr, key, unix_now_secs())
    }

    /// Deterministic timestamp variant of [`PeerCluster::verify_request`] for unit testing.
    pub fn verify_request_at(
        &self,
        hop: Option<&str>,
        ts_hdr: Option<&str>,
        sig_hdr: Option<&str>,
        key: &ContentKey,
        now_secs: u64,
    ) -> Result<(), PeerAuthError> {
        if hop.map(str::trim) != Some("1") {
            return Err(PeerAuthError::InvalidHop);
        }
        let ts = ts_hdr
            .and_then(|s| s.trim().parse::<u64>().ok())
            .ok_or(PeerAuthError::InvalidTimestamp)?;
        if now_secs.abs_diff(ts) > REPLAY_WINDOW_SECS {
            return Err(PeerAuthError::ExpiredTimestamp);
        }
        let sig_hex = sig_hdr
            .map(str::trim)
            .ok_or(PeerAuthError::InvalidSignature)?;
        let mut sig_bytes = [0u8; 32];
        if sig_hex.len() != 64 || hex::decode_to_slice(sig_hex, &mut sig_bytes).is_err() {
            return Err(PeerAuthError::InvalidSignature);
        }
        let msg = canonical_signing_message(ts, "1", key);
        let mut mac =
            HmacSha256::new_from_slice(&self.effective_key).expect("HMAC accepts 32-byte key");
        mac.update(&msg);
        mac.verify_slice(&sig_bytes)
            .map_err(|_| PeerAuthError::InvalidSignature)
    }

    /// Record bytes served to a peer via `/_internal/cache`.
    #[inline]
    pub fn record_tx_bytes(&self, len: usize) {
        self.stats
            .peer_bytes_tx
            .fetch_add(len as u64, Ordering::Relaxed);
    }

    /// Build the signed `/_internal/cache` URL for `peer` and `key`.
    pub fn build_peer_url(peer: &PeerNode, key: &ContentKey) -> String {
        format!(
            "{}{}?uri={}&v={}&offset={}&len={}",
            peer.base_url,
            PEER_CACHE_PATH,
            percent_encode_component(&key.uri),
            percent_encode_component(&key.validator),
            key.offset,
            key.len
        )
    }

    /// Query the deterministic HRW owner peer for `key` over HTTP/2 (`h2c`).
    ///
    /// Returns `None` immediately (fail-open) if:
    /// - this node itself is the HRW owner,
    /// - `key.len` is 0 or exceeds `max_entry_bytes`,
    /// - the peer's circuit breaker is open,
    /// - the peer misses (`404`), times out (`<= peer_timeout`), or fails.
    pub async fn fetch_peer_range(&self, key: &ContentKey) -> Option<Bytes> {
        if key.len == 0 || (key.len as usize) > self.max_entry_bytes {
            return None;
        }
        let owner_idx = self.router.hrw_owner_index(key)?;
        if Some(owner_idx) == self.self_idx {
            return None;
        }
        let peer = &self.router.peers()[owner_idx];
        let breaker = &self.breakers[owner_idx];
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        if breaker.is_open(now_ms) {
            self.stats.peer_misses.fetch_add(1, Ordering::Relaxed);
            self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let url = Self::build_peer_url(peer, key);
        let ts = unix_now_secs();
        let sig = self.sign_request(key, ts);

        let req = self
            .client
            .get(&url)
            .header(PEER_HOP_HEADER, "1")
            .header(PEER_TS_HEADER, ts.to_string())
            .header(PEER_SIG_HEADER, sig);

        let rpc = async {
            let resp = req.send().await?;
            let status = resp.status().as_u16();
            if status == 200 {
                let bytes = resp.bytes().await?;
                Ok((200u16, Some(bytes)))
            } else {
                Ok::<(u16, Option<Bytes>), reqwest::Error>((status, None))
            }
        };

        let res = match tokio::time::timeout(self.peer_timeout, rpc).await {
            Ok(inner) => inner,
            Err(_) => {
                breaker.on_failure(self.started_at.elapsed().as_millis() as u64);
                self.stats.peer_timeouts.fetch_add(1, Ordering::Relaxed);
                self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };

        match res {
            Ok((200, Some(bytes))) => {
                if bytes.len() == key.len as usize {
                    breaker.on_success();
                    self.stats.peer_hits.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .peer_bytes_rx
                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    Some(bytes)
                } else {
                    breaker.on_failure(self.started_at.elapsed().as_millis() as u64);
                    self.stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                    self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
            Ok((404, _)) => {
                breaker.on_success();
                self.stats.peer_misses.fetch_add(1, Ordering::Relaxed);
                self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
            Ok((status, _)) => {
                if status >= 500 {
                    breaker.on_failure(self.started_at.elapsed().as_millis() as u64);
                }
                self.stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(err) => {
                breaker.on_failure(self.started_at.elapsed().as_millis() as u64);
                if err.is_timeout() {
                    self.stats.peer_timeouts.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                }
                self.stats.peer_fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Concurrently query HRW peers for a batch of optional [`ContentKey`]s, preserving slot order.
    pub async fn fetch_peer_ranges(
        self: &Arc<Self>,
        keys: &[Option<ContentKey>],
    ) -> Vec<Option<Bytes>> {
        let mut out = vec![None; keys.len()];
        let remote_indices: Vec<usize> = keys
            .iter()
            .enumerate()
            .filter_map(|(idx, k_opt)| {
                let k = k_opt.as_ref()?;
                if k.len == 0 || (k.len as usize) > self.max_entry_bytes {
                    return None;
                }
                let owner_idx = self.router.hrw_owner_index(k)?;
                if Some(owner_idx) == self.self_idx {
                    return None;
                }
                Some(idx)
            })
            .collect();

        if remote_indices.is_empty() {
            return out;
        }
        if remote_indices.len() == 1 {
            let idx = remote_indices[0];
            if let Some(ref k) = keys[idx] {
                out[idx] = self.fetch_peer_range(k).await;
            }
            return out;
        }

        const MAX_PEER_CONC: usize = 16;
        let mut join_set = tokio::task::JoinSet::new();
        let mut iter = remote_indices.into_iter();
        let spawn_one = |set: &mut tokio::task::JoinSet<(usize, Option<Bytes>)>, slot: usize| {
            let cluster = Arc::clone(self);
            let key = keys[slot].clone().expect("filtered Some");
            set.spawn(async move {
                let res = cluster.fetch_peer_range(&key).await;
                (slot, res)
            });
        };

        for slot in iter.by_ref().take(MAX_PEER_CONC) {
            spawn_one(&mut join_set, slot);
        }
        while let Some(res) = join_set.join_next().await {
            if let Ok((slot, bytes)) = res {
                out[slot] = bytes;
            }
            if let Some(next_slot) = iter.next() {
                spawn_one(&mut join_set, next_slot);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::sync::atomic::AtomicUsize;

    use http_body_util::Full;
    use hyper::service::service_fn;
    use hyper::{Request, Response, StatusCode};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use hyper_util::server::conn::auto::Builder as ServerBuilder;

    fn three_peers() -> Vec<PeerNode> {
        vec![
            PeerNode::parse("node-1=http://127.0.0.1:18081").unwrap(),
            PeerNode::parse("node-2=http://127.0.0.1:18082").unwrap(),
            PeerNode::parse("node-3=http://127.0.0.1:18083").unwrap(),
        ]
    }

    #[test]
    fn hrw_balances_keys_evenly_and_remaps_only_one_over_n_on_removal() {
        let peers3 = three_peers();
        let r3 = RendezvousRouter::new(peers3.clone());
        let r2 = RendezvousRouter::new(vec![peers3[0].clone(), peers3[2].clone()]);

        let mut counts = [0usize; 3];
        let mut remapped_from_survivors = 0usize;
        let total = 3000usize;
        for i in 0..total {
            let key = ContentKey::new("s3://bucket/mosaic.tif", "\"v1\"", (i as u64) * 4096, 1024);
            let owner3 = r3.hrw_owner_index(&key).unwrap();
            counts[owner3] += 1;

            if owner3 != 1 {
                let owner2 = r2.hrw_owner(&key).unwrap();
                if owner2.id != peers3[owner3].id {
                    remapped_from_survivors += 1;
                }
            }
        }
        for (i, c) in counts.iter().enumerate() {
            assert!(
                *c > 850 && *c < 1150,
                "expected ~1000 keys on node {i}, got {c}"
            );
        }
        assert_eq!(
            remapped_from_survivors, 0,
            "removing node-2 must never remap keys owned by surviving nodes"
        );
    }

    #[test]
    fn hmac_signing_replay_window_hop_guard_and_scope_isolation() {
        let peers = three_peers();
        let c1 = PeerCluster::new(ClusterConfig {
            peers: peers.clone(),
            self_id: "node-1".into(),
            bind: None,
            secret: "top-secret".into(),
            scope: "tenant-a".into(),
            peer_timeout: Duration::from_millis(8),
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            allow_insecure_loopback: false,
        })
        .unwrap();
        let c2_different_scope = PeerCluster::new(ClusterConfig {
            peers,
            self_id: "node-2".into(),
            bind: None,
            secret: "top-secret".into(),
            scope: "tenant-b".into(),
            peer_timeout: Duration::from_millis(8),
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            allow_insecure_loopback: false,
        })
        .unwrap();

        let key = ContentKey::new("https://example.com/a.tif", "\"e1\"", 0, 512);
        let now = unix_now_secs();
        let sig = c1.sign_request(&key, now);

        assert_eq!(
            c1.verify_request_at(Some("1"), Some(&now.to_string()), Some(&sig), &key, now),
            Ok(())
        );
        // Hop != 1 rejected
        assert_eq!(
            c1.verify_request_at(Some("2"), Some(&now.to_string()), Some(&sig), &key, now),
            Err(PeerAuthError::InvalidHop)
        );
        assert_eq!(
            c1.verify_request_at(None, Some(&now.to_string()), Some(&sig), &key, now),
            Err(PeerAuthError::InvalidHop)
        );
        // Expired timestamp (> 30 s) rejected
        assert_eq!(
            c1.verify_request_at(
                Some("1"),
                Some(&now.to_string()),
                Some(&sig),
                &key,
                now + 31
            ),
            Err(PeerAuthError::ExpiredTimestamp)
        );
        // Tampered key or signature rejected
        let tampered_key = ContentKey::new("https://example.com/a.tif", "\"e1\"", 0, 513);
        assert_eq!(
            c1.verify_request_at(
                Some("1"),
                Some(&now.to_string()),
                Some(&sig),
                &tampered_key,
                now
            ),
            Err(PeerAuthError::InvalidSignature)
        );
        // Confused-deputy scope mismatch rejected
        assert_eq!(
            c2_different_scope.verify_request_at(
                Some("1"),
                Some(&now.to_string()),
                Some(&sig),
                &key,
                now
            ),
            Err(PeerAuthError::InvalidSignature)
        );
    }

    #[test]
    fn config_validation_requires_secret_unless_loopback_opt_in() {
        let mut cfg = ClusterConfig {
            peers: three_peers(),
            self_id: "node-1".into(),
            bind: Some("127.0.0.1:8081".parse().unwrap()),
            secret: String::new(),
            scope: String::new(),
            peer_timeout: Duration::from_millis(8),
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            allow_insecure_loopback: false,
        };
        assert!(cfg.validate().is_err());

        cfg.allow_insecure_loopback = true;
        assert!(cfg.validate().is_ok());

        // Non-loopback peer with empty secret must still be refused even with loopback flag!
        cfg.peers.push(PeerNode::parse("node-4=http://10.0.0.4:8081").unwrap());
        assert!(cfg.validate().is_err());
    }

    #[tokio::test]
    async fn h2c_peer_client_fetches_verifies_len_and_trips_circuit_breaker_on_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer_addr = listener.local_addr().unwrap();
        let delay_mode = Arc::new(AtomicUsize::new(0));
        let delay_srv = delay_mode.clone();

        let expected_payload = Bytes::from(vec![0xABu8; 256]);
        let payload_srv = expected_payload.clone();

        let peers = vec![
            PeerNode::parse("node-1=http://127.0.0.1:19999").unwrap(),
            PeerNode::parse(&format!("node-2=http://{peer_addr}")).unwrap(),
        ];
        let verifier = Arc::new(
            PeerCluster::new(ClusterConfig {
                peers: peers.clone(),
                self_id: "node-2".into(),
                bind: None,
                secret: "cluster-test-secret".into(),
                scope: String::new(),
                peer_timeout: Duration::from_millis(8),
                max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
                allow_insecure_loopback: false,
            })
            .unwrap(),
        );
        let verifier_srv = verifier.clone();

        let srv_handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let _ = stream.set_nodelay(true);
                let io = TokioIo::new(stream);
                let d = delay_srv.clone();
                let p = payload_srv.clone();
                let v = verifier_srv.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let d = d.clone();
                        let p = p.clone();
                        let v = v.clone();
                        async move {
                            if d.load(Ordering::Relaxed) == 1 {
                                tokio::time::sleep(Duration::from_millis(30)).await;
                            }
                            let q = req.uri().query().unwrap_or("");
                            let Some(ck) = parse_peer_cache_query(q) else {
                                return Ok::<_, Infallible>(
                                    Response::builder()
                                        .status(StatusCode::BAD_REQUEST)
                                        .body(Full::new(Bytes::new()))
                                        .unwrap(),
                                );
                            };
                            let hop = req.headers().get(PEER_HOP_HEADER).and_then(|h| h.to_str().ok());
                            let ts = req.headers().get(PEER_TS_HEADER).and_then(|h| h.to_str().ok());
                            let sig = req.headers().get(PEER_SIG_HEADER).and_then(|h| h.to_str().ok());
                            if v.verify_request(hop, ts, sig, &ck).is_err() {
                                return Ok::<_, Infallible>(
                                    Response::builder()
                                        .status(StatusCode::UNAUTHORIZED)
                                        .body(Full::new(Bytes::new()))
                                        .unwrap(),
                                );
                            }
                            if ck.offset == 4096 {
                                Ok::<_, Infallible>(
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .body(Full::new(p))
                                        .unwrap(),
                                )
                            } else {
                                Ok::<_, Infallible>(
                                    Response::builder()
                                        .status(StatusCode::NOT_FOUND)
                                        .body(Full::new(Bytes::new()))
                                        .unwrap(),
                                )
                            }
                        }
                    });
                    let _ = ServerBuilder::new(TokioExecutor::new())
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        let client = Arc::new(
            PeerCluster::new(ClusterConfig {
                peers,
                self_id: "node-1".into(),
                bind: None,
                secret: "cluster-test-secret".into(),
                scope: String::new(),
                peer_timeout: Duration::from_millis(25),
                max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
                allow_insecure_loopback: false,
            })
            .unwrap(),
        );

        // Find a key that hashes to node-2 (index 1)
        let mut hit_key = None;
        for i in 0..100u64 {
            let candidate = ContentKey::new(format!("s3://b/tile-{i}.tif"), "\"v1\"", 4096, 256);
            if client.router().hrw_owner_index(&candidate) == Some(1) {
                hit_key = Some(candidate);
                break;
            }
        }
        let hit_key = hit_key.expect("found key hashing to node-2");

        // 1. Hit over h2c
        let got = client.fetch_peer_range(&hit_key).await;
        assert_eq!(got, Some(expected_payload));
        assert_eq!(client.stats.peer_hits.load(Ordering::Relaxed), 1);

        // 2. 404 miss resets breaker & counts miss + fallback
        let mut miss_key = None;
        for i in 0..100u64 {
            let candidate = ContentKey::new(format!("s3://b/miss-{i}.tif"), "\"v1\"", 8192, 256);
            if client.router().hrw_owner_index(&candidate) == Some(1) {
                miss_key = Some(candidate);
                break;
            }
        }
        let miss_key = miss_key.unwrap();
        assert_eq!(client.fetch_peer_range(&miss_key).await, None);
        assert_eq!(client.stats.peer_misses.load(Ordering::Relaxed), 1);
        assert_eq!(client.stats.peer_fallbacks.load(Ordering::Relaxed), 1);

        // 3. Slow peer triggers timeout + trips circuit breaker after 3 consecutive failures
        delay_mode.store(1, Ordering::Relaxed);
        for _ in 0..3 {
            assert_eq!(client.fetch_peer_range(&hit_key).await, None);
        }
        assert!(client.is_peer_circuit_open(1));
        assert_eq!(client.stats.peer_timeouts.load(Ordering::Relaxed), 3);

        srv_handle.abort();
    }
}
