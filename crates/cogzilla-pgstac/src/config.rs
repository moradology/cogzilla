//! Connection settings, read the way titiler-pgstac 2+ reads them.
//!
//! `DATABASE_URL` wins when set. Otherwise the libpq variables `PGHOST`, `PGPORT`,
//! `PGUSER`, `PGPASSWORD` and `PGDATABASE` are used, and pgSTAC support stays off
//! unless at least `PGHOST` or `PGDATABASE` is present.

use std::time::Duration;

use tokio_postgres::config::SslMode;

use crate::PgStacError;
use crate::tls::TlsVerify;

// deadpool reserves storage for the full pool when constructing it.
const MAX_DB_POOL_SIZE: usize = 10_000;

pub(crate) fn validate_pool_size(size: usize) -> Result<(), PgStacError> {
    if !(1..=MAX_DB_POOL_SIZE).contains(&size) {
        return Err(PgStacError::Config(format!(
            "DB_MAX_CONN_SIZE must be between 1 and {MAX_DB_POOL_SIZE}"
        )));
    }
    Ok(())
}

/// Everything needed to open the pool.
#[derive(Clone)]
pub struct PgStacConfig {
    pub(crate) pg: tokio_postgres::Config,
    pub(crate) verify: TlsVerify,
    /// PEM file of trusted roots for the verifying modes; the public web roots when unset.
    pub(crate) root_cert: Option<String>,
    /// Largest number of open connections (`DB_MAX_CONN_SIZE`, 1 to 10,000, default 10).
    pub max_connections: usize,
    /// Separate limits for waiting for a pool slot and creating a connection (10 s each).
    /// Creation can expire before a longer `connect_timeout` (also 10 s by default).
    /// Neither setting limits SQL execution via `statement_timeout`.
    pub acquire_timeout: Duration,
    /// Whether pictures list their items with the lean lookup (`COGZILLA_PGSTAC_LEAN`).
    pub lean: LeanMode,
    /// Whether the in-memory TTL caches are disabled (`TITILER_PGSTAC_CACHE_DISABLE`, default `false`).
    pub cache_disabled: bool,
    /// Time-to-live for cached pgSTAC lookups in seconds (`TITILER_PGSTAC_CACHE_TTL`, default `300`).
    /// Setting `0` disables caching.
    pub cache_ttl_secs: u64,
    /// Lean partition discovery and dependent pixel result TTL in seconds
    /// (`COGZILLA_PGSTAC_PARTITION_TTL`, default 5). Zero discovers on every walk.
    pub partition_ttl_secs: u64,
    /// Maximum entries per pgSTAC TTL cache (`TITILER_PGSTAC_CACHE_MAXSIZE`, default `512`).
    /// Setting `0` disables caching.
    pub cache_max_entries: usize,
}

/// When the lean item lookup is used in place of pgSTAC's `geojsonsearch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeanMode {
    /// On the pgSTAC versions it was checked against.
    #[default]
    Auto,
    /// On every version. A request it cannot answer still goes to `geojsonsearch`.
    On,
    /// Always use the reference lookup.
    Off,
}

impl std::fmt::Debug for PgStacConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the password or the full connection string.
        f.debug_struct("PgStacConfig")
            .field("hosts", &self.pg.get_hosts())
            .field("dbname", &self.pg.get_dbname())
            .field("verify", &self.verify)
            .field("max_connections", &self.max_connections)
            .field("cache_disabled", &self.cache_disabled)
            .field("cache_ttl_secs", &self.cache_ttl_secs)
            .field("partition_ttl_secs", &self.partition_ttl_secs)
            .field("cache_max_entries", &self.cache_max_entries)
            .finish()
    }
}

fn env_nonempty(get: &dyn Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn invalid_connection_string() -> PgStacError {
    // Never quotes the string or any piece of it: any piece may be part of the password.
    PgStacError::Config("invalid database connection string".into())
}

/// Parameters tokio-postgres reads itself. `sslmode` and `sslrootcert` are handled here.
const PASSED_ON: &[&str] = &[
    "user",
    "password",
    "dbname",
    "options",
    "application_name",
    "sslnegotiation",
    "host",
    "hostaddr",
    "port",
    "connect_timeout",
    "tcp_user_timeout",
    "keepalives",
    "keepalives_idle",
    "keepalives_interval",
    "keepalives_retries",
    "target_session_attrs",
    "channel_binding",
    "load_balance_hosts",
];

/// libpq parameters that nothing here acts on. Naming them in the error is safe because
/// the name comes from this list, not from the connection string.
const NOT_SUPPORTED: &[&str] = &[
    "sslcert",
    "sslkey",
    "sslpassword",
    "sslcertmode",
    "sslcrl",
    "sslcrldir",
    "sslsni",
    "sslcompression",
    "sslkeylogfile",
    "ssl_min_protocol_version",
    "ssl_max_protocol_version",
    "requiressl",
    "requirepeer",
    "require_auth",
    "gssencmode",
    "krbsrvname",
    "gsslib",
    "gssdelegation",
    "passfile",
    "service",
    "client_encoding",
    "fallback_application_name",
    "keepalives_count",
    "replication",
    "min_protocol_version",
    "max_protocol_version",
];

/// The TLS settings of a connection string, and the string without them.
#[derive(Debug, Default, PartialEq)]
struct ConnParts {
    /// What is left for tokio-postgres, which rejects the verifying modes and `sslrootcert`.
    conn: String,
    sslmode: Option<String>,
    sslrootcert: Option<String>,
}

impl ConnParts {
    /// Take one decoded parameter. `Ok(true)` means it stays in the string.
    fn sort(&mut self, key: &str, value: &str) -> Result<bool, PgStacError> {
        // As in libpq, an empty value is the same as leaving the parameter out.
        let given = || Some(value.trim().to_string()).filter(|v| !v.is_empty());
        match key {
            "sslmode" => self.sslmode = given(),
            "sslrootcert" => self.sslrootcert = given(),
            _ if PASSED_ON.contains(&key) => return Ok(true),
            _ => {
                return Err(PgStacError::Config(
                    match NOT_SUPPORTED.iter().find(|k| **k == key) {
                        Some(known) => format!("connection parameter '{known}' is not supported"),
                        None => "unknown parameter in the database connection string".into(),
                    },
                ));
            }
        }
        Ok(false)
    }
}

fn percent_decode(s: &str) -> Result<String, PgStacError> {
    cogzilla_rt::text::percent_decode_utf8(s, false).map_err(|_| invalid_connection_string())
}

/// Split the TLS settings off a `postgresql://` URL. Only the query is looked at, and
/// only parameter names are compared, so a value or a password that happens to contain
/// `sslmode=` changes nothing.
fn split_url(conn: &str) -> Result<ConnParts, PgStacError> {
    // Only search for `@` before the path `/` (not in the query string) so both
    // passwords containing `?` (`postgresql://u:p?x@h/d`) and passwordless URLs with
    // `@` in a query value (`postgresql://h/d?application_name=svc@prod&sslmode=verify-full`)
    // split off TLS parameters cleanly.
    let after_scheme = conn.find("://").map_or(0, |i| i + 3);
    let path_start = conn[after_scheme..]
        .find('/')
        .map_or(conn.len(), |i| after_scheme + i);
    let after_credentials = conn[after_scheme..path_start]
        .find('@')
        .map_or(after_scheme, |i| after_scheme + i + 1);
    let Some(question) = conn[after_credentials..]
        .find('?')
        .map(|i| after_credentials + i)
    else {
        return Ok(ConnParts {
            conn: conn.to_string(),
            ..ConnParts::default()
        });
    };
    let mut parts = ConnParts::default();
    let mut kept: Vec<&str> = Vec::new();
    for pair in conn[question + 1..].split('&').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').ok_or_else(invalid_connection_string)?;
        if parts.sort(&percent_decode(key)?, &percent_decode(value)?)? {
            kept.push(pair);
        }
    }
    parts.conn = conn[..question].to_string();
    if !kept.is_empty() {
        parts.conn.push('?');
        parts.conn.push_str(&kept.join("&"));
    }
    Ok(parts)
}

/// Split the TLS settings off a libpq `keyword = value` string. Values may be quoted with
/// `'`, and a backslash takes the next character literally, quoted or not.
fn split_keyword_value(conn: &str) -> Result<ConnParts, PgStacError> {
    let mut parts = ConnParts::default();
    let mut chars = conn.chars().peekable();
    loop {
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        if chars.peek().is_none() {
            return Ok(parts);
        }
        let mut key = String::new();
        while let Some(c) = chars.next_if(|c| !c.is_whitespace() && *c != '=') {
            key.push(c);
        }
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        if key.is_empty() || chars.next() != Some('=') {
            return Err(invalid_connection_string());
        }
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        let quoted = chars.next_if_eq(&'\'').is_some();
        let mut value = String::new();
        loop {
            match chars.peek().copied() {
                Some('\'') if quoted => {
                    chars.next();
                    break;
                }
                Some(c) if !quoted && c.is_whitespace() => break,
                None if quoted => return Err(invalid_connection_string()),
                None => break,
                Some('\\') => {
                    chars.next();
                    value.push(chars.next().ok_or_else(invalid_connection_string)?);
                }
                Some(c) => {
                    chars.next();
                    value.push(c);
                }
            }
        }
        if parts.sort(&key, &value)? {
            if !parts.conn.is_empty() {
                parts.conn.push(' ');
            }
            // Written back quoted, which holds any value.
            parts.conn.push_str(&key);
            parts.conn.push_str("='");
            parts
                .conn
                .push_str(&value.replace('\\', "\\\\").replace('\'', "\\'"));
            parts.conn.push('\'');
        }
    }
}

fn split_connection_string(conn: &str) -> Result<ConnParts, PgStacError> {
    if conn.starts_with("postgresql://") || conn.starts_with("postgres://") {
        split_url(conn)
    } else {
        split_keyword_value(conn)
    }
}

/// Default `prefer` and its alias `allow` request TLS first and accept plaintext
/// if PostgreSQL declines TLS. `require` mandates TLS and only checks the chain
/// when a root file is configured. Only `verify-full` checks the host name.
fn tls_plan(
    mode: Option<&str>,
    root_cert: Option<String>,
) -> Result<(SslMode, TlsVerify, Option<String>), PgStacError> {
    // libpq's `sslrootcert=system` trusts the system's roots and insists on `verify-full`.
    // The public web roots stand in for the system's here.
    let system = root_cert.as_deref() == Some("system");
    let mode = mode.map(str::to_ascii_lowercase);
    let mode = match mode.as_deref() {
        Some(mode) => mode,
        None if system => "verify-full",
        None => "prefer",
    };
    if system && mode != "verify-full" {
        return Err(PgStacError::Config(
            "sslrootcert=system needs sslmode=verify-full".into(),
        ));
    }
    let root_cert = root_cert.filter(|_| !system);
    // Without the host name checked, the public web roots vouch for anyone who holds a
    // certificate for any name at all. libpq refuses this too, for want of a root file.
    if mode == "verify-ca" && root_cert.is_none() {
        return Err(PgStacError::Config(
            "sslmode=verify-ca needs a root certificate: set sslrootcert or PGSSLROOTCERT, or use verify-full".into(),
        ));
    }
    let (ssl_mode, verify) = match mode {
        "disable" => (SslMode::Disable, TlsVerify::None),
        "allow" | "prefer" => (SslMode::Prefer, TlsVerify::None),
        "require" if root_cert.is_none() => (SslMode::Require, TlsVerify::None),
        "require" | "verify-ca" => (SslMode::Require, TlsVerify::Ca),
        "verify-full" => (SslMode::Require, TlsVerify::Full),
        // The value is not quoted back: a badly quoted string can put anything here.
        _ => {
            return Err(PgStacError::Config(
                "unsupported sslmode: use disable, allow, prefer, require, verify-ca or verify-full".into(),
            ));
        }
    };
    Ok((ssl_mode, verify, root_cert))
}

impl PgStacConfig {
    /// Build from a `postgresql://` URL or a libpq key/value string.
    pub fn from_connection_string(conn: &str) -> Result<Self, PgStacError> {
        Self::build(conn, &|k| std::env::var(k).ok())
    }

    fn build(conn: &str, get: &dyn Fn(&str) -> Option<String>) -> Result<Self, PgStacError> {
        let parts = split_connection_string(conn)?;
        // The parse error can echo the string, password included, so it is not passed on.
        let mut pg: tokio_postgres::Config = parts
            .conn
            .parse()
            .map_err(|_| invalid_connection_string())?;
        let mode = parts.sslmode.or_else(|| env_nonempty(get, "PGSSLMODE"));
        let root_cert = parts
            .sslrootcert
            .or_else(|| env_nonempty(get, "PGSSLROOTCERT"));
        let (ssl_mode, verify, root_cert) = tls_plan(mode.as_deref(), root_cert)?;
        pg.ssl_mode(ssl_mode);
        // pgSTAC's functions and tables are found through the search path, as in titiler-pgstac.
        let schemas =
            env_nonempty(get, "PGSTAC_SEARCH_PATH").unwrap_or_else(|| "pgstac,public".into());
        if !schemas
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b',' | b' ' | b'$'))
        {
            return Err(PgStacError::Config("invalid PGSTAC_SEARCH_PATH".into()));
        }
        // No parallel workers: every query here is an index lookup of a few rows to a few
        // thousand, and starting workers costs more than such a query takes.
        // They go after any options the connection string carries, which are kept.
        let ours = format!(
            "-c search_path={} -c max_parallel_workers_per_gather=0",
            schemas.replace(' ', "")
        );
        let options = match pg.get_options().map(str::trim).filter(|o| !o.is_empty()) {
            Some(theirs) => format!("{theirs} {ours}"),
            None => ours,
        };
        pg.options(options);
        if pg.get_application_name().is_none() {
            pg.application_name("cogzilla");
        }
        if pg.get_connect_timeout().is_none() {
            pg.connect_timeout(Duration::from_secs(10));
        }
        let max_connections = match get("DB_MAX_CONN_SIZE") {
            None => 10,
            Some(raw) => raw.trim().parse::<usize>().map_err(|_| {
                PgStacError::Config("DB_MAX_CONN_SIZE must be a positive integer".into())
            })?,
        };
        validate_pool_size(max_connections)?;
        let cache_disabled = env_nonempty(get, "TITILER_PGSTAC_CACHE_DISABLE").is_some_and(|v| {
            matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
        });
        let cache_ttl_secs = env_nonempty(get, "TITILER_PGSTAC_CACHE_TTL")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(300);
        let cache_max_entries = env_nonempty(get, "TITILER_PGSTAC_CACHE_MAXSIZE")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512);
        Ok(Self {
            pg,
            verify,
            root_cert,
            max_connections,
            acquire_timeout: Duration::from_secs(10),
            lean: match env_nonempty(get, "COGZILLA_PGSTAC_LEAN")
                .map(|v| v.to_ascii_lowercase())
                .as_deref()
            {
                None | Some("auto") => LeanMode::Auto,
                Some("on" | "1" | "true" | "yes") => LeanMode::On,
                Some("off" | "0" | "false" | "no") => LeanMode::Off,
                Some(_) => {
                    return Err(PgStacError::Config(
                        "invalid 'lean' mode: expected 'auto', 'on', or 'off'".into(),
                    ));
                }
            },
            cache_disabled,
            cache_ttl_secs,
            partition_ttl_secs: env_nonempty(get, "COGZILLA_PGSTAC_PARTITION_TTL")
                .and_then(|v| v.parse().ok())
                .unwrap_or(5),
            cache_max_entries,
        })
    }

    /// Read the process environment. `Ok(None)` means no database is configured.
    pub fn from_env() -> Result<Option<Self>, PgStacError> {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    /// Read configuration from a custom environment lookup function without touching
    /// global process environment variables. `Ok(None)` means no database is configured.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Result<Option<Self>, PgStacError> {
        if let Some(url) = env_nonempty(get, "DATABASE_URL") {
            return Self::build(&url, get).map(Some);
        }
        let host = env_nonempty(get, "PGHOST");
        let dbname = env_nonempty(get, "PGDATABASE");
        if host.is_none() && dbname.is_none() {
            return Ok(None);
        }
        let mut cfg = Self::build("", get)?;
        cfg.pg.host(host.as_deref().unwrap_or("localhost"));
        if let Some(port) = env_nonempty(get, "PGPORT") {
            let port: u16 = port
                .parse()
                .map_err(|_| PgStacError::Config("PGPORT is not a port number".into()))?;
            cfg.pg.port(port);
        }
        if let Some(user) = env_nonempty(get, "PGUSER") {
            cfg.pg.user(&user);
        }
        if let Some(password) = get("PGPASSWORD").filter(|v| !v.is_empty()) {
            cfg.pg.password(password);
        }
        if let Some(db) = dbname {
            cfg.pg.dbname(&db);
        }
        Ok(Some(cfg))
    }
}

#[cfg(test)]
mod tests;
