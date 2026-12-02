//! Connection settings, read the way titiler-pgstac 2+ reads them.
//!
//! `DATABASE_URL` wins when set. Otherwise the libpq variables `PGHOST`, `PGPORT`,
//! `PGUSER`, `PGPASSWORD` and `PGDATABASE` are used, and pgSTAC support stays off
//! unless at least `PGHOST` or `PGDATABASE` is present.

use std::time::Duration;

use tokio_postgres::config::SslMode;

use crate::PgStacError;
use crate::tls::TlsVerify;

/// Everything needed to open the pool.
#[derive(Clone)]
pub struct PgStacConfig {
    pub(crate) pg: tokio_postgres::Config,
    pub(crate) verify: TlsVerify,
    /// PEM file of trusted roots for the verifying modes; the public web roots when unset.
    pub(crate) root_cert: Option<String>,
    /// Largest number of open connections (`DB_MAX_CONN_SIZE`, default 10).
    pub max_connections: usize,
    /// How long a request waits for a free connection before failing.
    pub acquire_timeout: Duration,
    /// Whether pictures list their items with the lean lookup (`COGZILLA_PGSTAC_LEAN`).
    pub lean: LeanMode,
    /// Whether the in-memory TTL caches are disabled (`TITILER_PGSTAC_CACHE_DISABLE`, default `false`).
    pub cache_disabled: bool,
    /// Time-to-live for cached pgSTAC lookups in seconds (`TITILER_PGSTAC_CACHE_TTL`, default `300`).
    /// Setting `0` disables caching.
    pub cache_ttl_secs: u64,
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
            .field("cache_max_entries", &self.cache_max_entries)
            .finish()
    }
}

fn env_nonempty(get: &dyn Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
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
                return Err(PgStacError::Config(match NOT_SUPPORTED.iter().find(|k| **k == key) {
                    Some(known) => format!("connection parameter '{known}' is not supported"),
                    None => "unknown parameter in the database connection string".into(),
                }));
            }
        }
        Ok(false)
    }
}

fn percent_decode(s: &str) -> Result<String, PgStacError> {
    cogzilla_raster::text::percent_decode_utf8(s, false).map_err(|_| invalid_connection_string())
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
    let Some(question) = conn[after_credentials..].find('?').map(|i| after_credentials + i) else {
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
            parts.conn.push_str(&value.replace('\\', "\\\\").replace('\'', "\\'"));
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

/// What to ask tokio-postgres for and how far to check the certificate, with libpq's
/// meanings. tokio-postgres knows `disable`, `prefer` and `require`; the checking is
/// done on our side. `require` checks the chain once a root certificate is configured,
/// and only `verify-full` checks the host name.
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
        return Err(PgStacError::Config("sslrootcert=system needs sslmode=verify-full".into()));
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
        let mut pg: tokio_postgres::Config = parts.conn.parse().map_err(|_| invalid_connection_string())?;
        let mode = parts.sslmode.or_else(|| env_nonempty(get, "PGSSLMODE"));
        let root_cert = parts.sslrootcert.or_else(|| env_nonempty(get, "PGSSLROOTCERT"));
        let (ssl_mode, verify, root_cert) = tls_plan(mode.as_deref(), root_cert)?;
        pg.ssl_mode(ssl_mode);
        // pgSTAC's functions and tables are found through the search path, as in titiler-pgstac.
        let schemas = env_nonempty(get, "PGSTAC_SEARCH_PATH").unwrap_or_else(|| "pgstac,public".into());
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
        let max_connections = env_nonempty(get, "DB_MAX_CONN_SIZE")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(10);
        let cache_disabled = env_nonempty(get, "TITILER_PGSTAC_CACHE_DISABLE")
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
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
            lean: match env_nonempty(get, "COGZILLA_PGSTAC_LEAN").map(|v| v.to_ascii_lowercase()).as_deref() {
                None | Some("auto") => LeanMode::Auto,
                Some("on" | "1" | "true" | "yes") => LeanMode::On,
                Some("off" | "0" | "false" | "no") => LeanMode::Off,
                Some(_) => {
                    return Err(PgStacError::Config(
                        "invalid 'lean' mode: expected 'auto', 'on', or 'off'".into(),
                    ))
                }
            },
            cache_disabled,
            cache_ttl_secs,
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
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k: &str| map.get(k).cloned()
    }

    #[test]
    fn nothing_configured_means_off() {
        assert!(PgStacConfig::from_lookup(&lookup(&[])).unwrap().is_none());
        assert!(PgStacConfig::from_lookup(&lookup(&[("PGUSER", "u")])).unwrap().is_none());
    }

    #[test]
    fn libpq_variables_build_a_config() {
        let get = lookup(&[
            ("PGHOST", "db.internal"),
            ("PGPORT", "5439"),
            ("PGUSER", "reader"),
            ("PGDATABASE", "postgis"),
            ("DB_MAX_CONN_SIZE", "4"),
        ]);
        let cfg = PgStacConfig::from_lookup(&get).unwrap().unwrap();
        assert_eq!(cfg.pg.get_ports(), &[5439]);
        assert_eq!(cfg.pg.get_user(), Some("reader"));
        assert_eq!(cfg.pg.get_dbname(), Some("postgis"));
        assert_eq!(
            cfg.pg.get_options(),
            Some("-c search_path=pgstac,public -c max_parallel_workers_per_gather=0")
        );
        assert_eq!(cfg.max_connections, 4);
        assert_eq!(cfg.verify, TlsVerify::None);
    }

    #[test]
    fn database_url_wins_and_verifying_modes_are_handled() {
        let get = lookup(&[
            ("DATABASE_URL", "postgresql://u:p@h:6000/d?sslmode=verify-full&connect_timeout=3"),
            ("PGHOST", "ignored"),
        ]);
        let cfg = PgStacConfig::from_lookup(&get).unwrap().unwrap();
        assert_eq!(cfg.pg.get_ports(), &[6000]);
        assert_eq!(cfg.pg.get_dbname(), Some("d"));
        assert_eq!(cfg.verify, TlsVerify::Full);
        assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Require);
        assert_eq!(cfg.pg.get_connect_timeout(), Some(&Duration::from_secs(3)));
    }

    fn built(conn: &str, env: &[(&str, &str)]) -> PgStacConfig {
        PgStacConfig::build(conn, &lookup(env)).unwrap()
    }

    fn refusal(conn: &str, env: &[(&str, &str)]) -> String {
        PgStacConfig::build(conn, &lookup(env)).unwrap_err().to_string()
    }

    #[test]
    fn verify_ca_needs_a_root_of_its_own() {
        // The public web roots with no name checked would vouch for anyone.
        assert!(refusal("postgresql://h/d?sslmode=verify-ca", &[]).contains("needs a root certificate"));
        assert!(refusal("host=h", &[("PGSSLMODE", "verify-ca")]).contains("needs a root certificate"));
    }

    #[test]
    fn sslmode_is_extracted_from_either_form() {
        let parts = split_connection_string("postgresql://h/d?sslmode=require").unwrap();
        assert_eq!((parts.conn.as_str(), parts.sslmode.as_deref()), ("postgresql://h/d", Some("require")));
        let parts = split_connection_string("host=h sslmode=verify-ca dbname=d").unwrap();
        assert_eq!((parts.conn.as_str(), parts.sslmode.as_deref()), ("host='h' dbname='d'", Some("verify-ca")));
        let parts = split_connection_string("host=h").unwrap();
        assert_eq!((parts.conn.as_str(), parts.sslmode), ("host='h'", None));
        // The parameters around it survive in a URL, percent-encoding untouched.
        let parts = split_connection_string("postgres://u:p@h/d?connect_timeout=3&sslmode=disable&user=a%20b").unwrap();
        assert_eq!(parts.conn, "postgres://u:p@h/d?connect_timeout=3&user=a%20b");
    }

    #[test]
    fn each_sslmode_checks_what_libpq_checks() {
        let cases = [
            ("disable", false, SslMode::Disable, TlsVerify::None),
            ("disable", true, SslMode::Disable, TlsVerify::None),
            ("allow", false, SslMode::Prefer, TlsVerify::None),
            ("prefer", true, SslMode::Prefer, TlsVerify::None),
            ("require", false, SslMode::Require, TlsVerify::None),
            ("require", true, SslMode::Require, TlsVerify::Ca),
            ("verify-ca", true, SslMode::Require, TlsVerify::Ca),
            ("verify-full", false, SslMode::Require, TlsVerify::Full),
            ("verify-full", true, SslMode::Require, TlsVerify::Full),
        ];
        for (mode, with_root, ssl_mode, verify) in cases {
            let env: &[(&str, &str)] = if with_root { &[("PGSSLROOTCERT", "/certs/root.pem")] } else { &[] };
            let cfg = built(&format!("host=h sslmode={mode}"), env);
            assert_eq!((cfg.pg.get_ssl_mode(), cfg.verify), (ssl_mode, verify), "{mode} {with_root}");
            assert_eq!(cfg.root_cert.is_some(), with_root);
        }
        // A root named in the connection string counts as configured too.
        assert_eq!(built("host=h sslmode=require sslrootcert=/r.pem", &[]).verify, TlsVerify::Ca);
        assert_eq!(built("postgresql://h/d?sslmode=require&sslrootcert=/r.pem", &[]).verify, TlsVerify::Ca);
    }

    #[test]
    fn sslmode_inside_a_value_is_not_a_setting() {
        let strict = [("PGSSLMODE", "verify-full")];
        for conn in [
            "host=h application_name=sslmode=disable",
            "host=h application_name='x sslmode=disable'",
            "host=h password='a sslmode=disable b'",
            "postgresql://h/d?application_name=sslmode=disable",
            "postgresql://h/d?application_name=x%26sslmode%3Ddisable",
            "postgresql://u:sslmode=disable@h/d",
            "postgresql://u:p?sslmode=disable&x@h/d",
        ] {
            let cfg = built(conn, &strict);
            assert_eq!(cfg.verify, TlsVerify::Full, "{conn}");
            assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Require, "{conn}");
        }
        let cfg = built("host=h application_name=sslmode=disable", &strict);
        assert_eq!(cfg.pg.get_application_name(), Some("sslmode=disable"));
        let cfg = built("host=h password='a sslmode=disable b' user=u", &strict);
        assert_eq!(cfg.pg.get_password(), Some(&b"a sslmode=disable b"[..]));
        assert_eq!(cfg.pg.get_user(), Some("u"));
        let cfg = built("postgresql://u:p?sslmode=disable&x@h/d", &strict);
        assert_eq!(cfg.pg.get_password(), Some(&b"p?sslmode=disable&x"[..]));
    }

    #[test]
    fn quoting_and_escaping_follow_libpq() {
        let cfg = built(r"host = h sslmode = 'require' password='it\'s \\ here' dbname=a\ b", &[]);
        assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Require);
        assert_eq!(cfg.pg.get_password(), Some(&br"it's \ here"[..]));
        assert_eq!(cfg.pg.get_dbname(), Some("a b"));
        assert_eq!(built("host=h sslmode='verify-full'", &[]).verify, TlsVerify::Full);
        // A URL's names and values are percent-decoded before they are read.
        let cfg = built("postgresql://h/d?ssl%6Dode=verify%2Dfull&sslrootcert=%2Fcerts%2Fmy%20root.pem", &[]);
        assert_eq!(cfg.verify, TlsVerify::Full);
        assert_eq!(cfg.root_cert.as_deref(), Some("/certs/my root.pem"));
        // The last of a repeated parameter wins, and an empty one counts as not given.
        assert_eq!(built("host=h sslmode=disable sslmode=verify-full", &[]).verify, TlsVerify::Full);
        let cfg = built("host=h sslmode='' sslrootcert=''", &[("PGSSLMODE", "verify-ca"), ("PGSSLROOTCERT", "/env.pem")]);
        assert_eq!((cfg.verify, cfg.root_cert.as_deref()), (TlsVerify::Ca, Some("/env.pem")));
    }

    #[test]
    fn sslrootcert_is_read_from_the_connection_string() {
        let cfg = built("postgresql://u:p@h/d?sslmode=verify-full&sslrootcert=/certs/root.pem", &[]);
        assert_eq!(cfg.verify, TlsVerify::Full);
        assert_eq!(cfg.root_cert.as_deref(), Some("/certs/root.pem"));
        assert_eq!(cfg.pg.get_dbname(), Some("d"));
        let cfg = built("host=h sslmode=verify-ca sslrootcert='/certs/my root.pem'", &[]);
        assert_eq!(cfg.root_cert.as_deref(), Some("/certs/my root.pem"));
        // The connection string wins over the environment, which is the fallback.
        let env = [("PGSSLROOTCERT", "/env.pem")];
        assert_eq!(built("host=h sslrootcert=/conn.pem", &env).root_cert.as_deref(), Some("/conn.pem"));
        assert_eq!(built("host=h", &env).root_cert.as_deref(), Some("/env.pem"));
        assert_eq!(built("host=h", &[]).root_cert, None);
    }

    #[test]
    fn system_roots_insist_on_full_verification() {
        let cfg = built("host=h sslrootcert=system", &[]);
        assert_eq!((cfg.verify, cfg.root_cert), (TlsVerify::Full, None));
        let cfg = built("host=h sslmode=verify-full", &[("PGSSLROOTCERT", "system")]);
        assert_eq!((cfg.verify, cfg.root_cert), (TlsVerify::Full, None));
        assert!(refusal("host=h sslmode=require sslrootcert=system", &[]).contains("verify-full"));
    }

    #[test]
    fn options_in_the_connection_string_are_kept() {
        let ours = "-c search_path=pgstac,public -c max_parallel_workers_per_gather=0";
        let cfg = built("host=h options='-c statement_timeout=5000'", &[]);
        assert_eq!(cfg.pg.get_options(), Some(format!("-c statement_timeout=5000 {ours}").as_str()));
        let cfg = built("postgresql://h/d?options=-c%20statement_timeout%3D5000", &[]);
        assert_eq!(cfg.pg.get_options(), Some(format!("-c statement_timeout=5000 {ours}").as_str()));
        assert_eq!(built("host=h", &[]).pg.get_options(), Some(ours));
        assert_eq!(built("host=h options=' '", &[]).pg.get_options(), Some(ours));
    }

    #[test]
    fn unsupported_parameters_are_named_without_their_values() {
        for conn in [
            "host=h sslcert=/secret/client.crt sslkey=/secret/client.key",
            "postgresql://h/d?sslkey=%2Fsecret%2Fclient.key",
            "host=h gssencmode=/secret/x",
        ] {
            let message = refusal(conn, &[]);
            assert!(message.contains("is not supported"), "{message}");
            assert!(message.contains("'sslcert'") || message.contains("'sslkey'") || message.contains("'gssencmode'"));
            assert!(!message.contains("secret"), "{message}");
        }
        // A name that is not a libpq parameter may be a stray piece of something else.
        let message = refusal("host=h password=hunter2 part2=more", &[]);
        assert!(!message.contains("part2") && !message.contains("more") && !message.contains("hunter2"));
        // tokio-postgres reads this one itself.
        let cfg = built("host=h channel_binding=require", &[]);
        assert_eq!(cfg.pg.get_channel_binding(), tokio_postgres::config::ChannelBinding::Require);
    }

    #[test]
    fn configuration_errors_carry_no_piece_of_the_password() {
        for conn in [
            "host=h password=hunter2 sslmode=hunter3",
            "host=h password='hunter2",
            "host=h password=hunter2 hunter3",
            "host=h password=hunter2 sslmode=hunter3 x",
            "postgresql://u:hunter2@h/d?sslmode=hunter3",
            "postgresql://u:hunter2@h/d?hunter3",
            "postgresql://u:hunter2@h/d?hunter3=x",
            "postgresql://u:hunter2@h:port/d",
        ] {
            let message = refusal(conn, &[]);
            assert!(!message.contains("hunter"), "{conn}: {message}");
        }
    }

    #[test]
    fn bad_values_are_refused_without_echoing_secrets() {
        let err = PgStacConfig::build("postgresql://u:hunter2@[bad/d", &lookup(&[])).unwrap_err();
        assert!(!err.to_string().contains("hunter2"));
        assert!(PgStacConfig::build("host=h sslmode=bogus", &lookup(&[])).is_err());
        let get = lookup(&[("PGSTAC_SEARCH_PATH", "pgstac; DROP")]);
        assert!(PgStacConfig::build("host=h", &get).is_err());
    }

    #[test]
    fn debug_output_has_no_password() {
        let cfg = PgStacConfig::build("postgresql://u:hunter2@h/d", &lookup(&[])).unwrap();
        assert!(!format!("{cfg:?}").contains("hunter2"));
    }

    #[test]
    fn cache_settings_are_parsed_from_lookup_without_reading_process_env() {
        // Defaults when no TITILER_PGSTAC_CACHE_* vars are set.
        let defaults = PgStacConfig::from_lookup(&lookup(&[("PGHOST", "db.internal")]))
            .unwrap()
            .unwrap();
        assert!(!defaults.cache_disabled);
        assert_eq!(defaults.cache_ttl_secs, 300);
        assert_eq!(defaults.cache_max_entries, 512);

        // Explicit TTL and capacity.
        let custom = PgStacConfig::from_lookup(&lookup(&[
            ("DATABASE_URL", "postgresql://u:p@h/d"),
            ("TITILER_PGSTAC_CACHE_TTL", " 45 "),
            ("TITILER_PGSTAC_CACHE_MAXSIZE", "128"),
            ("TITILER_PGSTAC_CACHE_DISABLE", "false"),
        ]))
        .unwrap()
        .unwrap();
        assert!(!custom.cache_disabled);
        assert_eq!(custom.cache_ttl_secs, 45);
        assert_eq!(custom.cache_max_entries, 128);

        // Disable flags (case-insensitive, trimmed).
        for flag in ["1", "true", "TRUE", " yes "] {
            let disabled = PgStacConfig::from_lookup(&lookup(&[
                ("PGHOST", "h"),
                ("TITILER_PGSTAC_CACHE_DISABLE", flag),
            ]))
            .unwrap()
            .unwrap();
            assert!(disabled.cache_disabled, "flag {flag:?} should disable cache");
        }

        // Zero TTL or capacity is preserved so TtlCache::from_config disables caching.
        let zeroed = PgStacConfig::from_lookup(&lookup(&[
            ("PGHOST", "h"),
            ("TITILER_PGSTAC_CACHE_TTL", "0"),
            ("TITILER_PGSTAC_CACHE_MAXSIZE", "0"),
        ]))
        .unwrap()
        .unwrap();
        assert!(!zeroed.cache_disabled);
        assert_eq!(zeroed.cache_ttl_secs, 0);
        assert_eq!(zeroed.cache_max_entries, 0);

        // Non-numeric TTL/maxsize fall back to defaults.
        let fallback = PgStacConfig::from_lookup(&lookup(&[
            ("PGHOST", "h"),
            ("TITILER_PGSTAC_CACHE_TTL", "not-a-number"),
            ("TITILER_PGSTAC_CACHE_MAXSIZE", "-5"),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(fallback.cache_ttl_secs, 300);
        assert_eq!(fallback.cache_max_entries, 512);
    }

    #[test]
    fn from_connection_string_valid_and_invalid_dsns() {
        let cfg = PgStacConfig::from_connection_string(
            "postgresql://reader:s3cr3t@db.internal:5433/postgis?sslmode=disable&application_name=custom_app&connect_timeout=7",
        )
        .unwrap();
        assert_eq!(cfg.pg.get_dbname(), Some("postgis"));
        assert_eq!(cfg.pg.get_ports(), &[5433]);
        assert_eq!(cfg.pg.get_application_name(), Some("custom_app"));
        assert_eq!(cfg.pg.get_connect_timeout(), Some(&Duration::from_secs(7)));
        assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Disable);
        assert_eq!(cfg.verify, TlsVerify::None);
        assert!(!format!("{cfg:?}").contains("s3cr3t"));
        assert!(!format!("{cfg:#?}").contains("s3cr3t"));

        // Invalid DSNs return Config errors without leaking credentials.
        for bad in [
            "postgresql://u:topsecret@h/d?badparam",
            "postgresql://u:topsecret@h/d?host=%FF",
            "host=h password='unterminated_topsecret",
            "host=h password=topsecret\\",
            "=value_without_key",
            "key_without_equals",
        ] {
            let err = PgStacConfig::from_connection_string(bad).unwrap_err();
            assert_eq!(err.kind(), crate::ErrorKind::InvalidInput, "{bad}");
            assert!(!err.to_string().contains("topsecret"), "{bad}: {err}");
        }
    }

    #[test]
    fn from_lookup_pgdatabase_only_defaults_host_and_validates_port_and_password() {
        // PGDATABASE alone enables config and defaults host to localhost.
        let cfg = PgStacConfig::from_lookup(&lookup(&[
            ("PGDATABASE", "stac"),
            ("PGPASSWORD", "  padded_secret  "),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(cfg.pg.get_dbname(), Some("stac"));
        assert_eq!(cfg.pg.get_password(), Some(&b"  padded_secret  "[..]));
        assert_eq!(cfg.pg.get_application_name(), Some("cogzilla"));
        assert_eq!(cfg.pg.get_connect_timeout(), Some(&Duration::from_secs(10)));
        // Debug redacts PGPASSWORD too.
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("padded_secret"), "{dbg}");
        assert!(dbg.contains("PgStacConfig"), "{dbg}");
        assert!(dbg.contains("stac"), "{dbg}");

        // Invalid PGPORT values are rejected.
        for bad_port in ["not-a-port", "70000", "-1"] {
            let err = PgStacConfig::from_lookup(&lookup(&[
                ("PGHOST", "db.internal"),
                ("PGPORT", bad_port),
            ]))
            .unwrap_err();
            assert!(err.to_string().contains("PGPORT"), "{bad_port}: {err}");
        }

        // Whitespace-only PGHOST/PGDATABASE/DATABASE_URL means unconfigured.
        assert!(
            PgStacConfig::from_lookup(&lookup(&[
                ("DATABASE_URL", "   "),
                ("PGHOST", " \t "),
                ("PGDATABASE", ""),
            ]))
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn pool_size_lean_mode_and_search_path_parsing() {
        // DB_MAX_CONN_SIZE: 0, negative, and non-numeric fall back to 10.
        for raw in ["0", "-4", "abc", ""] {
            let cfg = built("host=h", &[("DB_MAX_CONN_SIZE", raw)]);
            assert_eq!(cfg.max_connections, 10, "raw={raw:?}");
        }
        assert_eq!(built("host=h", &[("DB_MAX_CONN_SIZE", " 24 ")]).max_connections, 24);

        // COGZILLA_PGSTAC_LEAN: auto, on/1/true/yes, off/0/false/no, and invalid.
        assert_eq!(built("host=h", &[]).lean, LeanMode::Auto);
        assert_eq!(built("host=h", &[("COGZILLA_PGSTAC_LEAN", "AUTO")]).lean, LeanMode::Auto);
        for on in ["on", "ON", "1", "true", "True", "yes", " YES "] {
            assert_eq!(built("host=h", &[("COGZILLA_PGSTAC_LEAN", on)]).lean, LeanMode::On, "{on}");
        }
        for off in ["off", "OFF", "0", "false", "False", "no", " NO "] {
            assert_eq!(built("host=h", &[("COGZILLA_PGSTAC_LEAN", off)]).lean, LeanMode::Off, "{off}");
        }
        assert!(refusal("host=h", &[("COGZILLA_PGSTAC_LEAN", "maybe")]).contains("lean"));

        // PGSTAC_SEARCH_PATH: custom schemas strip spaces; punctuation/injection is refused.
        let cfg = built("host=h", &[("PGSTAC_SEARCH_PATH", " custom_1 , public , $user ")]);
        assert_eq!(
            cfg.pg.get_options(),
            Some("-c search_path=custom_1,public,$user -c max_parallel_workers_per_gather=0")
        );
        for bad_path in ["pgstac;drop", "pgstac'public", "pgstac-1", "pgstac/public"] {
            assert!(
                refusal("host=h", &[("PGSTAC_SEARCH_PATH", bad_path)]).contains("PGSTAC_SEARCH_PATH"),
                "{bad_path}"
            );
        }
    }

    #[test]
    fn url_query_edge_cases_and_case_insensitive_sslmode() {
        // Passwordless URL with literal '@' inside a query value still splits sslmode cleanly.
        let parts =
            split_url("postgresql://h/d?application_name=svc@prod&&sslmode=VERIFY-FULL&").unwrap();
        assert_eq!(parts.conn, "postgresql://h/d?application_name=svc@prod");
        assert_eq!(parts.sslmode.as_deref(), Some("VERIFY-FULL"));

        // Percent-encoded '@' and empty query segments parse end-to-end through tokio-postgres.
        let cfg = built(
            "postgresql://h/d?application_name=svc%40prod&&sslmode=VERIFY-FULL&",
            &[],
        );
        assert_eq!(cfg.pg.get_application_name(), Some("svc@prod"));
        assert_eq!(cfg.verify, TlsVerify::Full);
        assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Require);

        // Trailing '?' with no parameters is accepted.
        let cfg = built("postgresql://h/d?", &[]);
        assert_eq!(cfg.pg.get_dbname(), Some("d"));
        assert_eq!(cfg.verify, TlsVerify::None);

        // Case-insensitive sslmode values.
        assert_eq!(built("host=h sslmode=Disable", &[]).pg.get_ssl_mode(), SslMode::Disable);
        assert_eq!(built("host=h sslmode=ReQuIrE", &[]).pg.get_ssl_mode(), SslMode::Require);

        // sslrootcert=system rejects every sslmode other than verify-full.
        for mode in ["disable", "allow", "prefer", "require", "verify-ca"] {
            let msg = refusal(&format!("host=h sslmode={mode} sslrootcert=system"), &[]);
            assert!(msg.contains("verify-full"), "{mode}: {msg}");
        }
    }
}
