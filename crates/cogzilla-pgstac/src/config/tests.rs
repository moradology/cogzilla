use super::*;
use std::collections::HashMap;

fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| map.get(k).cloned()
}

#[test]
fn nothing_configured_means_off() {
    assert!(PgStacConfig::from_lookup(&lookup(&[])).unwrap().is_none());
    assert!(
        PgStacConfig::from_lookup(&lookup(&[("PGUSER", "u")]))
            .unwrap()
            .is_none()
    );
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
        (
            "DATABASE_URL",
            "postgresql://u:p@h:6000/d?sslmode=verify-full&connect_timeout=3",
        ),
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
    PgStacConfig::build(conn, &lookup(env))
        .unwrap_err()
        .to_string()
}

#[test]
fn verify_ca_needs_a_root_of_its_own() {
    // The public web roots with no name checked would vouch for anyone.
    assert!(
        refusal("postgresql://h/d?sslmode=verify-ca", &[]).contains("needs a root certificate")
    );
    assert!(refusal("host=h", &[("PGSSLMODE", "verify-ca")]).contains("needs a root certificate"));
}

#[test]
fn sslmode_is_extracted_from_either_form() {
    let parts = split_connection_string("postgresql://h/d?sslmode=require").unwrap();
    assert_eq!(
        (parts.conn.as_str(), parts.sslmode.as_deref()),
        ("postgresql://h/d", Some("require"))
    );
    let parts = split_connection_string("host=h sslmode=verify-ca dbname=d").unwrap();
    assert_eq!(
        (parts.conn.as_str(), parts.sslmode.as_deref()),
        ("host='h' dbname='d'", Some("verify-ca"))
    );
    let parts = split_connection_string("host=h").unwrap();
    assert_eq!((parts.conn.as_str(), parts.sslmode), ("host='h'", None));
    // The parameters around it survive in a URL, percent-encoding untouched.
    let parts =
        split_connection_string("postgres://u:p@h/d?connect_timeout=3&sslmode=disable&user=a%20b")
            .unwrap();
    assert_eq!(
        parts.conn,
        "postgres://u:p@h/d?connect_timeout=3&user=a%20b"
    );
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
        let env: &[(&str, &str)] = if with_root {
            &[("PGSSLROOTCERT", "/certs/root.pem")]
        } else {
            &[]
        };
        let cfg = built(&format!("host=h sslmode={mode}"), env);
        assert_eq!(
            (cfg.pg.get_ssl_mode(), cfg.verify),
            (ssl_mode, verify),
            "{mode} {with_root}"
        );
        assert_eq!(cfg.root_cert.is_some(), with_root);
    }
    // A root named in the connection string counts as configured too.
    assert_eq!(
        built("host=h sslmode=require sslrootcert=/r.pem", &[]).verify,
        TlsVerify::Ca
    );
    assert_eq!(
        built("postgresql://h/d?sslmode=require&sslrootcert=/r.pem", &[]).verify,
        TlsVerify::Ca
    );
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
    let cfg = built(
        r"host = h sslmode = 'require' password='it\'s \\ here' dbname=a\ b",
        &[],
    );
    assert_eq!(cfg.pg.get_ssl_mode(), SslMode::Require);
    assert_eq!(cfg.pg.get_password(), Some(&br"it's \ here"[..]));
    assert_eq!(cfg.pg.get_dbname(), Some("a b"));
    assert_eq!(
        built("host=h sslmode='verify-full'", &[]).verify,
        TlsVerify::Full
    );
    // A URL's names and values are percent-decoded before they are read.
    let cfg = built(
        "postgresql://h/d?ssl%6Dode=verify%2Dfull&sslrootcert=%2Fcerts%2Fmy%20root.pem",
        &[],
    );
    assert_eq!(cfg.verify, TlsVerify::Full);
    assert_eq!(cfg.root_cert.as_deref(), Some("/certs/my root.pem"));
    // The last of a repeated parameter wins, and an empty one counts as not given.
    assert_eq!(
        built("host=h sslmode=disable sslmode=verify-full", &[]).verify,
        TlsVerify::Full
    );
    let cfg = built(
        "host=h sslmode='' sslrootcert=''",
        &[("PGSSLMODE", "verify-ca"), ("PGSSLROOTCERT", "/env.pem")],
    );
    assert_eq!(
        (cfg.verify, cfg.root_cert.as_deref()),
        (TlsVerify::Ca, Some("/env.pem"))
    );
}

#[test]
fn sslrootcert_is_read_from_the_connection_string() {
    let cfg = built(
        "postgresql://u:p@h/d?sslmode=verify-full&sslrootcert=/certs/root.pem",
        &[],
    );
    assert_eq!(cfg.verify, TlsVerify::Full);
    assert_eq!(cfg.root_cert.as_deref(), Some("/certs/root.pem"));
    assert_eq!(cfg.pg.get_dbname(), Some("d"));
    let cfg = built(
        "host=h sslmode=verify-ca sslrootcert='/certs/my root.pem'",
        &[],
    );
    assert_eq!(cfg.root_cert.as_deref(), Some("/certs/my root.pem"));
    // The connection string wins over the environment, which is the fallback.
    let env = [("PGSSLROOTCERT", "/env.pem")];
    assert_eq!(
        built("host=h sslrootcert=/conn.pem", &env)
            .root_cert
            .as_deref(),
        Some("/conn.pem")
    );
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
    assert_eq!(
        cfg.pg.get_options(),
        Some(format!("-c statement_timeout=5000 {ours}").as_str())
    );
    let cfg = built(
        "postgresql://h/d?options=-c%20statement_timeout%3D5000",
        &[],
    );
    assert_eq!(
        cfg.pg.get_options(),
        Some(format!("-c statement_timeout=5000 {ours}").as_str())
    );
    assert_eq!(built("host=h", &[]).pg.get_options(), Some(ours));
    assert_eq!(
        built("host=h options=' '", &[]).pg.get_options(),
        Some(ours)
    );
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
        assert!(
            message.contains("'sslcert'")
                || message.contains("'sslkey'")
                || message.contains("'gssencmode'")
        );
        assert!(!message.contains("secret"), "{message}");
    }
    // A name that is not a libpq parameter may be a stray piece of something else.
    let message = refusal("host=h password=hunter2 part2=more", &[]);
    assert!(
        !message.contains("part2") && !message.contains("more") && !message.contains("hunter2")
    );
    // tokio-postgres reads this one itself.
    let cfg = built("host=h channel_binding=require", &[]);
    assert_eq!(
        cfg.pg.get_channel_binding(),
        tokio_postgres::config::ChannelBinding::Require
    );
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
        assert!(
            disabled.cache_disabled,
            "flag {flag:?} should disable cache"
        );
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
        let err =
            PgStacConfig::from_lookup(&lookup(&[("PGHOST", "db.internal"), ("PGPORT", bad_port)]))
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
fn pool_size_is_bounded_before_allocation() {
    let mut cfg = built(
        "host=h",
        &[("DB_MAX_CONN_SIZE", &MAX_DB_POOL_SIZE.to_string())],
    );
    assert_eq!(cfg.max_connections, MAX_DB_POOL_SIZE);
    for size in [MAX_DB_POOL_SIZE + 1, usize::MAX] {
        assert!(matches!(
            PgStacConfig::build("host=h", &lookup(&[("DB_MAX_CONN_SIZE", &size.to_string())])),
            Err(PgStacError::Config(msg)) if msg.contains("DB_MAX_CONN_SIZE")
        ));
        cfg.max_connections = size;
        assert!(matches!(
            crate::PgStac::new(cfg.clone()),
            Err(PgStacError::Config(_))
        ));
    }
}

#[test]
fn pool_size_lean_mode_and_search_path_parsing() {
    assert_eq!(built("host=h", &[]).max_connections, 10);
    for raw in ["0", "-4", "abc", "", "   "] {
        assert!(refusal("host=h", &[("DB_MAX_CONN_SIZE", raw)]).contains("DB_MAX_CONN_SIZE"));
    }
    assert_eq!(
        built("host=h", &[("DB_MAX_CONN_SIZE", " 24 ")]).max_connections,
        24
    );

    // COGZILLA_PGSTAC_LEAN: auto, on/1/true/yes, off/0/false/no, and invalid.
    assert_eq!(built("host=h", &[]).lean, LeanMode::Auto);
    assert_eq!(
        built("host=h", &[("COGZILLA_PGSTAC_LEAN", "AUTO")]).lean,
        LeanMode::Auto
    );
    for on in ["on", "ON", "1", "true", "True", "yes", " YES "] {
        assert_eq!(
            built("host=h", &[("COGZILLA_PGSTAC_LEAN", on)]).lean,
            LeanMode::On,
            "{on}"
        );
    }
    for off in ["off", "OFF", "0", "false", "False", "no", " NO "] {
        assert_eq!(
            built("host=h", &[("COGZILLA_PGSTAC_LEAN", off)]).lean,
            LeanMode::Off,
            "{off}"
        );
    }
    assert!(refusal("host=h", &[("COGZILLA_PGSTAC_LEAN", "maybe")]).contains("lean"));

    // PGSTAC_SEARCH_PATH: custom schemas strip spaces; punctuation/injection is refused.
    let cfg = built(
        "host=h",
        &[("PGSTAC_SEARCH_PATH", " custom_1 , public , $user ")],
    );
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
    assert_eq!(
        built("host=h sslmode=Disable", &[]).pg.get_ssl_mode(),
        SslMode::Disable
    );
    assert_eq!(
        built("host=h sslmode=ReQuIrE", &[]).pg.get_ssl_mode(),
        SslMode::Require
    );

    // sslrootcert=system rejects every sslmode other than verify-full.
    for mode in ["disable", "allow", "prefer", "require", "verify-ca"] {
        let msg = refusal(&format!("host=h sslmode={mode} sslrootcert=system"), &[]);
        assert!(msg.contains("verify-full"), "{mode}: {msg}");
    }
}
