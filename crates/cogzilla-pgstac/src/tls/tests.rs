use super::*;

#[test]
fn base64_round_trips_standard_alphabet() {
    assert_eq!(
        decode_pem_base64("aGVsbG8gd29ybGQ=").unwrap(),
        b"hello world"
    );
    assert_eq!(decode_pem_base64("aGVs\nbG8=").unwrap(), b"hello");
    assert!(decode_pem_base64("not*base64").is_none());
}

#[test]
fn pem_blocks_are_extracted_in_order() {
    let pem = b"junk\n-----BEGIN CERTIFICATE-----\nAQID\n-----END CERTIFICATE-----\n\
                    -----BEGIN CERTIFICATE-----\nBAUG\n-----END CERTIFICATE-----\n";
    assert_eq!(pem_certificates(pem), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

const TESTDATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata");

fn test_cert(name: &str) -> CertificateDer<'static> {
    let pem = std::fs::read(format!("{TESTDATA}/{name}")).unwrap();
    CertificateDer::from(pem_certificates(&pem).remove(0))
}

// The test certificates were issued in November 2026 and run for a hundred years.
fn a_time_they_are_valid() -> UnixTime {
    UnixTime::since_unix_epoch(std::time::Duration::from_secs(1_900_000_000))
}

fn chain_only(root_file: &str) -> CustomCertVerifier {
    CustomCertVerifier {
        roots: Some(load_root_file(&format!("{TESTDATA}/{root_file}")).unwrap()),
        provider: Arc::new(rustls::crypto::ring::default_provider()),
    }
}

fn full(root_file: &str) -> Arc<rustls::client::WebPkiServerVerifier> {
    let roots = load_root_file(&format!("{TESTDATA}/{root_file}")).unwrap();
    rustls::client::WebPkiServerVerifier::builder_with_provider(
        Arc::new(roots),
        Arc::new(rustls::crypto::ring::default_provider()),
    )
    .build()
    .unwrap()
}

#[test]
fn chain_only_accepts_a_trusted_certificate_under_any_name() {
    let verifier = chain_only("ca.pem");
    let leaf = test_cert("leaf.pem");
    for name in ["db.example.test", "an-alias.internal", "10.1.2.3"] {
        let name = ServerName::try_from(name).unwrap();
        assert!(
            verifier
                .verify_server_cert(&leaf, &[], &name, &[], a_time_they_are_valid())
                .is_ok()
        );
    }
}

#[test]
fn chain_only_refuses_an_untrusted_or_expired_certificate() {
    let leaf = test_cert("leaf.pem");
    let name = ServerName::try_from("db.example.test").unwrap();
    // Same issuer name, different key: the signature does not check out.
    assert!(
        chain_only("other-ca.pem")
            .verify_server_cert(&leaf, &[], &name, &[], a_time_they_are_valid())
            .is_err()
    );
    let long_after = UnixTime::since_unix_epoch(std::time::Duration::from_secs(9_000_000_000));
    assert!(
        chain_only("ca.pem")
            .verify_server_cert(&leaf, &[], &name, &[], long_after)
            .is_err()
    );
    let garbage = CertificateDer::from(vec![1u8, 2, 3]);
    assert!(
        chain_only("ca.pem")
            .verify_server_cert(&garbage, &[], &name, &[], a_time_they_are_valid())
            .is_err()
    );
}

#[test]
fn full_verification_still_checks_the_name() {
    let verifier = full("ca.pem");
    let leaf = test_cert("leaf.pem");
    let right = ServerName::try_from("db.example.test").unwrap();
    let alias = ServerName::try_from("an-alias.internal").unwrap();
    assert!(
        verifier
            .verify_server_cert(&leaf, &[], &right, &[], a_time_they_are_valid())
            .is_ok()
    );
    assert!(
        verifier
            .verify_server_cert(&leaf, &[], &alias, &[], a_time_they_are_valid())
            .is_err()
    );
}

#[test]
fn every_verification_mode_builds() {
    let root = format!("{TESTDATA}/ca.pem");
    for verify in [TlsVerify::None, TlsVerify::Ca, TlsVerify::Full] {
        assert!(make_connector(verify, None).is_ok());
        assert!(make_connector(verify, Some(&root)).is_ok());
    }
    assert!(make_connector(TlsVerify::None, Some("/no/such/file.pem")).is_ok());
    assert!(make_connector(TlsVerify::Ca, Some("/no/such/file.pem")).is_err());
    assert!(make_connector(TlsVerify::Full, Some("/no/such/file.pem")).is_err());
}

#[test]
fn pem_and_root_file_edge_cases() {
    // Empty input, unclosed BEGIN block, and invalid base64 blocks are handled safely.
    assert!(pem_certificates(b"").is_empty());
    assert!(pem_certificates(b"-----BEGIN CERTIFICATE-----\nAQID\n").is_empty());
    let mixed = b"-----BEGIN CERTIFICATE-----\nnot*base64\n-----END CERTIFICATE-----\n\
                      -----BEGIN CERTIFICATE-----\nAQID\n-----END CERTIFICATE-----\n";
    assert_eq!(pem_certificates(mixed), vec![vec![1, 2, 3]]);

    // A readable file with no PEM certificates returns a Config error.
    let cargo_toml = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let err = load_root_file(cargo_toml).unwrap_err();
    assert!(err.to_string().contains("no usable certificates"), "{err}");
    assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
}
