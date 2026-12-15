//! TLS for the Postgres connection, with libpq's `sslmode` meanings.
//!
//! `prefer` and `require` encrypt without checking who the server is, exactly as libpq
//! does, so managed databases whose certificates chain to a private CA work without
//! extra setup. `verify-ca` and `verify-full` check the chain against the configured
//! root certificate file when there is one and the public web roots otherwise, and
//! `require` checks the chain too once a root certificate file is configured. Only
//! `verify-full` also checks the host name.

use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::verify_server_cert_signed_by_trust_anchor;
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::PgStacError;

/// How far the server's certificate is checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsVerify {
    /// Encrypt only (`sslmode=prefer`, and `sslmode=require` with no root certificate).
    None,
    /// Check the chain but not the host name (`sslmode=verify-ca`, and `sslmode=require`
    /// with a root certificate).
    Ca,
    /// Check the chain and the host name (`sslmode=verify-full`).
    Full,
}

/// Custom server certificate verifier for `sslmode=prefer`/`require` (`roots: None`, encrypt only)
/// and `sslmode=verify-ca` (`roots: Some(...)`, verify chain and validity without hostname check).
#[derive(Debug)]
struct CustomCertVerifier {
    roots: Option<RootCertStore>,
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for CustomCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if let Some(ref roots) = self.roots {
            let cert = ParsedCertificate::try_from(end_entity)?;
            verify_server_cert_signed_by_trust_anchor(
                &cert,
                roots,
                intermediates,
                now,
                self.provider.signature_verification_algorithms.all,
            )?;
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn load_root_file(path: &str) -> Result<RootCertStore, PgStacError> {
    let pem = std::fs::read(path).map_err(|e| {
        PgStacError::Config(format!("cannot read root certificate file '{path}': {e}"))
    })?;
    let mut store = RootCertStore::empty();
    let mut found = 0usize;
    for der in pem_certificates(&pem) {
        if store.add(CertificateDer::from(der)).is_ok() {
            found += 1;
        }
    }
    if found == 0 {
        return Err(PgStacError::Config(format!(
            "root certificate file '{path}' contains no usable certificates"
        )));
    }
    Ok(store)
}

/// Decode every `CERTIFICATE` block of a PEM file to DER.
fn pem_certificates(pem: &[u8]) -> Vec<Vec<u8>> {
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    let text = String::from_utf8_lossy(pem);
    let mut out = Vec::new();
    let mut rest: &str = &text;
    while let Some(start) = rest.find(BEGIN) {
        let after = &rest[start + BEGIN.len()..];
        let Some(end) = after.find(END) else { break };
        if let Some(der) = decode_pem_base64(&after[..end]) {
            out.push(der);
        }
        rest = &after[end + END.len()..];
    }
    out
}

fn decode_pem_base64(input: &str) -> Option<Vec<u8>> {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;

    let stripped: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    STANDARD.decode(&stripped).ok()
}

/// The roots a verifying mode trusts: the given PEM file, or the public web roots.
fn trusted_roots(root_cert: Option<&str>) -> Result<RootCertStore, PgStacError> {
    match root_cert {
        Some(path) => load_root_file(path),
        None => Ok(RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
        }),
    }
}

/// Return the workspace's `ring`-backed `rustls` crypto provider.
// `rustls` 0.23.48 deprecated `ring::default_provider` for lacking post-quantum
// key exchange; cogzilla intentionally keeps `ring` to avoid `aws-lc-rs` build
// toolchain requirements.
#[allow(deprecated)]
fn ring_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

pub(crate) fn make_connector(
    verify: TlsVerify,
    root_cert: Option<&str>,
) -> Result<MakeRustlsConnect, PgStacError> {
    let provider = ring_provider();
    let builder = ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| PgStacError::Config(format!("TLS setup failed: {e}")))?;
    let config = match verify {
        TlsVerify::None | TlsVerify::Ca => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(CustomCertVerifier {
                roots: (verify == TlsVerify::Ca)
                    .then(|| trusted_roots(root_cert))
                    .transpose()?,
                provider,
            }))
            .with_no_client_auth(),
        TlsVerify::Full => builder
            .with_root_certificates(trusted_roots(root_cert)?)
            .with_no_client_auth(),
    };
    Ok(MakeRustlsConnect::new(config))
}

#[cfg(test)]
mod tests;
