//! Consolidated integration test suite: http_suite.

#[path = "../common/mod.rs"]
mod common;

mod cache_generation_linearizability_oracle;
mod connection_timeouts_1217;
mod debug_stack_1143;
mod gzip_content_encoding_3261;
mod html_security_headers_1218;
mod multiband_3233;
mod reader_server_parity_957;
mod route_parity_930;
mod scoped_invalidation_1224;
mod titiler_api;
mod upstream_limiter_isolation_1210;
mod vector_mvt_788;
mod wms_conformance;
mod working_memory_cancel_oracle;
