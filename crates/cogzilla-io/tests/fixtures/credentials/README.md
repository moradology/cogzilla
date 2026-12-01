# Test-only RSA key

`test-only-rsa-private-key.pem` and `test-only-rsa-public-key.pem` are a throwaway 2048-bit RSA
key pair generated with `openssl genpkey` for the JWT signing test in `src/cloud.rs`. The key
was never used for any account or service and must not be. It is public by being in this
repository.
