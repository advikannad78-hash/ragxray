# Authentication, OAuth 2.1, and API Keys

Aurora supports machine-to-machine API keys and user-delegated OAuth 2.1 authorization code flows with mandatory PKCE (`S256`).

## Token Lifetimes and Rotation

Access tokens are ES256-signed JWTs valid for **15 minutes** (900 seconds). Refresh tokens are opaque 256-bit cryptographically random values rotated on every exchange with a **14-day sliding expiration** window. Presenting a previously rotated refresh token triggers immediate revocation of the entire token family and records a `refresh_replay_detected` security event.

Signing keys rotate automatically every 30 days via JWKS (`/.well-known/jwks.json`). Clients should cache JWKS payloads for no longer than 60 minutes and re-fetch on unknown `kid` claims.

## Scoped API Keys

API keys use the prefix `aur_live_` for production and `aur_test_` for sandbox environments. Keys are hashed with **Argon2id** (64 MiB memory, 3 iterations) prior to PostgreSQL storage; plaintext secrets are displayed exactly once at creation time.

## Emergency Revocation

Compromised tokens or keys can be invalidated immediately via the admin endpoint `POST /v2/security/revoke`. Revoked JTIs are pushed into a Redis cluster bloom set with a TTL matching the token's remaining lifetime so edge gateways reject compromised credentials in under 50 milliseconds globally.
