# Incident Postmortem: INC-2025-114 Webhook Backlog

**Date:** 2025-11-18  
**Duration:** 47 minutes (14:12 UTC – 14:59 UTC)  
**Severity:** SEV-2 (Partial degradation of webhook deliveries in `us-east-1`)

## Root Cause

A retry storm originated from a malformed TLS certificate on a major customer's endpoint. Because our dispatcher used a fixed 2-second retry delay without jitter, 18,000 failed deliveries synchronized into simultaneous retry waves every 2 seconds, saturating outbound worker pools and exhausting PostgreSQL connection slots (`max_connections=400`).

## Remediation Timeline

- **14:18 UTC**: On-call paused the offending tenant's webhook subscription via `POST /v2/admin/webhooks/pause`.
- **14:27 UTC**: Raised PgBouncer default pool cap temporarily from 80 to 120 connections and drained stalled retry queues.
- **14:59 UTC**: Delivery backlog returned to zero; p95 delivery latency stabilized at 640 ms.

## Corrective Actions

1. Deployed **exponential backoff with full jitter** capped at 300 seconds across all outbound webhook workers (`retry_middleware.py`).
2. Added per-tenant circuit breaker tripping after **10 consecutive 5xx/timeout errors** with a 60-second half-open cooldown.
3. Enforced a dedicated outbound egress queue budget of 25% worker capacity per tenant to isolate noisy neighbors.
