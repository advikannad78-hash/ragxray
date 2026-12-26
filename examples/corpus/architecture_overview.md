# Aurora Platform Architecture Overview

Aurora is a multi-region API platform serving real-time telemetry ingestion, webhook delivery, and customer analytics. All external requests enter through an Envoy edge proxy cluster running in `us-east-1` and `eu-central-1` before reaching stateless FastAPI gateway workers.

## Request Lifecycle

Each incoming request passes through four sequential stages inside the gateway:

1. **TLS Termination & Edge Routing**: Envoy enforces TLS 1.3 minimum and strips hop-by-hop headers.
2. **Authentication & Tenant Resolution**: The auth middleware validates JWT bearer tokens or scoped API keys and attaches `tenant_id` to the request context.
3. **Token-Bucket Rate Limiting**: Redis Lua scripts enforce per-tenant burst and sustained quotas before executing business logic.
4. **Structured Telemetry Emission**: Every response emits OpenTelemetry spans and Prometheus counters tagged by route template and status code class.

## Primary Data Stores

Aurora separates hot operational state from analytical aggregates so ingestion spikes never stall dashboards:

- **PostgreSQL 16 (Primary + 2 Read Replicas)**: Stores tenant metadata, OAuth clients, webhook subscriptions, and billing ledger entries.
- **Redis 7 Cluster**: Ephemeral rate-limit buckets, short-lived session revocation lists, and L2 read-through response cache.
- **ClickHouse**: Append-only event warehouse retaining raw telemetry for 90 days with hourly materialized rollups.

## Failure Isolation

Regional failover uses Route 53 latency-based health checks with a 15-second probe interval and 3 consecutive failure threshold. When `us-east-1` degrades, traffic automatically drains to `eu-central-1` within 45 seconds without dropping in-flight idempotent writes.
