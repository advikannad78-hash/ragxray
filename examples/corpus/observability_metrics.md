# Observability, SLOs, and Alerting

Aurora tracks service reliability using Prometheus metrics, OpenTelemetry distributed tracing, and structured JSON logs shipped via Vector to Loki.

## Core Service Level Objectives (SLOs)

- **API Availability**: **99.95%** of non-4xx requests returning 2xx/3xx over a rolling 30-day window.
- **Read Latency**: p95 under **120 ms** and p99 under **350 ms** for authenticated GET endpoints.
- **Webhook Delivery Freshness**: 99.0% of events delivered within **30 seconds** of ingestion commit.

## Key Prometheus Metrics

- `gateway_http_requests_total{route, method, status}` — request counter for burn-rate alerts.
- `gateway_request_duration_seconds_bucket` — histogram backing p50/p95/p99 latency dashboards.
- `redis_cache_hit_ratio` — rolling 5-minute hit ratio per resource namespace (page if below 0.65).
- `webhook_dlq_messages_total` — dead-letter queue counter indicating permanent delivery exhaustion.

## Paging Thresholds

Fast-burn alerts fire PagerDuty immediately when **14.4x** error budget burn persists over 5 minutes AND 1 hour windows. Slow-burn alerts (3x over 6 hours) create Slack notifications in `#sre-triage` without waking on-call engineers.
