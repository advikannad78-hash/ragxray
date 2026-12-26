# Caching Strategy and Redis Operations

Aurora uses a two-tier cache combining per-worker in-process LRU dictionaries (L1) and a sharded Redis 7 Cluster (L2) to keep p95 read latency under 18 milliseconds.

## Cache Key Convention and TTLs

All Redis keys follow the namespace format `aurora:{env}:{tenant_id}:{resource}:{hash}`. Default TTLs vary by volatility:

- Tenant configuration objects: **300 seconds** in Redis L2, **30 seconds** in worker L1.
- Compiled webhook routing tables: **120 seconds** with active Pub/Sub invalidation on update.
- JWKS public signing keys: **3600 seconds** in both tiers.

## Cache Stampede Protection

Hot keys nearing expiration use **probabilistic early recomputation** (XFetch algorithm with beta=1.0) plus a distributed single-flight mutex (`SET key NX PX 5000`). If a worker fails to acquire the lock, it serves stale data for up to 30 seconds while retrying, preventing thundering herd queries against PostgreSQL.

## Eviction Policy

Redis nodes run with `maxmemory-policy allkeys-lru` and emit alerts when memory utilization crosses 78%. Operators must never run `KEYS *` on production shards; use `SCAN` with `COUNT 500` or the offline RDB analyzer instead.
