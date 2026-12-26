# Production Deployment Runbook

All production releases execute via blue/green canary rollouts orchestrated by Argo Rollouts on Kubernetes 1.30. Direct `kubectl apply` against production namespaces is blocked by admission policy.

## Canary Rollout Stages

Deployments advance strictly through four traffic weights with automated Prometheus analysis gates between every step:

1. **5% traffic** for 5 minutes (smoke check + error budget gate)
2. **25% traffic** for 10 minutes (p99 latency regression gate)
3. **50% traffic** for 15 minutes (saturation & DB connection pool check)
4. **100% traffic** promotion once all analysis runs report `Successful`

## Database Migrations

Schema changes follow the **expand-and-contract** pattern. Destructive `DROP COLUMN` or `ALTER TYPE` statements are rejected during CI unless the column has been unreferenced for at least two prior releases. Always run `alembic upgrade head --sql` and verify lock timeouts stay below 2 seconds (`SET lock_timeout = '2s'`).

## Instant Rollback Procedure

If the 5xx error rate exceeds 0.5% for 3 consecutive minutes or p99 latency jumps above 450 ms, Argo triggers automatic abort. Operators can also force an immediate rollback with:

```bash
argo rollouts abort aurora-gateway -n prod
argo rollouts undo aurora-gateway -n prod
```

Verify post-rollback recovery by confirming `gateway_http_requests_total{status=~"5.."}` drops below baseline and consumer lag stabilizes under 500 messages.
