# Prometheus Local Monitoring Design

## Goal

Run Prometheus locally on port 9090 and expose actionable alerts to the existing `query_prometheus_alerts` tool.

## Scope

- Add Prometheus and Blackbox Exporter to `vector-database.yml`.
- Scrape Prometheus itself and probe the existing FastAPI health endpoint at `http://host.docker.internal:9900/health`.
- Define alerts for an unavailable OnCall API and unavailable Prometheus scrape target.
- Keep the existing `PROMETHEUS_BASE_URL=http://127.0.0.1:9090` configuration unchanged.

## Architecture

Prometheus loads a static scrape configuration and a rule file from `monitoring/`. It scrapes its own `/metrics` endpoint and calls Blackbox Exporter for an HTTP probe of the host FastAPI health endpoint. Blackbox Exporter uses Docker Desktop's `host.docker.internal` hostname to reach the service running on the macOS host.

## Alert Rules

- `OnCallApiUnavailable`: fire when the HTTP health probe returns no success for one minute.
- `PrometheusTargetMissing`: fire when the Prometheus self-scrape target is down for one minute.

## Verification

1. `docker compose -f vector-database.yml up -d prometheus blackbox-exporter` starts both services.
2. `http://127.0.0.1:9090/-/ready` returns HTTP 200.
3. `http://127.0.0.1:9090/api/v1/targets` reports the `oncall-api-health` target as up.
4. The existing application tool returns a successful Prometheus alert payload instead of a connection-refused error.

## Boundaries

This deployment monitors only the local OnCall API availability. It does not add application-level metrics, real cloud monitoring, Alertmanager notifications, or production access control.
