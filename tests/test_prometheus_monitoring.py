"""Regression checks for the local Prometheus monitoring stack."""

from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PrometheusMonitoringConfigTests(unittest.TestCase):
    def test_compose_exposes_prometheus_alert_api_and_health_probe(self) -> None:
        compose = (ROOT / "vector-database.yml").read_text(encoding="utf-8")
        prometheus_config = (ROOT / "monitoring" / "prometheus.yml").read_text(encoding="utf-8")
        alerts = (ROOT / "monitoring" / "alerts.yml").read_text(encoding="utf-8")
        blackbox_config = (ROOT / "monitoring" / "blackbox.yml").read_text(encoding="utf-8")

        self.assertIn("prometheus:", compose)
        self.assertIn('"9090:9090"', compose)
        self.assertIn("blackbox-exporter:", compose)
        self.assertIn("host.docker.internal:9900/health", prometheus_config)
        self.assertIn("OnCallApiUnavailable", alerts)
        self.assertIn("PrometheusTargetMissing", alerts)
        self.assertIn("http_2xx", blackbox_config)


if __name__ == "__main__":
    unittest.main()
