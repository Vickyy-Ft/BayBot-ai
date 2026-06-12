from __future__ import annotations

import shutil
from pathlib import Path


class SystemHealthService:
    def snapshot(self) -> dict[str, float | str]:
        cpu = -1.0
        battery = -1.0
        try:
            import psutil  # type: ignore

            cpu = float(psutil.cpu_percent(interval=0.1))
            if hasattr(psutil, "sensors_battery"):
                batt = psutil.sensors_battery()
                battery = float(batt.percent) if batt else -1.0
        except Exception:
            pass
        usage = shutil.disk_usage(Path.home())
        return {
            "cpu_percent": cpu,
            "battery_percent": battery,
            "disk_free_gb": round(usage.free / (1024**3), 2),
            "disk_total_gb": round(usage.total / (1024**3), 2),
        }

    def alerts(self) -> list[str]:
        snap = self.snapshot()
        alerts = []
        cpu = float(snap["cpu_percent"])
        if cpu >= 90:
            alerts.append(f"CPU is high at {cpu:.0f}%.")
        free = float(snap["disk_free_gb"])
        if free < 5:
            alerts.append(f"Disk space is low: {free:.2f} GB free.")
        battery = float(snap["battery_percent"])
        if 0 <= battery <= 15:
            alerts.append(f"Battery is low at {battery:.0f}%.")
        return alerts
