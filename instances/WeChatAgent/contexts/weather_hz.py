"""Always-on Live City Weather + Sunrise/Sunset Daylight Context (Open-Meteo, configured via config.yaml)."""
from __future__ import annotations

import logging
import time
import urllib.parse
from typing import Any

import httpx

from core.memory import now_dt

logger = logging.getLogger("wechat_agent.context.weather")

_WMO_CN = {
    0: "晴天", 1: "大部晴朗", 2: "多云", 3: "阴天",
    45: "有雾", 48: "雾凇", 51: "毛毛雨", 53: "小毛毛雨", 55: "细雨",
    61: "小雨", 63: "中雨", 65: "大雨", 71: "小雪", 73: "中雪", 75: "大雪",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 95: "雷阵雨",
}


class WeatherContext:
    """Provides live city weather + exact minute-accurate is_dark / is_twilight for Prompts and PhotoAction."""

    name = "weather_city"

    def __init__(
        self,
        *,
        city: str = "杭州",
        lat: float = 30.2741,
        lon: float = 120.1551,
        timezone: str = "Asia/Shanghai",
        refresh_sec: float = 3600.0,
    ) -> None:
        self.city = city
        self.lat = float(lat)
        self.lon = float(lon)
        self.timezone = timezone
        self.refresh_sec = refresh_sec
        self._cache: dict[str, Any] = {}
        self._last_ts: float = 0.0

    async def refresh(self) -> dict[str, Any]:
        tz = urllib.parse.quote(self.timezone)
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={self.lat}&longitude={self.lon}"
            "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,is_day"
            "&daily=temperature_2m_max,temperature_2m_min,weather_code,sunrise,sunset"
            f"&timezone={tz}&forecast_days=2"
        )
        try:
            async with httpx.AsyncClient(timeout=8.0) as c:
                r = await c.get(url)
                if r.status_code == 200:
                    j = r.json() or {}
                    cur = j.get("current") or {}
                    daily = j.get("daily") or {}
                    code = int(cur.get("weather_code", 2))
                    cond = _WMO_CN.get(code, "多云")
                    dcode = int((daily.get("weather_code") or [code])[0])
                    tmr_code = int((daily.get("weather_code") or [code, code])[1]) if len(daily.get("weather_code") or []) > 1 else code
                    sr_raw = str((daily.get("sunrise") or [""])[0])
                    ss_raw = str((daily.get("sunset") or [""])[0])
                    self._cache = {
                        "city": self.city,
                        "cond": cond,
                        "temp": cur.get("temperature_2m"),
                        "feels": cur.get("apparent_temperature"),
                        "tmin": (daily.get("temperature_2m_min") or [None])[0],
                        "tmax": (daily.get("temperature_2m_max") or [None])[0],
                        "dcond": _WMO_CN.get(dcode, cond),
                        "tmr_cond": _WMO_CN.get(tmr_code, "多云"),
                        "sunrise": sr_raw.split("T", 1)[1][:5] if "T" in sr_raw else "06:45",
                        "sunset": ss_raw.split("T", 1)[1][:5] if "T" in ss_raw else "17:02",
                    }
                    self._last_ts = time.time()
                    logger.info("%s weather updated: %s %s°C (sunrise=%s sunset=%s)", self.city, cond, self._cache["temp"], self._cache["sunrise"], self._cache["sunset"])
        except Exception as e:
            logger.debug("%s weather fetch failed: %r", self.city, e)
        return self._cache

    def get_snapshot(self) -> dict[str, Any]:
        dt = now_dt()
        now_m = dt.hour * 60 + dt.minute
        sr_s = str(self._cache.get("sunrise") or "")
        ss_s = str(self._cache.get("sunset") or "")
        try:
            sr_h, sr_min = [int(x) for x in sr_s.split(":")]
            ss_h, ss_min = [int(x) for x in ss_s.split(":")]
            sr_m, ss_m = sr_h * 60 + sr_min, ss_h * 60 + ss_min
        except Exception:
            m = dt.month
            sr_m, ss_m = (6 * 60 + 45, 17 * 60 + 2) if m in (11, 12, 1) else (6 * 60, 18 * 60 + 20)
            sr_s, ss_s = f"{sr_m // 60:02d}:{sr_m % 60:02d}", f"{ss_m // 60:02d}:{ss_m % 60:02d}"

        is_dark = (now_m < sr_m) or (now_m >= ss_m + 10)
        is_twilight = (ss_m - 35 <= now_m < ss_m + 10)
        day_label = "当前室外已经彻底天黑" if is_dark else ("当前临近日落天色变暗" if is_twilight else "当前白天")
        return {
            **self._cache,
            "city": self.city,
            "sunrise": sr_s,
            "sunset": ss_s,
            "is_dark": is_dark,
            "is_twilight": is_twilight,
            "day_label": day_label,
        }

    async def get_text(self, env: dict[str, Any]) -> str:
        if (time.time() - self._last_ts) > self.refresh_sec or not self._cache:
            await self.refresh()
        snap = self.get_snapshot()
        if not snap.get("cond"):
            return f"{self.city}实况：{snap['day_label']}（日出 {snap['sunrise']} / 日落 {snap['sunset']}）"
        return (
            f"{self.city}实时天气：{snap['cond']}，当前 {snap['temp']}°C（体感 {snap['feels']}°C），"
            f"今日日出 {snap['sunrise']} / 日落 {snap['sunset']}（{snap['day_label']}），"
            f"今日 {snap['tmin']}~{snap['tmax']}°C（全天偏{snap['dcond']}），明天预计{snap['tmr_cond']}"
        )


# Backwards-compatible alias
HangzhouWeatherContext = WeatherContext
