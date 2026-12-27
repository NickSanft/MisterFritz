import contextlib
import json
import logging
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

_DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"

logger = logging.getLogger(__name__)

# ── Optional Prometheus integration ──────────────────────────────────────────
# prometheus-client is listed in requirements.txt. If somehow absent, metrics
# are still tracked internally; Prometheus scraping just won't be available.
try:
    from prometheus_client import (
        Counter, Gauge, Histogram,
        CONTENT_TYPE_LATEST, generate_latest,
    )

    _PROM_TOOL_CALLS = Counter(
        "misterfritz_tool_calls_total",
        "LangChain tool invocations",
        ["tool"],
    )
    _PROM_DISCORD_MESSAGES = Counter(
        "misterfritz_discord_messages_total",
        "Discord messages processed by the bot",
    )
    _PROM_ERRORS = Counter(
        "misterfritz_errors_total",
        "Errors recorded by the bot",
        ["operation"],
    )
    _PROM_LATENCY = Histogram(
        "misterfritz_request_duration_seconds",
        "End-to-end request latency",
        ["operation"],
        buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
    )
    _PROM_UPTIME = Gauge(
        "misterfritz_uptime_seconds",
        "Bot uptime in seconds",
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False


# ── JSON log formatter ────────────────────────────────────────────────────────

class _JsonFormatter(logging.Formatter):
    """Emit log records as single-line JSON — compatible with Loki/ELK ingest."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # exc_text first: the record factory leaves a masked one there when
        # the traceback held a secret (_mask_record).
        if record.exc_text or record.exc_info:
            payload["exc"] = record.exc_text or self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload)


# ── Logging initialisation ────────────────────────────────────────────────────

# Loggers held at a floor whatever LOG_LEVEL says (at LOG_LEVEL when that is
# higher), so a secret never reaches the log through them:
# - discord, the whole tree. discord.py's own log setup held it at INFO, and
#   main_discord skips that setup. At DEBUG it writes every raw gateway
#   payload (a modal's fields among them), every request, and every
#   interaction token (in the URL of each response to a slash command).
# - httpcore: at DEBUG, every connection and every response's headers.
# - httpx: at INFO, every URL it fetches; a Telegram bot token is in one.
# - primp, which the web search (ddgs) fetches with: at INFO, every URL, and
#   the words searched for are in it. ddgs: at INFO, an engine's error, with
#   the same URL.
# python-telegram-bot logs each Bot API call's parameters and answer at
# DEBUG: the text of every message, a pasted key's and a GW2 answer's too.
QUIET_LOGGERS = {"discord": logging.INFO, "httpcore": logging.INFO,
                 "httpx": logging.WARNING, "telegram": logging.INFO,
                 "primp": logging.WARNING, "ddgs": logging.WARNING}


def _mask_record(record: logging.LogRecord, mask) -> None:
    """Mask `record`'s secrets in place: its message, traceback and stack."""
    message = record.getMessage()
    masked = mask(message)
    if masked != message:
        # The message formatted and masked, with no args left to format it
        # again: a '%' the mask leaves is then only a character.
        record.msg, record.args = masked, None
    if record.exc_info and not record.exc_text:
        text = logging.Formatter().formatException(record.exc_info)
        masked = mask(text)
        if masked != text:
            # Every formatter uses exc_text when there is one (the standard
            # one, and _JsonFormatter), instead of formatting exc_info.
            record.exc_text = masked
    if record.stack_info:
        record.stack_info = mask(record.stack_info)


def _install_record_masking() -> None:
    """Mask secrets in every log record as it is made, once per process.

    A record factory, not a filter or a formatter: every record passes it,
    whichever logger made it and whichever handler writes it (root's,
    uvicorn's own, a library's). The masking is fritz_utils.mask_secrets: a
    Guild Wars 2 key, and any JSON Web Token. Masking never fails a log call;
    a record it cannot mask is left as it was made.
    """
    current = logging.getLogRecordFactory()
    if getattr(current, "masks_secrets", False):
        return
    from fritz_utils import mask_secrets   # not at import: fritz_utils reads .env

    def factory(*args, **kwargs):
        record = current(*args, **kwargs)
        try:
            _mask_record(record, mask_secrets)
        except Exception:
            pass
        return record

    factory.masks_secrets = True
    logging.setLogRecordFactory(factory)


def _quiet(level: int) -> None:
    """Hold each of QUIET_LOGGERS at its floor, or at `level` when higher."""
    for name, floor in QUIET_LOGGERS.items():
        logging.getLogger(name).setLevel(max(level, floor))


def init_logging() -> None:
    """Initialise application-wide logging once.

    Set LOG_LEVEL env var to control verbosity (default INFO).
    Set LOG_FORMAT=json to emit structured JSON — useful in containers / Loki.

    Secrets are masked in every record (_install_record_masking), and
    QUIET_LOGGERS never go below their floors, even when logging was set up
    before.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    _install_record_masking()
    _quiet(level)
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler()
    if os.getenv("LOG_FORMAT", "").lower() == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(_DEFAULT_LOG_FORMAT))
    root.addHandler(handler)
    root.setLevel(level)


# ── Internal metrics store ────────────────────────────────────────────────────

class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._latencies: dict[str, deque[float]] = {}
        self._errors: dict[str, int] = {}
        self._last_error: tuple[str, float, str] | None = None
        self._start_time = time.time()

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value
        # Mirror into Prometheus
        if _PROMETHEUS_AVAILABLE:
            if name == "discord_messages":
                _PROM_DISCORD_MESSAGES.inc(value)
            elif name.startswith("tool."):
                _PROM_TOOL_CALLS.labels(tool=name[5:]).inc(value)

    def record_latency(self, name: str, duration_sec: float, max_samples: int = 200) -> None:
        with self._lock:
            samples = self._latencies.get(name)
            if samples is None:
                samples = deque(maxlen=max_samples)
                self._latencies[name] = samples
            samples.append(duration_sec)
        if _PROMETHEUS_AVAILABLE:
            _PROM_LATENCY.labels(operation=name).observe(duration_sec)

    def record_error(self, name: str, error: Exception | str) -> None:
        message = str(error)
        with self._lock:
            self._errors[name] = self._errors.get(name, 0) + 1
            self._last_error = (name, time.time(), message)
        if _PROMETHEUS_AVAILABLE:
            _PROM_ERRORS.labels(operation=name).inc()

    @contextlib.contextmanager
    def time_block(self, name: str):
        """Increment a counter, time the wrapped block, record any raised
        exception. Use as:

            with METRICS.time_block("tool.scrape_web"):
                ...

        Latency is recorded whether the block succeeded or raised.
        """
        self.increment(name)
        start = time.perf_counter()
        try:
            yield
        except Exception as e:
            self.record_error(name, e)
            raise
        finally:
            self.record_latency(name, time.perf_counter() - start)

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
            errors = dict(self._errors)
            latencies = {k: list(v) for k, v in self._latencies.items()}
            last_error = self._last_error
            start_time = self._start_time
        return {
            "start_time": start_time,
            "counters": counters,
            "errors": errors,
            "latencies": latencies,
            "last_error": last_error,
        }


METRICS = Metrics()


def time_tool(name: str):
    """Context manager that records counter + latency + errors for a tool call.

    Auto-prefixes the metric name with 'tool.' so callers can pass the bare
    tool name (e.g. 'scrape_web' → metric 'tool.scrape_web').
    """
    return METRICS.time_block(f"tool.{name}")


# ── HTTP servers (metrics + health) ──────────────────────────────────────────

class _MetricsHandler(BaseHTTPRequestHandler):
    """Serves /metrics (Prometheus) and /health (JSON)."""

    def do_GET(self) -> None:
        if self.path == "/metrics":
            if _PROMETHEUS_AVAILABLE:
                body = generate_latest()
                self._respond(200, CONTENT_TYPE_LATEST, body)
            else:
                self._respond(503, "text/plain", b"prometheus_client not installed")
        elif self.path in ("/health", "/healthz"):
            snapshot = get_health_snapshot()
            body = json.dumps({
                "status": "ok",
                "uptime_sec": round(snapshot["uptime_sec"], 1),
                "discord_messages": snapshot["counters"].get("discord_messages", 0),
                "total_errors": sum(snapshot["errors"].values()),
            }).encode()
            self._respond(200, "application/json", body)
        else:
            self._respond(404, "text/plain", b"not found")

    def _respond(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args) -> None:  # silence default access log
        pass


def start_metrics_server(port: int | None = None,
                         host: str | None = None) -> int:
    """Start a background HTTP server for Prometheus scraping and health checks.

    Serves:
      GET /metrics  — Prometheus text format
      GET /health   — JSON health payload

    Both are unauthenticated, and this used to bind 0.0.0.0 with no way to
    change it: on a laptop or a home server that put the whole counter set and
    the health snapshot on every interface, for anyone on the network. Nothing
    anybody wrote is in there, but it is a readable map of what this bot is
    doing and how often it fails, served to whoever asks.

    So the default is localhost. A container sets METRICS_HOST=0.0.0.0, and has
    to: Prometheus scrapes it across the compose network, and the kubelet's
    liveness and readiness probes reach /health on the pod IP — neither can
    see a listener bound inside the container's loopback. There the container
    boundary is what limits reach, which is the thing a bare 0.0.0.0 on a
    laptop does not have.

    Returns the port the server is listening on.
    """
    port = port or int(os.getenv("METRICS_PORT", "8000").strip() or "8000")
    host = host or os.getenv("METRICS_HOST", "127.0.0.1")
    server = HTTPServer((host, port), _MetricsHandler)

    def _run() -> None:
        if _PROMETHEUS_AVAILABLE:
            # Keep uptime gauge current in a side-thread loop
            def _uptime_updater():
                while True:
                    _PROM_UPTIME.set(time.time() - METRICS._start_time)
                    time.sleep(15)
            threading.Thread(target=_uptime_updater, daemon=True).start()
        server.serve_forever()

    t = threading.Thread(target=_run, name="metrics-server", daemon=True)
    t.start()
    logger.info(
        "Metrics server started on %s:%d  "
        "(/metrics for Prometheus, /health for status)",
        host, port,
    )
    return port


# ── Health snapshot helpers ───────────────────────────────────────────────────

def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    mins, sec = divmod(seconds, 60)
    hrs, mins = divmod(mins, 60)
    days, hrs = divmod(hrs, 24)
    if days:
        return f"{days}d {hrs}h {mins}m {sec}s"
    if hrs:
        return f"{hrs}h {mins}m {sec}s"
    if mins:
        return f"{mins}m {sec}s"
    return f"{sec}s"


# ── Audit log ────────────────────────────────────────────────────────────────
# Append-only NDJSON log for actions admins might want to investigate later
# (data deletion, user-data export, permission changes). Path is env-overridable.

AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", "").strip() or "audit.log"
_AUDIT_LOCK = threading.Lock()


def _positive_int_env(name: str, default: int) -> int:
    """Read a size/count knob, falling back to the default when unusable.

    Falls back rather than clamping to 1 (which is what fritz_utils'
    _at_least_one does for worker counts): a 1-byte cap would rotate on every
    write and a 0-backup policy would delete audit history, and neither is a
    plausible thing to have meant. Someone setting 0 hoping to switch rotation
    off gets rotation — the safe reading for a log of who deleted what.
    Parsed here rather than in fritz_utils because this module imports nothing
    from the repo, and that is worth keeping.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logger.warning("%s=%r is not usable; using %d.", name, raw, default)
        return default
    return value


# Size-based rotation. audit_log used to be a bare append with no cap, and the
# relay feature puts a line in it per message relayed — an unbounded file of
# who-messaged-whom that deliberately survives /forget all. Worst case on disk
# is (BACKUPS + 1) * MAX_BYTES; 30 MiB at the defaults.
AUDIT_LOG_MAX_BYTES = _positive_int_env("AUDIT_LOG_MAX_BYTES", 5 * 1024 * 1024)
AUDIT_LOG_BACKUPS = _positive_int_env("AUDIT_LOG_BACKUPS", 5)


def _rotate_audit_log(path: str, incoming: int) -> None:
    """Shift audit.log -> .1 -> .2 ... if the next write would cross the cap.

    The caller holds _AUDIT_LOCK, which covers writers in this process only; a
    second process appending to the same file could race a rotation. Nothing
    does that today.

    Raises OSError on failure. The caller treats that as "write to the
    oversized file anyway": an audit event outranks the size cap.
    """
    try:
        size = os.path.getsize(path)
    except FileNotFoundError:
        return
    # size == 0: one line bigger than the whole cap should land in a fresh
    # file, not shuffle an empty one into the backups.
    if size == 0 or size + incoming <= AUDIT_LOG_MAX_BYTES:
        return
    # os.replace overwrites, so the oldest backup falls off the end.
    for n in range(AUDIT_LOG_BACKUPS - 1, 0, -1):
        older = f"{path}.{n}"
        if os.path.exists(older):
            os.replace(older, f"{path}.{n + 1}")
    os.replace(path, f"{path}.1")


def audit_log(event: str, **fields) -> None:
    """Append a single JSON event to AUDIT_LOG_PATH.

    Best-effort: never raises. Used by /forget and /export so deletion
    events are reconstructable even after the data itself is gone.
    """
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event,
        **fields,
    }
    try:
        line = json.dumps(record, default=str)
    except Exception as e:
        logger.warning("audit_log JSON encode failed (%s); event=%s", e, event)
        return
    line += "\n"
    with _AUDIT_LOCK:
        try:
            _rotate_audit_log(AUDIT_LOG_PATH, len(line.encode("utf-8")))
        except OSError as e:
            # Typically Windows refusing to rename a file another process has
            # open. Keep the event; the next write will try again.
            logger.warning("audit_log rotation failed, appending anyway: %s", e)
        try:
            with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError as e:
            logger.warning("audit_log write failed: %s", e)


def get_health_snapshot() -> dict:
    snapshot = METRICS.snapshot()
    now = time.time()
    uptime = now - snapshot["start_time"]
    latency_summary = {}
    for name, samples in snapshot["latencies"].items():
        if samples:
            avg = sum(samples) / len(samples)
            latency_summary[name] = {"avg_sec": avg, "count": len(samples)}
    return {
        "uptime_sec": uptime,
        "counters": snapshot["counters"],
        "errors": snapshot["errors"],
        "latencies": latency_summary,
        "last_error": snapshot["last_error"],
    }


def format_health_text(snapshot: dict) -> str:
    uptime = _format_duration(snapshot["uptime_sec"])
    counters = snapshot["counters"]
    errors = snapshot["errors"]
    latencies = snapshot["latencies"]
    last_error = snapshot["last_error"]

    total_errors = sum(errors.values()) if errors else 0
    last_error_text = "none"
    if last_error:
        name, ts, message = last_error
        age = _format_duration(time.time() - ts)
        last_error_text = f"{name} {age} ago: {message}"

    lines = [
        "Status: OK",
        f"Uptime: {uptime}",
        f"Discord messages: {counters.get('discord_messages', 0)}",
        f"Errors: {total_errors} (last: {last_error_text})",
    ]
    for name, summary in latencies.items():
        lines.append(f"Latency {name}: {summary['avg_sec']:.2f}s (n={summary['count']})")
    return "\n".join(lines)
