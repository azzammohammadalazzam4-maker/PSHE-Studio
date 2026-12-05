#!/usr/bin/env python3
"""Exercise PSHE Studio cooldown, request cleanup, responsiveness, and attribution checks."""

import argparse
import json
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from integrity_guard import IntegrityError, verify_integrity


QUESTIONS = [
    "اكتب دالة Python تتحقق من توازن الأقواس في نص طويل، واشرح تعقيد الزمن والذاكرة.",
    "حلل منطقياً العبارة: إذا كان كل المهندسين قراء، وبعض القراء شعراء، فهل يلزم أن بعض المهندسين شعراء؟ وضح.",
    "اشرح الفرق بين deadlock وrace condition مع مثال صغير وكيفية تجنبهما.",
    "لدي مصفوفة من مليون رقم؛ اقترح طريقة لحساب الوسيط بذاكرة محدودة واذكر حدود الدقة.",
    "اكتب استعلام SQL يعرض أعلى ثلاث فئات حسب متوسط قيمة الطلب، مع استبعاد الفئات التي لديها أقل من خمسة طلبات.",
    "اشرح بالعربية كيف يعمل backpressure في نظام بث، وما الذي يحدث إذا كانت سرعة المنتج أعلى من المستهلك.",
    "Given a directed graph, describe an algorithm to detect whether it contains a cycle and state its complexity.",
    "قارن بين mmap وقراءة الملف كاملة إلى الذاكرة، واذكر متى قد يزيد mmap من ضغط الذاكرة.",
    "راجع هذا الشرط المنطقي: (x > 5 and y < 3) or (x > 5 and z == 0). هل يمكن تبسيطه؟ اشرح التكافؤ.",
    "اكتب خطة اختبار عربية لواجهة API تتعامل مع انتهاء المهلة، والطلبات المتزامنة، وإعادة المحاولة بعد 429.",
]


class APIError(RuntimeError):
    def __init__(self, status, payload, headers=None):
        super().__init__(payload.get("error", f"HTTP {status}"))
        self.status = status
        self.payload = payload
        self.headers = headers or {}


def request_json(url, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8")), dict(response.headers)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            response_payload = json.loads(body)
        except json.JSONDecodeError:
            response_payload = {"error": body or str(exc)}
        raise APIError(exc.code, response_payload, dict(exc.headers)) from exc


class HealthProbe:
    def __init__(self, base_url):
        self.url = base_url.rstrip("/") + "/health"
        self.stop_event = threading.Event()
        self.failures = []
        self.latencies = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                status, payload, _ = request_json(self.url, timeout=5)
                if status != 200 or not payload.get("ok"):
                    self.failures.append(f"unexpected health response: {payload}")
                else:
                    self.latencies.append(time.monotonic() - started)
            except Exception as exc:
                self.failures.append(str(exc))
            self.stop_event.wait(1.0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=6)


def test_attribution_tamper(project_root: Path) -> bool:
    verify_integrity(project_root)
    with tempfile.TemporaryDirectory(prefix="pshe-integrity-") as directory:
        fixture = Path(directory)
        shutil.copyfile(project_root / "AUTHORS.md", fixture / "AUTHORS.md")
        shutil.copyfile(project_root / "README.md", fixture / "README.md")
        shutil.copyfile(project_root / "pshe_studio.py", fixture / "pshe_studio.py")
        authors_path = fixture / "AUTHORS.md"
        authors_path.write_text(
            authors_path.read_text(encoding="utf-8").replace(
                "Mohammed Hussam Al-Azzam", "Modified Author"
            ),
            encoding="utf-8",
        )
        try:
            verify_integrity(fixture)
        except IntegrityError:
            return True
        return False


def wait_for_cooldown(base_url: str, fallback_seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, fallback_seconds) + 1.0
    while True:
        _, state, _ = request_json(base_url.rstrip("/") + "/api/stability")
        remaining = float(state["cooldown_remaining_seconds"])
        if remaining <= 0.05:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("server cooldown did not expire within the expected window")
        time.sleep(min(2.0, remaining + 0.15))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--model-path")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--memory-tolerance-mb", type=int, default=128)
    args = parser.parse_args()
    if args.iterations < 1 or args.iterations > len(QUESTIONS):
        parser.error(f"--iterations must be between 1 and {len(QUESTIONS)}")
    if not 1 <= args.max_new_tokens <= 64:
        parser.error("--max-new-tokens must be between 1 and 64")
    if args.memory_tolerance_mb < 0:
        parser.error("--memory-tolerance-mb cannot be negative")

    base_url = args.base_url.rstrip("/")
    baseline_rss = 0.0
    tolerance_gb = args.memory_tolerance_mb / 1024
    results = []
    cooldown_checks = []
    memory_checks = []
    run_errors = []
    health = None
    try:
        if args.model_path:
            request_json(
                base_url + "/api/initialize",
                {"model_path": args.model_path},
                timeout=600,
            )
        _, baseline_state, _ = request_json(base_url + "/api/stability")
        baseline_rss = float(baseline_state["process_rss_gb"])
        with HealthProbe(base_url) as health:
            for index, question in enumerate(QUESTIONS[:args.iterations]):
                started = time.monotonic()
                _, response, _ = request_json(
                    base_url + "/api/chat",
                    {"messages": [{"role": "user", "content": question}],
                     "max_new_tokens": args.max_new_tokens},
                    timeout=INFERENCE_TIMEOUT_SECONDS + 30,
                )
                elapsed = time.monotonic() - started
                results.append({
                    "question": index + 1,
                    "response_chars": len(response.get("answer", "")),
                    "request_seconds": round(elapsed, 2),
                })

                if index + 1 < args.iterations:
                    try:
                        request_json(
                            base_url + "/api/chat",
                            {"messages": [{"role": "user", "content": "early retry"}],
                             "max_new_tokens": 1},
                            timeout=10,
                        )
                    except APIError as exc:
                        passed = exc.status == 429 and "remaining_seconds" in exc.payload
                        cooldown_checks.append(passed)
                        if not passed:
                            raise
                        retry_after = float(exc.payload["remaining_seconds"])
                    else:
                        cooldown_checks.append(False)
                        run_errors.append("API accepted a request during cooldown")
                        retry_after = float(response.get("cooldown_seconds", 20))
                        wait_for_cooldown(base_url, retry_after)
                        break
                    wait_for_cooldown(base_url, retry_after)
                else:
                    wait_for_cooldown(
                        base_url, float(response.get("cooldown_seconds", 20))
                    )

                _, state, _ = request_json(base_url + "/api/stability")
                rss = float(state["process_rss_gb"])
                memory_checks.append({
                    "question": index + 1,
                    "rss_gb": rss,
                    "delta_mb": round((rss - baseline_rss) * 1024, 1),
                    "within_tolerance": rss <= baseline_rss + tolerance_gb,
                })
    except Exception as exc:
        run_errors.append(str(exc))

    try:
        attribution_tamper_rejected = test_attribution_tamper(Path(__file__).parent)
    except Exception as exc:
        attribution_tamper_rejected = False
        run_errors.append(f"attribution guard test: {exc}")
    responsiveness = (
        health is not None
        and not health.failures
        and (not health.latencies or max(health.latencies) < 5.0)
    )
    passed = (
        len(results) == args.iterations
        and all(cooldown_checks)
        and all(item["within_tolerance"] for item in memory_checks)
        and attribution_tamper_rejected
        and responsiveness
        and not run_errors
    )
    report = {
        "certification": "PASS" if passed else "FAIL",
        "questions_completed": len(results),
        "cooldown_seconds": 20,
        "cooldown_checks_passed": sum(cooldown_checks),
        "rss_baseline_gb": baseline_rss,
        "rss_tolerance_mb": args.memory_tolerance_mb,
        "memory_checks": memory_checks,
        "attribution_tamper_rejected": attribution_tamper_rejected,
        "health_probe_responsive": responsiveness,
        "health_probe_max_latency_seconds": (
            round(max(health.latencies), 3) if health.latencies else None
        ),
        "health_probe_failures": health.failures,
        "run_errors": run_errors,
        "question_results": results,
        "memory_note": (
            "RSS-within-tolerance is not proof of zero leak or secure RAM erasure; "
            "Python, native runtimes, the OS allocator, and file cache can retain pages."
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


INFERENCE_TIMEOUT_SECONDS = 300


if __name__ == "__main__":
    raise SystemExit(main())
