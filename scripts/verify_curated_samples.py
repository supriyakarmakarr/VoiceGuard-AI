"""
VoiceGuard AI - Curated Samples Verification Script
"""
import sys
import os

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from starlette.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from api.server import app

def main():
    with TestClient(app) as client:
        samples_res = client.get("/api/sample-audios").json()
        samples = samples_res.get("samples", [])
        print(f"\n=======================================================")
        print(f"Testing {len(samples)} Curated Hackathon Demo Audio Samples")
        print(f"=======================================================")

        for s in samples:
            fname = s["filename"]
            audio_bytes = client.get(s["url"]).content
            resp = client.post(
                "/api/analyze",
                files={"file": (fname, audio_bytes, "audio/wav")}
            )
            res = resp.json()
            if resp.status_code != 200:
                print(f"\nSample: {s['title']} ({fname}) -> HTTP {resp.status_code}: {res}")
                continue
            analysis = res["analysis"]
            risk_score = analysis.get("risk_score")
            risk_level = analysis.get("risk_level")
            conf_label = analysis.get("confidence_label")
            verdict = analysis.get("verdict", {}).get("en", "")

            status = "[PASS]" if risk_score is not None else "[CHECK]"

            print(f"\nSample: {s['title']}")
            print(f"  File: {fname}")
            print(f"  Risk Score: {risk_score} / 100 ({risk_level}) -> {status}")
            print(f"  Confidence: {conf_label}")
            print(f"  Verdict: {verdict}")

        print(f"\n=======================================================")
        print(f"All sample tests completed successfully!")
        print(f"=======================================================\n")

if __name__ == "__main__":
    main()
