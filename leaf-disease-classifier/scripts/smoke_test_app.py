"""End-to-end check of the web demo: start app.py headless, send it a real
photo and an empty request through gradio_client, then shut it down.

    python scripts/smoke_test_app.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:7860/"


def main():
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    os.environ.update(NO_PROXY=env["NO_PROXY"], no_proxy=env["no_proxy"])
    proc = subprocess.Popen([sys.executable, str(HERE / "app.py")], cwd="/", env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:  # wait until the server says it is up
            print("app:", line.rstrip())
            if "Running on" in line:
                break
        else:
            raise SystemExit("app.py exited before starting")
        from gradio_client import Client, handle_file

        client = Client(URL, verbose=False)
        label, knn, report = client.predict(handle_file(str(HERE / "samples/late_blight.jpg")),
                                    api_name="/diagnose")
        print("late_blight.jpg -> CNN:", label["label"], "| kNN:", knn)
        assert label["label"] == "late_blight", label
        assert len(label["confidences"]) == 3
        assert "<iframe" in report and "dir=&quot;rtl&quot;" in report, report[:200]
        print("farmer report:", len(report), "characters of HTML")

        try:
            client.predict(None, api_name="/diagnose")
            raise AssertionError("empty input should be rejected")
        except Exception as e:  # gradio_client raises AppError for gr.Error
            assert "Upload a photo" in str(e), e
            print("empty input -> friendly error:", str(e).splitlines()[0])
        print("OK")
    finally:
        proc.terminate()
        time.sleep(1)
        proc.kill()


if __name__ == "__main__":
    main()
