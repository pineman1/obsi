"""사용: python -m dtwin.web [--port 8000] [--open] [--config config.yaml]"""
import argparse
import os
import threading
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="Digital Twin 웹 화면")
    ap.add_argument("--host", default="127.0.0.1", help="기본은 이 컴퓨터에서만 접속 가능")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--open", action="store_true", help="실행 후 브라우저 열기")
    a = ap.parse_args()
    os.environ["DTWIN_CONFIG"] = a.config
    url = f"http://{a.host}:{a.port}"
    print(f"Digital Twin 웹 화면: {url}  (종료: Ctrl+C)")
    if a.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run("dtwin.web.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
