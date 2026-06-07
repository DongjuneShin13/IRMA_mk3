"""
로컬 PC 전용 웹 서버 (외부 네트워크에 바인딩하지 않음).

  cd IRMA_mk3/IRMA_mk2
  python3 -m web

브라우저: http://127.0.0.1:8080

  다른 기기에서 접속: IRMA_HOST=0.0.0.0 python3 -m web
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
os.environ.setdefault("IRMA_QUIET_INNER", "1")

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    host = (os.environ.get("IRMA_HOST") or os.environ.get("HOST") or "127.0.0.1").strip()
    print(
        f"\n  IRMA 웹: http://127.0.0.1:{port}/  (바인딩: {host})\n",
        flush=True,
    )
    if host == "0.0.0.0":
        print(
            "  다른 기기: 이 Mac의 IP로 http://<로컬IP>:{port}/ 접속\n".format(port=port),
            flush=True,
        )
    uvicorn.run(
        "web.app:app",
        host=host,
        port=port,
        reload=True,
    )
