"""Register a PD prefill request's DP rank with the bootstrap server as soon as the DP controller dispatches it
(SGLANG_PREFILL_EARLY_DP_REGISTER=1).

Without it the rank registers in the KV sender, which is created when the rank's scheduler loop picks the request up,
i.e. after the forward step in flight on that rank; the decode cannot resolve the rank and complete the handshake
before then, so the request's bootstrap waits one more step. The posts run on a background thread; the KV sender's
later registration writes the same mapping."""
from __future__ import annotations

import logging
import os
import queue
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class EarlyDpRegister:
    def __init__(self, bootstrap_port: int):
        import requests

        self.port = bootstrap_port
        self.session = requests.Session()
        self.q: "queue.Queue" = queue.Queue()
        threading.Thread(target=self._run, name="early-dp-register", daemon=True).start()

    def put(self, req, rank: int) -> None:
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

        room = getattr(req, "bootstrap_room", None)
        host = getattr(req, "bootstrap_host", None)
        if room is None or host is None or host == FAKE_BOOTSTRAP_HOST:
            return
        self.q.put((f"http://{host}:{self.port}/register_dp_rank", room, rank))

    def _run(self) -> None:
        while True:
            url, room, rank = self.q.get()
            try:
                self.session.post(url, json={"bootstrap_room": room, "dp_rank": rank}, timeout=2)
            except Exception as e:
                logger.warning(f"early dp rank register failed for room {room}: {e}")


def make(server_args) -> Optional[EarlyDpRegister]:
    if os.environ.get("SGLANG_PREFILL_EARLY_DP_REGISTER") != "1":
        return None
    if getattr(server_args, "disaggregation_mode", "null") != "prefill":
        return None
    return EarlyDpRegister(server_args.disaggregation_bootstrap_port)
