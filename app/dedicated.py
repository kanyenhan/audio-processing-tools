"""Dedicated-window auto-stop (``WHISPER_LIVE_DEDICATED=1``).

When started via the start scripts, the app runs in a dedicated terminal
window together with its own dedicated browser window.  The page keeps a
websocket open for its whole lifetime (and reconnects within ~2 s on a
reload), so "no browser connection left" is a reliable signal that the
browser window was closed: stop the app so the terminal window closes too.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal

log = logging.getLogger("whisper-live")

#: How long to wait after the last disconnect before quitting.  The browser
#: client reconnects after 2 s, so a page reload or transient blip is
#: cancelled out; a genuinely closed window has nothing coming back.
BROWSER_CLOSE_GRACE_S = 5.0


class BrowserCloseWatcher:
    """Counts browser connections and, in dedicated mode, SIGTERMs the
    process a few seconds after the last one drops."""

    def __init__(self, enabled: bool, grace_s: float = BROWSER_CLOSE_GRACE_S) -> None:
        self._enabled = enabled
        self._grace_s = grace_s
        self._conns = 0
        self._shutting_down = False
        self._task: asyncio.Task | None = None

    def note_connected(self) -> None:
        """A browser websocket opened."""
        self._conns += 1

    def note_disconnected(self) -> None:
        """A browser websocket ended.  In dedicated mode, arm the
        quit-on-idle watcher when this was the last connection; the watcher
        re-checks the connection count when the grace period expires, so a
        reconnect within the window (page reload, quick reopen) aborts it."""
        self._conns -= 1
        if not self._enabled or self._shutting_down or self._conns > 0:
            self._cancel()
            return
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._quit_after_grace())

    def request_shutdown(self) -> None:
        """A deliberate stop (the Quit button) is in progress: the
        shutdown-triggered disconnects must not re-arm the close watcher."""
        self._shutting_down = True
        self._cancel()

    def _cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    async def _quit_after_grace(self) -> None:
        await asyncio.sleep(self._grace_s)
        if self._shutting_down or self._conns > 0:
            return
        log.info(
            "Browser window closed (no connections after %.0fs grace) — "
            "stopping the app; the dedicated terminal window will close",
            self._grace_s,
        )
        self._shutting_down = True
        # uvicorn's SIGTERM handler runs on the event loop (add_signal_handler),
        # so sending the signal from this task is safe and triggers the same
        # graceful shutdown as the Quit button / Ctrl-C.
        os.kill(os.getpid(), signal.SIGTERM)
