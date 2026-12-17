"""Whisper Live Transcriber — FastAPI app package.

Module layout:
  app.transcriber   in-process Whisper backend (model cache, VAD options)
  app.live_buffer   speech segmentation of streamed PCM16 audio
  app.session       per-browser session: live loop + file-mode pipeline
  app.file_audio    audio-file decoding + upload bookkeeping
  app.dedicated     dedicated-window auto-stop (quit when the browser closes)
  app.llm           LLM post-processing proxy helpers (advanced panel)
  app.main          FastAPI entry point (routes + websocket endpoint)
"""

__version__ = "0.1.0"
