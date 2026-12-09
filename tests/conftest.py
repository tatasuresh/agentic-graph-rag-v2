import os
os.environ.setdefault("SKIP_BUILD_MANIFEST", "1")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for k, v in {"GEMINI_API_KEY": "x", "GEMINI_CHAT_MODEL": "fake-chat", "GEMINI_EMBED_MODEL": "fake-embed", "GEMINI_EMBED_DIM": "4",
             "PRICE_IN_PER_M": "0.30", "PRICE_OUT_PER_M": "2.50", "TG_HOST": "http://fake"}.items():
    os.environ[k] = v
