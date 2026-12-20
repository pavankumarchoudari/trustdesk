import sys


def use_utf8_output() -> None:
    """Print ₹, ✅ and emoji safely everywhere.

    On Windows, output sent to a pipe or file uses the old cp1252 encoding, which can't
    encode these characters and crashes the script. Called at the start of every CLI.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
