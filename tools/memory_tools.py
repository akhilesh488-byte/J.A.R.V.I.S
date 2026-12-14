import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import memory


def remember_note(note: str) -> str:
    try:
        from core import object_memory
        object_memory.maybe_extract_from_note(note)
    except Exception:
        pass
    return memory.append_note(note)
