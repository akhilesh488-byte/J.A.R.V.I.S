import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import memory


def remember_note(note: str) -> str:
    """
    Single source of truth for memory writes:
    - Object location facts go ONLY to data/object_locations.json.
    - General notes go ONLY to data/notes.md.
    """
    try:
        from core import object_memory
        obj_reply = object_memory.maybe_extract_from_note(note)
        if obj_reply is not None:
            return obj_reply
    except Exception:
        pass
    return memory.append_note(note)


def save_object_location(obj: str, location: str) -> str:
    from core import object_memory
    return object_memory.save_object_location(obj, location)


def find_object_location(query_obj: str) -> str:
    from core import object_memory
    return object_memory.find_object_location(query_obj)
