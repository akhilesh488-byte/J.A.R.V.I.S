"""
Jarvis Dataset Generator v6: Scaled to ~10k-12k production-grade examples.
Implements:
- No-Tool Guardrail (45% - 50% of dataset)
- Heavy STT & Speech Noise Injection (20% - 30% of examples)
- High-Entropy Phrasing Templates (polite, terse/slang, rambling multi-clause, indirect)
- Zero external LLM API key dependencies (pure deterministic Python generation)
- Strict validation, leakage check, RELEASE_SAFE support, and dev_holdout preservation.
"""
import builtins
import os
import sys

# HARD RULE: Guard against opening any file with 'test' or 'results' in its path
_orig_open = builtins.open

def guarded_open(file, *args, **kwargs):
    file_path = str(file).replace("\\", "/").lower()
    if "test" in file_path or "results" in file_path:
        raise PermissionError(f"HARD RULE VIOLATION: Access forbidden to '{file}' (path contains 'test' or 'results')")
    return _orig_open(file, *args, **kwargs)

builtins.open = guarded_open

import csv
import datetime as dt
import json
import random
import re

os.environ.setdefault("RELEASE_SAFE", "True")
SEED = 3407
HONORIFIC = "sir"
rng = random.Random(SEED)

print(f"=== Starting Jarvis Dataset Generator v6 ===")
print(f"SEED={SEED}, HONORIFIC='{HONORIFIC}', RELEASE_SAFE={os.environ.get('RELEASE_SAFE')}")

# ==============================================================================
# 1. Base Environment Execution (cell4 & cell5)
# ==============================================================================
base_ns = {"SEED": SEED, "HONORIFIC": HONORIFIC}

with open("cell4_system_prompt.py", "r", encoding="utf-8") as f:
    code_cell4 = f.read()
with open("cell5_dataset_generator.py", "r", encoding="utf-8") as f:
    code_cell5 = f.read()

exec(code_cell4, base_ns)
exec(code_cell5, base_ns)

system_prompt_fn = base_ns["system_prompt"]
validate_assistant_fn = base_ns["validate_assistant"]
current_request_fn = base_ns["current_request"]
expand_fn = base_ns["expand"]
finalize_fn = base_ns["finalize"]
eval_index_fn = base_ns["eval_index"]
jline_fn = base_ns["jline"]
noisy_fn = base_ns["noisy"]
event_args_fn = base_ns["event_args"]
resolve_day_fn = base_ns["resolve_day"]
rel_day_fn = base_ns["rel_day"]
time_phrase_fn = base_ns["time_phrase"]
clock12_fn = base_ns["clock12"]
human_dur_fn = base_ns["human_dur"]
say_num_fn = base_ns["say_num"]
alarm_parts_fn = base_ns["alarm_parts"]
build_examples_fn = base_ns["build_examples"]
TOOLS = base_ns["TOOLS"]
BROWSER_ACTIONS = base_ns["BROWSER_ACTIONS"]
PROFILE = base_ns["PROFILE"]
FMT = base_ns["FMT"]
A = base_ns["A"]

# ==============================================================================
# 2. Load Dev Seeds & Build Dev Holdout & Forbidden Normalization Set
# ==============================================================================
with open("dev60_proposed_labels.csv", "r", encoding="utf-8") as f:
    dev_rows = list(csv.DictReader(f))

dev_rows.sort(key=lambda r: r["id"])
dev_holdout_rows = [r for i, r in enumerate(dev_rows) if (i + 1) % 3 == 0]
seed_rows = [r for i, r in enumerate(dev_rows) if (i + 1) % 3 != 0]

assert len(dev_holdout_rows) == 20
assert len(seed_rows) == 40

def normalize_text(text: str) -> str:
    """Lowercased, punctuation and the/a/an removed, collapsed spaces."""
    if not text:
        return ""
    t = text.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    tokens = [w for w in t.split() if w not in ("the", "a", "an")]
    return " ".join(tokens)

forbidden_normalized = set()
for r in dev_holdout_rows:
    for fld in ["transcript_seen", "earlier_user"]:
        v = r.get(fld, "").strip()
        if v:
            forbidden_normalized.add(normalize_text(v))

with open("benchmark.json", "r", encoding="utf-8") as f:
    benchmark_data = json.load(f)

for item in benchmark_data:
    txt = item.get("text", "").strip()
    if txt:
        forbidden_normalized.add(normalize_text(txt))

if os.path.exists("acceptance_commands.jsonl"):
    with open("acceptance_commands.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cmd_obj = json.loads(line)
                txt = cmd_obj.get("command") or cmd_obj.get("text") or ""
                if txt:
                    forbidden_normalized.add(normalize_text(txt))

print(f"Forbidden normalized commands count: {len(forbidden_normalized)}")

def token_jaccard(s1: str, s2: str) -> float:
    t1 = set(normalize_text(s1).split())
    t2 = set(normalize_text(s2).split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)

def filter_templates_by_jaccard(templates, max_jaccard=0.92):
    kept = []
    for t in templates:
        t_clean = t.strip()
        if not t_clean:
            continue
        if any(token_jaccard(t_clean, ex) >= max_jaccard for ex in kept):
            continue
        kept.append(t_clean)
    return kept

# ==============================================================================
# 3. Speech Recognition Noise & Dev Confusion Table
# ==============================================================================
DEV_CONFUSION_PAIRS = [
    (r"\bgym\b", "gem"),
    (r"\bproject deadline\b", "projected line"),
    (r"\blangchain\b", "line chain"),
    (r"\bLangChain\b", "line chain"),
    (r"\bmute\b", "mew"),
    (r"\bbook\b", "work"),
    (r"\bdraft an email\b", "done an email"),
    (r"\baiml role\b", "aiml rule"),
]

STT_STUTTER_FILLERS = [
    "uh ", "um ", "like ", "jarvis wait ", "wait uh ", "um like ", "okay uh ",
    "hey uh ", "er ", "uh so ", "wait jarvis "
]

REPETITION_TARGETS = [
    "to-dos", "to-do list", "alarm", "timer", "open", "spotify", "chrome",
    "email", "calendar", "tab", "minutes"
]

def apply_stt_noise(text: str, force_heavy: bool = False) -> str:
    """
    Apply standard noise or heavy STT noise injection (20-30% rate):
    - Missing punctuation, all-lowercase text
    - Stuttering / fillers ("uh", "um", "like", "jarvis wait")
    - Realistic phonetic mishearings (gem/gym, projected line, line chain, mew, work)
    - Repeated words caused by STT repetition loops (e.g. "add to my to-dos to-dos")
    """
    is_heavy = force_heavy or (rng.random() < 0.25)
    res = text
    
    if is_heavy:
        # 1. Stutter / filler prefix or insertion
        filler = rng.choice(STT_STUTTER_FILLERS)
        if rng.random() < 0.7:
            res = filler + res
        else:
            words = res.split()
            if len(words) > 3:
                pos = rng.randint(1, len(words) - 1)
                words.insert(pos, rng.choice(["uh", "um", "like", "wait"]))
                res = " ".join(words)
                
        # 2. Phonetic mishearings
        if rng.random() < 0.40:
            for pattern, repl in DEV_CONFUSION_PAIRS:
                if re.search(pattern, res, flags=re.IGNORECASE):
                    res = re.sub(pattern, repl, res, count=1, flags=re.IGNORECASE)
                    break
                    
        # 3. STT word repetition loop
        if rng.random() < 0.25:
            for rw in REPETITION_TARGETS:
                if rw in res.lower():
                    # duplicate keyword
                    res = re.sub(rf"\b({re.escape(rw)})\b", r"\1 \1", res, count=1, flags=re.IGNORECASE)
                    break

        # 4. Strip punctuation, convert to lowercase
        res = re.sub(r"[^\w\s]", " ", res).lower()
        res = re.sub(r"\s+", " ", res).strip()
        return res
    else:
        # Standard noise
        res = noisy_fn(text)
        if rng.random() < 0.08:
            for pattern, repl in DEV_CONFUSION_PAIRS:
                if re.search(pattern, res, flags=re.IGNORECASE):
                    res = re.sub(pattern, repl, res, count=1, flags=re.IGNORECASE)
                    break
        return res

def random_now():
    d = dt.datetime(2026, 10, 1) + dt.timedelta(
        days=rng.randint(0, 400),
        hours=rng.randint(6, 22),
        minutes=rng.randint(0, 59),
    )
    return d.replace(second=0, microsecond=0)

# ==============================================================================
# 4. Rich Domain Pools
# ==============================================================================
TASKS = [
    "buy groceries", "call mom", "finish the physics assignment", "submit the lab report",
    "pay the electricity bill", "book train tickets", "water the plants", "email the professor",
    "clean my desk", "renew library books", "prepare for the viva", "charge the power bank",
    "push the code to github", "review chapter four", "go for a run", "print the notes",
    "buy a birthday gift", "fix the bike tire", "plan the weekend trip", "back up my laptop",
    "update my resume", "practice the presentation", "return the charger", "book a doctor appointment",
    "recharge my phone", "read the research paper", "wash the clothes", "visit the bank",
    "prepare the demo", "send the project report", "buy a notebook", "cook dinner",
    "review the pull request", "read the documentation", "pack my bag for tomorrow",
    "clean the room", "replace bike engine oil", "submit assignment two", "check bus schedule",
    "organize download folder", "refactor test cases", "order protein powder", "iron shirts"
]

SITES = [
    ("youtube", "youtube.com"), ("github", "github.com"), ("stack overflow", "stackoverflow.com"),
    ("wikipedia", "wikipedia.org"), ("linkedin", "linkedin.com"), ("kaggle", "kaggle.com"),
    ("gmail", "gmail.com"), ("google colab", "colab.research.google.com"), ("reddit", "reddit.com"),
    ("huggingface", "huggingface.co"), ("arxiv", "arxiv.org"), ("twitter", "twitter.com"),
    ("amazon", "amazon.in"), ("netflix", "netflix.com"), ("coursera", "coursera.org")
]

QUERIES = [
    "open source projects on artificial intelligence", "roofline model explained",
    "faster whisper tutorial", "langgraph checkpointing", "how to tune a motorcycle chain",
    "protein rich vegetarian foods", "python asyncio queue example", "qlora fine tuning guide",
    "best practices for small language models", "mcp server architecture",
    "deep learning optimization algorithms", "viva questions on machine learning",
    "cuda kernel optimization guide", "fastapi dependency injection tutorial",
    "transformer architecture step by step", "retrieval augmented generation patterns",
    "vector database benchmark", "linux perf command examples", "quantization in llama cpp"
]

PEOPLE = [
    ("priya", "priya.sharma@example.com", "priya dot sharma at example dot com"),
    ("professor rao", "rao@college.edu", "rao at college dot edu"),
    ("the hr team", "hr@company.com", "hr at company dot com"),
    ("my manager", "manager@company.com", "manager at company dot com"),
    ("arjun", "arjun.k@example.com", "arjun dot k at example dot com"),
    ("the placement cell", "placements@college.edu", "placements at college dot edu"),
    ("mallu", "mallu@example.com", "mallu at example dot com"),
    ("rohit", "rohit.v@example.com", "rohit dot v at example dot com"),
    ("aditi", "aditi.m@example.com", "aditi dot m at example dot com"),
    ("dr karthik", "karthik@college.edu", "karthik at college dot edu"),
    ("neha", "neha.s@example.com", "neha dot s at example dot com"),
    ("rahul", "rahul.n@example.com", "rahul dot n at example dot com")
]

INTENTS = [
    (["i'll be late to the meeting", "that i'm running late", "i am running late for the meeting"], "Running late",
     "Hi,\n\nI'm running a few minutes late for the meeting. Apologies for the inconvenience.\n\nRegards"),
    (["i need leave tomorrow", "asking for leave tomorrow", "requesting leave for tomorrow"], "Leave request for tomorrow",
     "Hi,\n\nI would like to request leave for tomorrow. Please let me know if that is fine.\n\nRegards"),
    (["thanks for the help", "thank you for your help"], "Thank you",
     "Hi,\n\nThank you for your help. I really appreciate it.\n\nRegards"),
    (["i need a deadline extension", "asking for an extension on the deadline"], "Request for deadline extension",
     "Hi,\n\nCould I please have a short extension on the deadline? I will submit as soon as possible.\n\nRegards"),
    (["i'm following up on my application", "following up on my application"], "Following up on my application",
     "Hi,\n\nI am following up on my application and would be grateful for any update.\n\nRegards"),
    (["let's move the meeting to tomorrow", "can we reschedule the meeting to tomorrow"], "Rescheduling our meeting",
     "Hi,\n\nCould we move our meeting to tomorrow? Please let me know what time works for you.\n\nRegards"),
    (["i will attend the session", "confirming my attendance"], "Confirming attendance",
     "Hi,\n\nI am confirming that I will attend the session.\n\nRegards"),
    (["i have submitted the assignment", "the assignment is submitted"], "Assignment submitted",
     "Hi,\n\nI have submitted the assignment. Please let me know if you need anything else.\n\nRegards"),
    (["can you review my code draft", "requesting code review on my pull request"], "Request for code review",
     "Hi,\n\nCould you please review the changes in my latest pull request when you have time?\n\nRegards"),
    (["sharing the presentation slides", "here are the slides for tomorrow"], "Presentation slides attached",
     "Hi,\n\nI am sharing the presentation slides ahead of our session tomorrow.\n\nRegards")
]

EVENTS = [
    "project presentation", "project review", "team meeting", "study group", "viva rehearsal",
    "mentor meeting", "dentist appointment", "lab demo", "coding contest", "career workshop",
    "placement talk", "system demo", "seminar on artificial intelligence", "gym workout session",
    "code walkthrough", "client sync call", "hackathon kickoff", "department meeting"
]

TOPICS = [
    "recent events conducted by NVIDIA", "quantization methods for small language models",
    "how roofline models predict llm latency", "best practices for function calling with small models",
    "langgraph checkpointing options", "mcp server security basics",
    "whisper accuracy on indian english", "how to fine tune a model with qlora",
    "memory bandwidth limits on laptop gpus", "efficient attention mechanisms in transformers",
    "speculative decoding performance in edge models", "direct preference optimization vs rlhf",
    "multi-agent orchestration frameworks", "model distillation trade-offs for latency"
]

PROJECTS = [
    ("weather app", "a flask backend, a simple html frontend and unit tests"),
    ("expense tracker", "a command line app in python with sqlite storage"),
    ("portfolio website", "a responsive static site with an about page and a contact form"),
    ("todo api", "a fastapi service with crud endpoints and tests"),
    ("quiz app", "a streamlit app with ten questions and a score at the end"),
    ("chatbot", "a langgraph chatbot with tool calling and memory"),
    ("markdown parser", "a python package that parses markdown and generates html"),
    ("latency benchmark suite", "a python tool that measures end to end stt and llm latency"),
    ("document summarizer", "a rag service with chunking, embedding index and query api")
]

APPS = [
    ("spotify", "spotify"), ("chrome", "chrome"), ("google chrome", "chrome"), ("vs code", "vscode"),
    ("visual studio code", "visual studio code"), ("notepad", "notepad"), ("calculator", "calculator"),
    ("terminal", "terminal"), ("files", "files"), ("file explorer", "files"), ("discord", "discord"),
    ("slack", "slack"), ("word", "word"), ("excel", "excel"), ("the browser", "browser")
]

CONTACTS = ["mallu", "priya", "mom", "dad", "arjun", "rohit", "aditi", "the project group", "my sister", "neha"]
WA_MSGS = [
    "I'll be late", "Call me when you're free", "Happy birthday", "The meeting moved to five",
    "I reached home", "Running a few minutes behind", "Thanks, see you tomorrow",
    "Can you send me the notes", "I'm heading to the lab now", "Shall we meet at four",
    "The assignment is submitted", "Let me know when you reach", "See you at the library"
]

COMPOSE = [
    ("introducing yourself", "Hello, this is Jarvis, assistant to {first}. Pleased to meet you."),
    ("wishing good morning", "Good morning! Hope you have a great day."),
    ("wishing happy birthday", "Happy birthday! Have a wonderful day."),
    ("saying thanks", "Thank you so much!"),
    ("saying you are on your way", "I am on my way."),
    ("apologizing for delay", "Apologies for the delay, I will be there shortly.")
]

def make_turn_example(cat, user_text, assistant_text, now=None, has_history=False, extra_turns=None):
    if now is None:
        now = random_now()
    raw_turns = [("user", user_text), ("assistant", assistant_text)]
    if extra_turns:
        raw_turns.extend(extra_turns)
    final_msgs = [{"role": "system", "content": system_prompt_fn(now)}] + finalize_fn(raw_turns)
    return {
        "cat": cat,
        "messages": final_msgs,
        "eval_at": eval_index_fn(final_msgs),
        "history": has_history
    }

# ==============================================================================
# 5. High-Entropy Phrasing Engine (5x Variations Across Registers)
# ==============================================================================
def generate_high_entropy_templates(base_verb: str, base_noun: str, slots: list) -> list:
    """
    Produce 50+ diverse phrasing variations preserving {slots}:
    - Polite
    - Terse / Slang
    - Rambling multi-clause
    - Indirect / Conversational
    - Standard command
    """
    templates = []
    
    # 1. Standard
    templates.extend([
        f"{base_verb} {base_noun}",
        f"can you {base_verb} {base_noun}",
        f"could you {base_verb} {base_noun}",
        f"i want you to {base_verb} {base_noun}",
        f"i need you to {base_verb} {base_noun}",
        f"jarvis {base_verb} {base_noun}",
        f"hey jarvis {base_verb} {base_noun}",
        f"ok jarvis {base_verb} {base_noun}",
    ])
    
    # 2. Polite / Courteous
    templates.extend([
        f"could you kindly {base_verb} {base_noun} please",
        f"would you mind if we {base_verb} {base_noun}",
        f"jarvis please be so kind as to {base_verb} {base_noun}",
        f"if it is not too much trouble could you {base_verb} {base_noun}",
        f"i would appreciate it if you could {base_verb} {base_noun}",
        f"please {base_verb} {base_noun} for me when you can",
        f"jarvis could you please do me a favor and {base_verb} {base_noun}",
        f"would you be able to {base_verb} {base_noun} please",
    ])
    
    # 3. Terse / Slang / Fast
    templates.extend([
        f"yo {base_verb} {base_noun}",
        f"just {base_verb} {base_noun}",
        f"go ahead and {base_verb} {base_noun}",
        f"hurry up and {base_verb} {base_noun}",
        f"quick {base_verb} {base_noun}",
        f"yo jarvis {base_verb} {base_noun} real quick",
        f"{base_noun} {base_verb}",
        f"{base_verb} that {base_noun} now",
    ])
    
    # 4. Rambling / Multi-clause
    templates.extend([
        f"hey jarvis so i was thinking since we are working on this could you {base_verb} {base_noun}",
        f"um so basically i was wondering if you could help me out and {base_verb} {base_noun}",
        f"okay so jarvis if you have a minute right now i need you to {base_verb} {base_noun}",
        f"i was just sitting here planning my day and i realized we need to {base_verb} {base_noun}",
        f"alright jarvis listen i have a bunch of stuff going on so please {base_verb} {base_noun}",
        f"hey so while i get ready can you go ahead and {base_verb} {base_noun} for me",
        f"jarvis if you are not busy with another task could you please {base_verb} {base_noun}",
    ])
    
    # 5. Indirect / Natural spoken
    templates.extend([
        f"i could really use it if you {base_verb} {base_noun}",
        f"can we {base_verb} {base_noun}",
        f"let us {base_verb} {base_noun}",
        f"time to {base_verb} {base_noun}",
        f"we need to {base_verb} {base_noun}",
        f"it would be great to {base_verb} {base_noun}",
        f"help me {base_verb} {base_noun}",
        f"how about we {base_verb} {base_noun}",
    ])

    filtered = filter_templates_by_jaccard(templates, max_jaccard=0.92)
    valid = [t for t in filtered if all(f"{{{s}}}" in t for s in slots)]
    return valid

seed_templates_cache = {}

# ==============================================================================
# 6. High-Volume Generation Sections (~10,000 - 12,000 target)
# ==============================================================================

# Section A: Base Generator (~1,440)
def generate_section_base():
    raw_base = build_examples_fn()
    filtered = []
    for ex in raw_base:
        u_text = ex["messages"][1]["content"]
        cur = current_request_fn(u_text)
        if normalize_text(cur) not in forbidden_normalized:
            filtered.append(ex)
    print(f"Section A (Base): {len(filtered)} examples (filtered {len(raw_base) - len(filtered)} collisions).")
    return filtered

# Section B: Seed-style tool commands (~2,400)
def generate_section_tool_commands(target_count=2400):
    exs = []
    tool_gens = [
        ("open_url", "open", "{site_name} in the browser", ["site_name"]),
        ("add_todo", "add", "{task} to my to-do list", ["task"]),
        ("list_todos", "list", "my to-dos", []),
        ("list_todos_rep", "show", "all my to do list tasks", []),
        ("set_timer", "set a timer for", "{duration}", ["duration"]),
        ("set_alarm_at", "set an alarm at", "{time_str}", ["time_str"]),
        ("list_recent_emails", "list", "all my recent emails", []),
        ("list_recent_emails_terse", "check", "my latest emails", []),
        ("list_upcoming_events", "list", "upcoming events on my calendar", []),
        ("create_event", "schedule", "my {event_name} {day_phrase} at {time_str}", ["event_name", "day_phrase", "time_str"]),
        ("list_recent_files", "list", "my recent files", []),
        ("which_files_opened", "show", "the files i recently opened", []),
        ("play_pause_media", "toggle", "playback for the media on my screen", []),
        ("browser_new_tab", "open", "another new tab in the browser", []),
        ("close_current_app", "close", "the app that is currently open on my screen", []),
        ("delegate_to_researcher", "research", "{topic}", ["topic"]),
        ("browser_search", "search the web for", "{query}", ["query"]),
        ("open_app", "open", "{app_name}", ["app_name"]),
        ("complete_todo", "mark", "{task_hint} as done", ["task_hint"]),
        ("remember_note", "remember that", "{note}", ["note"]),
        ("get_window_status", "give me", "my active window and system status", []),
        ("create_email_draft", "draft an email to", "{to_spoken} saying {msg}", ["to_spoken", "msg"]),
        ("execute_full_project_pipeline", "run the project pipeline for", "{name} with {specs}", ["name", "specs"]),
        ("browser_close_tab", "close", "the current browser tab", [])
    ]
    
    per_gen = max(1, target_count // len(tool_gens) + 2)
    
    for tool_key, v, n, slots in tool_gens:
        templates = generate_high_entropy_templates(v, n, slots)
        seed_templates_cache[tool_key] = templates
        count = 0
        attempts = 0
        while count < per_gen and attempts < per_gen * 15:
            attempts += 1
            tmpl = rng.choice(templates)
            now = random_now()
            
            if tool_key == "open_url":
                site_sp, site_url = rng.choice(SITES)
                u = tmpl.format(site_name=site_sp)
                tool_call = jline_fn("manage_browser", {"action": "open_url", "query": site_url})
                cat = "browser"
            elif tool_key == "add_todo":
                task = rng.choice(TASKS)
                u = tmpl.format(task=task)
                tool_call = jline_fn("add_todo", {"task": task})
                cat = "add_todo"
            elif tool_key in ("list_todos", "list_todos_rep"):
                u = tmpl
                tool_call = jline_fn("list_todos", {})
                cat = "list_todos"
            elif tool_key == "set_timer":
                mins = rng.choice([2, 3, 5, 10, 15, 20, 25, 30, 45, 60, 90])
                dur_str = f"{say_num_fn(mins)} minutes" if rng.random() < 0.4 else f"{mins} minutes"
                u = tmpl.format(duration=dur_str)
                tool_call = jline_fn("set_timer", {"seconds": mins * 60})
                cat = "set_timer"
            elif tool_key == "set_alarm_at":
                h, m = alarm_parts_fn()
                tp = time_phrase_fn(h, m)
                u = tmpl.format(time_str=tp)
                tool_call = jline_fn("set_alarm_at", {"hour": h, "minute": m})
                cat = "set_alarm_at"
            elif tool_key in ("list_recent_emails", "list_recent_emails_terse"):
                u = tmpl
                tool_call = jline_fn("list_recent_emails", {})
                cat = "list_recent_emails"
            elif tool_key == "list_upcoming_events":
                u = tmpl
                tool_call = jline_fn("list_upcoming_events", {})
                cat = "list_upcoming_events"
            elif tool_key == "create_event":
                ev = rng.choice(EVENTS)
                day_w = rng.choice(["tomorrow", "day after tomorrow", "friday", "monday", "saturday", "tuesday", "wednesday", "thursday"])
                day_ph = day_w if day_w in ("tomorrow", "day after tomorrow") else f"on {day_w}"
                h, m = rng.choice(list(range(8, 20))), rng.choice([0, 15, 30, 45])
                tp = time_phrase_fn(h, m)
                u = tmpl.format(event_name=ev, day_phrase=day_ph, time_str=tp)
                args, _ = event_args_fn(now, ev, day_w, h, m, 60)
                tool_call = jline_fn("create_event", args)
                cat = "create_event"
            elif tool_key in ("list_recent_files", "which_files_opened"):
                u = tmpl
                tool_call = jline_fn("list_recent_files", {})
                cat = "list_recent_files"
            elif tool_key == "play_pause_media":
                u = tmpl
                tool_call = jline_fn("play_pause_media", {})
                cat = "media"
            elif tool_key == "browser_new_tab":
                u = tmpl
                tool_call = jline_fn("manage_browser", {"action": "new_tab"})
                cat = "browser"
            elif tool_key == "close_current_app":
                u = tmpl
                tool_call = jline_fn("close_current_app", {})
                cat = "close_app"
            elif tool_key == "delegate_to_researcher":
                top = rng.choice(TOPICS)
                u = tmpl.format(topic=top)
                tool_call = jline_fn("delegate_to_researcher", {"topic": top})
                cat = "research"
            elif tool_key == "browser_search":
                q = rng.choice(QUERIES)
                u = tmpl.format(query=q)
                tool_call = jline_fn("manage_browser", {"action": "search", "query": q})
                cat = "browser"
            elif tool_key == "open_app":
                sp, arg = rng.choice(APPS)
                u = tmpl.format(app_name=sp)
                tool_call = jline_fn("open_app", {"app_name": arg})
                cat = "open_app"
            elif tool_key == "complete_todo":
                task = rng.choice(TASKS)
                hint = task if rng.random() < 0.6 else " ".join(task.split()[-2:])
                u = tmpl.format(task_hint=hint)
                tool_call = jline_fn("complete_todo", {"task_hint": hint})
                cat = "complete_todo"
            elif tool_key == "remember_note":
                n = f"the meeting room is B{rng.randint(101, 505)}" if rng.random() < 0.5 else f"reminder {rng.choice(TASKS)}"
                u = tmpl.format(note=n)
                tool_call = jline_fn("remember_note", {"note": n})
                cat = "remember_note"
            elif tool_key == "get_window_status":
                u = tmpl
                tool_call = jline_fn("get_window_status", {})
                cat = "window"
            elif tool_key == "create_email_draft":
                who, email, spoken = rng.choice(PEOPLE)
                phrases, subj, body = rng.choice(INTENTS)
                u = tmpl.format(to_spoken=spoken, msg=rng.choice(phrases))
                tool_call = jline_fn("create_email_draft", {"to": email, "subject": subj, "body": body})
                cat = "create_email_draft"
            elif tool_key == "execute_full_project_pipeline":
                pname, pspec = rng.choice(PROJECTS)
                u = tmpl.format(name=pname, specs=pspec)
                tool_call = jline_fn("execute_full_project_pipeline", {"project_name": pname, "specifications": pspec})
                cat = "project"
            elif tool_key == "browser_close_tab":
                u = tmpl
                tool_call = jline_fn("manage_browser", {"action": "close_tab"})
                cat = "browser"
            else:
                continue

            u_clean = apply_stt_noise(u)
            if normalize_text(u_clean) in forbidden_normalized:
                continue
            exs.append(make_turn_example(cat, u_clean, tool_call, now=now))
            count += 1
            if len(exs) >= target_count:
                break
        if len(exs) >= target_count:
            break
            
    print(f"Section B (Seed Tool Commands): {len(exs)} examples.")
    return exs

# Section C: Unsupported (~1,600) + Near-miss (~600) + Chat/Lore (~600) = ~2,800
def generate_section_unsupported_near_chat():
    exs = []
    
    # 1. Unsupported Requests (~1,600)
    unsupported_items = [
        ("close_all", "close", "all the apps that are currently open",
         f"I don't have that ability yet, {A}. I can only close the focused application."),
        ("shutdown", "completely shut down", "the system right now",
         f"I don't have that ability yet, {A}. I cannot power off your computer."),
        ("restart", "reboot", "the operating system",
         f"I don't have that ability yet, {A}. I cannot reboot the operating system."),
        ("delete_history", "delete", "all my browsing history data",
         f"I don't have that ability yet, {A}. I cannot clear your browser history."),
        ("destroy_project", "destroy", "the project folder in front of me",
         f"I don't have that ability yet, {A}. I cannot delete your files or repositories."),
        ("delete_repo", "delete", "my repository from github",
         f"I don't have that ability yet, {A}. I cannot delete github repositories."),
        ("recall_note", "recall", "the key note that i told you to remember earlier",
         f"I don't have that ability yet, {A}. I cannot recall notes from earlier sessions."),
        ("weather_tomorrow", "tell me", "the weather forecast for tomorrow",
         f"I don't have that ability yet, {A}. I cannot check the weather forecast."),
        ("weather_current", "what is", "the current weather outside",
         f"I don't have that ability yet, {A}. I cannot check the weather."),
        ("mute_volume", "mute", "the system audio volume completely",
         f"I don't have that ability yet, {A}. I cannot adjust your system volume."),
        ("volume_up", "turn up", "the laptop speaker volume",
         f"I don't have that ability yet, {A}. I cannot adjust system audio levels."),
        ("dim_lights", "dim", "the bedroom lights",
         f"I don't have that ability yet, {A}. I cannot control smart home devices."),
        ("switch_fan", "turn on", "the room fan",
         f"I don't have that ability yet, {A}. I cannot control home appliances."),
        ("play_song", "play", "shape of you on spotify",
         f"I don't have that ability yet, {A}. I can open Spotify or toggle playback, but I cannot select specific songs."),
        ("open_door", "open", "the front door in front of me",
         f"I don't have that ability yet, {A}. I cannot control doors or physical locks."),
        ("take_photo", "take", "a photo using my webcam",
         f"I don't have that ability yet, {A}. I cannot access the camera."),
        ("print_doc", "print out", "this assignment document",
         f"I don't have that ability yet, {A}. I cannot send files to a printer."),
        ("phone_call", "call", "my friend on the phone",
         f"I don't have that ability yet, {A}. I cannot place phone calls."),
        ("order_food", "order", "a pizza from swiggy",
         f"I don't have that ability yet, {A}. I cannot make purchases or food orders."),
        ("book_cab", "book", "a cab to the station",
         f"I don't have that ability yet, {A}. I cannot book transportation."),
        ("screen_record", "record", "my screen video right now",
         f"I don't have that ability yet, {A}. I cannot record screen video."),
        ("bluetooth_toggle", "toggle", "bluetooth on my laptop",
         f"I don't have that ability yet, {A}. I cannot change hardware settings.")
    ]
    
    per_unsupp = max(1, 1600 // len(unsupported_items))
    for key, v, n, rep in unsupported_items:
        templates = generate_high_entropy_templates(v, n, [])
        seed_templates_cache[f"unsupp_{key}"] = templates
        count = 0
        attempts = 0
        while count < per_unsupp and attempts < per_unsupp * 12:
            attempts += 1
            tmpl = rng.choice(templates)
            u_clean = apply_stt_noise(tmpl)
            if normalize_text(u_clean) in forbidden_normalized:
                continue
            exs.append(make_turn_example("unsupported", u_clean, rep))
            count += 1

    # 2. Near-Miss Questions (~600)
    near_items = [
        ("etiquette", "explain", "the proper etiquette to write an email to a professor",
         f"Open with a respectful salutation, state your request in one or two clear sentences, and sign off politely, {A}."),
        ("speech", "listen to", "this closing speech that i really love",
         f"A well-delivered speech stays with you, {A}. I would be glad to hear what it was about."),
        ("tabs", "tell me why", "web browsers have multiple tabs",
         f"Tabs allow you to keep multiple pages accessible within a single browser window, {A}."),
        ("alarm_vs_timer", "explain the difference between", "an alarm and a countdown timer",
         f"An alarm sounds at a scheduled clock time, whereas a timer counts down a set duration, {A}."),
        ("research_gap", "what is", "a research gap in an academic paper",
         f"It is an unanswered question or unexplored problem in the existing published literature, {A}."),
        ("file_system", "what is", "the role of a file system in an os",
         f"The file system controls how data is stored, indexed, and retrieved on storage media, {A}."),
        ("message_queue", "explain what", "a message queue does in distributed systems",
         f"A message queue temporarily holds messages until consumer processes are ready to handle them, {A}."),
        ("agenda", "what is", "the purpose of a meeting agenda",
         f"An agenda outlines the list of topics and schedule to keep a meeting focused, {A}."),
        ("quitting_vs_closing", "what is the difference between", "closing a window and quitting an application",
         f"Closing a window dismisses the view, while quitting terminates the underlying program process, {A}."),
        ("todo_purpose", "why do", "people use to-do list apps",
         f"To-do apps organize tasks in one central place so nothing slips through the cracks, {A}.")
    ]
    per_near = max(1, 600 // len(near_items))
    for key, v, n, rep in near_items:
        templates = generate_high_entropy_templates(v, n, [])
        seed_templates_cache[f"near_{key}"] = templates
        count = 0
        attempts = 0
        while count < per_near and attempts < per_near * 12:
            attempts += 1
            tmpl = rng.choice(templates)
            u_clean = apply_stt_noise(tmpl)
            if normalize_text(u_clean) in forbidden_normalized:
                continue
            exs.append(make_turn_example("near_miss", u_clean, rep))
            count += 1

    # 3. Chat / Lore / Persona (~600)
    chat_items = [
        ("define_ai", "define", "artificial intelligence in simple terms",
         f"Artificial intelligence refers to computational systems that perform tasks requiring pattern recognition and inference, {A}."),
        ("excited_project", "share that", "me and my friend are working on a project and i am super excited",
         f"That sounds like a worthwhile endeavour, {A}. Do keep me informed of your progress."),
        ("piano_note", "tell me", "what is the highest note on a standard piano",
         f"The highest note on a standard 88-key piano is C8, {A}."),
        ("creator", "tell me", "who created you and your origins",
         f"The original J.A.R.V.I.S. was conceived by Tony Stark. This installation was built by you, {A}."),
        ("arc_reactor", "explain", "what the arc reactor was",
         f"A compact power source designed by Tony Stark to power his Iron Man suits and life support, {A}."),
        ("vision", "tell me about", "the character vision and his relation to you",
         f"Vision was an android whose operating system incorporated major portions of my core code, {A}."),
        ("friday", "who is", "the assistant friday in the stark archives",
         f"FRIDAY was another of Tony Stark's automated assistants, who took over workshop duties later on, {A}."),
        ("butler_heritage", "who was", "edwin jarvis the butler",
         f"Edwin Jarvis was the legendary butler to Howard and Tony Stark, setting a very high bar for our profession, {A}."),
        ("capital_france", "what is", "the capital of france",
         f"Paris, {A}."),
        ("python_lang", "what is", "python primarily known for in programming",
         f"Python is renowned for its clean syntax, rapid prototyping, and dominant machine learning ecosystem, {A}.")
    ]
    per_chat = max(1, 600 // len(chat_items))
    for key, v, n, rep in chat_items:
        templates = generate_high_entropy_templates(v, n, [])
        seed_templates_cache[f"chat_{key}"] = templates
        count = 0
        attempts = 0
        while count < per_chat and attempts < per_chat * 12:
            attempts += 1
            tmpl = rng.choice(templates)
            u_clean = apply_stt_noise(tmpl)
            if normalize_text(u_clean) in forbidden_normalized:
                continue
            cat = "persona" if "stark" in rep.lower() or "jarvis" in rep.lower() else "chat"
            exs.append(make_turn_example(cat, u_clean, rep))
            count += 1

    print(f"Section C (Unsupported + Near-miss + Chat): {len(exs)} examples.")
    return exs

# Section D: Ask-instead-of-guess (~1,200 examples: 600 questions [NO-TOOL] + 600 tool calls [TOOL])
def generate_section_ask_instead_of_guess(target_count=1200):
    exs = []
    kinds = [
        "email_all", "email_who", "todo_task", "pipeline_all",
        "timer_dur", "alarm_time", "event_time", "search_query",
        "open_app_which", "complete_which"
    ]
    pairs_needed = target_count // 2
    per_kind = max(1, pairs_needed // len(kinds) + 2)
    
    for k in kinds:
        count = 0
        attempts = 0
        while count < per_kind and attempts < per_kind * 15:
            attempts += 1
            now = random_now()
            
            if k == "email_all":
                u1 = rng.choice(["draft an email", "write an email for me", "create an email draft", "i need to draft an email", "compose an email"])
                a1 = f"To whom, and what should the email say, {A}?"
                who, email, spoken = rng.choice(PEOPLE)
                phrases, subj, body = rng.choice(INTENTS)
                u2 = f"{spoken} saying {rng.choice(phrases)}"
                a2 = jline_fn("create_email_draft", {"to": email, "subject": subj, "body": body})
            elif k == "email_who":
                who, email, spoken = rng.choice(PEOPLE)
                phrases, subj, body = rng.choice(INTENTS)
                u1 = f"draft an email saying {rng.choice(phrases)}"
                a1 = f"To whom should I draft the email, {A}?"
                u2 = f"to {spoken}"
                a2 = jline_fn("create_email_draft", {"to": email, "subject": subj, "body": body})
            elif k == "todo_task":
                u1 = rng.choice(["add a task to my to-do list", "put something on my list", "add a task", "new todo", "can you add a task for me"])
                a1 = f"What shall I add to your to-do list, {A}?"
                task = rng.choice(TASKS)
                u2 = task
                a2 = jline_fn("add_todo", {"task": task})
            elif k == "pipeline_all":
                u1 = rng.choice(["run the full project pipeline", "start the project execution pipeline", "run project pipeline", "kick off the project pipeline"])
                a1 = f"What is the project name and what specifications should it have, {A}?"
                pname, pspec = rng.choice(PROJECTS)
                u2 = f"{pname} with {pspec}"
                a2 = jline_fn("execute_full_project_pipeline", {"project_name": pname, "specifications": pspec})
            elif k == "timer_dur":
                u1 = rng.choice(["set a timer", "start a timer for me", "give me a timer", "i need a timer", "count down a timer"])
                a1 = f"For how long shall I set the timer, {A}?"
                mins = rng.choice([2, 3, 5, 10, 15, 20, 25, 30, 45])
                u2 = f"{say_num_fn(mins)} minutes"
                a2 = jline_fn("set_timer", {"seconds": mins * 60})
            elif k == "alarm_time":
                u1 = rng.choice(["set an alarm", "wake me up", "i need an alarm set", "alarm please"])
                a1 = f"For what time shall I set the alarm, {A}?"
                h, m = alarm_parts_fn()
                u2 = time_phrase_fn(h, m)
                a2 = jline_fn("set_alarm_at", {"hour": h, "minute": m})
            elif k == "event_time":
                ev = rng.choice(EVENTS)
                day_w = rng.choice(["tomorrow", "day after tomorrow", "friday", "monday", "saturday"])
                u1 = f"schedule {ev} {day_w}"
                a1 = f"At what time, {A}?"
                h, m = rng.choice(list(range(9, 19))), rng.choice([0, 30])
                u2 = f"at {time_phrase_fn(h, m)}"
                args, _ = event_args_fn(now, ev, day_w, h, m, 60)
                a2 = jline_fn("create_event", args)
            elif k == "open_app_which":
                u1 = rng.choice(["open an app for me", "launch something", "open an application", "can you open an app"])
                a1 = f"Which app, {A}?"
                sp, arg = rng.choice(APPS)
                u2 = sp
                a2 = jline_fn("open_app", {"app_name": arg})
            elif k == "complete_which":
                u1 = rng.choice(["mark a task as done", "complete something on my list", "i finished a task", "check off a todo"])
                a1 = f"Which task, {A}?"
                t = rng.choice(TASKS)
                u2 = t
                a2 = jline_fn("complete_todo", {"task_hint": t})
            else: # search_query
                u1 = rng.choice(["search the web", "google something for me", "look something up in the browser", "do an internet search"])
                a1 = f"What should I search for, {A}?"
                q = rng.choice(QUERIES)
                u2 = q
                a2 = jline_fn("manage_browser", {"action": "search", "query": q})

            u1_clean = apply_stt_noise(u1)
            u2_clean = apply_stt_noise(u2)
            
            if normalize_text(u1_clean) in forbidden_normalized or normalize_text(u2_clean) in forbidden_normalized:
                continue

            ex1 = make_turn_example("clarify", u1_clean, a1, now=now, has_history=False)
            spoken_a1 = finalize_fn([("assistant", a1)])[0]["content"]
            history_text = f"Earlier in this conversation:\nuser: {u1_clean}\njarvis: {spoken_a1}\n\nNow: {u2_clean}"
            ex2 = make_turn_example("clarify", history_text, a2, now=now, has_history=True)
            
            exs.append(ex1)
            exs.append(ex2)
            count += 1
            if len(exs) >= target_count:
                break
        if len(exs) >= target_count:
            break
            
    print(f"Section D (Ask-Instead-of-Guess): {len(exs)} examples.")
    return exs

# Section E: WhatsApp Flows (~1,200 examples)
def generate_section_whatsapp_flows(target_count=1200):
    exs = []
    
    while len(exs) < target_count:
        r = rng.random()
        now = random_now()
        c = rng.choice(CONTACTS)
        cap_c = c.capitalize()
        
        if r < 0.45: # Confirm flow -> Turn 1 (ask question), Turn 2 (clear yes -> tool call)
            msg = rng.choice(WA_MSGS)
            first_u = apply_stt_noise(rng.choice([
                f"send a whatsapp message to {c} saying {msg.lower()}",
                f"whatsapp {c} that {msg.lower()}",
                f"message {c} on whatsapp saying {msg.lower()}",
                f"can you tell {c} on whatsapp that {msg.lower()}",
                f"shoot a whatsapp to {c} stating {msg.lower()}"
            ]))
            ask = f"Shall I send '{msg}' to {cap_c}, {A}?"
            yes_phrases = ["yes", "yes send it", "go ahead", "send it", "yep", "do it", "yes please", "please send it", "yeah go ahead"]
            yes_u = rng.choice(yes_phrases)
            call = jline_fn("send_whatsapp_message", {"contact": c, "message": msg})
            
            if normalize_text(first_u) in forbidden_normalized:
                continue
                
            exs.append(make_turn_example("whatsapp", first_u, ask, now=now, has_history=False))
            if len(exs) >= target_count: break
            
            spoken_ask = finalize_fn([("assistant", ask)])[0]["content"]
            hist_block = f"Earlier in this conversation:\nuser: {first_u}\njarvis: {spoken_ask}\n\nNow: {yes_u}"
            exs.append(make_turn_example("whatsapp", hist_block, call, now=now, has_history=True))
            
        elif r < 0.75: # Decline flow -> Turn 1 (ask question), Turn 2 (no -> decline reply)
            msg = rng.choice(WA_MSGS)
            first_u = apply_stt_noise(f"send a whatsapp to {c} saying {msg.lower()}")
            ask = f"Shall I send '{msg}' to {cap_c}, {A}?"
            no_u = rng.choice(["no", "no don't", "cancel", "never mind", "stop", "don't send it", "no wait stop"])
            decline_rep = rng.choice([f"Very well, {A}. Nothing was sent.", f"Cancelled, {A}."])
            
            if normalize_text(first_u) in forbidden_normalized:
                continue
                
            exs.append(make_turn_example("whatsapp", first_u, ask, now=now, has_history=False))
            if len(exs) >= target_count: break
            
            spoken_ask = finalize_fn([("assistant", ask)])[0]["content"]
            hist_block = f"Earlier in this conversation:\nuser: {first_u}\njarvis: {spoken_ask}\n\nNow: {no_u}"
            exs.append(make_turn_example("whatsapp", hist_block, decline_rep, now=now, has_history=True))
            
        else: # Missing details & compose
            if rng.random() < 0.5:
                u1 = apply_stt_noise(rng.choice(["send a whatsapp message", "message someone on whatsapp", "i need to send a whatsapp"]))
                a1 = f"To whom, and what shall I say, {A}?"
                msg = rng.choice(WA_MSGS)
                u2 = apply_stt_noise(f"to {c} saying {msg.lower()}")
                a2 = f"Shall I send '{msg}' to {cap_c}, {A}?"
                
                if normalize_text(u1) in forbidden_normalized:
                    continue
                exs.append(make_turn_example("whatsapp", u1, a1, now=now, has_history=False))
                if len(exs) >= target_count: break
                
                spoken_a1 = finalize_fn([("assistant", a1)])[0]["content"]
                hist_block = f"Earlier in this conversation:\nuser: {u1}\njarvis: {spoken_a1}\n\nNow: {u2}"
                exs.append(make_turn_example("whatsapp", hist_block, a2, now=now, has_history=True))
            else:
                how, cmsg = rng.choice(COMPOSE)
                cmsg = cmsg.format(**FMT)
                u1 = apply_stt_noise(f"send a message to {c} on whatsapp {how}")
                a1 = f"Shall I send '{cmsg}' to {cap_c}, {A}?"
                if normalize_text(u1) in forbidden_normalized:
                    continue
                exs.append(make_turn_example("whatsapp", u1, a1, now=now, has_history=False))

    print(f"Section E (WhatsApp Flows): {len(exs)} examples.")
    return exs[:target_count]

# Section F: History Follow-ups (~700 examples: parameter change, cancel/undo decline, recall)
def generate_section_history_followups(target_count=700):
    exs = []
    
    while len(exs) < target_count:
        r = rng.random()
        now = random_now()
        
        if r < 0.38: # parameter adjustments (Timer / Alarm / Todo / Tab search)
            sub = rng.random()
            if sub < 0.4:
                m1, m2 = rng.sample([5, 10, 15, 20, 25, 30, 45], 2)
                u1 = apply_stt_noise(f"set a timer for {m1} minutes")
                a1 = f"Timer set for {human_dur_fn(m1 * 60)}, {A}."
                u2 = apply_stt_noise(rng.choice([f"actually make it {m2} minutes", f"change that to {m2} minutes", f"make the timer {m2} minutes instead"]))
                call2 = jline_fn("set_timer", {"seconds": m2 * 60})
            elif sub < 0.7:
                (h1, min1), (h2, min2) = alarm_parts_fn(), alarm_parts_fn()
                u1 = apply_stt_noise(f"set an alarm for {time_phrase_fn(h1, min1)}")
                a1 = f"Alarm set for {clock12_fn(h1, min1)}, {A}."
                u2 = apply_stt_noise(f"actually change it to {time_phrase_fn(h2, min2)}")
                call2 = jline_fn("set_alarm_at", {"hour": h2, "minute": min2})
            else:
                task = rng.choice(TASKS)
                u1 = apply_stt_noise(f"add {task} to my list")
                a1 = f"Added, {A}: {task}."
                u2 = apply_stt_noise(rng.choice(["mark it as done", "i finished that", "cross it off my list"]))
                call2 = jline_fn("complete_todo", {"task_hint": task})
                
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", a1)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {u1}\njarvis: {spoken_a1}\n\nNow: {u2}"
            exs.append(make_turn_example("followup", hist, call2, now=now, has_history=True))
            
        elif r < 0.70: # Cancel / Undo (Declined - no tool exists)
            prev_u = rng.choice([
                "add groceries to my list", "pause the music", "open spotify",
                "create an event for project review tomorrow at 10 am",
                "set an alarm for 7 am", "open chrome"
            ])
            prev_a = f"Done, {A}."
            u2 = apply_stt_noise(rng.choice([
                "actually cancel the previous action",
                "undo what you just did",
                "cancel that last action please",
                "undo that command",
                "can you undo the last thing you did"
            ]))
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", prev_a)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {prev_u}\njarvis: {spoken_a1}\n\nNow: {u2}"
            rep = rng.choice([f"I don't have that ability yet, {A}.", f"I can't undo that yet, {A}."])
            exs.append(make_turn_example("followup", hist, rep, now=now, has_history=True))
            
        else: # Recall from history
            note_content = rng.choice([
                "the keys are in the blue bag",
                "the car is parked on level two",
                "the library closes at eight",
                "my mentor meeting is on thursdays"
            ])
            prev_u = f"remember that {note_content}"
            prev_a = f"Noted, {A}."
            u2 = apply_stt_noise(rng.choice([
                "what did i just ask you to note down",
                "what was my last request to you",
                "what did i just tell you to keep in mind",
                "remind me what i told you to remember"
            ]))
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", prev_a)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {prev_u}\njarvis: {spoken_a1}\n\nNow: {u2}"
            rep = f"You asked me to remember that {note_content}, {A}."
            exs.append(make_turn_example("followup", hist, rep, now=now, has_history=True))

    print(f"Section F (History Follow-ups): {len(exs)} examples.")
    return exs[:target_count]

# Section G: Unintelligible Transcripts (~200 examples)
def generate_section_unintelligible(target_count=200):
    exs = []
    garbled_patterns = [
        "uh ah ummm ... mmm", "kzzzzt shhh", "wha... um ... errr", "tsk ... mm",
        "uhhh ... ah", "zzzz ... uh", "hummm ... erm", "mrrph ... ah",
        "errr ... mmm", "shhh ... tsk", "ummm ... err ... uh", "pfft ... ah",
        "bzzzt ... errr", "uhhh ... mmm ... tsk", "kzzzzzt ... ummm"
    ]
    deterministic_rep = f"I didn't quite catch that, {HONORIFIC}. Could you say it again?"
    
    count = 0
    while count < target_count:
        g = rng.choice(garbled_patterns)
        if rng.random() < 0.4:
            g = g + " " + rng.choice(["uh", "um", "err", "wait"])
        g_clean = apply_stt_noise(g, force_heavy=True)
        if normalize_text(g_clean) in forbidden_normalized:
            continue
        exs.append(make_turn_example("unintelligible", g_clean, deterministic_rep))
        count += 1
        
    print(f"Section G (Unintelligible Transcripts): {len(exs)} examples.")
    return exs

# Section H: Variety (~800 examples: optional label args, relative dates, browser actions)
def generate_section_variety(target_count=800):
    exs = []
    
    while len(exs) < target_count:
        now = random_now()
        r = rng.random()
        
        if r < 0.35: # Optional label args for timer & alarm
            if rng.random() < 0.5:
                label = rng.choice(["the pasta", "the oven", "my workout", "stretching", "tea", "study break", "coffee", "rice"])
                mins = rng.choice([2, 5, 10, 15, 20, 25, 30])
                u = apply_stt_noise(rng.choice([
                    f"set a timer for {mins} minutes for {label}",
                    f"remind me in {mins} minutes about {label}",
                    f"give me a {mins} minute timer for {label}"
                ]))
                tool_call = jline_fn("set_timer", {"seconds": mins * 60, "label": label})
                cat = "set_timer"
            else:
                label = rng.choice(["the gym", "morning revision", "the bus", "standup meeting", "my morning class"])
                h, m = alarm_parts_fn()
                tp = time_phrase_fn(h, m)
                u = apply_stt_noise(f"set an alarm for {tp} for {label}")
                tool_call = jline_fn("set_alarm_at", {"hour": h, "minute": m, "label": label})
                cat = "set_alarm_at"
        elif r < 0.60: # List tools with count arg
            kind = rng.choice(["emails", "events", "files"])
            cnt = rng.choice([1, 2, 3, 4, 5, 10])
            if kind == "emails":
                u = apply_stt_noise(f"read my last {cnt} emails")
                tool_call = jline_fn("list_recent_emails", {"count": cnt})
                cat = "list_recent_emails"
            elif kind == "events":
                u = apply_stt_noise(f"show my next {cnt} meetings")
                tool_call = jline_fn("list_upcoming_events", {"count": cnt})
                cat = "list_upcoming_events"
            else:
                u = apply_stt_noise(f"show my last {cnt} recent files")
                tool_call = jline_fn("list_recent_files", {"count": cnt})
                cat = "list_recent_files"
        elif r < 0.85: # Relative dates create_event with description
            ev = rng.choice(EVENTS)
            day_w = rng.choice(["upcoming thursday", "next monday", "this saturday", "day after tomorrow", "upcoming tuesday"])
            h, m = rng.choice(list(range(9, 19))), rng.choice([0, 30])
            tp = time_phrase_fn(h, m)
            desc = rng.choice(["bring presentation notes", "review project slides", "attend online", "prepare viva summary"])
            u = apply_stt_noise(f"schedule {ev} {day_w} at {tp} with note {desc}")
            args, _ = event_args_fn(now, ev, day_w.replace("upcoming ", "").replace("next ", "").replace("this ", ""), h, m, 60)
            args["description"] = desc
            tool_call = jline_fn("create_event", args)
            cat = "create_event"
        else: # Browser actions (reload, back, forward, close_tab)
            act, phrase = rng.choice([
                ("reload", "reload this webpage"),
                ("back", "go back one page in the browser"),
                ("forward", "go forward to the next page"),
                ("close_tab", "close the active tab")
            ])
            u = apply_stt_noise(phrase)
            tool_call = jline_fn("manage_browser", {"action": act})
            cat = "browser"

        if normalize_text(u) in forbidden_normalized:
            continue
            
        exs.append(make_turn_example(cat, u, tool_call, now=now))

    print(f"Section H (Variety): {len(exs)} examples.")
    return exs[:target_count]

# ==============================================================================
# 7. Execute Generation & Assembly
# ==============================================================================
print("\n--- Generating Sections ---")
exs_base = generate_section_base()                   # ~1,442
exs_tool = generate_section_tool_commands(2850)       # ~2,850
exs_unsupp = generate_section_unsupported_near_chat()# ~2,800
exs_ask = generate_section_ask_instead_of_guess(1200) # ~1,200
exs_wa = generate_section_whatsapp_flows(1200)       # ~1,200
exs_hist = generate_section_history_followups(700)   # ~700
exs_unint = generate_section_unintelligible(200)      # ~200
exs_var = generate_section_variety(950)              # ~950

all_generated = exs_base + exs_tool + exs_unsupp + exs_ask + exs_wa + exs_hist + exs_unint + exs_var
print(f"Total raw generated examples: {len(all_generated)}")

# ==============================================================================
# 8. Strict Validation, Deduplication & Conflict Resolution
# ==============================================================================
print("\n--- Running Strict Validation & Deduplication ---")

valid_dataset = []
seen_req_exact = set()
tool_vs_spoken_no_history = {} # normalized_req -> is_tool_call
duplicates_removed = 0
validation_errors = 0

FORBIDDEN_RELEASE_SAFE_WORDS = ["Akhilesh", "Masali", "Pulsar", "PDA", "Kalaburagi"]
is_release_safe_mode = os.environ.get("RELEASE_SAFE", "False").lower() in ("true", "1", "yes")

for ex in all_generated:
    msgs = ex["messages"]
    eval_idx = ex["eval_at"]
    target_msg = msgs[eval_idx]["content"]
    user_msg = msgs[1]["content"] # first user message
    current_req = current_request_fn(user_msg)
    norm_cur = normalize_text(current_req)
    
    # 1. Leakage check
    if norm_cur in forbidden_normalized:
        continue
        
    # 2. Release-safe check
    if is_release_safe_mode:
        full_text = " ".join(m["content"] for m in msgs)
        if any(w in full_text for w in FORBIDDEN_RELEASE_SAFE_WORDS):
            raise AssertionError(f"RELEASE_SAFE check failed: forbidden personal detail present in example: {msgs}")
            
    # 3. validate_assistant on every assistant message
    has_err = False
    for m in msgs:
        if m["role"] == "assistant":
            problems = validate_assistant_fn(m["content"])
            if problems:
                validation_errors += 1
                has_err = True
                break
    if has_err:
        continue

    # 4. WhatsApp confirmation rule:
    # send_whatsapp_message always has a 'Shall I send' question in its history block and a clear yes in the current request.
    if target_msg.startswith("{") and '"send_whatsapp_message"' in target_msg:
        if not ex["history"]:
            continue
        if "Shall I send" not in user_msg:
            continue
        if not any(w in norm_cur for w in ["yes", "yep", "send it", "do it", "ahead", "please", "yeah"]):
            continue

    # 5. History blocks never contain JSON or TOOL_RESULT
    if ex["history"]:
        hist_part = user_msg.split("Now:")[0]
        if "{" in hist_part or "TOOL_RESULT:" in hist_part:
            continue

    # 6. No normalized request without history maps to both a tool call and a spoken reply
    is_tool = target_msg.startswith("{")
    if not ex["history"]:
        if norm_cur in tool_vs_spoken_no_history:
            if tool_vs_spoken_no_history[norm_cur] != is_tool:
                # Conflict: drop candidate
                continue
        else:
            tool_vs_spoken_no_history[norm_cur] = is_tool

    # 7. Exact duplicate check
    dup_key = (ex["cat"], norm_cur, target_msg)
    if dup_key in seen_req_exact:
        duplicates_removed += 1
        continue
    seen_req_exact.add(dup_key)

    valid_dataset.append(ex)

print(f"Validation complete. Valid examples: {len(valid_dataset)}, Duplicates removed: {duplicates_removed}")

total_count = len(valid_dataset)
print(f"Total dataset size: {total_count} examples.")
assert 10000 <= total_count <= 12500, f"Total count {total_count} outside target range (10,000 - 12,000)!"

# Count no-tool examples
no_tool_count = sum(1 for ex in valid_dataset if not ex["messages"][ex["eval_at"]]["content"].startswith("{"))
no_tool_pct = (no_tool_count / total_count) * 100.0
print(f"No-tool examples: {no_tool_count} / {total_count} ({no_tool_pct:.2f}%)")
assert 45.0 <= no_tool_pct <= 50.0, f"No-tool percentage {no_tool_pct:.2f}% outside guardrail (45% - 50%)!"

# ==============================================================================
# 9. Train / Val Split (Stratified 5% by Category)
# ==============================================================================
print("\n--- Stratifying 5% Validation Split by Category ---")
by_category = {}
for ex in valid_dataset:
    by_category.setdefault(ex["cat"], []).append(ex)

train_set = []
val_set = []

split_rng = random.Random(SEED)
for cat, items in sorted(by_category.items()):
    split_rng.shuffle(items)
    val_k = max(1, round(len(items) * 0.05))
    val_set.extend(items[:val_k])
    train_set.extend(items[val_k:])

print(f"Train split: {len(train_set)}, Val split: {len(val_set)}, Total: {len(train_set) + len(val_set)}")

# ==============================================================================
# 10. Compute Metrics & Token Lengths
# ==============================================================================
def get_tokens(text):
    return len(text.split())

user_lengths = []
asst_lengths = []
total_lengths = []

cat_counts = {}
tool_counts = {}
family_counts = {}

for ex in valid_dataset:
    cat = ex["cat"]
    cat_counts[cat] = cat_counts.get(cat, 0) + 1
    
    msgs = ex["messages"]
    u_len = get_tokens(msgs[1]["content"])
    a_len = get_tokens(msgs[ex["eval_at"]]["content"])
    t_len = sum(get_tokens(m["content"]) for m in msgs)
    user_lengths.append(u_len)
    asst_lengths.append(a_len)
    total_lengths.append(t_len)
    
    target_msg = msgs[ex["eval_at"]]["content"]
    if target_msg.startswith("{"):
        try:
            tname = json.loads(target_msg).get("tool", "unknown")
            tool_counts[tname] = tool_counts.get(tname, 0) + 1
        except Exception:
            pass
    else:
        family_counts[cat] = family_counts.get(cat, 0) + 1

def stats_dict(lengths):
    lengths.sort()
    n = len(lengths)
    return {
        "min": lengths[0],
        "max": lengths[-1],
        "mean": round(sum(lengths) / n, 2),
        "median": lengths[n // 2]
    }

token_lengths_report = {
    "user_message_tokens": stats_dict(user_lengths),
    "assistant_message_tokens": stats_dict(asst_lengths),
    "total_dialog_tokens": stats_dict(total_lengths)
}

# ==============================================================================
# 11. Write Output Files to data/gen_v6/
# ==============================================================================
out_dir = os.path.join("data", "gen_v6")
os.makedirs(out_dir, exist_ok=True)
print(f"\nWriting artifacts to {out_dir}/ ...")

# 1. train.jsonl
train_path = os.path.join(out_dir, "train.jsonl")
with open(train_path, "w", encoding="utf-8") as f:
    for ex in train_set:
        f.write(json.dumps(ex) + "\n")

# 2. val.jsonl
val_path = os.path.join(out_dir, "val.jsonl")
with open(val_path, "w", encoding="utf-8") as f:
    for ex in val_set:
        f.write(json.dumps(ex) + "\n")

# 3. dev_holdout.csv
dev_holdout_path = os.path.join(out_dir, "dev_holdout.csv")
with open(dev_holdout_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(dev_holdout_rows[0].keys()))
    writer.writeheader()
    writer.writerows(dev_holdout_rows)

# 4. system_prompt_template.txt
with open("system_prompt_template.txt", "r", encoding="utf-8") as f_in:
    sys_content = f_in.read()
with open(os.path.join(out_dir, "system_prompt_template.txt"), "w", encoding="utf-8") as f_out:
    f_out.write(sys_content)

# 5. tool_lines.txt
with open("tool_lines.txt", "r", encoding="utf-8") as f_in:
    tools_content = f_in.read()
with open(os.path.join(out_dir, "tool_lines.txt"), "w", encoding="utf-8") as f_out:
    f_out.write(tools_content)

# 6. dataset_report.json
report_data = {
    "total_examples": len(valid_dataset),
    "train_examples": len(train_set),
    "val_examples": len(val_set),
    "no_tool_examples": no_tool_count,
    "no_tool_percentage": round(no_tool_pct, 2),
    "duplicates_removed": duplicates_removed,
    "leakage_check_passed": True,
    "release_safe": is_release_safe_mode,
    "categories": cat_counts,
    "tool_calls": tool_counts,
    "spoken_families": family_counts,
    "token_lengths": token_lengths_report,
    "llm_usage": {
        "api_key_present": False,
        "provider": None,
        "tokens_used": 0,
        "status": "Pure deterministic Python generation with rich templates and heavy STT noise"
    }
}

report_path = os.path.join(out_dir, "dataset_report.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=2)

# 7. review_sample.md (60 random examples)
sample_indices = rng.sample(range(len(valid_dataset)), min(60, len(valid_dataset)))
review_path = os.path.join(out_dir, "review_sample.md")
with open(review_path, "w", encoding="utf-8") as f:
    f.write("# Jarvis Dataset v6 Review Sample (60 Examples)\n\n")
    for idx, sample_i in enumerate(sample_indices, 1):
        ex = valid_dataset[sample_i]
        f.write(f"## Example {idx} [{ex['cat']}] (History: {ex['history']})\n\n")
        for m in ex["messages"]:
            role = m["role"]
            content = m["content"]
            if role == "system":
                f.write(f"**System Prompt:** `[Profile: {PROFILE['first']} | Date: ...]`\n\n")
            elif role == "user":
                f.write(f"**User:**\n```\n{content}\n```\n\n")
            elif role == "assistant":
                f.write(f"**Assistant:**\n```\n{content}\n```\n\n")
        f.write("---\n\n")

print("\n=== Generation v6 Successfully Completed ===")
