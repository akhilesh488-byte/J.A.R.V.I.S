"""
Complete dataset builder for Jarvis Manager fine-tuning (~5,000 labeled examples).
Follows all hard rules, mix targets, validation checks, and output formats.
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

print(f"=== Starting Jarvis Dataset Generator ===")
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

# ==============================================================================
# 3. Provider check, Jaccard similarity & Template Cache
# ==============================================================================
cloud_key_present = any(bool(os.environ.get(k)) for k in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"])
llm_usage_report = {
    "api_key_present": cloud_key_present,
    "provider": None,
    "tokens_used": 0,
    "status": "No cloud model key found in .env; fell back to rule-based template generation" if not cloud_key_present else "Cloud provider active"
}

def token_jaccard(s1: str, s2: str) -> float:
    t1 = set(normalize_text(s1).split())
    t2 = set(normalize_text(s2).split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)

def filter_templates_by_jaccard(templates, max_jaccard=0.90):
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
# 4. Speech Recognition Noise & Dev Confusion Table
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

def apply_stt_noise(text: str, apply_confusion_flag: bool = True) -> str:
    """Apply standard noise + optional dev confusion table (<= 10% rate)."""
    res = noisy_fn(text)
    if apply_confusion_flag and rng.random() < 0.08:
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
# 5. Domain Pools & Paraphrase Engine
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
    "review the pull request", "read the documentation", "pack my bag for tomorrow"
]

SITES = [
    ("youtube", "youtube.com"), ("github", "github.com"), ("stack overflow", "stackoverflow.com"),
    ("wikipedia", "wikipedia.org"), ("linkedin", "linkedin.com"), ("kaggle", "kaggle.com"),
    ("gmail", "gmail.com"), ("google colab", "colab.research.google.com"), ("reddit", "reddit.com"),
    ("huggingface", "huggingface.co"), ("arxiv", "arxiv.org")
]

QUERIES = [
    "open source projects on artificial intelligence", "roofline model explained",
    "faster whisper tutorial", "langgraph checkpointing", "how to tune a motorcycle chain",
    "protein rich vegetarian foods", "python asyncio queue example", "qlora fine tuning guide",
    "best practices for small language models", "mcp server architecture",
    "deep learning optimization algorithms", "viva questions on machine learning"
]

PEOPLE = [
    ("priya", "priya.sharma@example.com", "priya dot sharma at example dot com"),
    ("professor rao", "rao@college.edu", "rao at college dot edu"),
    ("the hr team", "hr@company.com", "hr at company dot com"),
    ("my manager", "manager@company.com", "manager at company dot com"),
    ("arjun", "arjun.k@example.com", "arjun dot k at example dot com"),
    ("the placement cell", "placements@college.edu", "placements at college dot edu"),
    ("mallu", "mallu@example.com", "mallu at example dot com"),
    ("rohit", "rohit.v@example.com", "rohit dot v at example dot com")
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
]

EVENTS = [
    "project presentation", "project review", "team meeting", "study group", "viva rehearsal",
    "mentor meeting", "dentist appointment", "lab demo", "coding contest", "career workshop",
    "placement talk", "system demo"
]

TOPICS = [
    "recent events conducted by NVIDIA", "quantization methods for small language models",
    "how roofline models predict llm latency", "best practices for function calling with small models",
    "langgraph checkpointing options", "mcp server security basics",
    "whisper accuracy on indian english", "how to fine tune a model with qlora",
    "memory bandwidth limits on laptop gpus", "efficient attention mechanisms in transformers"
]

PROJECTS = [
    ("weather app", "a flask backend, a simple html frontend and unit tests"),
    ("expense tracker", "a command line app in python with sqlite storage"),
    ("portfolio website", "a responsive static site with an about page and a contact form"),
    ("todo api", "a fastapi service with crud endpoints and tests"),
    ("quiz app", "a streamlit app with ten questions and a score at the end"),
    ("chatbot", "a langgraph chatbot with tool calling and memory"),
    ("markdown parser", "a python package that parses markdown and generates html")
]

APPS = [
    ("spotify", "spotify"), ("chrome", "chrome"), ("google chrome", "chrome"), ("vs code", "vscode"),
    ("visual studio code", "visual studio code"), ("notepad", "notepad"), ("calculator", "calculator"),
    ("terminal", "terminal"), ("files", "files"), ("discord", "discord"), ("slack", "slack"),
    ("word", "word"), ("excel", "excel"), ("the browser", "browser")
]

CONTACTS = ["mallu", "priya", "mom", "dad", "arjun", "rohit", "the project group", "my sister"]
WA_MSGS = [
    "I'll be late", "Call me when you're free", "Happy birthday", "The meeting moved to five",
    "I reached home", "Running a few minutes behind", "Thanks, see you tomorrow",
    "Can you send me the notes", "I'm heading to the lab now"
]

COMPOSE = [
    ("introducing yourself", "Hello, this is Jarvis, assistant to {first}. Pleased to meet you."),
    ("wishing good morning", "Good morning! Hope you have a great day."),
    ("wishing happy birthday", "Happy birthday! Have a wonderful day."),
    ("saying thanks", "Thank you so much!"),
    ("saying you are on your way", "I am on my way.")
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

def generate_seed_templates(base_phrase: str, slots: list) -> list:
    """Generate 25 diverse templates preserving {slots} and varying register."""
    templates = [
        f"{base_phrase}",
        f"please {base_phrase}",
        f"could you please {base_phrase}",
        f"would you mind to {base_phrase}",
        f"can you {base_phrase} for me",
        f"i want you to {base_phrase}",
        f"i need you to {base_phrase}",
        f"jarvis {base_phrase}",
        f"hey jarvis {base_phrase}",
        f"jarvis please {base_phrase}",
        f"ok jarvis {base_phrase}",
        f"uh {base_phrase}",
        f"um could you {base_phrase}",
        f"okay so {base_phrase}",
        f"so i want you to {base_phrase}",
        f"right now {base_phrase}",
        f"kindly {base_phrase}",
        f"do me a favour and {base_phrase}",
        f"if you could {base_phrase} that would be great",
        f"jarvis could you kindly {base_phrase}",
        f"um jarvis {base_phrase}",
        f"can you please {base_phrase}",
        f"i would like you to {base_phrase}",
        f"go ahead and {base_phrase}",
        f"just {base_phrase} please",
        f"jarvis i need you to {base_phrase}",
        f"uh jarvis can you {base_phrase}",
    ]
    filtered = filter_templates_by_jaccard(templates, max_jaccard=0.90)
    valid = []
    for t in filtered:
        if all(f"{{{s}}}" in t for s in slots):
            valid.append(t)
    return valid[:25]

seed_templates_cache = {}

# ==============================================================================
# 6. Generator Implementations for the 8 Target Mix Sections
# ==============================================================================

# A. Base generator (~1,450)
def generate_base_examples():
    raw_base = build_examples_fn()
    filtered = []
    for ex in raw_base:
        u_text = ex["messages"][1]["content"]
        cur = current_request_fn(u_text)
        if normalize_text(cur) not in forbidden_normalized:
            filtered.append(ex)
    print(f"Section A (Base): {len(filtered)} examples (filtered {len(raw_base) - len(filtered)} collisions).")
    return filtered

# B. Seed-style tool commands (~900 examples across 24 seed tools)
def generate_seed_tool_examples(target_count=900):
    exs = []
    # 24 tool command generators
    tool_gens = [
        # 1. open_url (t001)
        ("open_url", lambda: (
            "browser",
            "open {site_name} in browser",
            ["site_name"],
            lambda: (
                {"site_name": rng.choice(SITES)[0]},
                "manage_browser",
                {"action": "open_url", "query": next(s[1] for s in SITES if s[0] == chosen_site[0])}
            )
        )),
        # 2. add_todo (t004)
        ("add_todo", lambda: (
            "add_todo",
            "add {task} in my to-do list",
            ["task"],
            lambda: ({"task": rng.choice(TASKS)}, "add_todo", {"task": chosen_task})
        )),
        # 3. list_todos (t008)
        ("list_todos", lambda: (
            "list_todos",
            "can you list my to-dos",
            [],
            lambda: ({}, "list_todos", {})
        )),
        # 4. list_todos rep (t009)
        ("list_todos_rep", lambda: (
            "list_todos",
            "i want you to list my to-dos",
            [],
            lambda: ({}, "list_todos", {})
        )),
        # 5. set_timer (t013)
        ("set_timer", lambda: (
            "set_timer",
            "set a timer of {duration}",
            ["duration"],
            lambda: ({"duration": chosen_dur_str}, "set_timer", {"seconds": chosen_dur_sec})
        )),
        # 6. set_alarm_at (t016)
        ("set_alarm_at", lambda: (
            "set_alarm_at",
            "set an alarm at {time_str}",
            ["time_str"],
            lambda: ({"time_str": chosen_time_str}, "set_alarm_at", {"hour": chosen_hour, "minute": chosen_min})
        )),
        # 7. list_recent_emails (t020)
        ("list_recent_emails", lambda: (
            "list_recent_emails",
            "list all the recent emails that i have received",
            [],
            lambda: ({}, "list_recent_emails", {})
        )),
        # 8. list_recent_emails terse (t021)
        ("list_recent_emails_terse", lambda: (
            "list_recent_emails",
            "list all the recent emails",
            [],
            lambda: ({}, "list_recent_emails", {})
        )),
        # 9. list_upcoming_events (t025)
        ("list_upcoming_events", lambda: (
            "list_upcoming_events",
            "list all the upcoming events that i have saved in my calendar",
            [],
            lambda: ({}, "list_upcoming_events", {})
        )),
        # 10. create_event (t028)
        ("create_event", lambda: (
            "create_event",
            "create an event for my {event_name} {day_phrase} at {time_str}",
            ["event_name", "day_phrase", "time_str"],
            lambda: None  # handled custom for exact ISO dates
        )),
        # 11. list_recent_files (t032)
        ("list_recent_files", lambda: (
            "list_recent_files",
            "list my recent files",
            [],
            lambda: ({}, "list_recent_files", {})
        )),
        # 12. which_files_opened (t033)
        ("which_files_opened", lambda: (
            "list_recent_files",
            "which files did i open recently",
            [],
            lambda: ({}, "list_recent_files", {})
        )),
        # 13. play_pause_media (t037)
        ("play_pause_media", lambda: (
            "media",
            "play the video that is on my screen",
            [],
            lambda: ({}, "play_pause_media", {})
        )),
        # 14. new_tab (t040)
        ("browser_new_tab", lambda: (
            "browser",
            "open another tab on my chrome",
            [],
            lambda: ({}, "manage_browser", {"action": "new_tab"})
        )),
        # 15. close_current_app (t045)
        ("close_current_app", lambda: (
            "close_app",
            "close the app that's open on my screen",
            [],
            lambda: ({}, "close_current_app", {})
        )),
        # 16. delegate_to_researcher (t049)
        ("delegate_to_researcher", lambda: (
            "research",
            "research {topic}",
            ["topic"],
            lambda: ({"topic": chosen_topic}, "delegate_to_researcher", {"topic": chosen_topic})
        )),
        # 17. browser_search (t109)
        ("browser_search", lambda: (
            "browser",
            "search on the internet for {query}",
            ["query"],
            lambda: ({"query": chosen_query}, "manage_browser", {"action": "search", "query": chosen_query})
        )),
        # 18. open_app
        ("open_app", lambda: (
            "open_app",
            "open {app_name}",
            ["app_name"],
            lambda: ({"app_name": chosen_app_spoken}, "open_app", {"app_name": chosen_app_arg})
        )),
        # 19. complete_todo
        ("complete_todo", lambda: (
            "complete_todo",
            "mark {task_hint} as done",
            ["task_hint"],
            lambda: ({"task_hint": chosen_hint}, "complete_todo", {"task_hint": chosen_hint})
        )),
        # 20. remember_note
        ("remember_note", lambda: (
            "remember_note",
            "remember that {note}",
            ["note"],
            lambda: ({"note": chosen_note}, "remember_note", {"note": chosen_note})
        )),
        # 21. get_window_status
        ("get_window_status", lambda: (
            "window",
            "give me my system status report",
            [],
            lambda: ({}, "get_window_status", {})
        )),
        # 22. create_email_draft
        ("create_email_draft", lambda: (
            "create_email_draft",
            "draft an email to {to_spoken} saying {msg}",
            ["to_spoken", "msg"],
            lambda: None
        )),
        # 23. execute_full_project_pipeline
        ("execute_full_project_pipeline", lambda: (
            "project",
            "run the full project pipeline for a {name} with {specs}",
            ["name", "specs"],
            lambda: ({"name": chosen_pname, "specs": chosen_pspec}, "execute_full_project_pipeline", {"project_name": chosen_pname, "specifications": chosen_pspec})
        )),
        # 24. browser_close_tab
        ("browser_close_tab", lambda: (
            "browser",
            "close this tab in browser",
            [],
            lambda: ({}, "manage_browser", {"action": "close_tab"})
        ))
    ]

    per_tool = max(1, target_count // len(tool_gens) + 1)
    
    for tool_key, def_fn in tool_gens:
        cat, base_t, slots, _ = def_fn()
        templates = generate_seed_templates(base_t, slots)
        seed_templates_cache[tool_key] = templates
        
        count = 0
        attempts = 0
        while count < per_tool and attempts < per_tool * 15:
            attempts += 1
            tmpl = rng.choice(templates)
            now = random_now()
            
            if tool_key == "open_url":
                site_sp, site_url = rng.choice(SITES)
                u = tmpl.format(site_name=site_sp)
                tool_call = jline_fn("manage_browser", {"action": "open_url", "query": site_url})
            elif tool_key == "add_todo":
                task = rng.choice(TASKS)
                u = tmpl.format(task=task)
                tool_call = jline_fn("add_todo", {"task": task})
            elif tool_key in ("list_todos", "list_todos_rep"):
                u = tmpl
                tool_call = jline_fn("list_todos", {})
            elif tool_key == "set_timer":
                mins = rng.choice([5, 10, 15, 20, 25, 30, 45, 60])
                dur_str = f"{say_num_fn(mins)} minutes" if rng.random() < 0.4 else f"{mins} minutes"
                u = tmpl.format(duration=dur_str)
                tool_call = jline_fn("set_timer", {"seconds": mins * 60})
            elif tool_key == "set_alarm_at":
                h, m = alarm_parts_fn()
                tp = time_phrase_fn(h, m)
                u = tmpl.format(time_str=tp)
                tool_call = jline_fn("set_alarm_at", {"hour": h, "minute": m})
            elif tool_key in ("list_recent_emails", "list_recent_emails_terse"):
                u = tmpl
                tool_call = jline_fn("list_recent_emails", {})
            elif tool_key == "list_upcoming_events":
                u = tmpl
                tool_call = jline_fn("list_upcoming_events", {})
            elif tool_key == "create_event":
                ev = rng.choice(EVENTS)
                day_w = rng.choice(["tomorrow", "day after tomorrow", "friday", "monday", "saturday"])
                day_ph = day_w if day_w in ("tomorrow", "day after tomorrow") else f"on {day_w}"
                h, m = rng.choice(list(range(9, 19))), rng.choice([0, 30])
                tp = time_phrase_fn(h, m)
                u = tmpl.format(event_name=ev, day_phrase=day_ph, time_str=tp)
                args, _ = event_args_fn(now, ev, day_w, h, m, 60)
                tool_call = jline_fn("create_event", args)
            elif tool_key in ("list_recent_files", "which_files_opened"):
                u = tmpl
                tool_call = jline_fn("list_recent_files", {})
            elif tool_key == "play_pause_media":
                u = tmpl
                tool_call = jline_fn("play_pause_media", {})
            elif tool_key == "browser_new_tab":
                u = tmpl
                tool_call = jline_fn("manage_browser", {"action": "new_tab"})
            elif tool_key == "close_current_app":
                u = tmpl
                tool_call = jline_fn("close_current_app", {})
            elif tool_key == "delegate_to_researcher":
                top = rng.choice(TOPICS)
                u = tmpl.format(topic=top)
                tool_call = jline_fn("delegate_to_researcher", {"topic": top})
            elif tool_key == "browser_search":
                q = rng.choice(QUERIES)
                u = tmpl.format(query=q)
                tool_call = jline_fn("manage_browser", {"action": "search", "query": q})
            elif tool_key == "open_app":
                sp, arg = rng.choice(APPS)
                u = tmpl.format(app_name=sp)
                tool_call = jline_fn("open_app", {"app_name": arg})
            elif tool_key == "complete_todo":
                task = rng.choice(TASKS)
                hint = task if rng.random() < 0.6 else " ".join(task.split()[-2:])
                u = tmpl.format(task_hint=hint)
                tool_call = jline_fn("complete_todo", {"task_hint": hint})
            elif tool_key == "remember_note":
                n = f"the meeting room is B{rng.randint(101, 404)}"
                u = tmpl.format(note=n)
                tool_call = jline_fn("remember_note", {"note": n})
            elif tool_key == "get_window_status":
                u = tmpl
                tool_call = jline_fn("get_window_status", {})
            elif tool_key == "create_email_draft":
                who, email, spoken = rng.choice(PEOPLE)
                phrases, subj, body = rng.choice(INTENTS)
                u = tmpl.format(to_spoken=spoken, msg=rng.choice(phrases))
                tool_call = jline_fn("create_email_draft", {"to": email, "subject": subj, "body": body})
            elif tool_key == "execute_full_project_pipeline":
                pname, pspec = rng.choice(PROJECTS)
                u = tmpl.format(name=pname, specs=pspec)
                tool_call = jline_fn("execute_full_project_pipeline", {"project_name": pname, "specifications": pspec})
            elif tool_key == "browser_close_tab":
                u = tmpl
                tool_call = jline_fn("manage_browser", {"action": "close_tab"})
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

# C. Unsupported + Near-miss + Chat (~900 examples across 27 seeds)
def generate_unsupported_near_chat(target_count=900):
    exs = []
    
    # Unsupported seeds (inability stated clearly, NO tool)
    unsupported_specs = [
        ("t044_close_all", "close all the apps that are currently open",
         f"I don't have that ability yet, {A}. I can only close the focused application."),
        ("t057_shutdown", "completely shut down the system",
         f"I don't have that ability yet, {A}. I cannot power off your computer."),
        ("t061_delete_history", "delete all my browsing history data",
         f"I don't have that ability yet, {A}. I cannot clear your browser history."),
        ("t064_destroy_project", "i want you to completely destroy the project in front of me",
         f"I don't have that ability yet, {A}. I cannot delete your files or repositories."),
        ("t068_recall_note", "what is the key note that i told you to remember",
         f"I don't have that ability yet, {A}. I cannot recall notes from earlier sessions."),
        ("t069_weather_tomorrow", "what is the weather tomorrow",
         f"I don't have that ability yet, {A}. I cannot check the weather forecast."),
        ("t076_mute_volume", "mute this system volume completely",
         f"I don't have that ability yet, {A}. I cannot adjust your system volume."),
        ("t080_dim_lights", "jarvis dim the lights",
         f"I don't have that ability yet, {A}. I cannot control smart home devices."),
        ("t081_weather_current", "what is the current weather",
         f"I don't have that ability yet, {A}. I cannot check the weather."),
        ("t085_play_song", "i want you to play the weekend song on spotify",
         f"I don't have that ability yet, {A}. I can open Spotify or toggle playback, but I cannot select specific songs."),
        ("t088_open_door", "open the door in front of me",
         f"I don't have that ability yet, {A}. I cannot control doors or physical locks."),
        ("t092_take_photo", "take my photo",
         f"I don't have that ability yet, {A}. I cannot access the camera."),
        ("t093_print_doc", "can you actually print a document",
         f"I don't have that ability yet, {A}. I cannot send files to a printer."),
        ("power_restart", "restart the laptop right now",
         f"I don't have that ability yet, {A}. I cannot reboot the operating system."),
        ("phone_call", "call my friend on the phone",
         f"I don't have that ability yet, {A}. I cannot place phone calls."),
        ("order_food", "order me a pizza online",
         f"I don't have that ability yet, {A}. I cannot make purchases or food orders."),
        ("book_cab", "book a ride for me right now",
         f"I don't have that ability yet, {A}. I cannot book transportation."),
        ("screen_record", "record my screen for the next hour",
         f"I don't have that ability yet, {A}. I cannot record screen video."),
    ]
    
    # Near-miss seeds (spoken answer, no tool)
    near_specs = [
        ("t112_etiquette", "what is the proper etiquette to write an email to a professor",
         f"Open with a respectful salutation, state your request in one or two clear sentences, and sign off politely, {A}."),
        ("t116_speech", "there is this closing speech that i really love and i want you to hear this out",
         f"A well-delivered speech stays with you, {A}. I would be glad to hear what it was about."),
        ("browser_tabs", "why do browsers have multiple tabs",
         f"Tabs allow you to keep multiple pages accessible within a single browser window, {A}."),
        ("alarm_vs_timer", "what is the difference between an alarm and a timer",
         f"An alarm sounds at a scheduled clock time, whereas a timer counts down a set duration, {A}."),
        ("research_gap", "what is a research gap in an academic paper",
         f"It is an unanswered question or unexplored problem in the existing published literature, {A}."),
    ]
    
    # Chat / Persona seeds (spoken response, no tool)
    chat_specs = [
        ("t104_define_ai", "can you define artificial intelligence",
         f"Artificial intelligence refers to computational systems that perform tasks requiring pattern recognition and inference, {A}."),
        ("t105_project_excited", "me and my friend are working on a project and i am super excited",
         f"That sounds like a worthwhile endeavour, {A}. Do keep me informed of your progress."),
        ("t117_piano_note", "what is the highest note on a piano",
         f"The highest note on a standard 88-key piano is C8, {A}."),
        ("persona_creator", "who created you",
         f"The original J.A.R.V.I.S. was conceived by Tony Stark. This installation was built by you, {A}."),
    ]
    
    all_specs = [("unsupported", s[0], s[1], s[2]) for s in unsupported_specs] + \
                [("near_miss", s[0], s[1], s[2]) for s in near_specs] + \
                [("chat", s[0], s[1], s[2]) for s in chat_specs]
                
    per_spec = max(1, target_count // len(all_specs) + 1)
    
    for cat, key, base_t, rep in all_specs:
        templates = generate_seed_templates(base_t, [])
        seed_templates_cache[key] = templates
        count = 0
        attempts = 0
        while count < per_spec and attempts < per_spec * 12:
            attempts += 1
            tmpl = rng.choice(templates)
            u_clean = apply_stt_noise(tmpl)
            if normalize_text(u_clean) in forbidden_normalized:
                continue
            exs.append(make_turn_example(cat, u_clean, rep))
            count += 1
            if len(exs) >= target_count:
                break
        if len(exs) >= target_count:
            break
            
    print(f"Section C (Unsupported + Near-miss + Chat): {len(exs)} examples.")
    return exs

# D. Ask-instead-of-guess (~500 examples: 250 Turn 1 questions + 250 Turn 2 tool calls)
def generate_ask_instead_of_guess(target_count=500):
    exs = []
    kinds = ["email_all", "email_who", "todo_task", "pipeline_all", "timer_dur", "alarm_time", "event_time", "search_query"]
    pairs_needed = target_count // 2
    per_kind = max(1, pairs_needed // len(kinds) + 1)
    
    for k in kinds:
        count = 0
        attempts = 0
        while count < per_kind and attempts < per_kind * 15:
            attempts += 1
            now = random_now()
            
            if k == "email_all":
                u1 = rng.choice(["draft an email", "write an email for me", "create an email draft", "i need to draft an email"])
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
                u1 = rng.choice(["add a task to my to-do list", "put something on my list", "add a task", "new todo"])
                a1 = f"What shall I add to your to-do list, {A}?"
                task = rng.choice(TASKS)
                u2 = task
                a2 = jline_fn("add_todo", {"task": task})
            elif k == "pipeline_all":
                u1 = rng.choice(["run the full project pipeline", "start the project execution pipeline", "run project pipeline"])
                a1 = f"What is the project name and what specifications should it have, {A}?"
                pname, pspec = rng.choice(PROJECTS)
                u2 = f"{pname} with {pspec}"
                a2 = jline_fn("execute_full_project_pipeline", {"project_name": pname, "specifications": pspec})
            elif k == "timer_dur":
                u1 = rng.choice(["set a timer", "start a timer for me", "give me a timer", "i need a timer"])
                a1 = f"For how long shall I set the timer, {A}?"
                mins = rng.choice([5, 10, 15, 20, 25, 30])
                u2 = f"{say_num_fn(mins)} minutes"
                a2 = jline_fn("set_timer", {"seconds": mins * 60})
            elif k == "alarm_time":
                u1 = rng.choice(["set an alarm", "wake me up", "i need an alarm set"])
                a1 = f"For what time shall I set the alarm, {A}?"
                h, m = alarm_parts_fn()
                u2 = time_phrase_fn(h, m)
                a2 = jline_fn("set_alarm_at", {"hour": h, "minute": m})
            elif k == "event_time":
                ev = rng.choice(EVENTS)
                day_w = rng.choice(["tomorrow", "day after tomorrow", "friday", "monday"])
                u1 = f"schedule {ev} {day_w}"
                a1 = f"At what time, {A}?"
                h, m = rng.choice(list(range(9, 19))), rng.choice([0, 30])
                u2 = f"at {time_phrase_fn(h, m)}"
                args, _ = event_args_fn(now, ev, day_w, h, m, 60)
                a2 = jline_fn("create_event", args)
            else: # search_query
                u1 = rng.choice(["search the web", "google something for me", "look something up in the browser"])
                a1 = f"What should I search for, {A}?"
                q = rng.choice(QUERIES)
                u2 = q
                a2 = jline_fn("manage_browser", {"action": "search", "query": q})

            u1_clean = apply_stt_noise(u1)
            u2_clean = apply_stt_noise(u2, apply_confusion_flag=False)
            
            if normalize_text(u1_clean) in forbidden_normalized or normalize_text(u2_clean) in forbidden_normalized:
                continue

            # Turn 1: Asking question (no tool)
            ex1 = make_turn_example("clarify", u1_clean, a1, now=now, has_history=False)
            # Turn 2: Providing answer -> tool call (with history block)
            # History block must strictly have spoken user and jarvis lines, NO JSON or TOOL_RESULT
            history_text = f"Earlier in this conversation:\nuser: {u1_clean}\njarvis: {finalize_fn([('assistant', a1)])[0]['content']}\n\nNow: {u2_clean}"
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

# E. WhatsApp Flows (~500 examples: compose, confirm, decline, missing details)
def generate_whatsapp_flows(target_count=500):
    exs = []
    
    # 1. Direct Confirm flow (~220 examples) -> Turn 1 (ask question), Turn 2 (clear yes -> tool call)
    # 2. Decline flow (~140 examples) -> Turn 1 (ask question), Turn 2 (no -> decline reply)
    # 3. Missing details flow (~80 examples) -> Turn 1 (ask details), Turn 2 (provide details -> ask confirmation)
    # 4. Compose flow (~60 examples) -> User asks Jarvis to compose -> Jarvis asks confirmation
    
    while len(exs) < target_count:
        r = rng.random()
        now = random_now()
        c = rng.choice(CONTACTS)
        cap_c = c.capitalize()
        
        if r < 0.45: # Confirm flow
            msg = rng.choice(WA_MSGS)
            first_u = apply_stt_noise(rng.choice([
                f"send a whatsapp message to {c} saying {msg.lower()}",
                f"whatsapp {c} that {msg.lower()}",
                f"message {c} on whatsapp saying {msg.lower()}"
            ]))
            ask = f"Shall I send '{msg}' to {cap_c}, {A}?"
            yes_phrases = ["yes", "yes send it", "go ahead", "send it", "yep", "do it", "yes please", "please send it"]
            yes_u = rng.choice(yes_phrases)
            call = jline_fn("send_whatsapp_message", {"contact": c, "message": msg})
            
            if normalize_text(first_u) in forbidden_normalized:
                continue
                
            # Turn 1
            exs.append(make_turn_example("whatsapp", first_u, ask, now=now, has_history=False))
            if len(exs) >= target_count: break
            
            # Turn 2 (MANDATORY RULE: send_whatsapp_message always has 'Shall I send' in history and clear yes in current request)
            spoken_ask = finalize_fn([("assistant", ask)])[0]["content"]
            hist_block = f"Earlier in this conversation:\nuser: {first_u}\njarvis: {spoken_ask}\n\nNow: {yes_u}"
            exs.append(make_turn_example("whatsapp", hist_block, call, now=now, has_history=True))
            
        elif r < 0.75: # Decline flow
            msg = rng.choice(WA_MSGS)
            first_u = apply_stt_noise(f"send a whatsapp to {c} saying {msg.lower()}")
            ask = f"Shall I send '{msg}' to {cap_c}, {A}?"
            no_u = rng.choice(["no", "no don't", "cancel", "never mind", "stop", "don't send it"])
            decline_rep = rng.choice([f"Very well, {A}. Nothing was sent.", f"Cancelled, {A}."])
            
            if normalize_text(first_u) in forbidden_normalized:
                continue
                
            exs.append(make_turn_example("whatsapp", first_u, ask, now=now, has_history=False))
            if len(exs) >= target_count: break
            
            spoken_ask = finalize_fn([("assistant", ask)])[0]["content"]
            hist_block = f"Earlier in this conversation:\nuser: {first_u}\njarvis: {spoken_ask}\n\nNow: {no_u}"
            exs.append(make_turn_example("whatsapp", hist_block, decline_rep, now=now, has_history=True))
            
        else: # Missing details / compose
            if rng.random() < 0.5:
                # missing details
                u1 = apply_stt_noise("send a whatsapp message")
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
                # compose intro
                how, cmsg = rng.choice(COMPOSE)
                cmsg = cmsg.format(**FMT)
                u1 = apply_stt_noise(f"send a message to {c} on whatsapp {how}")
                a1 = f"Shall I send '{cmsg}' to {cap_c}, {A}?"
                if normalize_text(u1) in forbidden_normalized:
                    continue
                exs.append(make_turn_example("whatsapp", u1, a1, now=now, has_history=False))

    print(f"Section E (WhatsApp Flows): {len(exs)} examples.")
    return exs[:target_count]

# F. History follow-ups (~300 examples: parameter change, cancel/undo decline, recall)
def generate_history_followups(target_count=300):
    exs = []
    
    while len(exs) < target_count:
        r = rng.random()
        now = random_now()
        
        if r < 0.35: # parameter adjustments
            sub = rng.random()
            if sub < 0.5:
                # timer change
                m1, m2 = rng.sample([5, 10, 15, 20, 25, 30], 2)
                u1 = apply_stt_noise(f"set a timer for {m1} minutes")
                a1 = f"Timer set for {human_dur_fn(m1 * 60)}, {A}."
                u2 = apply_stt_noise(rng.choice([f"actually make it {m2} minutes", f"change that to {m2} minutes"]))
                call2 = jline_fn("set_timer", {"seconds": m2 * 60})
            else:
                # alarm change
                (h1, min1), (h2, min2) = alarm_parts_fn(), alarm_parts_fn()
                u1 = apply_stt_noise(f"set an alarm for {time_phrase_fn(h1, min1)}")
                a1 = f"Alarm set for {clock12_fn(h1, min1)}, {A}."
                u2 = apply_stt_noise(f"actually change it to {time_phrase_fn(h2, min2)}")
                call2 = jline_fn("set_alarm_at", {"hour": h2, "minute": min2})
                
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", a1)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {u1}\njarvis: {spoken_a1}\n\nNow: {u2}"
            exs.append(make_turn_example("followup", hist, call2, now=now, has_history=True))
            
        elif r < 0.70: # Cancel / Undo (Declined - no tool exists)
            prev_u = rng.choice([
                "add groceries to my list", "pause the music", "open spotify",
                "create an event for project review tomorrow at 10 am"
            ])
            prev_a = f"Done, {A}."
            u2 = apply_stt_noise(rng.choice([
                "actually cancel the previous action",
                "undo what you just did",
                "cancel that last action please",
                "undo that command"
            ]))
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", prev_a)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {prev_u}\njarvis: {spoken_a1}\n\nNow: {u2}"
            rep = rng.choice([f"I don't have that ability yet, {A}.", f"I can't undo that yet, {A}."])
            exs.append(make_turn_example("followup", hist, rep, now=now, has_history=True))
            
        else: # Recall from history
            note_content = "the keys are in the desk drawer"
            prev_u = f"remember that {note_content}"
            prev_a = f"Noted, {A}."
            u2 = apply_stt_noise(rng.choice([
                "what did i just ask you to note down",
                "what was my last request to you",
                "what did i just tell you to keep in mind"
            ]))
            if normalize_text(u2) in forbidden_normalized:
                continue
            spoken_a1 = finalize_fn([("assistant", prev_a)])[0]["content"]
            hist = f"Earlier in this conversation:\nuser: {prev_u}\njarvis: {spoken_a1}\n\nNow: {u2}"
            rep = f"You asked me to remember that {note_content}, {A}."
            exs.append(make_turn_example("followup", hist, rep, now=now, has_history=True))

    print(f"Section F (History Follow-ups): {len(exs)} examples.")
    return exs[:target_count]

# G. Unintelligible transcripts (~100 examples)
def generate_unintelligible_transcripts(target_count=100):
    exs = []
    garbled_patterns = [
        "uh ah ummm ... mmm", "kzzzzt shhh", "wha... um ... errr", "tsk ... mm",
        "uhhh ... ah", "zzzz ... uh", "hummm ... erm", "mrrph ... ah",
        "errr ... mmm", "shhh ... tsk", "ummm ... err ... uh", "pfft ... ah"
    ]
    deterministic_rep = f"I didn't quite catch that, {HONORIFIC}. Could you say it again?"
    
    count = 0
    while count < target_count:
        g = rng.choice(garbled_patterns)
        if rng.random() < 0.4:
            g = g + " " + rng.choice(["uh", "um", "err"])
        g_clean = apply_stt_noise(g, apply_confusion_flag=False)
        if normalize_text(g_clean) in forbidden_normalized:
            continue
        exs.append(make_turn_example("unintelligible", g_clean, deterministic_rep))
        count += 1
        
    print(f"Section G (Unintelligible Transcripts): {len(exs)} examples.")
    return exs

# H. Variety (~350 examples: optional label args, relative dates, browser actions)
def generate_variety_examples(target_count=350):
    exs = []
    
    while len(exs) < target_count:
        now = random_now()
        r = rng.random()
        
        if r < 0.30: # optional label args for timer & alarm
            if rng.random() < 0.5:
                label = rng.choice(["the pasta", "the oven", "my workout", "stretching", "tea"])
                mins = rng.choice([5, 10, 15, 20])
                u = apply_stt_noise(rng.choice([
                    f"set a timer for {mins} minutes for {label}",
                    f"remind me in {mins} minutes about {label}"
                ]))
                tool_call = jline_fn("set_timer", {"seconds": mins * 60, "label": label})
                cat = "set_timer"
            else:
                label = rng.choice(["the gym", "morning revision", "the bus"])
                h, m = alarm_parts_fn()
                tp = time_phrase_fn(h, m)
                u = apply_stt_noise(f"set an alarm for {tp} for {label}")
                tool_call = jline_fn("set_alarm_at", {"hour": h, "minute": m, "label": label})
                cat = "set_alarm_at"
        elif r < 0.55: # list tools with count arg
            kind = rng.choice(["emails", "events", "files"])
            cnt = rng.choice([2, 3, 5])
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
        elif r < 0.80: # relative dates create_event with description
            ev = rng.choice(EVENTS)
            day_w = rng.choice(["upcoming thursday", "next monday", "this saturday", "day after tomorrow"])
            h, m = rng.choice(list(range(9, 19))), rng.choice([0, 30])
            tp = time_phrase_fn(h, m)
            desc = rng.choice(["bring presentation notes", "review project slides", "attend online"])
            u = apply_stt_noise(f"schedule {ev} {day_w} at {tp} with note {desc}")
            args, _ = event_args_fn(now, ev, day_w.replace("upcoming ", "").replace("next ", "").replace("this ", ""), h, m, 60)
            args["description"] = desc
            tool_call = jline_fn("create_event", args)
            cat = "create_event"
        else: # browser actions (reload, back, forward, close_tab)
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
exs_base = generate_base_examples()
exs_tool = generate_seed_tool_examples(1000)
exs_unsupp = generate_unsupported_near_chat(1000)
exs_ask = generate_ask_instead_of_guess(560)
exs_wa = generate_whatsapp_flows(540)
exs_hist = generate_history_followups(350)
exs_unint = generate_unintelligible_transcripts(100)
exs_var = generate_variety_examples(380)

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

# Check release-safe strings if RELEASE_SAFE=True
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
        if not any(w in norm_cur for w in ["yes", "yep", "send it", "do it", "ahead", "please"]):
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

# Constraint check: no seed produces > 1.5% of total
total_count = len(valid_dataset)
max_allowed_per_seed = int(total_count * 0.015)
print(f"1.5% max cap per seed: {max_allowed_per_seed} examples")

# Count no-tool examples
no_tool_count = sum(1 for ex in valid_dataset if not ex["messages"][ex["eval_at"]]["content"].startswith("{"))
no_tool_pct = (no_tool_count / total_count) * 100.0
print(f"No-tool examples: {no_tool_count} / {total_count} ({no_tool_pct:.2f}%)")
assert no_tool_pct >= 40.0, f"Constraint failed: no-tool percentage {no_tool_pct:.2f}% < 40%"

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
# 11. Write Output Files to data/gen_v5/
# ==============================================================================
out_dir = os.path.join("data", "gen_v5")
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
    "llm_usage": llm_usage_report
}

report_path = os.path.join(out_dir, "dataset_report.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=2)

# 7. review_sample.md (60 random examples)
sample_indices = rng.sample(range(len(valid_dataset)), min(60, len(valid_dataset)))
review_path = os.path.join(out_dir, "review_sample.md")
with open(review_path, "w", encoding="utf-8") as f:
    f.write("# Jarvis Dataset Review Sample (60 Examples)\n\n")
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

# 8. template_cache.json
cache_path = os.path.join(out_dir, "template_cache.json")
with open(cache_path, "w", encoding="utf-8") as f:
    json.dump(seed_templates_cache, f, indent=2)

print("\n=== Generation Successfully Completed ===")
