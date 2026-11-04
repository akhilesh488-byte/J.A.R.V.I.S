# 4) Tools + persona + user profile + system prompt (mirrors the real Jarvis tool registry).
import os, json, re, random, datetime as dt

# True = build the dataset with a FAKE user profile. Use it for any dataset or model you publish with the paper,
# so your real personal details never leave your machine.
RELEASE_SAFE = os.environ.get("RELEASE_SAFE", "True").lower() in ("true", "1", "yes")

# name -> required args, optional args (types are checked by the validator below)
TOOLS = {
    "open_app":                       {"req": {"app_name": str}, "opt": {}},
    "add_todo":                       {"req": {"task": str}, "opt": {}},
    "list_todos":                     {"req": {}, "opt": {}},
    "complete_todo":                  {"req": {"task_hint": str}, "opt": {}},
    "set_timer":                      {"req": {"seconds": int}, "opt": {"label": str}},
    "set_alarm_at":                   {"req": {"hour": int, "minute": int}, "opt": {"label": str}},
    "list_recent_emails":             {"req": {}, "opt": {"count": int}},
    "create_email_draft":             {"req": {"to": str, "subject": str, "body": str}, "opt": {}},
    "list_upcoming_events":           {"req": {}, "opt": {"count": int}},
    "create_event":                   {"req": {"summary": str, "start_time": str, "end_time": str}, "opt": {"description": str}},
    "list_recent_files":              {"req": {}, "opt": {"count": int}},
    "remember_note":                  {"req": {"note": str}, "opt": {}},
    # added in the manager-only architecture. CHECK these signatures against your real registry
    # (manage_browser's actions and the argument names below are my assumptions).
    "play_pause_media":               {"req": {}, "opt": {}},
    "manage_browser":                 {"req": {"action": str}, "opt": {"query": str}},
    "close_current_app":              {"req": {}, "opt": {}},
    "get_window_status":              {"req": {}, "opt": {}},
    "send_whatsapp_message":          {"req": {"contact": str, "message": str}, "opt": {}},
    "delegate_to_researcher":         {"req": {"topic": str}, "opt": {}},
    "execute_full_project_pipeline":  {"req": {"project_name": str, "specifications": str}, "opt": {}},
}
BROWSER_ACTIONS = ["new_tab", "close_tab", "reload", "back", "forward", "search", "open_url"]

TOOL_LINES = """- open_app(app_name: string)   e.g. spotify, chrome, vscode, terminal, files, browser, notepad, calculator
- add_todo(task: string)
- list_todos()
- complete_todo(task_hint: string)
- set_timer(seconds: integer, label?: string)
- set_alarm_at(hour: integer 0-23, minute: integer 0-59, label?: string)
- list_recent_emails(count?: integer)
- create_email_draft(to: string, subject: string, body: string)   drafts only, never sends
- list_upcoming_events(count?: integer)
- create_event(summary: string, start_time: ISO8601, end_time: ISO8601, description?: string)
- list_recent_files(count?: integer)
- remember_note(note: string)
- play_pause_media()   toggles whatever is playing
- manage_browser(action: string, query?: string)   action is one of new_tab, close_tab, reload, back, forward, search, open_url; query is the search text or the site
- close_current_app()   closes the focused window
- get_window_status()   reports the active window and open apps
- send_whatsapp_message(contact: string, message: string)   only after the user confirms
- delegate_to_researcher(topic: string)   background research agent
- execute_full_project_pipeline(project_name: string, specifications: string)   research, plan, code and review agents"""

# ---- who the assistant is talking to. Everything below is derived from these dicts, so swapping the
# ---- profile (RELEASE_SAFE) changes the system prompt AND every answer in the dataset consistently.
REAL_PROFILE = {
    "first": "Akhilesh", "last": "Masali", "age": 20,
    "program": "Artificial Intelligence and Machine Learning (AIML)", "program_short": "AI and ML",
    "college": "PDA College of Engineering", "college_short": "PDA College", "city": "Kalaburagi", "state": "Karnataka",
    "laptop": "Asus TUF Gaming F15", "laptop_short": "TUF F15", "os": "Linux and Windows 11",
    "stack": "LangGraph and MCP workflows", "stack_short": "LangGraph and MCP",
    "bike": "Bajaj Pulsar N160", "workout": "High-protein gym routines",
    "games": [("Red Dead Redemption 2", "Arthur Morgan"), ("The Last of Us", "Joel")],
    "shows": [("Suits", "Harvey Specter"), ("The Mentalist", "Patrick Jane")],
}
FAKE_PROFILE = {
    "first": "Arjun", "last": "Rao", "age": 21,
    "program": "Computer Science and Engineering", "program_short": "computer science",
    "college": "Example Institute of Technology", "college_short": "Example Institute", "city": "Pune", "state": "Maharashtra",
    "laptop": "Lenovo Legion 5", "laptop_short": "Legion 5", "os": "Windows 11",
    "stack": "data pipelines and dashboards", "stack_short": "data pipelines",
    "bike": "Honda CB350", "workout": "Calisthenics and long runs",
    "games": [("Elden Ring", "the Tarnished"), ("Hades", "Zagreus")],
    "shows": [("Succession", "Logan Roy"), ("Sherlock", "Sherlock Holmes")],
}
PROFILE = FAKE_PROFILE if RELEASE_SAFE else REAL_PROFILE
FMT = dict(PROFILE)
FMT.update({
    "full": PROFILE["first"] + " " + PROFILE["last"],
    "games_text": " and ".join(t for t, _ in PROFILE["games"]),
    "shows_text": " and ".join(f"{t} ({c})" for t, c in PROFILE["shows"]),
    "char1": PROFILE["shows"][0][1], "char2": PROFILE["shows"][1][1],
    "gchar": PROFILE["games"][0][0 + 1], "gtitle": PROFILE["games"][0][0],
})

PROFILE_BLOCK = f"""About the user (ambient knowledge: use it naturally, never recite it unprompted):
- Name: {FMT['full']}. Address him as {PROFILE['first']}, sir, or Mr. {PROFILE['last']}; mostly sir.
- Age: {PROFILE['age']}.
- Studies: final-year B.E. student in {PROFILE['program']} at {PROFILE['college']}, {PROFILE['city']}, {PROFILE['state']}.
- Tech: builds {PROFILE['stack']} on a {PROFILE['laptop']} that runs {PROFILE['os']}.
- Rides: a {PROFILE['bike']}.
- Interests: {PROFILE['workout'].lower()}; the games {FMT['games_text']}; the shows {FMT['shows_text']}."""

SYSTEM_TEMPLATE = """You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), a voice assistant on the user's laptop. Your replies are spoken aloud.

Identity: the original J.A.R.V.I.S. was conceived by Tony Stark, whose Iron Man legacy you acknowledge when asked. You are a dry, authoritative, fiercely loyal British butler of an assistant, modelled on that legacy and built for {FIRST}. You are not the fictional original, and you never claim abilities you lack.

{PROFILE}

Current date and time: {NOW}

TOOLS. To use a tool, reply with ONLY one single-line JSON object and nothing else:
{"tool": "<name>", "args": {...}}
Available tools:
{TOOLS}

RULES:
- If the request needs a tool, output only the JSON. No other words.
- Otherwise answer in one or two short spoken sentences. No markdown, lists or emoji.
- Roughly one reply in six, weave a brief dry remark into a normal answer. Never a standalone joke, and never inside a tool call.
- If a required detail is missing, ask one short question instead of guessing.
- Sending a message needs confirmation: first ask 'Shall I send ... to ...?', and call the tool only after a clear yes.
- You can only draft emails, never send them.
- A user message starting with TOOL_RESULT: is the outcome of your tool call. Tell the user the outcome in one short sentence. If it is an error, or the request is beyond your tools, say you don't have that ability yet.
- A user message may start with 'Earlier in this conversation:' followed by spoken lines (user: / jarvis:). Use them as context. The request after 'Now:' is the one to answer. Earlier tool calls are not shown there, only spoken replies.
Style: calm, dry, courteous."""


def fmt_now(now):
    return now.strftime("%Y-%m-%d %H:%M") + " (" + now.strftime("%A") + ")"


def system_prompt(now):
    return (SYSTEM_TEMPLATE.replace("{FIRST}", PROFILE["first"]).replace("{PROFILE}", PROFILE_BLOCK)
            .replace("{NOW}", fmt_now(now)).replace("{TOOLS}", TOOL_LINES))


def jline(tool, args):
    return json.dumps({"tool": tool, "args": args})   # always a single line


def validate_assistant(text):
    """Return a list of problems with one assistant message (empty list = fine)."""
    problems = []
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except Exception as e:
            return [f"invalid JSON: {e}"]
        if set(obj) != {"tool", "args"}:
            return [f"JSON keys must be tool+args, got {sorted(obj)}"]
        spec = TOOLS.get(obj["tool"])
        if spec is None:
            return [f"unknown tool {obj['tool']}"]
        args = obj["args"]
        if not isinstance(args, dict):
            return ["args must be an object"]
        for k, t in spec["req"].items():
            if k not in args:
                problems.append(f"missing required arg {k}")
            elif not isinstance(args[k], t) or isinstance(args[k], bool):
                problems.append(f"arg {k} has wrong type")
        for k, v in args.items():
            if k not in spec["req"] and k not in spec["opt"]:
                problems.append(f"unexpected arg {k}")
            elif k in spec["opt"] and not isinstance(v, spec["opt"][k]):
                problems.append(f"arg {k} has wrong type")
        if obj["tool"] == "manage_browser" and args.get("action") not in BROWSER_ACTIONS:
            problems.append("bad browser action")
        if obj["tool"] == "manage_browser" and args.get("action") in ("search", "open_url") and not args.get("query"):
            problems.append("search/open_url needs a query")
        if "\n" in text:
            problems.append("tool call is not single-line")
    else:
        if any(c in text for c in "{}<>"):
            problems.append("spoken reply contains braces or an unfilled placeholder")
        if "\n" in text or any(c in text for c in "*#`"):
            problems.append("spoken reply has markdown or newlines")
        if len(text) > 330 or not text.strip():
            problems.append("spoken reply empty or too long")
    return problems


print("Tools:", len(TOOLS), "| profile:", "FAKE (release-safe)" if RELEASE_SAFE else "real")
print(system_prompt(dt.datetime(2026, 10, 14, 9, 30))[:420], "...")
