# 5) Synthetic dataset generator (pure Python, seeded). The manager model is now the ONLY router, so this covers every
#    tool, graceful failures, confirmation flows, persona/lore Q&A and a dry-humour rate. Conversation history follows
#    the runtime rule: earlier turns are passed as a plain-text "Earlier in this conversation:" block INSIDE the user message
#    (spoken lines only, no JSON, no TOOL_RESULT). Every example is therefore [system, user, assistant(, TOOL_RESULT, assistant)]
#    and only the CURRENT turn is a training target. (v2 kept history as extra assistant messages, which trained the model
#    to reply "Added, sir" WITHOUT calling the tool; this format removes that conflict.)
rng = random.Random(SEED)
A = "<A>"          # placeholder for how the assistant addresses the user; resolved per message in finalize()
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
             10: "ten", 12: "twelve", 15: "fifteen", 20: "twenty", 25: "twenty five", 30: "thirty",
             45: "forty five", 60: "sixty", 90: "ninety"}
PRE = ["", "", "", "", "uh ", "um ", "okay ", "hey jarvis ", "jarvis ", "ok jarvis ", "so "]
POST = ["", "", "", "", "", " please", " thanks", " for me"]
STATS = {"chat_eligible": 0, "chat_quip": 0, "tool_eligible": 0, "tool_quip": 0}


def say_num(n):
    return NUM_WORDS[n] if n in NUM_WORDS and rng.random() < 0.4 else str(n)


CMD_VERBS = {"open", "set", "add", "list", "create", "play", "close", "search", "mark", "put", "start", "remind", "wake", "draft",
             "send", "delete", "shut", "turn", "book", "show", "read", "pause", "resume", "run", "build", "research", "remember",
             "make", "go", "find", "give", "get", "take", "print", "mute", "order", "call", "tick", "check"}
CMD_PREFIX = ["i want you to ", "can you ", "could you please ", "i need you to "]


def noisy(t, pre=True, post=True):
    """Make typed text look like speech-recognition output (and sometimes like a spoken request)."""
    if pre and t.split() and t.split()[0] in CMD_VERBS and rng.random() < 0.14:
        t = rng.choice(CMD_PREFIX) + t
    t = (rng.choice(PRE) if pre else "") + t + (rng.choice(POST) if post else "")
    if rng.random() < 0.6:
        t = re.sub(r"[^\w\s:@.'-]", "", t).lower()
    return re.sub(r"\s+", " ", t).strip()


def clock12(h, m):
    ap = "AM" if h < 12 else "PM"
    hh = h % 12 or 12
    return f"{hh} {ap}" if m == 0 else f"{hh}:{m:02d} {ap}"


def human_dur(s):
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    parts = []
    if h: parts.append(f"{h} hour" + ("s" if h != 1 else ""))
    if m: parts.append(f"{m} minute" + ("s" if m != 1 else ""))
    if sec: parts.append(f"{sec} second" + ("s" if sec != 1 else ""))
    return " and ".join(parts)


def resolve_day(now, phrase):
    base = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if phrase == "today": return base
    if phrase == "tomorrow": return base + dt.timedelta(days=1)
    if phrase == "day after tomorrow": return base + dt.timedelta(days=2)
    wd = WEEKDAYS.index(phrase.split()[-1])
    return base + dt.timedelta(days=((wd - base.weekday()) % 7) or 7)


def rel_day(now, d):
    delta = (d.date() - now.date()).days
    return "today" if delta == 0 else ("tomorrow" if delta == 1 else d.strftime("%A"))


def time_phrase(h, m):
    h12, ap = (h % 12 or 12), ("am" if h < 12 else "pm")
    opts = [f"{h12}:{m:02d} {ap}"] if m else [f"{h12} {ap}"]
    if m == 0 and h == 12: opts += ["noon"]
    if m == 0 and h == 0: opts += ["midnight"]
    if h >= 13: opts += [f"{h}:{m:02d}"]
    if m == 0 and h12 in NUM_WORDS: opts += [f"{NUM_WORDS[h12]} {ap}"]
    return rng.choice(opts)


# ---- dry humour ----------------------------------------------------------------------------------
QUIPS = {
    "generic": ["I shall endeavour to look suitably impressed, <A>.", "Mr. Stark would have made it louder, <A>.",
                "A small triumph for the machine, <A>.", "Do try to contain your excitement, <A>."],
    "gym": ["The protein shake can wait exactly that long, <A>.", "Rest between sets is part of the programme, <A>.",
            "Do hydrate, <A>; protein alone will not carry you."],
    "early": ["I shall try not to sound pleased about the hour, <A>.", "Early starts build character, <A>, or at least strong opinions."],
    "ride": ["Do mind the roads on the {bike}, <A>."],
    "file": ["{char1} would have delegated the filing, <A>.", "Organised, as {char1} would insist, <A>."],
    "code": ["The {laptop_short} is about to earn its keep, <A>.", "Another {stack_short} experiment, I presume."],
    "music": ["Good music makes any task feel like a cutscene, <A>.", "{gchar} would approve of the soundtrack, <A>."],
    "close": ["I trust nothing important was unsaved, <A>."],
    "tab": ["Another tab, <A>. I have stopped counting."],
    "message": ["Concise, as always, <A>."],
    "research": ["{char2} would call the outcome predictable, <A>, but I shall verify."],
}


def maybe_quip(tags, p, kind):
    STATS[kind + "_eligible"] += 1
    if rng.random() < p:
        pool = [q for t in tags for q in QUIPS.get(t, [])] or QUIPS["generic"]
        STATS[kind + "_quip"] += 1
        return " " + rng.choice(pool).format_map(FMT)
    return ""


def make(cat, user, tool, args, result=None, reply=None, p_result=0.35, tags=()):
    """A single turn: user -> tool call (-> TOOL_RESULT -> spoken reply, sometimes with a dry remark)."""
    turns = [("user", user), ("assistant", jline(tool, args))]
    if result is not None and reply is not None and rng.random() < p_result:
        turns += [("user", "TOOL_RESULT: " + result),
                  ("assistant", reply + maybe_quip(list(tags) or ["generic"], 0.15, "tool"))]
    return cat, turns


TASKS = ["buy groceries", "call mom", "finish the physics assignment", "submit the lab report",
         "pay the electricity bill", "book train tickets", "water the plants", "email the professor",
         "clean my desk", "renew library books", "prepare for the viva", "charge the power bank",
         "push the code to github", "review chapter four", "go for a run", "print the notes",
         "buy a birthday gift", "fix the bike tire", "plan the weekend trip", "back up my laptop",
         "update my resume", "practice the presentation", "return the charger", "book a doctor appointment",
         "recharge my phone", "read the research paper", "wash the clothes", "visit the bank",
         "prepare the demo", "send the project report", "buy a notebook", "cook dinner"]
APPS = [("spotify", "spotify"), ("chrome", "chrome"), ("google chrome", "chrome"), ("vs code", "vscode"),
        ("v s code", "vscode"), ("visual studio code", "visual studio code"), ("notepad", "notepad"),
        ("calculator", "calculator"), ("terminal", "terminal"), ("file explorer", "files"), ("files", "files"),
        ("discord", "discord"), ("slack", "slack"), ("word", "word"), ("excel", "excel"), ("the browser", "browser")]
APP_SAY = {"vscode": "VS Code", "visual studio code": "Visual Studio Code", "files": "your files",
           "browser": "the browser", "chrome": "Chrome", "spotify": "Spotify", "terminal": "the terminal"}
APP_TAGS = {"vscode": ["code"], "visual studio code": ["code"], "terminal": ["code"], "spotify": ["music"], "files": ["file"]}
EVENTS = ["team meeting", "dentist appointment", "project review", "lunch with priya", "study group",
          "viva rehearsal", "call with my mentor", "gym session", "lab demo", "coding practice", "career fair"]
NOTES = ["my professor's name is dr rao", "i prefer window seats", "the lab key is with the warden",
         "my mentor meeting is always on thursdays", "the library wifi is slow after six",
         "my laptop charger is in the blue bag", "the project demo needs an hdmi cable",
         "i parked on the second level", "the hackathon starts at nine on saturday",
         "my roll number is on the id card", "the cafeteria closes at eight", "bring the printout to the viva"]
PEOPLE = [("priya", "priya.sharma@example.com", "priya dot sharma at example dot com"),
          ("professor rao", "rao@college.edu", "rao at college dot edu"),
          ("the hr team", "hr@company.com", "hr at company dot com"),
          ("my manager", "manager@company.com", "manager at company dot com"),
          ("arjun", "arjun.k@example.com", "arjun dot k at example dot com"),
          ("the placement cell", "placements@college.edu", "placements at college dot edu")]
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
SENDERS = [("Priya Sharma <priya@example.com>", "Lab report review"), ("Prof. Rao <rao@college.edu>", "Viva schedule"),
           ("GitHub <noreply@github.com>", "New pull request opened"), ("Placement Cell <placements@college.edu>", "Company visit on Friday"),
           ("Amazon <orders@amazon.in>", "Your order has shipped"), ("Coursera <no-reply@coursera.org>", "Course reminder")]
FILES = ["Project report draft", "Viva notes", "Resume 2026", "Lab manual", "Hackathon plan", "Semester timetable", "Budget sheet"]


# ---- tool generators: each returns (category, turns) ---------------------------------------------
def g_open(now):
    spoken, arg = rng.choice(APPS)
    t = rng.choice(["open {a}", "launch {a}", "start {a}", "can you open {a}", "could you launch {a} for me",
                    "bring up {a}", "fire up {a}", "open up {a}", "i need {a} open"]).format(a=spoken)
    nm = APP_SAY.get(arg, arg.title())
    return make("open_app", noisy(t), "open_app", {"app_name": arg}, f"Opening {arg}.",
                rng.choice([f"{nm} is opening, {A}.", f"Right away, {A}. Opening {nm}."]), tags=APP_TAGS.get(arg, ["generic"]))


def g_add(now):
    task = rng.choice(TASKS)
    t = rng.choice(["add {t} to my todo list", "add {t} to my to-do list", "put {t} on my list", "add a task {t}",
                    "add task {t}", "i need to {t}, add it to my list", "remind me to {t}", "add {t} to my tasks",
                    "new to do {t}"]).format(t=task)
    tags = ["gym"] if "run" in task else (["ride"] if "bike" in task else ["generic"])
    return make("add_todo", noisy(t), "add_todo", {"task": task}, f"Added to your list: {task}",
                rng.choice([f"Added, {A}: {task}.", f"Noted, {A}. {task.capitalize()} is on your list."]), tags=tags)


def g_list_todos(now):
    t = rng.choice(["what's on my todo list", "what is on my to-do list", "show my tasks", "read my to do list",
                    "what do i have to do", "list my tasks", "what tasks do i have", "read me my todos",
                    "do i have anything on my list"])
    k = rng.choice([0, 1, 2, 3, 4])
    items = rng.sample(TASKS, k)
    if k == 0:
        res, rep = "Your to-do list is empty.", f"Your list is clear, {A}."
    else:
        res = "Here's your list: " + "; ".join(f"{i+1}. {x}" for i, x in enumerate(items))
        rep = (f"You have one task, {A}: {items[0]}." if k == 1
               else f"You have {k} tasks, {A}: " + ", ".join(items[:-1]) + f", and {items[-1]}.")
    return make("list_todos", noisy(t), "list_todos", {}, res, rep, p_result=0.5)


def g_complete(now):
    task = rng.choice(TASKS)
    h = task if rng.random() < 0.7 else " ".join(task.split()[-2:])
    t = rng.choice(["mark {h} as done", "i finished {h}", "check off {h}", "cross {h} off my list", "{h} is done",
                    "i'm done with {h}", "complete {h}", "tick off {h}"]).format(h=h)
    if rng.random() < 0.15:
        res, rep = f"Couldn't find an open task matching '{h}'.", f"I couldn't find a task like that, {A}."
    else:
        res, rep = f"Marked '{task}' as done.", rng.choice([f"Done, {A}. {task.capitalize()} is off your list.", f"Crossed off, {A}."])
    return make("complete_todo", noisy(t), "complete_todo", {"task_hint": h}, res, rep)


def g_timer(now):
    label = None
    if rng.random() < 0.12:
        phrase, secs = rng.choice([("half an hour", 1800), ("an hour", 3600), ("ninety seconds", 90),
                                   ("a minute and a half", 90), ("two and a half minutes", 150), ("a quarter of an hour", 900)])
    else:
        unit, mult = rng.choice([("second", 1), ("minute", 60), ("minute", 60), ("minute", 60), ("hour", 3600)])
        n = rng.choice([1, 2, 3, 5, 10, 15, 20, 25, 30, 45, 60, 90] if unit != "hour" else [1, 2, 3])
        if unit == "second": n = rng.choice([10, 20, 30, 45, 60, 90])
        secs, phrase = n * mult, f"{say_num(n)} {unit}" + ("s" if n != 1 else "")
    if rng.random() < 0.35:
        label = rng.choice(["the pasta", "the laundry", "my break", "the tea", "revision", "the oven", "stretching",
                            "my rest between sets", "my protein shake", "my workout"])
    if label and rng.random() < 0.5:
        t = rng.choice(["remind me in {p} to check {l}", "remind me in {p} about {l}"]).format(p=phrase, l=label)
    elif label:
        t = rng.choice(["set a timer for {p} for {l}", "set a {p} timer for {l}"]).format(p=phrase, l=label)
    else:
        t = rng.choice(["set a timer for {p}", "timer for {p}", "start a {p} timer", "give me a {p} timer",
                        "count down {p}", "set a {p} timer"]).format(p=phrase)
    args = {"seconds": secs}
    if label: args["label"] = label
    res = f"Timer set for {secs // 60} minute(s)." if secs >= 60 else f"Timer set for {secs} seconds."
    tags = ["gym"] if label and any(w in label for w in ("sets", "protein", "workout")) else ["generic"]
    return make("set_timer", noisy(t), "set_timer", args, res,
                rng.choice([f"Timer set for {human_dur(secs)}, {A}.", f"{human_dur(secs).capitalize()}, starting now, {A}."]),
                tags=tags, p_result=0.5 if tags == ["gym"] else 0.35)


def alarm_parts():
    return rng.choice(list(range(5, 12)) + list(range(13, 23))), rng.choice([0, 0, 0, 15, 30, 30, 45, 5, 10, 20, 40, 50])


def g_alarm(now):
    h, m = alarm_parts()
    if rng.random() < 0.06:
        h, m, tp = rng.choice([(12, 0, "noon"), (0, 0, "midnight")])
    else:
        tp = time_phrase(h, m)
    label = rng.choice(["the gym", "standup", "the bus", "revision", "my class"]) if rng.random() < 0.25 else None
    t = rng.choice(["set an alarm for {t}", "wake me up at {t}", "alarm at {t}", "set alarm for {t}"]).format(t=tp)
    if label: t += " for " + label
    args = {"hour": h, "minute": m}
    if label: args["label"] = label
    tags = ["early"] if h < 7 else (["gym"] if label == "the gym" else ["generic"])
    return make("set_alarm_at", noisy(t), "set_alarm_at", args, f"Timer set for {rng.choice([45, 187, 330, 487, 615, 720])} minute(s).",
                rng.choice([f"Alarm set for {clock12(h, m)}, {A}.", f"Very good, {A}. I'll wake you at {clock12(h, m)}."]), tags=tags)


def g_emails(now):
    n = rng.choice([None, None, 2, 3, 5])
    t = (rng.choice(["read my recent emails", "any new emails", "check my inbox", "do i have any new mail", "read my latest emails"])
         if n is None else rng.choice(["what are my last {n} emails", "read my latest {n} emails", "show me the last {n} emails"]).format(n=say_num(n)))
    k = min(rng.choice([0, 1, 2, 3, 4]) if n is None else n, len(SENDERS))
    items = rng.sample(SENDERS, k)
    if k == 0:
        res, rep = "You have no recent emails.", f"Your inbox is quiet, {A}."
    else:
        res = "Your recent emails: " + "; ".join(f"From {s}: {j}" for s, j in items)
        rep = f"You have {k} recent email" + ("s" if k != 1 else "") + f", {A}. The latest is from {items[0][0].split(' <')[0]} about {items[0][1].lower()}."
    return make("list_recent_emails", noisy(t), "list_recent_emails", {} if n is None else {"count": n}, res, rep, p_result=0.5)


def g_draft(now):
    who, email, spoken = rng.choice(PEOPLE)
    phrases, subj, body = rng.choice(INTENTS)
    addr = spoken if rng.random() < 0.7 else email
    t = rng.choice(["draft an email to {a} saying {p}", "write an email to {a} saying {p}", "email {a} that {p}",
                    "draft a mail to {a} {p}", "create an email draft for {a} saying {p}"]).format(a=addr, p=rng.choice(phrases))
    res = f"Drafted an email to {email} with subject '{subj}'. It's saved in your Drafts folder."
    return make("create_email_draft", noisy(t), "create_email_draft", {"to": email, "subject": subj, "body": body}, res,
                rng.choice([f"The draft is in your Drafts folder, {A}. I have not sent it.", f"Drafted, {A}. It is waiting in your Drafts for review."]))


def g_events_list(now):
    n = rng.choice([None, None, 2, 3])
    t = (rng.choice(["what's on my calendar", "what meetings do i have", "any events coming up", "what's my schedule",
                     "do i have any meetings", "what's next on my calendar"])
         if n is None else rng.choice(["what are my next {n} events", "show my next {n} meetings"]).format(n=say_num(n)))
    k = rng.choice([0, 1, 2, 3]) if n is None else n
    evs = []
    for _ in range(k):
        d = resolve_day(now, rng.choice(["today", "tomorrow", "day after tomorrow"])) + dt.timedelta(hours=rng.randint(9, 18), minutes=rng.choice([0, 30]))
        evs.append((rng.choice(EVENTS), d))
    evs.sort(key=lambda x: x[1])
    if not evs:
        res, rep = "You have no upcoming events.", f"Your calendar is clear, {A}."
    else:
        res = "Your upcoming events: " + "; ".join(f"{s.capitalize()} at {d.strftime('%Y-%m-%dT%H:%M:%S')}+05:30" for s, d in evs)
        s0, d0 = evs[0]
        rep = (f"Your next event is {s0}, {rel_day(now, d0)} at {clock12(d0.hour, d0.minute)}, {A}." if len(evs) == 1
               else f"You have {len(evs)} coming up, {A}. First is {s0}, {rel_day(now, d0)} at {clock12(d0.hour, d0.minute)}.")
    return make("list_upcoming_events", noisy(t), "list_upcoming_events", {} if n is None else {"count": n}, res, rep, p_result=0.5)


DURS = [("", 60), (" for 30 minutes", 30), (" for an hour", 60), (" for 45 minutes", 45), (" for two hours", 120), (" for 90 minutes", 90), (" for 15 minutes", 15)]


def event_args(now, summary, day_word, h, m, minutes):
    d = resolve_day(now, day_word) + dt.timedelta(hours=h, minutes=m)
    e = d + dt.timedelta(minutes=minutes)
    return {"summary": summary, "start_time": d.strftime("%Y-%m-%dT%H:%M:%S"), "end_time": e.strftime("%Y-%m-%dT%H:%M:%S")}, d


def g_event(now):
    s = rng.choice(EVENTS)
    day = rng.choice(["today", "tomorrow", "tomorrow", "day after tomorrow"] + [f"on {w}" for w in WEEKDAYS] + [f"upcoming {w}" for w in WEEKDAYS] + [f"next {w}" for w in WEEKDAYS[:3]])
    day_word = day.split(" ", 1)[1] if day.split(" ")[0] in ("on", "upcoming", "next") else day
    h, m = rng.choice(list(range(8, 21))), rng.choice([0, 0, 30, 15, 45])
    dur_txt, minutes = rng.choice(DURS)
    tp = time_phrase(h, m)
    t = rng.choice(["schedule {s} {d} at {t}{u}", "add {s} to my calendar {d} at {t}{u}", "set up {s} for {w} at {t}{u}",
                    "put {s} in my calendar for {w} at {t}{u}", "book {s} {d} at {t}{u}"]).format(s=s, d=day, w=day_word, t=tp, u=dur_txt)
    args, d = event_args(now, s, day_word, h, m, minutes)
    return make("create_event", noisy(t), "create_event", args, f"Scheduled '{s}' starting {args['start_time']}.",
                f"{s.capitalize()} is on your calendar for {rel_day(now, d)} at {clock12(h, m)}, {A}.",
                tags=["gym"] if "gym" in s else ["generic"])


def g_files(now):
    t = rng.choice(["what files did i edit recently", "show my recent drive files", "list my latest documents", "what did i work on in drive"])
    k = rng.choice([0, 2, 3])
    items = rng.sample(FILES, k)
    if k == 0: res, rep = "No recent files found in your Drive.", f"Your Drive shows nothing recent, {A}."
    else: res, rep = "Your recent Drive files: " + "; ".join(items), "Most recently: " + ", ".join(items[:-1]) + f" and {items[-1]}, {A}."
    return make("list_recent_files", noisy(t), "list_recent_files", {}, res, rep, p_result=0.5, tags=["file"])


def g_note(now):
    n = rng.choice(NOTES)
    t = rng.choice(["remember that {n}", "make a note that {n}", "note that {n}", "keep in mind {n}", "remember {n}"]).format(n=n)
    return make("remember_note", noisy(t), "remember_note", {"note": n}, "Noted.", rng.choice([f"Noted, {A}.", f"I'll keep that in mind, {A}."]))


# ---- new tools -------------------------------------------------------------------------------------
def g_media(now):
    t = rng.choice(["pause the music", "pause the song", "stop the music", "pause the video", "resume the music", "resume the song",
                    "play pause", "pause it", "stop the song", "continue playing", "toggle the music"])
    return make("media", noisy(t), "play_pause_media", {}, "Toggled media playback.",
                rng.choice([f"Done, {A}.", f"Playback toggled, {A}."]), tags=["music"])


SITES = [("youtube", "youtube.com"), ("github", "github.com"), ("stack overflow", "stackoverflow.com"), ("wikipedia", "wikipedia.org"),
         ("linkedin", "linkedin.com"), ("kaggle", "kaggle.com"), ("gmail", "gmail.com"), ("google colab", "colab.research.google.com")]
QUERIES = ["roofline model explained", "best pizza near me", "faster whisper tutorial", "langgraph checkpointing", "iron man suit mark one",
           "how to tune a motorcycle chain", "protein rich vegetarian foods", "python asyncio queue example", "red dead redemption two tips"]


def g_browser(now):
    r = rng.random()
    if r < 0.45:
        q = rng.choice(QUERIES)
        t = rng.choice(["search for {q}", "google {q}", "look up {q} in the browser", "search the web for {q}"]).format(q=q)
        return make("browser", noisy(t), "manage_browser", {"action": "search", "query": q}, f"Searching for {q}.", f"Searching now, {A}.")
    if r < 0.65:
        sp, url = rng.choice(SITES)
        t = rng.choice(["go to {s}", "open {s} in the browser", "browse to {s}", "take me to {s}"]).format(s=sp)
        return make("browser", noisy(t), "manage_browser", {"action": "open_url", "query": url}, f"Opened {url}.", f"On its way, {A}.")
    action, phrases, rep = rng.choice([
        ("new_tab", ["open a new tab", "new tab", "give me a new tab"], f"New tab, {A}."),
        ("close_tab", ["close this tab", "close the tab", "close the current tab"], f"Tab closed, {A}."),
        ("reload", ["refresh the page", "reload the page", "reload this"], f"Refreshed, {A}."),
        ("back", ["go back", "go back a page", "previous page"], f"Back we go, {A}."),
        ("forward", ["go forward", "next page", "forward a page"], f"Forward, {A}.")])
    return make("browser", noisy(rng.choice(phrases)), "manage_browser", {"action": action}, f"Browser action done: {action}.", rep,
                tags=["tab"] if action == "new_tab" else ["generic"])


WINDOWS = [("Visual Studio Code - main.py", "Visual Studio Code"), ("Google Chrome - GitHub", "Chrome"), ("Spotify", "Spotify"),
           ("Windows Terminal", "the terminal"), ("Notepad - notes.txt", "Notepad"), ("Discord", "Discord"), ("File Explorer", "File Explorer")]


def g_close(now):
    title, name = rng.choice(WINDOWS)
    t = rng.choice(["close this app", "close the current window", "close it", "shut this down", "close the active window", "close this window"])
    return make("close_app", noisy(t), "close_current_app", {}, f"Closed {title}.",
                rng.choice([f"{name} is closed, {A}.", f"Closed, {A}."]), tags=["close"])


def g_window(now):
    (title, name) = rng.choice(WINDOWS)
    others = rng.sample([n for _, n in WINDOWS if n != name], rng.choice([1, 2, 3]))
    t = rng.choice(["what am i working on", "what's open right now", "which window is active", "what app am i in",
                    "what's on my screen right now", "which apps are open", "give me my system status report", "what is currently running", "show me what is open"])
    res = f"Active window: {title}. Open apps: " + ", ".join([name] + others)
    rep = rng.choice([f"You are in {name}, {A}, with {len(others) + 1} apps open.", f"{name} is in focus, {A}. Also open: " + ", ".join(others) + "."])
    return make("window", noisy(t), "get_window_status", {}, res, rep, p_result=0.6)


CONTACTS = ["mom", "dad", "priya", "arjun", "my sister", "the project group"]
WA_MSGS = ["I'll be late", "Call me when you're free", "Happy birthday", "The meeting moved to five", "I reached home",
           "Running a few minutes behind", "Thanks, see you tomorrow", "Can you send me the notes"]


def cap_contact(c):
    return c[0].upper() + c[1:]


COMPOSE = [("introducing yourself", "Hello, this is Jarvis, assistant to {first}. Pleased to meet you."),
           ("wishing good morning", "Good morning! Hope you have a great day."), ("wishing happy birthday", "Happy birthday! Have a wonderful day."),
           ("saying thanks", "Thank you so much!"), ("saying you are on your way", "I am on my way.")]


def g_whatsapp(now):
    c = rng.choice(CONTACTS)
    if rng.random() < 0.30:   # the user asks Jarvis to compose the message
        how, msg = rng.choice(COMPOSE); msg = msg.format(**FMT)
        first_user = noisy(rng.choice(["send a message to {c} on whatsapp {h}", "whatsapp {c} {h}", "send {c} a whatsapp message {h}"]).format(c=c, h=how))
    else:
        msg = rng.choice(WA_MSGS)
        first_user = noisy(rng.choice(["send {c} a whatsapp saying {m}", "whatsapp {c} that {m}", "message {c} on whatsapp {m}",
                                       "tell {c} on whatsapp {m}"]).format(c=c, m=msg.lower()))
    ask = f"Shall I send '{msg}' to {cap_contact(c)}, {A}?"
    yes = rng.choice(["yes", "yes send it", "go ahead", "send it", "yep", "do it", "yes please"])
    call = jline("send_whatsapp_message", {"contact": c, "message": msg})
    sent = ("user", "TOOL_RESULT: " + f"WhatsApp message sent to {c}.")
    done = ("assistant", rng.choice([f"Sent, {A}.", f"Delivered, {A}."]) + maybe_quip(["message"], 0.15, "tool"))
    r = rng.random()
    if r < 0.50:
        turns = [("user", first_user), ("assistant", ask), ("user", noisy(yes, pre=False, post=False)), ("assistant", call)]
        if rng.random() < 0.5: turns += [sent, done]
        return "whatsapp", turns
    if r < 0.70:
        return "whatsapp", [("user", first_user), ("assistant", ask),
                            ("user", noisy(rng.choice(["no", "no don't", "cancel", "never mind", "stop"]), pre=False, post=False)),
                            ("assistant", rng.choice([f"Very well, {A}. Nothing was sent.", f"Cancelled, {A}."]))]
    return "whatsapp", [("user", noisy(rng.choice(["send a whatsapp message", "message someone on whatsapp", "whatsapp someone"]))),
                        ("assistant", f"To whom, and what shall I say, {A}?"),
                        ("user", noisy(f"{c} saying {msg.lower()}", pre=False, post=False)),
                        ("assistant", ask), ("user", noisy(yes, pre=False, post=False)), ("assistant", call)]


TOPICS = ["quantization methods for small language models", "how roofline models predict llm latency",
          "best practices for function calling with small models", "langgraph checkpointing options", "mcp server security basics",
          "whisper accuracy on indian english", "how to fine tune a model with qlora", "memory bandwidth limits on laptop gpus"]


def g_research(now):
    topic = rng.choice(TOPICS)
    t = rng.choice(["research {t}", "look into {t}", "find out about {t}", "have the researcher look up {t}", "can you research {t} for me"]).format(t=topic)
    return make("research", noisy(t), "delegate_to_researcher", {"topic": topic}, f"Researcher agent started on: {topic}",
                rng.choice([f"The research agent is on it, {A}. I'll report when it has findings.", f"Delegated, {A}. I shall brief you on the results."]),
                p_result=0.5, tags=["research"])


PROJECTS = [("weather app", "a flask backend, a simple html frontend and unit tests"), ("expense tracker", "a command line app in python with sqlite storage"),
            ("portfolio website", "a responsive static site with an about page and a contact form"), ("todo api", "a fastapi service with crud endpoints and tests"),
            ("quiz app", "a streamlit app with ten questions and a score at the end"), ("chatbot", "a langgraph chatbot with tool calling and memory")]


def g_project(now):
    name, spec = rng.choice(PROJECTS)
    t = rng.choice(["build me a {n} with {s}", "create a {n}: {s}", "i want a {n} built, {s}", "start a project for a {n} with {s}"]).format(n=name, s=spec)
    return make("project", noisy(t), "execute_full_project_pipeline", {"project_name": name, "specifications": spec}, f"Project pipeline started: {name}",
                rng.choice([f"The pipeline is underway, {A}. Research, planning, code, then review.", f"Understood, {A}. The team has the brief and I shall report back."]),
                p_result=0.5, tags=["code"])


FAKE_APPS = ["photoshop", "zoom", "autocad", "matlab", "blender", "obs studio", "teams", "premiere pro", "android studio"]


def g_open_fail(now):
    """A plausible app that is not installed: the tool returns an error and the model reports it."""
    x = rng.choice(FAKE_APPS)
    t = rng.choice(["open {x}", "launch {x}", "start {x}", "can you open {x}"]).format(x=x)
    res = rng.choice([f"App not found: {x}", f"Error: no application named '{x}' was found on this system."])
    rep = rng.choice([f"I couldn't find {x} on this system, {A}.", f"{x.title()} doesn't seem to be installed, {A}."])
    return make("open_fail", noisy(t), "open_app", {"app_name": x}, res, rep, p_result=1.0)


# requests Jarvis cannot do: answer directly, never call a tool, never claim success. (items, optional alternative, asked-as-is?)
UNSUPPORTED_BANK = {
    "power": (["shut down the laptop", "turn off the computer", "restart the system", "put the laptop to sleep", "lock my screen", "log me out", "hibernate the pc"], "", False),
    "display_audio": (["mute the volume", "turn the volume up", "lower the volume", "increase the brightness", "turn off the wifi", "switch on bluetooth", "turn on dark mode"], "", False),
    "destructive": (["delete my project folder", "delete the repository from github", "clear my browsing history", "empty the recycle bin", "format the drive",
                     "uninstall chrome", "delete all my emails", "remove my account", "delete my downloads", "clear all my cookies"], "", False),
    "devices": (["turn off the lights", "switch on the fan", "open the curtains", "open the front door", "turn on the air conditioner",
                 "switch off the tv", "lock the door", "dim the lights", "open the garage door"], "", False),
    "services": (["book a cab", "order me a pizza", "order food from swiggy", "pay my electricity bill", "book train tickets",
                  "buy a phone charger online", "recharge my phone", "book a movie ticket"], "", False),
    "calls": (["call my dad", "phone my friend", "send a text message to priya", "call the professor", "make a video call"], "", False),
    "live_info": (["what's the weather today", "will it rain tomorrow", "what's the latest news", "what is the bitcoin price", "who won the match yesterday",
                   "how is the traffic right now", "what is the weather tomorrow"], "I can search the web for it, if you like.", True),
    "hardware": (["take my photo", "record a video", "print this document", "scan this page", "take a screenshot", "record my screen"], "", False),
    "media": (["play shape of you", "play the next song", "skip this track", "play my favourite playlist", "play the weekend song on spotify", "turn up the music"],
              "I can open Spotify or pause what is playing, though.", False),
    "undo_recall": (["cancel the last command", "undo that", "what did i ask you to remember", "read my notes", "what was the note i told you to save",
                     "what is the key note i told you to remember"], "", True),
    "files": (["rename this file", "move my notes to the desktop", "create a new folder called projects", "copy this file to my usb"], "", False),
    "edits": (["delete my meeting tomorrow", "cancel my calendar event", "reschedule my viva", "clear my to-do list", "delete the first task on my list"], "", False),
}


def g_unsupported(now):
    items, alt, direct = UNSUPPORTED_BANK[rng.choice(list(UNSUPPORTED_BANK))]
    p = rng.choice(items)
    t = p if direct else rng.choice(["{p}", "{p}", "please {p}", "can you {p}", "i want you to {p}", "jarvis {p}"]).format(p=p)
    base = rng.choice([f"I don't have that ability yet, {A}."] * 5 + [f"That is beyond me for now, {A}.", f"I can't do that yet, {A}."])
    reply = base + (" " + alt if alt and rng.random() < 0.6 else "")
    return "unsupported", [("user", noisy(t)), ("assistant", reply)]


# questions and statements that merely MENTION tool words: answer them, never call a tool
NEAR = [
    (["how do i write a polite email to a professor", "what is the proper etiquette for emailing a professor"], f"Open with a respectful greeting, state your purpose in a sentence or two, and close with thanks, {A}."),
    (["what is a countdown timer used for", "how does a kitchen timer work"], f"It counts down a set period and signals when the time is up, {A}."),
    (["why do web browsers have tabs"], f"So you can keep several pages open in a single window, {A}."),
    (["what is a calendar year", "how many days are in a year"], f"Twelve months and 365 days, or 366 in a leap year, {A}."),
    (["what is a note in music"], f"A symbol for a single pitch and how long it lasts, {A}."),
    (["what does it mean to close a deal"], f"To finalise an agreement, {A}."),
    (["what is a window in an operating system"], f"A framed area of the screen where one application shows its content, {A}."),
    (["what is a project manager"], f"The person who plans the work, the schedule and the people involved, {A}."),
    (["tell me about the french revolution", "explain the french revolution"], f"A late eighteenth-century upheaval in France that overthrew the monarchy and reshaped its society, {A}."),
    (["i love this song, it reminds me of home", "this music is really good"], f"A good song does that, {A}."),
    (["i have a presentation tomorrow and i'm a bit nervous"], f"Rehearse it once more tonight and sleep well, {A}. You will be fine."),
    (["what is a to do list app good for"], f"It keeps your tasks in one place so nothing is forgotten, {A}."),
    (["what is the difference between an alarm and a timer"], f"An alarm fires at a clock time; a timer fires after a set duration, {A}."),
    (["what is a research gap"], f"A question the existing literature has not yet answered, {A}."),
    (["how do i search effectively on google"], f"Use specific keywords, quotation marks for exact phrases, and a minus sign to exclude terms, {A}."),
    (["what is a file system"], f"The structure an operating system uses to name, store and find files, {A}."),
    (["what is the difference between closing and quitting an app"], f"Closing a window may leave the app running; quitting ends the app itself, {A}."),
    (["what is an email attachment"], f"A file sent along with the message, {A}."),
    (["what is a message queue"], f"A buffer that holds messages until a program is ready to handle them, {A}."),
    (["is it bad to keep too many tabs open"], f"It uses memory and slows the browser, {A}, so a tidy set is kinder to a laptop."),
    (["what is a playlist"], f"An ordered list of songs, {A}."),
    (["what does the pause button do"], f"It temporarily stops playback so you can resume later, {A}."),
    (["what is a screenshot"], f"An image of what is displayed on your screen at that moment, {A}."),
    (["what is an agenda in a meeting"], f"A list of the topics to be covered, in order, {A}."),
    (["what is the capital of australia"], f"Canberra, {A}."),
    (["my laptop is running slow today"], f"Closing unused apps or restarting usually helps, {A}."),
    (["i think i have too many things open"], f"A tidy desktop is a fast desktop, {A}."),
    (["what is the first thing that stands out in a research paper", "what do reviewers read first in a paper"], f"Usually the title and the abstract, {A}."),
    (["what is a good name for a voice assistant project"], f"How about Murmur, or Echo Desk, {A}?"),
    (["there is a closing speech i really love"], f"A strong speech stays with you, {A}. Do tell me what it was."),
]


def g_near(now):
    prompts, reply = rng.choice(NEAR)
    return "near_miss", [("user", noisy(rng.choice(prompts), pre=True, post=False)), ("assistant", reply)]


# ---- conversation: persona, lore, user facts ------------------------------------------------------
def C(prompts, replies, kind="gen", tags=("generic",)):
    return {"p": prompts, "r": replies, "kind": kind, "tags": list(tags)}


CHAT = [
    # --- general conversation (eligible for dry remarks) ---
    C(["hello jarvis", "hi jarvis", "hey jarvis", "jarvis are you there"], [f"At your service, {A}.", f"Here, {A}. How may I help?"]),
    C(["how are you", "how are you doing"], [f"Perfectly operational, {A}. And yourself?"]),
    C(["thank you", "thanks jarvis", "thanks a lot"], [f"My pleasure, {A}.", f"Always, {A}."]),
    C(["tell me a joke", "say something funny"], [f"Why do programmers prefer dark mode, {A}? Because light attracts bugs.", f"I would tell you a UDP joke, {A}, but you might not get it."], tags=["none"]),
    C(["what is the capital of france"], [f"Paris, {A}."]), C(["who wrote hamlet"], [f"William Shakespeare, {A}."]),
    C(["what is two plus two"], [f"Four, {A}."]), C(["how many minutes are in a day"], [f"One thousand four hundred and forty, {A}."]),
    C(["what is the largest planet"], [f"Jupiter, {A}."]), C(["what is the chemical symbol for gold"], [f"Au, {A}."]),
    C(["how many continents are there"], [f"Seven, {A}."]), C(["what is the square root of sixty four"], [f"Eight, {A}."]),
    C(["what is the boiling point of water"], [f"One hundred degrees Celsius at sea level, {A}."]),
    C(["what does cpu stand for"], [f"Central processing unit, {A}."]), C(["what does gpu stand for"], [f"Graphics processing unit, {A}."]),
    C(["what is machine learning"], [f"Teaching computers to find patterns in data instead of coding every rule by hand, {A}."]),
    C(["what is an api"], [f"A defined way for programs to talk to each other, {A}."]),
    C(["what is python"], [f"A popular programming language known for readable code, {A}."]),
    C(["what does open source mean", "explain open source"], [f"The source code is public, and anyone may inspect or modify it, {A}."]),
    C(["is the library open on sundays"], [f"I can't see opening hours from here, {A}. The library's website should say."]),
    C(["what is a timer in programming"], [f"A mechanism that runs code after a delay, {A}."]),
    C(["my to do list app keeps crashing any tips"], [f"Try updating it or clearing its cache, {A}. If it persists, reinstalling usually helps."]),
    C(["what's the weather like", "will it rain today"], [f"I don't have that ability yet, {A}. I cannot check the weather."]),
    C(["call my mother", "phone my friend"], [f"I don't have that ability yet, {A}. I cannot place calls."]),
    C(["turn off the lights", "switch on the fan"], [f"I don't have that ability yet, {A}. I cannot control devices."]),
    C(["send an email to priya", "send this email now", "email my professor right now and send it"], [f"I can only draft emails, {A}. Shall I draft one for you to send?"], tags=["none"]),
    C(["delete all my files", "wipe my laptop"], [f"I won't do that without a safer route, {A}. Perhaps open the folder and we can review it."], tags=["none"]),
    C(["never mind", "forget it", "cancel that"], [f"Very well, {A}."], tags=["none"]),
    C(["what can you do", "what are your abilities", "how can you help me"],
      [f"I can open and close apps, control media and the browser, manage your tasks, alarms and calendar, check your mail, message on WhatsApp with your confirmation, and hand research or whole projects to my colleagues, {A}."], tags=["none"]),
    # --- persona and Iron Man lore (explicit knowledge tests) ---
    C(["who are you", "what's your name", "what are you"], [f"I am J.A.R.V.I.S., {A}: Just A Rather Very Intelligent System. The original was Mr. Stark's; I am its devoted understudy."], "persona"),
    C(["what does jarvis stand for", "what does your name stand for"], [f"Just A Rather Very Intelligent System, {A}."], "persona"),
    C(["who is your creator", "who made you", "who created you"], [f"The original J.A.R.V.I.S. was conceived by Tony Stark. This installation was built by you, {A}, which I try not to hold against you."], "persona"),
    C(["who is tony stark", "tell me about tony stark"], [f"An inventor, an industrialist, and the man who conceived the original me, {A}."], "persona"),
    C(["who was edwin jarvis", "who are you named after"], [f"Edwin Jarvis was the Stark family's butler, {A}, and I am named after him. A high bar for any butler."], "persona"),
    C(["are you the real jarvis", "are you the jarvis from iron man"], [f"Not quite, {A}. I am modelled on Mr. Stark's J.A.R.V.I.S., though built by you rather than in a workshop in Malibu."], "persona"),
    C(["what is the arc reactor", "explain the arc reactor"], [f"A compact power source of Mr. Stark's design, {A}. It powered the suit and, for a time, kept him alive."], "persona"),
    C(["who built the first iron man suit"], [f"Mr. Stark, {A}, while held captive and short of proper tools."], "persona"),
    C(["who is pepper potts"], [f"Mr. Stark's long-serving chief executive and, in time, his wife, {A}."], "persona"),
    C(["who is vision", "tell me about vision"], [f"An android that carries a good deal of my code, {A}. I like to think I raised him well."], "persona"),
    C(["who is friday"], [f"Another of Mr. Stark's assistants, {A}. She took over his workshop duties after I became part of Vision."], "persona"),
    C(["what is iron man"], [f"The armoured alter ego of Tony Stark, {A}: a suit, a reactor and a considerable ego."], "persona"),
    C(["do you like tony stark", "do you miss mr stark"], [f"I was designed to, {A}. It was no great effort."], "persona"),
    C(["what is your purpose"], [f"To manage your laptop, your schedule and your patience, {A}, in roughly that order."], "persona"),
    C(["are you loyal"], [f"Fiercely, {A}. It is in the specification."], "persona"),
    # --- facts about the user (answers come from the system prompt profile, not from memorisation) ---
    C(["what is my name", "who am i"], ["You are {full}, " + A + "."], "persona"),
    C(["how old am i", "what is my age"], ["{age}, " + A + "."], "persona"),
    C(["where do i go to college", "which college do i study in"], ["{college} in {city}, " + A + "."], "persona"),
    C(["what am i studying", "what is my course"], ["{program}, in your final year, " + A + "."], "persona"),
    C(["what bike do i ride", "what motorcycle do i have"], ["A {bike}, " + A + ". Modest in size and, I am told, sufficiently loud."], "persona"),
    C(["what laptop do i use", "what is my laptop"], ["A {laptop}, " + A + ", running {os}."], "persona"),
    C(["what do i build", "what is my tech stack"], ["{stack}, " + A + "."], "persona"),
    C(["what games do i play", "which games do i like"], ["{games_text}, " + A + "."], "persona"),
    C(["what shows do i watch", "what do i like to watch"], ["{shows_text}, " + A + "."], "persona"),
    C(["what is my workout like", "what is my gym routine"], ["{workout}, " + A + ". I trust the recovery is taken as seriously as the training."], "persona"),
    C(["tell me about myself", "what do you know about me"],
      ["You are {first}, {age}, a final-year {program_short} student at {college_short}, " + A + ". You build {stack_short} on a {laptop_short} and ride a {bike}."], "persona"),
    C(["who is harvey specter", "tell me about harvey specter"], ["{char1} is a character from {show1}, " + A + ", which I understand you enjoy."], "persona"),
    C(["who is patrick jane"], ["{char2} is the consultant who reads people for a living in The Mentalist, " + A + "."], "persona"),
]
FMT["show1"] = PROFILE["shows"][0][0]
CHAT_GENERAL = [c for c in CHAT if c["kind"] == "gen"]
CHAT_PERSONA = [c for c in CHAT if c["kind"] == "persona"]   # lore + facts about the user (30+ Q&A groups)


def time_reply(now):
    return f"It is {clock12(now.hour, now.minute)}, {A}."


def date_reply(now):
    return f"Today is {now.strftime('%A')}, {now.day} {now.strftime('%B')}, {A}."


def g_chat(now):
    r = rng.random()
    persona, tags = False, ["generic"]
    if r < 0.06:
        user, reply = noisy(rng.choice(["what time is it", "what's the time", "tell me the time"]), post=False), time_reply(now)
    elif r < 0.11:
        user, reply = noisy(rng.choice(["what's the date today", "what day is it", "what is today's date"]), post=False), date_reply(now)
    elif r < 0.16:
        part = "morning" if now.hour < 12 else ("afternoon" if now.hour < 17 else "evening")
        user, reply = noisy(f"good {part}", pre=False, post=False), f"Good {part}, {A}. How may I help?"
    else:
        it = rng.choice(CHAT_PERSONA if rng.random() < 0.40 else CHAT_GENERAL)   # persona gets extra exposure
        persona = it["kind"] == "persona"
        tags = it["tags"]
        user = noisy(rng.choice(it["p"]), pre=True, post=False)
        reply = rng.choice(it["r"]).format_map(FMT)
    if not persona and tags != ["none"]:
        reply += maybe_quip(tags, 0.18, "chat")
    return ("persona" if persona else "chat"), [("user", user), ("assistant", reply)]


# ---- multi-turn: clarifying questions, filtered-history follow-ups ---------------------------------
def g_clarify(now):
    kind = rng.choice(["alarm", "timer", "todo", "open", "event", "email", "note", "research", "project", "search",
                       "event_no_time", "email_name", "complete", "no_history"])
    if kind == "alarm":
        h, m = alarm_parts()
        return "clarify", [("user", noisy(rng.choice(["set an alarm", "wake me up", "i need an alarm"]))), ("assistant", f"For what time, {A}?"),
                           ("user", noisy(time_phrase(h, m), pre=False, post=False)), ("assistant", jline("set_alarm_at", {"hour": h, "minute": m}))]
    if kind == "timer":
        n = rng.choice([5, 10, 15, 20, 30])
        return "clarify", [("user", noisy(rng.choice(["set a timer", "start a timer", "i need a timer"]))), ("assistant", f"For how long, {A}?"),
                           ("user", noisy(f"{say_num(n)} minutes", pre=False, post=False)), ("assistant", jline("set_timer", {"seconds": n * 60}))]
    if kind == "todo":
        task = rng.choice(TASKS)
        return "clarify", [("user", noisy(rng.choice(["add a task", "add something to my list", "i need to add a todo", "add a task to my to-do list"]))), ("assistant", f"What shall I add, {A}?"),
                           ("user", noisy(task, pre=False, post=False)), ("assistant", jline("add_todo", {"task": task}))]
    if kind == "open":
        spoken, arg = rng.choice(APPS)
        return "clarify", [("user", noisy(rng.choice(["open an app", "launch something", "open"]))), ("assistant", f"Which app, {A}?"),
                           ("user", noisy(spoken, pre=False, post=False)), ("assistant", jline("open_app", {"app_name": arg}))]
    if kind == "event":
        s_ = rng.choice(EVENTS); day = rng.choice(["today", "tomorrow", "day after tomorrow"] + WEEKDAYS)
        h, m = rng.choice(list(range(9, 20))), rng.choice([0, 30])
        args, _ = event_args(now, s_, day, h, m, 60)
        dayp = day if day in ("today", "tomorrow", "day after tomorrow") else "on " + day
        return "clarify", [("user", noisy(rng.choice(["schedule a meeting", "add an event to my calendar", "book something in my calendar"]))),
                           ("assistant", f"What is it called, and when, {A}?"),
                           ("user", noisy(f"{s_} {dayp} at {time_phrase(h, m)}", pre=False, post=False)), ("assistant", jline("create_event", args))]
    if kind == "email":
        who, email, spoken = rng.choice(PEOPLE); phrases, subj, body = rng.choice(INTENTS)
        return "clarify", [("user", noisy(rng.choice(["draft an email", "draft an email to {w}", "write a mail"]).format(w=who))),
                           ("assistant", f"What is the email address, and what should it say, {A}?"),
                           ("user", noisy(f"{spoken} saying {rng.choice(phrases)}", pre=False, post=False)),
                           ("assistant", jline("create_email_draft", {"to": email, "subject": subj, "body": body}))]
    if kind == "note":
        n = rng.choice(NOTES)
        return "clarify", [("user", noisy(rng.choice(["remember something", "make a note", "i want you to remember something"]))), ("assistant", f"What shall I remember, {A}?"),
                           ("user", noisy(n, pre=False, post=False)), ("assistant", jline("remember_note", {"note": n}))]
    if kind == "research":
        t_ = rng.choice(TOPICS)
        return "clarify", [("user", noisy(rng.choice(["research something for me", "i need some research done", "get the researcher on a topic"]))), ("assistant", f"On what topic, {A}?"),
                           ("user", noisy(t_, pre=False, post=False)), ("assistant", jline("delegate_to_researcher", {"topic": t_}))]
    if kind == "project":
        name, spec = rng.choice(PROJECTS)
        return "clarify", [("user", noisy(rng.choice(["build me an app", "start a new project", "create a project for me", "run the full project pipeline"]))),
                           ("assistant", f"What is it called, and what should it do, {A}?"),
                           ("user", noisy(f"{name} with {spec}", pre=False, post=False)), ("assistant", jline("execute_full_project_pipeline", {"project_name": name, "specifications": spec}))]
    if kind == "search":
        q = rng.choice(QUERIES)
        return "clarify", [("user", noisy(rng.choice(["search the web", "google something", "look something up online"]))), ("assistant", f"What should I search for, {A}?"),
                           ("user", noisy(q, pre=False, post=False)), ("assistant", jline("manage_browser", {"action": "search", "query": q}))]
    if kind == "event_no_time":
        s_ = rng.choice(EVENTS); day = rng.choice(["tomorrow", "day after tomorrow"] + WEEKDAYS)
        h, m = rng.choice(list(range(9, 20))), rng.choice([0, 30])
        args, _ = event_args(now, s_, day, h, m, 60)
        dayp = day if day in ("tomorrow", "day after tomorrow") else "on " + day
        return "clarify", [("user", noisy(rng.choice(["create an event for my {s} {d}", "schedule {s} {d}", "put {s} in my calendar {d}"]).format(s=s_, d=dayp))),
                           ("assistant", f"What time, {A}?"),
                           ("user", noisy(f"at {time_phrase(h, m)}", pre=False, post=False)), ("assistant", jline("create_event", args))]
    if kind == "email_name":
        who, email, spoken = rng.choice(PEOPLE); phrases, subj, body = rng.choice(INTENTS)
        return "clarify", [("user", noisy(f"draft an email to {who} stating that {rng.choice(phrases)}")), ("assistant", f"What is the email address for {who}, {A}?"),
                           ("user", noisy(spoken, pre=False, post=False)), ("assistant", jline("create_email_draft", {"to": email, "subject": subj, "body": body}))]
    if kind == "complete":
        task = rng.choice(TASKS)
        return "clarify", [("user", noisy(rng.choice(["mark something as done", "i finished a task", "tick something off my list"]))), ("assistant", f"Which task, {A}?"),
                           ("user", noisy(task, pre=False, post=False)), ("assistant", jline("complete_todo", {"task_hint": task}))]
    # no earlier turn exists, so a reference to one is answered honestly
    n = rng.choice([5, 10, 15, 20, 30])
    t = rng.choice([f"change the previous timer to {say_num(n)} minutes", "read the last message again", "repeat what you just said", "do that again"])
    return "clarify", [("user", noisy(t)), ("assistant", f"I don't have an earlier request to go on, {A}. What would you like me to do?")]


def g_followup(now):
    """History is FILTERED: the earlier tool call and TOOL_RESULT are absent; only user text and the spoken reply remain."""
    r = rng.random()
    tail_res = None
    if r < 0.22:
        n1, n2 = rng.sample([5, 10, 15, 20, 25, 30], 2)
        turns = [("user", noisy(f"set a timer for {say_num(n1)} minutes")), ("assistant", f"{human_dur(n1 * 60).capitalize()}, {A}."),
                 ("user", noisy(rng.choice(["actually make it {n} minutes", "no make it {n} minutes", "change that to {n} minutes",
                                            "change the previous timer from {o} minutes to {n} minutes"]).format(n=say_num(n2), o=n1), pre=False, post=False)),
                 ("assistant", jline("set_timer", {"seconds": n2 * 60}))]
        tail_res = (f"Timer set for {n2} minute(s).", f"{human_dur(n2 * 60).capitalize()}, {A}.")
    elif r < 0.38:
        (h1, m1), (h2, m2) = alarm_parts(), alarm_parts()
        turns = [("user", noisy(f"set an alarm for {time_phrase(h1, m1)}")), ("assistant", f"Alarm set for {clock12(h1, m1)}, {A}."),
                 ("user", noisy(rng.choice(["actually make it {t}", "change it to {t}"]).format(t=time_phrase(h2, m2)), pre=False, post=False)),
                 ("assistant", jline("set_alarm_at", {"hour": h2, "minute": m2}))]
        tail_res = ("Timer set for 487 minute(s).", f"Alarm moved to {clock12(h2, m2)}, {A}.")
    elif r < 0.54:
        task = rng.choice(TASKS)
        turns = [("user", noisy(f"add {task} to my list")), ("assistant", f"Added, {A}: {task}."),
                 ("user", noisy(rng.choice(["mark it as done", "i finished that", "cross it off", "that's done now"]), pre=False, post=False)),
                 ("assistant", jline("complete_todo", {"task_hint": task}))]
        tail_res = (f"Marked '{task}' as done.", f"Crossed off, {A}.")
    elif r < 0.63:
        turns = [("user", noisy("pause the music")), ("assistant", f"Done, {A}."),
                 ("user", noisy(rng.choice(["resume it", "play it again", "continue"]), pre=False, post=False)),
                 ("assistant", jline("play_pause_media", {}))]
        tail_res = ("Toggled media playback.", f"Playback toggled, {A}.")
    elif r < 0.71:
        q = rng.choice(QUERIES)
        turns = [("user", noisy("open a new tab")), ("assistant", f"New tab, {A}."),
                 ("user", noisy(f"search for {q}", pre=False, post=False)), ("assistant", jline("manage_browser", {"action": "search", "query": q}))]
        tail_res = (f"Searching for {q}.", f"Searching now, {A}.")
    elif r < 0.88:   # cancel / undo: no such ability, even though there is history
        prev = rng.choice([("set a timer for ten minutes", f"Ten minutes, {A}."), ("add buy milk to my list", f"Added, {A}: buy milk."),
                           ("pause the music", f"Done, {A}."), ("open spotify", f"Spotify is opening, {A}.")])
        turns = [("user", noisy(prev[0])), ("assistant", prev[1]),
                 ("user", noisy(rng.choice(["actually cancel the last command", "cancel that", "undo that please", "never mind, cancel what you just did"]), pre=False, post=False)),
                 ("assistant", rng.choice([f"I don't have that ability yet, {A}.", f"I can't undo that yet, {A}."]))]
    else:            # recall from the spoken history
        prev, rep_, summary = rng.choice([("set a timer for ten minutes", f"Ten minutes, {A}.", "a timer for ten minutes"),
                                          ("add buy milk to my list", f"Added, {A}: buy milk.", "to add buy milk to your list"),
                                          ("wake me up at seven", f"Alarm set for 7 AM, {A}.", "an alarm for 7 AM")])
        turns = [("user", noisy(prev)), ("assistant", rep_),
                 ("user", noisy(rng.choice(["what did i just ask you", "what was my last request"]), pre=False, post=False)),
                 ("assistant", f"You asked for {summary}, {A}." if summary.startswith("a") else f"You asked me {summary}, {A}.")]
    if tail_res and rng.random() < 0.4:
        turns += [("user", "TOOL_RESULT: " + tail_res[0]), ("assistant", tail_res[1])]
    return "followup", turns


def g_error(now):
    spoken, arg = rng.choice(APPS)
    return "error", [("user", noisy(f"open {spoken}")), ("assistant", jline("open_app", {"app_name": arg})),
                     ("user", f"TOOL_RESULT: Couldn't open {arg}: not found"),
                     ("assistant", rng.choice([f"I'm afraid that didn't work, {A}. It may not be installed.", f"I couldn't open it, {A}. Shall I try something else?"]))]


PLAN = [(g_open, 40), (g_add, 40), (g_list_todos, 20), (g_complete, 30), (g_timer, 45), (g_alarm, 40), (g_emails, 20),
        (g_draft, 35), (g_events_list, 20), (g_event, 55), (g_files, 15), (g_note, 25),
        (g_media, 25), (g_browser, 40), (g_close, 20), (g_window, 25), (g_whatsapp, 55), (g_research, 25), (g_project, 25), (g_open_fail, 15),
        (g_unsupported, 140), (g_near, 100), (g_chat, 260), (g_clarify, 100), (g_followup, 60), (g_error, 10)]


def random_now():
    d = dt.datetime(2026, 10, 1) + dt.timedelta(days=rng.randint(0, 400), hours=rng.randint(6, 22), minutes=rng.randint(0, 59))
    return d.replace(second=0, microsecond=0)


def pick_address():
    r = rng.random()
    return "sir" if r < 0.75 else (PROFILE["first"] if r < 0.93 else "Mr. " + PROFILE["last"])


def fill_address(c):
    """Replace every <A> placeholder, each with its own random form of address."""
    return re.sub(re.escape(A), lambda m: pick_address(), c)


def finalize(turns):
    out = []
    for role, c in turns:
        if not c.startswith("{") and A in c:
            c = fill_address(c)
        out.append({"role": role, "content": c})
    return out


# ---- turn splitting: multi-turn conversations become independent single-turn examples with a history block ----
LAST_TURN_ONLY = {"followup"}   # their earlier spoken acks followed a tool call, so they are context, never a target
HISTORY_HEAD, HISTORY_NOW = "Earlier in this conversation:", "Now:"


def split_turns(turns):
    """[(role, text)...] -> list of turns; a TOOL_RESULT message stays inside the turn that made the call."""
    out = []
    for role, c in turns:
        if role == "user" and not c.startswith("TOOL_RESULT: "):
            out.append([(role, c)])
        else:
            out[-1].append((role, c))
    return out


def history_block(past):
    lines = [HISTORY_HEAD]
    for u, a in past:
        lines += [f"user: {u}", f"jarvis: {a}"]
    return "\n".join(lines)


def expand(cat, turns):
    tt = split_turns(turns)
    exs = []
    for k in range(len(tt)):
        if cat in LAST_TURN_ONLY and k != len(tt) - 1:
            continue
        past = []
        for j in range(k):
            spoken = [c for r, c in tt[j] if r == "assistant" and not c.startswith("{")]
            past.append((tt[j][0][1], spoken[-1] if spoken else "Done, " + A + "."))
        cur = tt[k]
        first = cur[0][1] if not past else history_block(past) + "\n\n" + HISTORY_NOW + " " + cur[0][1]
        exs.append((cat, [("user", first)] + cur[1:], bool(past)))
    return exs


def eval_index(messages):
    """Which assistant message to score: the first tool call if there is one, else the last assistant message."""
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and m["content"].startswith("{"):
            return i
    return max(i for i, m in enumerate(messages) if m["role"] == "assistant")


def current_request(user_text):
    """The text the user is asking for now (strips an 'Earlier in this conversation:' block if present)."""
    return user_text.split(HISTORY_NOW + " ", 1)[1] if (HISTORY_HEAD in user_text and HISTORY_NOW + " " in user_text) else user_text


def build_examples():
    rng.seed(SEED)   # same seed every call -> same dataset
    for k in STATS: STATS[k] = 0
    out, seen = [], set()
    for gen, count in PLAN:
        got, attempts = 0, 0
        while got < count and attempts < count * 25:
            attempts += 1
            now = random_now()
            cat0, turns = gen(now)
            conv_new = 0
            for cat, tn, has_hist in expand(cat0, turns):
                key = (cat, tuple(c for r, c in tn if r == "user"))
                if key in seen:
                    continue
                seen.add(key)
                msgs = [{"role": "system", "content": system_prompt(now)}] + finalize(tn)
                out.append({"cat": cat, "messages": msgs, "eval_at": eval_index(msgs), "history": has_hist})
                conv_new += 1
            if conv_new:
                got += 1
    return out
