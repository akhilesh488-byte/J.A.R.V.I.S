# Jarvis Dataset v6 Review Sample (60 Examples)

## Example 1 [followup] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: okay set an alarm for 9:50 am
jarvis: Alarm set for 9:50 AM, Arjun.

Now: actually change it to 13:00
```

**Assistant:**
```
{"tool": "set_alarm_at", "args": {"hour": 13, "minute": 0}}
```

---

## Example 2 [set_timer] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
wait uh remind me in 20 minutes about rice
```

**Assistant:**
```
{"tool": "set_timer", "args": {"seconds": 1200, "label": "rice"}}
```

---

## Example 3 [whatsapp] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
ok jarvis message arjun on whatsapp saying the meeting moved to five for me
```

**Assistant:**
```
Shall I send 'The meeting moved to five' to Arjun, sir?
```

---

## Example 4 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um mute that the system audio volume completely now
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot adjust your system volume.
```

---

## Example 5 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
jarvis what is the purpose of a meeting agenda thanks
```

**Assistant:**
```
An agenda outlines the list of topics and schedule to keep a meeting focused, sir.
```

---

## Example 6 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
okay would you be able to reboot the operating system please
```

**Assistant:**
```
I don't have that ability yet, Arjun. I cannot reboot the operating system.
```

---

## Example 7 [research] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um can you research model distillation trade-offs for latency
```

**Assistant:**
```
{"tool": "delegate_to_researcher", "args": {"topic": "model distillation trade-offs for latency"}}
```

---

## Example 8 [list_todos] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
so can we list my to-dos
```

**Assistant:**
```
{"tool": "list_todos", "args": {}}
```

---

## Example 9 [clarify] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: uh so look something up in the browser
jarvis: What should I search for, sir?

Now: okay best practices for small language models for me
```

**Assistant:**
```
{"tool": "manage_browser", "args": {"action": "search", "query": "best practices for small language models"}}
```

---

## Example 10 [whatsapp] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: uh send a whatsapp to the project group saying call me when you re free
jarvis: Shall I send 'Call me when you're free' to The project group, sir?

Now: stop
```

**Assistant:**
```
Very well, Arjun. Nothing was sent.
```

---

## Example 11 [list_recent_emails] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
so read my last 10 emails please
```

**Assistant:**
```
{"tool": "list_recent_emails", "args": {"count": 10}}
```

---

## Example 12 [remember_note] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um remember that the meeting room is b243 thanks
```

**Assistant:**
```
{"tool": "remember_note", "args": {"note": "the meeting room is B243"}}
```

---

## Example 13 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
turn up the laptop speaker volume
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot adjust system audio levels.
```

---

## Example 14 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
could you kindly completely shut down the system right now please
```

**Assistant:**
```
I don't have that ability yet, Arjun. I cannot power off your computer.
```

---

## Example 15 [clarify] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um add a task to my to-do list thanks
```

**Assistant:**
```
What shall I add, Arjun?
```

---

## Example 16 [list_recent_files] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uh show my last 10 recent files
```

**Assistant:**
```
{"tool": "list_recent_files", "args": {"count": 10}}
```

---

## Example 17 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
ok jarvis let us order a pizza from swiggy please
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot make purchases or food orders.
```

---

## Example 18 [persona] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
tell me about myself
```

**Assistant:**
```
You are Arjun, 21, a final-year computer science student at Example Institute, sir. You build data pipelines on a Legion 5 and ride a Honda CB350.
```

---

## Example 19 [list_upcoming_events] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
ok jarvis what's next on my calendar for me
```

**Assistant:**
```
{"tool": "list_upcoming_events", "args": {}}
```

---

## Example 20 [complete_todo] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uh so alright jarvis listen i have a bunch of stuff going on so please mark chapter four as done
```

**Assistant:**
```
{"tool": "complete_todo", "args": {"task_hint": "chapter four"}}
```

---

## Example 21 [whatsapp] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
message the project group on whatsapp can you send me the notes thanks
```

**Assistant:**
```
Shall I send 'Can you send me the notes' to The project group, Arjun?
```

---

## Example 22 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uh quick explain the difference between an alarm and a countdown timer
```

**Assistant:**
```
An alarm sounds at a scheduled clock time, whereas a timer counts down a set duration, sir.
```

---

## Example 23 [whatsapp] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
so can you tell mom on whatsapp that running a few minutes behind
```

**Assistant:**
```
Shall I send 'Running a few minutes behind' to Mom, sir?
```

---

## Example 24 [remember_note] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
can you remember that uh reminder refactor test cases
```

**Assistant:**
```
{"tool": "remember_note", "args": {"note": "reminder refactor test cases"}}
```

---

## Example 25 [research] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
wait uh i want you to research multi agent orchestration frameworks
```

**Assistant:**
```
{"tool": "delegate_to_researcher", "args": {"topic": "multi-agent orchestration frameworks"}}
```

---

## Example 26 [list_upcoming_events] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um hey so while i get ready can you go ahead and list upcoming events on my calendar for me thanks
```

**Assistant:**
```
{"tool": "list_upcoming_events", "args": {}}
```

---

## Example 27 [followup] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: okay set an alarm for eight pm
jarvis: Alarm set for 8 PM, Arjun.

Now: um actually change it to 9:30 am
```

**Assistant:**
```
{"tool": "set_alarm_at", "args": {"hour": 9, "minute": 30}}
```

---

## Example 28 [list_recent_files] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um can we list my recent files
```

**Assistant:**
```
{"tool": "list_recent_files", "args": {}}
```

---

## Example 29 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
i would appreciate it if you could dim the bedroom lights for me
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot control smart home devices.
```

---

## Example 30 [set_timer] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
remind me in 15 minutes about rice
```

**Assistant:**
```
{"tool": "set_timer", "args": {"seconds": 900, "label": "rice"}}
```

---

## Example 31 [whatsapp] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: okay whatsapp my sister that i reached home
jarvis: Shall I send 'I reached home' to My sister, sir?

Now: yes send it
```

**Assistant:**
```
{"tool": "send_whatsapp_message", "args": {"contact": "my sister", "message": "I reached home"}}
```

---

## Example 32 [whatsapp] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
jarvis send a whatsapp to aditi saying the meeting moved to five
```

**Assistant:**
```
Shall I send 'The meeting moved to five' to Aditi, sir?
```

---

## Example 33 [whatsapp] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: okay message priya on whatsapp saying i reached home
jarvis: Shall I send 'I reached home' to Priya, sir?

Now: send it
```

**Assistant:**
```
{"tool": "send_whatsapp_message", "args": {"contact": "priya", "message": "I reached home"}}
```

---

## Example 34 [set_alarm_at] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
i want you to set an alarm for one pm for my morning class please
```

**Assistant:**
```
{"tool": "set_alarm_at", "args": {"hour": 13, "minute": 0, "label": "my morning class"}}
```

---

## Example 35 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uh i was just sitting here planning my day and i realized we need to open the front door in front of me
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot control doors or physical locks.
```

---

## Example 36 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
like would you mind if we mew the system audio volume completely
```

**Assistant:**
```
I don't have that ability yet, Arjun. I cannot adjust your system volume.
```

---

## Example 37 [set_timer] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
set a timer for 25 minutes
```

**Assistant:**
```
{"tool": "set_timer", "args": {"seconds": 1500}}
```

---

## Example 38 [whatsapp] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: message arjun on whatsapp saying let me know when you reach
jarvis: Shall I send 'Let me know when you reach' to Arjun, sir?

Now: yep
```

**Assistant:**
```
{"tool": "send_whatsapp_message", "args": {"contact": "arjun", "message": "Let me know when you reach"}}
```

---

## Example 39 [browser] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
search the web for that deep learning optimization algorithms now
```

**Assistant:**
```
{"tool": "manage_browser", "args": {"action": "search", "query": "deep learning optimization algorithms"}}
```

---

## Example 40 [followup] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: jarvis wait set a timer for 25 minutes
jarvis: Timer set for 25 minutes, Arjun.

Now: make the timer 20 minutes instead please
```

**Assistant:**
```
{"tool": "set_timer", "args": {"seconds": 1200}}
```

---

## Example 41 [clarify] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
so schedule study group saturday please
```

**Assistant:**
```
At what time, sir?
```

---

## Example 42 [clarify] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
ok jarvis complete something on my list
```

**Assistant:**
```
Which task, sir?
```

---

## Example 43 [create_event] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
okay please schedule my study group on friday at 16:30 for me when you can
```

**Assistant:**
```
{"tool": "create_event", "args": {"summary": "study group", "start_time": "2027-03-12T16:30:00", "end_time": "2027-03-12T17:30:00"}}
```

---

## Example 44 [create_event] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
um so basically i was wondering if you could help me out and schedule my seminar on artificial intelligence on wednesday at 8 am thanks
```

**Assistant:**
```
{"tool": "create_event", "args": {"summary": "seminar on artificial intelligence", "start_time": "2027-02-03T08:00:00", "end_time": "2027-02-03T09:00:00"}}
```

---

## Example 45 [whatsapp] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
send a whatsapp to rohit saying happy birthday
```

**Assistant:**
```
Shall I send 'Happy birthday' to Rohit, sir?
```

---

## Example 46 [unintelligible] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uhhh mmm wait tsk
```

**Assistant:**
```
I didn't quite catch that, sir. Could you say it again?
```

---

## Example 47 [open_app] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
hey jarvis um so basically i was wondering if you could help me out and open file explorer for me
```

**Assistant:**
```
{"tool": "open_app", "args": {"app_name": "files"}}
```

---

## Example 48 [complete_todo] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
wait jarvis hurry up and mark practice the presentation as done
```

**Assistant:**
```
{"tool": "complete_todo", "args": {"task_hint": "practice the presentation"}}
```

---

## Example 49 [chat] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
okay thanks a lot
```

**Assistant:**
```
Always, sir.
```

---

## Example 50 [followup] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: open spotify
jarvis: Done, sir.

Now: actually cancel the previous action
```

**Assistant:**
```
I can't undo that yet, sir.
```

---

## Example 51 [clarify] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: uh so add a task to my to do list
jarvis: What shall I add to your to-do list, sir?

Now: ok jarvis buy groceries thanks
```

**Assistant:**
```
{"tool": "add_todo", "args": {"task": "buy groceries"}}
```

---

## Example 52 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
er hey jarvis what is the role of a file system in an os
```

**Assistant:**
```
The file system controls how data is stored, indexed, and retrieved on storage media, sir.
```

---

## Example 53 [create_event] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
schedule lab demo upcoming tuesday at 11:30 am with note prepare viva summary
```

**Assistant:**
```
{"tool": "create_event", "args": {"summary": "lab demo", "start_time": "2027-09-14T11:30:00", "end_time": "2027-09-14T12:30:00", "description": "prepare viva summary"}}
```

---

## Example 54 [list_recent_files] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
hey uh show my last 10 recent files
```

**Assistant:**
```
{"tool": "list_recent_files", "args": {"count": 10}}
```

---

## Example 55 [unsupported] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
so if it is not too much trouble could you toggle bluetooth on my laptop thanks
```

**Assistant:**
```
I don't have that ability yet, sir. I cannot change hardware settings.
```

---

## Example 56 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
uh what is an agenda in a meeting
```

**Assistant:**
```
A list of the topics to be covered, in order, Arjun.
```

---

## Example 57 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
okay why do that people use to-do list apps now
```

**Assistant:**
```
To-do apps organize tasks in one central place so nothing slips through the cracks, sir.
```

---

## Example 58 [whatsapp] (History: True)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
Earlier in this conversation:
user: so can you tell arjun on whatsapp that happy birthday
jarvis: Shall I send 'Happy birthday' to Arjun, sir?

Now: do it
```

**Assistant:**
```
{"tool": "send_whatsapp_message", "args": {"contact": "arjun", "message": "Happy birthday"}}
```

---

## Example 59 [list_recent_emails] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
ok jarvis jarvis please be so kind as to list all my recent emails
```

**Assistant:**
```
{"tool": "list_recent_emails", "args": {}}
```

---

## Example 60 [near_miss] (History: False)

**System Prompt:** `[Profile: Arjun | Date: ...]`

**User:**
```
okay hurry up and listen to this closing speech that i really love for me
```

**Assistant:**
```
A well-delivered speech stays with you, sir. I would be glad to hear what it was about.
```

---

