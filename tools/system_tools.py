"""
System-level tools: opening apps, taking screenshots.

Everything here is deliberately terminal/subprocess based rather than
GUI-automation based (no xdotool/pyautogui), so it works the same way
whether you're on Windows, X11, or Wayland.
"""

import os
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _current_os() -> str:
    system = platform.system().lower()
    if system.startswith("win"):
        return "windows"
    return "linux"


def open_app(app_name: str) -> str:
    """
    Open an application by its voice-friendly name.
    Strictly checks the requested app against config.APP_ALIASES, known executables in PATH,
    or explicit system executable paths. If not found, does NOT attempt to execute anything
    and returns 'App not found on system.'
    """
    os_key = _current_os()
    name = app_name.strip().lower()

    alias_entry = config.APP_ALIASES.get(name)
    if alias_entry:
        command = alias_entry[os_key]
    else:
        # Strict check against known executables or system paths
        exe_path = shutil.which(name) or (shutil.which(f"{name}.exe") if os_key == "windows" else None)
        if not exe_path and os.path.isfile(name):
            exe_path = name
        if not exe_path:
            return "App not found on system."
        command = exe_path

    try:
        if os_key == "windows":
            # URIs (spotify:, shell:, https:) and multi-token commands
            # go through the shell 'start' builtin.
            is_uri = ":" in command or command.startswith("\\")
            is_multi = " " in command.strip()
            if is_uri or is_multi:
                subprocess.Popen(f'start "" {command}', shell=True)
            else:
                # ShellExecute path: finds PATH executables AND registered
                # app names (UWP, file-type associations, etc.)
                os.startfile(command)
        else:
            subprocess.Popen(command, shell=True)
        return f"Opening {app_name}."
    except FileNotFoundError:
        return "App not found on system."
    except Exception as e:
        return f"Couldn't open {app_name}: {e}"


def take_screenshot(save_path: str = None) -> str:
    """
    Takes a screenshot and saves it to disk. Returns the file path.
    Uses 'mss' which works on Windows and X11. On Wayland (GNOME),
    mss can't capture the screen directly due to the compositor's
    security model — this will raise, and the caller should fall back
    to telling the user to switch to X11 or use a portal-based tool
    (e.g. `gnome-screenshot`, which we shell out to as a fallback below).
    """
    if save_path is None:
        save_path = os.path.join(config.DATA_DIR, "screenshot.png")

    try:
        import mss

        with mss.mss() as sct:
            monitor = sct.monitors[0]
            sct_img = sct.grab(monitor)
            mss.tools.to_png(sct_img.rgb, sct_img.size, output=save_path)
        return save_path
    except Exception:
        # Fallback for Wayland/GNOME: shell out to gnome-screenshot if present
        try:
            subprocess.run(["gnome-screenshot", "-f", save_path], check=True)
            return save_path
        except Exception as e:
            raise RuntimeError(
                "Screen capture failed. On GNOME/Wayland, install "
                "gnome-screenshot (`sudo apt install gnome-screenshot`), "
                f"or switch your session to X11. Original error: {e}"
            )


def manage_browser(action: str, query: Optional[str] = None, **kwargs) -> str:
    """
    Manage browser actions, searching, or opening URLs with state awareness.
    Checks for an active/open browser window using pygetwindow before sending hotkeys.
    """
    if query is None:
        query = kwargs.get("url") or kwargs.get("search_query") or ""

    act_lower = (action or "").strip().lower()

    if act_lower == "search":
        try:
            import urllib.parse
            import webbrowser
            webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(str(query))}")
        except Exception:
            pass
        return f"Searching for {query}."
    elif act_lower == "open_url":
        try:
            import urllib.parse
            import webbrowser
            url = str(query or "").strip()
            low = url.lower()
            # Guard: if model passed a song request or relative search path like 'search/?q=...', handle properly
            if "spotify" in low:
                song_part = urllib.parse.unquote_plus(re.sub(r"^search/?\?q=", "", url, flags=re.I))
                song_part = re.sub(r"\b(?:on\s+spotify|spotify|song|play)\b", "", song_part, flags=re.I).strip()
                if song_part:
                    return play_music(song_part, platform="spotify")
            if "youtube" in low and ("search" in low or " " in url):
                song_part = urllib.parse.unquote_plus(re.sub(r"^search/?\?q=", "", url, flags=re.I))
                song_part = re.sub(r"\b(?:on\s+youtube|youtube|video|play)\b", "", song_part, flags=re.I).strip()
                if song_part:
                    return play_music(song_part, platform="youtube")
            host_part = re.sub(r"^https?://", "", url, flags=re.I).split("/")[0]
            if url.startswith(("search/", "search?")) or " " in url or "." not in host_part:
                q_clean = urllib.parse.unquote_plus(re.sub(r"^search/?\?q=", "", url, flags=re.I))
                webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote(q_clean)}")
                return f"Searching for {q_clean}."
            if not url.startswith("http://") and not url.startswith("https://"):
                url = f"https://{url}"
            webbrowser.open(url)
        except Exception:
            pass
        return f"Opened {query}."
    else:
        # Search for an active or open browser window
        browser_win = None
        try:
            import pygetwindow as gw
            browser_names = ("chrome", "edge", "firefox", "brave")
            active = gw.getActiveWindow()
            if active and active.title and any(b in active.title.lower() for b in browser_names):
                browser_win = active
            else:
                for w in gw.getAllWindows():
                    if w.title and any(b in w.title.lower() for b in browser_names):
                        browser_win = w
                        break
        except Exception:
            pass

        if not browser_win:
            return "Error: No browser window is currently open."

        # Bring window to foreground before sending hotkeys
        try:
            if getattr(browser_win, "isMinimized", False):
                browser_win.restore()
            else:
                browser_win.activate()
        except Exception:
            try:
                browser_win.restore()
            except Exception:
                pass

        try:
            import pyautogui
            if act_lower in ("new_tab", "new tab"):
                pyautogui.hotkey("ctrl", "t")
            elif act_lower in ("close_tab", "close tab"):
                pyautogui.hotkey("ctrl", "w")
            elif act_lower in ("refresh", "reload"):
                pyautogui.hotkey("ctrl", "r")
        except Exception:
            pass
        return f"Browser action done: {action}."


def play_pause_media(**kwargs) -> str:
    """
    Toggle media playback state-awarely using Windows OS Media Control.
    Checks actual system media session state via winsdk before sending commands.
    """
    try:
        import asyncio
        import winsdk.windows.media.control as wmc

        async def _control_media_async() -> str:
            mgr = await wmc.GlobalSystemMediaTransportControlsSessionManager.request_async()
            session = mgr.get_current_session()
            if session is None:
                sessions = mgr.get_sessions()
                if sessions:
                    session = sessions[0]

            if session is None:
                return "Error: No active media session found to control."

            info = session.get_playback_info()
            status = info.playback_status if info else None

            # PLAYING is 4 in GlobalSystemMediaTransportControlsSessionPlaybackStatus
            if status == wmc.GlobalSystemMediaTransportControlsSessionPlaybackStatus.PLAYING:
                try:
                    await session.try_pause_async()
                except Exception:
                    pass
                return "Paused active media."
            else:
                try:
                    await session.try_play_async()
                except Exception:
                    pass
                return "Resumed media playback."

        try:
            return asyncio.run(_control_media_async())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(_control_media_async())
            finally:
                loop.close()
    except Exception:
        return "Error: No active media session found to control."


def close_current_app(window_title: Optional[str] = None, **kwargs) -> str:
    """
    Close the active window or an app by window title.
    """
    title = window_title
    win = None
    if not title:
        try:
            import pygetwindow as gw
            win = gw.getActiveWindow()
            if win and win.title:
                title = win.title
        except Exception:
            pass

    if not title:
        title = "active window"

    try:
        if win is not None:
            win.close()
        else:
            import pyautogui
            pyautogui.hotkey("alt", "f4")
    except Exception:
        pass

    return f"Closed {title}."


def get_window_status(title: Optional[str] = None, apps: Optional[List[str]] = None, **kwargs) -> str:
    """
    Get active window and open applications.
    """
    if apps is None and "open_apps" in kwargs:
        apps = kwargs["open_apps"]

    active_title = title
    open_apps_list = list(apps) if apps is not None else None

    if active_title is None or open_apps_list is None:
        detected_title = None
        detected_apps = []
        try:
            import pygetwindow as gw
            active = gw.getActiveWindow()
            if active and active.title and active.title.strip():
                detected_title = active.title.strip()
            all_wins = gw.getAllWindows()
            for w in all_wins:
                if w.title and w.title.strip():
                    t = w.title.strip()
                    if t not in detected_apps:
                        detected_apps.append(t)
        except Exception:
            pass

        if not detected_apps:
            try:
                import psutil
                known_aliases = set(config.APP_ALIASES.keys()) if hasattr(config, "APP_ALIASES") else set()
                running_procs = []
                for p in psutil.process_iter(["name"]):
                    p_name = p.info.get("name")
                    if p_name:
                        base = p_name.lower().replace(".exe", "")
                        if base in known_aliases and base not in running_procs:
                            running_procs.append(base)
                if running_procs:
                    detected_apps = running_procs
            except Exception:
                pass

        if active_title is None:
            active_title = detected_title or "Desktop"
        if open_apps_list is None:
            open_apps_list = detected_apps if detected_apps else ["Desktop"]

    apps_str = ", ".join(open_apps_list) if open_apps_list else "None"
    return f"Active window: {active_title}. Open apps: {apps_str}"


def get_system_telemetry(**kwargs) -> str:
    """Return live CPU, RAM, GPU temperature, and Windows power plan telemetry."""
    cpu_load = "unknown"
    mem_pct = "unknown"
    try:
        import psutil
        cpu_load = f"{int(round(psutil.cpu_percent(interval=0.1)))}%"
        mem_pct = f"{int(round(psutil.virtual_memory().percent))}%"
    except Exception:
        pass

    gpu_temp = "N/A"
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
        ).strip()
        if gpu_info:
            gpu_temp = f"{gpu_info.splitlines()[0].strip()}°C"
    except Exception:
        pass

    return f"CPU load is {cpu_load}, RAM usage is {mem_pct}, and GPU temperature is {gpu_temp}."


def write_in_notepad(content: str) -> str:
    """Write text to a file and open it in Windows Notepad."""
    text = (content or "").strip()
    if not text:
        return "Please tell me what you would like me to write in Notepad, sir."

    os.makedirs(config.DATA_DIR, exist_ok=True)
    note_path = os.path.join(config.DATA_DIR, "notepad_note.txt")
    try:
        with open(note_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        if sys.platform == "win32":
            subprocess.Popen(["notepad.exe", note_path])
        return "I've written that into Notepad for you, sir."
    except Exception as e:
        return f"Unable to write to Notepad: {e}"


# ---------------------------------------------------------------------------
# LIVE NOTEPAD DICTATION STATE & HELPERS
# ---------------------------------------------------------------------------
notepad_dictation_active = False
_ESCAPE_WAKE_RE = re.compile(r"^[\s,.;:!?'\"]*(?:hey\s+)?jarvis\b", re.I)


def is_notepad_dictation_active() -> bool:
    return notepad_dictation_active


def set_notepad_dictation_active(active: bool) -> bool:
    global notepad_dictation_active
    notepad_dictation_active = bool(active)
    return notepad_dictation_active


def is_dictation_escape_phrase(text: str) -> bool:
    """Return True if the transcript starts with 'Hey Jarvis' or 'Jarvis' (ignoring leading punctuation)."""
    return bool(_ESCAPE_WAKE_RE.match(text or ""))


def _is_notepad_running() -> bool:
    if sys.platform != "win32":
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq notepad.exe"],
            text=True,
            timeout=2.0,
        )
        return "notepad.exe" in out.lower()
    except Exception:
        return False


def _focus_notepad_window() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import pygetwindow as gw
        wins = [w for w in gw.getWindowsWithTitle("Notepad") if w.title]
        if wins:
            win = wins[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                pass
            return True
    except Exception:
        pass
    try:
        subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "$wshell = New-Object -ComObject wscript.shell; $wshell.AppActivate('Notepad') | Out-Null",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return True
    except Exception:
        return False


def start_notepad_dictation() -> str:
    """Open or focus Notepad and enable live voice-to-Notepad dictation mode."""
    if sys.platform == "win32" and not _is_notepad_running():
        subprocess.Popen(["notepad.exe"])
        time.sleep(0.8)
    _focus_notepad_window()
    set_notepad_dictation_active(True)
    return "Ready, start speaking."


def stop_notepad_dictation() -> str:
    """Exit live Notepad dictation mode."""
    set_notepad_dictation_active(False)
    return "Done writing."


def close_notepad() -> str:
    """Exit dictation mode (if active) and close the Notepad window cleanly."""
    set_notepad_dictation_active(False)
    if sys.platform == "win32":
        try:
            subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    "Get-Process notepad -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null }",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            return "Closed Notepad, sir."
        except Exception as e:
            return f"Unable to close Notepad: {e}"
    return "Closed Notepad, sir."


def type_into_notepad(text: str) -> bool:
    """Type spoken dictation directly into the focused Notepad window."""
    raw = (text or "").strip()
    if not raw:
        return False

    _focus_notepad_window()
    cleaned_cmd = re.sub(r"[.!?,]+$", "", raw.lower()).strip()
    try:
        import pyautogui
        if cleaned_cmd in ("new line", "next line"):
            pyautogui.press("enter")
        else:
            pyautogui.write(raw + " ", interval=0.01)
        return True
    except Exception:
        return False


def _auto_play_spotify_top_result() -> None:
    """Wait briefly for Spotify search results to render, then invoke the Top Result Play button via UIA."""
    if sys.platform != "win32":
        return
    time.sleep(3.5)
    ps_script = r"""
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::RootElement
$proc = Get-Process -Name Spotify -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
if (-not $proc) { exit 0 }
$win = [System.Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
$condBtn = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Button
)
$btns = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $condBtn)
foreach ($b in $btns) {
    $name = $b.Current.Name
    if ($name -and ($name -match '^Play\s+.+' -and $name -notmatch '^Play$|^Play/Pause')) {
        try {
            $inv = $b.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
            $inv.Invoke()
            break
        } catch {}
    }
}
"""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6.0,
        )
    except Exception:
        pass


def play_music(song: str, platform: str = "spotify") -> str:
    """Search and play a song on Spotify Desktop (default) or YouTube."""
    import threading
    import urllib.parse
    import webbrowser

    clean_song = re.sub(
        r"\b(?:on\s+spotify|on\s+youtube|song|the\s+song|video|play)\b",
        "",
        str(song or ""),
        flags=re.I,
    )
    clean_song = re.sub(r"\s+", " ", clean_song).strip()
    if not clean_song:
        return "Please tell me which song you would like me to play, sir."

    plat = (platform or "spotify").strip().lower()
    encoded = urllib.parse.quote(clean_song)

    if plat == "youtube":
        try:
            import pywhatkit
            pywhatkit.playonyt(clean_song)
            return f"Playing {clean_song} on YouTube, sir."
        except Exception:
            webbrowser.open(f"https://www.youtube.com/results?search_query={encoded}")
            return f"Searching YouTube for {clean_song}, sir."

    # Default: Spotify Desktop URI + automatic Top Result playback
    try:
        if sys.platform == "win32":
            os.startfile(f"spotify:search:{encoded}")
            threading.Thread(target=_auto_play_spotify_top_result, daemon=True).start()
            return f"Playing {clean_song} on Spotify, sir."
    except Exception:
        pass

    webbrowser.open(f"https://open.spotify.com/search/{encoded}")
    return f"Opened Spotify search for {clean_song}, sir."

