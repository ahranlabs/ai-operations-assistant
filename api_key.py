"""
Keeps the API key for your AI provider in Windows Credential Manager, encrypted under your Windows
sign-in, so it is never in a file or on screen and is still there after the window closes.

    py api_key.py save      asks for the key without showing it, checks it, then saves it
    py api_key.py check     says whether a key is saved and whether the provider accepts it
    py api_key.py remove    deletes the saved key

It works on the provider chosen in settings.json; --provider names another. Each provider's key is
kept under its own name, so one provider's key is never sent to another. A key set in the window
(py ai_provider.py lists the names) is used instead of the saved one. Saving uses the keyring
library, which also works with the macOS Keychain and the Linux Secret Service.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from ai_provider import PROVIDERS, Provider, check_key, window_key

SERVICE = "ai-api-key"   # the entry's name in Credential Manager; each provider is its own account
RUN = "py api_key.py"
PIP = "py -m pip install"
INSTALL = f"{PIP} keyring"
STORE = {"win32": "Windows Credential Manager", "darwin": "the macOS Keychain"}.get(sys.platform, "the system keyring")
SETTINGS = Path(__file__).parent / "settings.json"


def saved_key(provider: str) -> str | None:
    """The key saved for this provider with  py api_key.py save, or None (nothing saved, or keyring
    isn't installed)."""
    try:
        import keyring
        return keyring.get_password(SERVICE, provider) or None
    except Exception:  # keyring missing, or no credential store on this computer
        return None


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ------------------------------------------------------------------ commands

def save(p: Provider, settings: dict) -> int:
    if not p.keys:
        print(f"{p.label[0].upper()}{p.label[1:]} needs no API key.")
        return 0
    try:
        import keyring
        from keyring.errors import KeyringError, PasswordDeleteError
    except ImportError:
        print(f"keyring isn't installed. Run:  {INSTALL}")
        return 1
    key = getpass.getpass(f"Paste your {p.label} API key, then press Enter (nothing shows while you paste): ").strip()
    if not key:
        print("Nothing was entered, so nothing was saved.")
        return 1
    status = check_key(p.name, key, settings)
    if status == "rejected":
        print(f"{p.label} rejected this key, so it wasn't saved. Copy it again from the page where you created it.")
        return 1
    try:
        try:
            keyring.delete_password(SERVICE, p.name)  # replace an older key instead of keeping a copy
        except PasswordDeleteError:
            pass
        keyring.set_password(SERVICE, p.name, key)
    except KeyringError as exc:
        print(f"The key couldn't be saved ({type(exc).__name__}). Set {p.keys[0]} in the window instead.")
        return 1
    print(f"Saved in {STORE} for {p.label}.")
    if status == "accepted":
        print(f"{p.label} accepted it.")
    else:
        print(f"It couldn't be checked with {p.label} just now. Run  {RUN} check  later.")
    return 0


def check(p: Provider, settings: dict) -> int:
    if not p.keys:
        print(f"{p.label[0].upper()}{p.label[1:]} needs no API key.")
        return 0
    if window_key(p):
        print(f"This window sets {' or '.join(p.keys)}, which is used instead of a saved key.")
    key = saved_key(p.name)
    if key is None:
        print(f"No {p.label} key is saved in {STORE}. Run:  {RUN} save")
        return 1
    status = check_key(p.name, key, settings)
    if status == "rejected":
        print(f"A key for {p.label} is saved in {STORE}, but {p.label} rejects it. Run  {RUN} save  again.")
        return 1
    if status == "accepted":
        print(f"A key for {p.label} is saved in {STORE}, and {p.label} accepts it.")
    else:
        print(f"A key for {p.label} is saved in {STORE}. It couldn't be checked with {p.label} just now.")
    return 0


def remove(p: Provider) -> int:
    if not p.keys:
        print(f"{p.label[0].upper()}{p.label[1:]} needs no API key.")
        return 0
    try:
        import keyring
        from keyring.errors import PasswordDeleteError
    except ImportError:
        print("keyring isn't installed, so no key is saved.")
        return 0
    try:
        keyring.delete_password(SERVICE, p.name)
    except PasswordDeleteError:
        print(f"No {p.label} key was saved in {STORE}.")
        return 0
    print(f"The saved {p.label} key was deleted from {STORE}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=f"Save your AI provider's API key in {STORE}, check it or delete it.")
    p.add_argument("action", choices=["save", "check", "remove"])
    p.add_argument("--provider", choices=list(PROVIDERS), help="the provider (default: the one in settings.json)")
    a = p.parse_args(argv)
    settings = load_settings()
    name = a.provider or str(settings.get("provider") or "").strip().lower()
    if name not in PROVIDERS:
        p.error(f'choose the provider first: set "provider" in settings.json, or add --provider '
                f'({", ".join(PROVIDERS)})')
    chosen = PROVIDERS[name]
    if a.action == "save":
        return save(chosen, settings)
    if a.action == "check":
        return check(chosen, settings)
    return remove(chosen)


if __name__ == "__main__":
    sys.exit(main())
