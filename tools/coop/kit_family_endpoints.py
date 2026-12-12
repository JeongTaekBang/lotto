# GENERATED FROM sibling-kit/python/kit_family_endpoints.py @ 70838838d53379297f29a168531796c7975c2848 — DO NOT EDIT HERE. Edit the kit in bjtForrest and run tools/siblings/vendor_kit.py py-deploy.
"""Sibling Kit: the family ledger's ports and origins, asked where they stand.

Pippa Backend L9: every Python member of the family reads the family through
its own vendored `kit_family_endpoints.py`. This is that file's first piece:
the network ledger (`config/family-ledger.json`) as the one owner of every
family port and origin (Firelink, "Compose, Don't Copy"; Sibling Kit, "Facts
Belong to Their Owner"). A member asks it at run time and writes no number of
its own. Roles (Backend L9's `family_roles()` and its baked table) are a later
piece.

The ledger is `config/family-ledger.json` in bjtFirelink (Backend L9: "cwkFirelink
의 port ledger 에 `roles` 표가 있고"). The kit is
`sibling-kit/python/kit_family_endpoints.py` in bjtForrest. A copy
starts with one line naming the kit and the commit it came from, and below
that line it is the kit byte for byte: `tools/siblings/vendor_kit.py
py-check` holds it there (Sibling Kit, "A Copy With a Birth Certificate").
Edit the kit, never a copy.

Standard library only. Nothing stands in for an answer the ledger cannot
give, neither a baked copy nor a default number (Sibling Kit, "No Fallback
Copy"): every refusal is a `LedgerUnavailable` that names what was asked, a
code and the cause in one line.
"""
from __future__ import annotations

from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

# The repository that holds the ledger, and where in it (Backend L9: "이 Mac 의
# ledger 체크아웃"). Moving the ledger is a change here and a deploy of every
# copy.
LEDGER_OWNER = 'bjtFirelink'
LEDGER = Path('config', 'family-ledger.json')
# The repository that holds the kit and its deployer
# (`tools/siblings/vendor_kit.py`), whose suite checks every copy.
KIT_OWNER = 'bjtForrest'
# A process that must read another ledger (a test, a second instance) names it.
LEDGER_VARIABLE = 'FORREST_FAMILY_LEDGER'

_CACHE: tuple[tuple[str, int, int], dict[str, Any]] | None = None
_LOCK = threading.RLock()


def ledger_path() -> Path:
    """Where this Mac's family ledger is.

    `FORREST_FAMILY_LEDGER` when it is set to something. Otherwise from the
    first folder above this file that is a Git checkout: in the ledger's own
    repository, or a worktree of it, that checkout's ledger; anywhere else,
    the ledger's checkout beside the main checkout, where the family's
    siblings live, wherever a worktree sits. Raises `FileNotFoundError` when
    this file is in no checkout, and `OSError` when a worktree's Git files
    cannot be read.
    """
    explicit = os.environ.get(LEDGER_VARIABLE, '').strip()
    if explicit:
        return Path(explicit).expanduser()
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        if (folder / '.git').exists():
            main = _main_checkout(folder)
            if main.name == LEDGER_OWNER:
                return folder / LEDGER
            return main.parent / LEDGER_OWNER / LEDGER
    raise FileNotFoundError(f'{here} is in no checkout, so no {LEDGER_OWNER} checkout beside one')


def _main_checkout(checkout: Path) -> Path:
    """The main checkout `checkout` belongs to: itself, or for a linked
    worktree (a `.git` file naming `<main>/.git/worktrees/<name>`) the folder
    of the common Git directory that worktree's `commondir` names."""
    dot_git = checkout / '.git'
    if dot_git.is_dir():
        return checkout
    pointer = dot_git.read_text(encoding='utf-8').strip()
    if not pointer.startswith('gitdir:'):
        raise FileNotFoundError(f'{dot_git} names no Git directory')
    gitdir = Path(pointer[len('gitdir:'):].strip())
    gitdir = gitdir if gitdir.is_absolute() else checkout / gitdir
    common = gitdir / 'commondir'
    if not common.is_file():
        return checkout  # its own Git directory elsewhere, not a linked worktree
    shared = Path(common.read_text(encoding='utf-8').strip())
    return (shared if shared.is_absolute() else gitdir / shared).resolve().parent


def valid(raw: object) -> bool:
    if (not isinstance(raw, dict) or type(raw.get('schema_version')) is not int
            or raw['schema_version'] != 1):
        return False
    roles, machines = raw.get('roles'), raw.get('machines')
    return (isinstance(roles, dict) and set(roles) == {'forrest', 'workbench'}
            and isinstance(machines, dict)
            and all(isinstance(value, str) and value and not value.startswith('@')
                    and value in machines for value in roles.values())
            and all(isinstance(key, str) and key and isinstance(machine, dict)
                    and isinstance(machine.get('hostnames'), list) and machine['hostnames']
                    and all(isinstance(name, str) and name for name in machine['hostnames'])
                    and _valid_address_metadata(machine)
                    for key, machine in machines.items())
            and (raw.get('ark_machine') is None or isinstance(raw['ark_machine'], str) and raw['ark_machine'] in machines)
            and _valid_members(raw.get('members', {}), roles, machines))


def _valid_address_metadata(machine: dict) -> bool:
    for key in ('fleet_label', 'magic_dns'):
        if key in machine and (not isinstance(machine[key], str) or not machine[key].strip()):
            return False
    if 'tailnet_ipv4' in machine:
        try:
            if not isinstance(machine['tailnet_ipv4'], str):
                return False
            IPv4Address(machine['tailnet_ipv4'])
        except ValueError:
            return False
    return True


def _valid_members(members: object, roles: dict, machines: dict) -> bool:
    if not isinstance(members, dict):
        return False
    for name, row in members.items():
        if not isinstance(name, str) or not name or not isinstance(row, dict):
            return False
        host = row.get('host')
        if not isinstance(host, str) or not (host == '*' or host in machines
                or host.startswith('@') and host[1:] in roles):
            return False
        if type(row.get('port')) is not int or not 1 <= row['port'] <= 65535:
            return False
        for key in ('web_port', 'https_port'):
            if key in row and (type(row[key]) is not int or not 1 <= row[key] <= 65535):
                return False
        for key in ('https_twin', 'loopback_only', 'browser_client'):
            if key in row and type(row[key]) is not bool:
                return False
        if 'compat_path' in row and (name != 'coop' or row['compat_path'] != '/api/coop/compat'):
            return False
        if 'origin_env' in row and (not isinstance(row['origin_env'], str)
                or not re.fullmatch(r'[A-Z][A-Z0-9_]*', row['origin_env'])):
            return False
    return True


def live_ledger() -> dict[str, Any]:
    """The ledger as it stands, or why it cannot be used.

    Raises `OSError` or `ValueError`. The table is cached by path, mtime and
    size: read it, never change it.
    """
    global _CACHE
    with _LOCK:
        path = ledger_path()
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if _CACHE is not None and _CACHE[0] == key:
            return _CACHE[1]
        raw = json.loads(path.read_text(encoding='utf-8'))
        if not valid(raw):
            raise ValueError('it is not a valid family ledger')
        _CACHE = key, raw
        return raw


class LedgerUnavailable(Exception):
    """An answer the family ledger cannot give, by name.

    `service` is what was asked about (a member, or the listener a caller
    names), `code` why there is no answer, and `refusal` the one line a
    caller shows.
    """

    noun = 'answer'

    def __init__(self, service: str, code: str, cause: str) -> None:
        self.service = service
        self.code = code
        self.cause = cause
        self.refusal = f'{service} {self.noun} unavailable: {code}: {cause}'
        super().__init__(self.refusal)


class PortUnavailable(LedgerUnavailable):
    """A port: `override_not_a_port`, `ledger_unreadable`,
    `member_not_registered` or `port_not_registered`."""

    noun = 'port'


class OriginUnavailable(LedgerUnavailable):
    """An HTTPS twin's origin: `ledger_unreadable`, `member_not_registered`,
    `no_https_twin`, `host_not_registered` or `no_magic_dns`."""

    noun = 'origin'


def _table(source: dict[str, Any] | None, service: str, refusal: type[LedgerUnavailable],
           unset: str = '') -> tuple[str, dict[str, Any]]:
    """The ledger table to answer from, and how a refusal names it."""
    if source is not None:
        return 'the family ledger table in hand', source
    where = 'the family ledger'
    try:
        where = f'the family ledger {ledger_path()}'
        return where, live_ledger()
    except (OSError, ValueError) as exc:
        raise refusal(service, 'ledger_unreadable',
                      f'{where} cannot be used ({type(exc).__name__}: {exc}){unset}') from exc


def _row(source: dict[str, Any], member: str) -> dict[str, Any] | None:
    members = source.get('members')
    row = members.get(member) if isinstance(members, dict) else None
    return row if isinstance(row, dict) else None


def member_port(member: str, key: str = 'port', *, override: str | None = None,
                service: str | None = None, source: dict[str, Any] | None = None) -> int:
    """The port the ledger registers for `member` under `key` (`port`,
    `web_port` or `https_port`).

    `override` names an environment variable that answers instead when it is
    set to something (a second instance, a test); set to nothing, it is
    unset. `service` is the word a refusal starts with, the member's name
    unless given. `source` is a ledger table the caller already holds;
    without it the ledger is read as it stands.

    Raises `PortUnavailable`: `override_not_a_port`, `ledger_unreadable`,
    `member_not_registered` or `port_not_registered`.
    """
    service = service or member
    raw = os.environ.get(override, '').strip() if override else ''
    if raw:
        if not (raw.isascii() and raw.isdigit() and 1 <= int(raw) <= 65535):
            raise PortUnavailable(service, 'override_not_a_port', f'{override}={raw!r} is not a port number')
        return int(raw)
    unset = f' and {override} is not set' if override else ''
    where, source = _table(source, service, PortUnavailable, unset)
    row = _row(source, member)
    if row is None:
        raise PortUnavailable(service, 'member_not_registered',
                              f'{where} registers no member named {member}{unset}')
    port = row.get(key)
    if type(port) is not int or not 1 <= port <= 65535:
        raise PortUnavailable(service, 'port_not_registered',
                              f'the {member} member in {where} registers no {key}{unset}')
    return port


def loopback_origin(member: str, key: str = 'port', *, override: str | None = None,
                    service: str | None = None, source: dict[str, Any] | None = None) -> str:
    """`http://127.0.0.1:<port>`: the member on this Mac's loopback.

    For a caller on the member's own Mac (the Mac its host claim names). The
    port is `member_port`'s answer, and the refusals are its own.
    """
    port = member_port(member, key, override=override, service=service, source=source)
    return f'http://127.0.0.1:{port}'


def twin_origin(member: str, *, source: dict[str, Any] | None = None) -> str:
    """The member's HTTPS twin, `https://<magic_dns>[:<https_port>]`: where a
    browser or another Mac of the tailnet reaches it (`tailscale serve`).

    The member declares `https_twin`, and its host claim (`@role` or a
    machine) names a machine with a `magic_dns`; a wildcard claim (`*`) names
    no one machine. Raises `OriginUnavailable`.
    """
    where, source = _table(source, member, OriginUnavailable)
    row = _row(source, member)
    if row is None:
        raise OriginUnavailable(member, 'member_not_registered', f'{where} registers no member named {member}')
    if row.get('https_twin') is not True:
        raise OriginUnavailable(member, 'no_https_twin', f'the {member} member in {where} declares no HTTPS twin')
    host = row.get('host')
    roles, machines = source.get('roles'), source.get('machines')
    name = roles.get(host[1:]) if isinstance(host, str) and host.startswith('@') and isinstance(roles, dict) else host
    machine = machines.get(name) if isinstance(name, str) and name != '*' and isinstance(machines, dict) else None
    if not isinstance(machine, dict):
        raise OriginUnavailable(member, 'host_not_registered',
                                f'the {member} member in {where} claims {host!r}, which names no one machine')
    dns = machine.get('magic_dns')
    if not isinstance(dns, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', dns.strip()):
        raise OriginUnavailable(member, 'no_magic_dns', f'the machine {name} in {where} registers no usable magic_dns')
    port = row.get('https_port', 443)
    return f'https://{dns.strip().rstrip(".").lower()}' + ('' if port == 443 else f':{port}')


def family_port_numbers(source: dict[str, Any] | None = None) -> frozenset[int]:
    """Every port number the ledger registers: each member's `port`,
    `web_port` and `https_port`. What a family source file may not spell
    (Sibling Kit, "Facts Belong to Their Owner": a test refuses one).
    Raises `PortUnavailable` (`ledger_unreadable`)."""
    _where, source = _table(source, 'family', PortUnavailable)
    members = source.get('members')
    rows = members.values() if isinstance(members, dict) else ()
    return frozenset(row[key] for row in rows if isinstance(row, dict)
                     for key in ('port', 'web_port', 'https_port') if type(row.get(key)) is int)
