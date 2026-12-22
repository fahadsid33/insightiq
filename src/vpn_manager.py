"""Real VPN connection management and verified workflow starter for InsightIQ."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values, set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

VpnState = Literal["disconnected", "connected", "failed"]


@dataclass
class VpnStatus:
    """Live VPN verification status."""

    status: VpnState
    adapter_active: bool
    telegram_reachable: bool
    message: str
    workflow_pid: int | None = None


def _run_cmd(args: list[str], timeout: int = 12) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return proc.returncode, output.strip()
    except Exception as exc:
        return 1, str(exc)


def _check_telegram_reachable(timeout: float = 4.0) -> bool:
    try:
        resp = httpx.get("https://api.telegram.org", timeout=timeout)
        return resp.status_code < 500
    except Exception:
        return False


def _detect_active_vpn_adapter() -> tuple[bool, str]:
    """Detect whether a real VPN tunnel/interface is currently active on this OS."""
    if shutil.which("warp-cli"):
        rc, out = _run_cmd(["warp-cli", "status"], timeout=6)
        if rc == 0 and "connected" in out.lower() and "disconnected" not in out.lower():
            return True, "Cloudflare WARP connected"

    if sys.platform.startswith("win"):
        rc, out = _run_cmd(["rasdial"], timeout=6)
        if rc == 0 and "no connections" not in out.lower() and out.strip():
            return True, f"Windows VPN active ({out.splitlines()[0]})"

        ps_cmd = (
            "Get-NetAdapter | Where-Object { $_.Status -eq 'Up' -and "
            "($_.InterfaceDescription -match 'VPN|WireGuard|TAP|TUN|Proton|Cloudflare|OpenVPN|Wintun|Cisco|Fortinet') } "
            "| Select-Object -ExpandProperty Name"
        )
        rc2, out2 = _run_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=6)
        if rc2 == 0 and out2.strip():
            return True, f"VPN interface active: {out2.splitlines()[0]}"

    return False, "No active VPN tunnel detected"


def get_vpn_config(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Read saved VPN configuration from `.env`."""
    vals = dotenv_values(env_path) if env_path.exists() else {}
    return {
        "profile_name": str(vals.get("VPN_PROFILE_NAME") or os.getenv("VPN_PROFILE_NAME") or "").strip(),
        "connect_cmd": str(vals.get("VPN_CONNECT_CMD") or os.getenv("VPN_CONNECT_CMD") or "").strip(),
        "disconnect_cmd": str(vals.get("VPN_DISCONNECT_CMD") or os.getenv("VPN_DISCONNECT_CMD") or "").strip(),
    }


def save_vpn_config(
    profile_name: str = "",
    connect_cmd: str = "",
    disconnect_cmd: str = "",
    env_path: Path = DEFAULT_ENV_PATH,
) -> None:
    """Save VPN profile/commands to `.env`."""
    if not env_path.exists():
        env_path.write_text("", encoding="utf-8")
    set_key(str(env_path), "VPN_PROFILE_NAME", profile_name.strip())
    set_key(str(env_path), "VPN_CONNECT_CMD", connect_cmd.strip())
    set_key(str(env_path), "VPN_DISCONNECT_CMD", disconnect_cmd.strip())


def get_vpn_status(workflow_pid: int | None = None) -> VpnStatus:
    """Verify actual VPN connection and Telegram API reachability."""
    adapter_ok, adapter_msg = _detect_active_vpn_adapter()
    tg_ok = _check_telegram_reachable()

    if adapter_ok and tg_ok:
        return VpnStatus(
            status="connected",
            adapter_active=True,
            telegram_reachable=True,
            message=f"{adapter_msg} & Telegram API reachable.",
            workflow_pid=workflow_pid,
        )
    if adapter_ok and not tg_ok:
        return VpnStatus(
            status="failed",
            adapter_active=True,
            telegram_reachable=False,
            message=f"{adapter_msg}, but api.telegram.org is still unreachable.",
            workflow_pid=workflow_pid,
        )
    return VpnStatus(
        status="disconnected",
        adapter_active=False,
        telegram_reachable=tg_ok,
        message=adapter_msg,
        workflow_pid=workflow_pid,
    )


def _is_pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform.startswith("win"):
        rc, out = _run_cmd(["tasklist", "/FI", f"PID eq {pid}"], timeout=5)
        return rc == 0 and str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_insightiq_telegram_workflow(existing_pid: int | None = None) -> int:
    """Start the existing InsightIQ Telegram bot subprocess after VPN verification."""
    if _is_pid_running(existing_pid):
        assert existing_pid is not None
        return existing_pid

    proc = subprocess.Popen(
        [sys.executable, "-m", "bot.telegram_bot"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.pid


def connect_vpn_and_start_workflow(
    env_path: Path = DEFAULT_ENV_PATH,
    existing_pid: int | None = None,
) -> VpnStatus:
    """Connect configured VPN client, verify real connection, and start workflow only if verified."""
    cfg = get_vpn_config(env_path)

    # 1. If VPN is already genuinely active and Telegram reachable, verify & start workflow
    pre = get_vpn_status(existing_pid)
    if pre.status == "connected":
        pid = start_insightiq_telegram_workflow(existing_pid)
        pre.workflow_pid = pid
        pre.message = f"{pre.message} InsightIQ Telegram workflow started (PID {pid})."
        return pre

    # 2. Attempt connection via configured command, warp-cli, or Windows rasdial
    rc = 1
    out = ""
    if cfg["connect_cmd"]:
        rc, out = _run_cmd(["powershell", "-NoProfile", "-Command", cfg["connect_cmd"]], timeout=20)
    elif shutil.which("warp-cli"):
        rc, out = _run_cmd(["warp-cli", "connect"], timeout=15)
    elif cfg["profile_name"] and sys.platform.startswith("win"):
        rc, out = _run_cmd(["rasdial", cfg["profile_name"]], timeout=20)
    else:
        return VpnStatus(
            status="failed",
            adapter_active=False,
            telegram_reachable=False,
            message=(
                "No VPN client/profile configured. Install Cloudflare WARP (`warp-cli`), "
                "enter a Windows VPN profile name, or set a custom VPN Connect command."
            ),
        )

    if rc != 0:
        return VpnStatus(
            status="failed",
            adapter_active=False,
            telegram_reachable=False,
            message=f"VPN connect command failed: {out or 'Unknown error'}",
        )

    # 3. Wait briefly and verify actual VPN tunnel + Telegram reachability
    time.sleep(2.5)
    verified = get_vpn_status(existing_pid)
    if verified.status == "connected":
        pid = start_insightiq_telegram_workflow(existing_pid)
        verified.workflow_pid = pid
        verified.message = f"{verified.message} InsightIQ Telegram workflow started (PID {pid})."
        return verified

    return VpnStatus(
        status="failed",
        adapter_active=verified.adapter_active,
        telegram_reachable=verified.telegram_reachable,
        message=f"VPN verification failed: {verified.message}",
    )


def disconnect_vpn(
    env_path: Path = DEFAULT_ENV_PATH,
    workflow_pid: int | None = None,
) -> VpnStatus:
    """Disconnect configured VPN client and stop managed bot subprocess if running."""
    cfg = get_vpn_config(env_path)
    if cfg["disconnect_cmd"]:
        _run_cmd(["powershell", "-NoProfile", "-Command", cfg["disconnect_cmd"]], timeout=15)
    elif shutil.which("warp-cli"):
        _run_cmd(["warp-cli", "disconnect"], timeout=15)
    elif cfg["profile_name"] and sys.platform.startswith("win"):
        _run_cmd(["rasdial", cfg["profile_name"], "/disconnect"], timeout=15)

    if _is_pid_running(workflow_pid):
        assert workflow_pid is not None
        if sys.platform.startswith("win"):
            _run_cmd(["taskkill", "/PID", str(workflow_pid), "/F"], timeout=5)
        else:
            os.kill(workflow_pid, 15)

    return get_vpn_status(workflow_pid=None)
