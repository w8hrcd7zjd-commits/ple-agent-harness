# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi coding agent harness (`@earendil-works/pi-coding-agent`) with M1-M4."""

from __future__ import annotations

import asyncio
import collections
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")
THINKING = os.environ.get("PI_THINKING", "max")
STOP_BEFORE_SEC = 90
CATALOG_TIMEOUT_SEC = 30
PREFLIGHT_MIN_FILES = 5
MAX_PREFLIGHT_CHARS = 4000
MAX_CONTINUATION_ROUNDS = 2
MAX_TRANSIENT_RETRIES = int(os.environ.get("MAX_TRANSIENT_RETRIES", "15"))
MAX_VERIFIER_TRANSIENT_RETRIES = 3
VERIFIER_BUDGET_SEC = 240.0
VERIFIER_FMT_BUDGET_SEC = 45.0
VERIFIER_FIX_BUDGET_SEC = float(os.environ.get("VERIFIER_FIX_BUDGET_SEC", "180.0"))
MIN_CONTINUE_SEC = 180
MIN_VERIFIER_SEC = 300
SOFT_BUFFER_THRESHOLD_SEC = 600
SOFT_BUFFER_MAX_SEC = 600
TRANSIENT_BACKOFF_SCHEDULE = (30.0, 60.0, 90.0)


def _flag(name: str, default: bool = True) -> bool:
  raw = os.environ.get(name)
  if raw is None:
    return default
  return raw.strip().lower() not in ("0", "false", "no", "off", "")


ENABLE_PREFLIGHT_TRIAGE = _flag("ENABLE_PREFLIGHT_TRIAGE", True)
ENABLE_ENGINEERING_PROTOCOL = _flag("ENABLE_ENGINEERING_PROTOCOL", True)
ENABLE_STEP_CONSOLIDATION = _flag("ENABLE_STEP_CONSOLIDATION", True)
ENABLE_DELIVERABLE_GUARD = _flag("ENABLE_DELIVERABLE_GUARD", True)
ENABLE_INDEPENDENT_VERIFIER = _flag("ENABLE_INDEPENDENT_VERIFIER", True)

COMPAT = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}
UNKNOWN_MODEL = {"input": ["text"], "contextWindow": 128000, "maxTokens": 16384}

BASE_NOTE = (
    "You are working on an engineering task. Your tools act on the task's Linux"
    " container, whose working directory is {workdir}; it has no internet"
    " access. Read the whole instruction and the files it points to, put every"
    " deliverable exactly where and in the format the instruction asks, and"
    " check what you wrote. When you are done, reply with a short summary of"
    " what you delivered and where."
)

PROTOCOL_NOTE = (
    "\n\nEngineering Execution Protocol:\n"
    "1. Version & Precedence: Always check for Amendment, Addendum, CO, RFI,"
    " or revision emails (.eml) that supersede older drawings/memos. Ignore"
    " draft, superseded, or unrelated HR/template files.\n"
    "2. Token-Efficient Extraction & Timeout Safety: When reading large files"
    " (PDF/XLSX/CSV/IFC/XML), use short Python scripts to extract only needed"
    " fields and print <= 50 lines per command; never dump entire files. Perform"
    " all unit conversions, code checks, and geometry/load calculations in"
    " Python with explicit per-script timeouts (e.g., `timeout 120 python3 ...`).\n"
    "3. Single Source of Truth & Safety Margin First: When producing multiple"
    " deliverables (reports, drawings, schedules, JSON, ZIP), first compute and"
    " save a single truth file (e.g., `_design_truth.json`), programmatically"
    " populate all deliverables from it, and run a Python self-check script"
    " before packaging to verify 100% consistency of key numbers and units."
    " For hard-constraint-gated designs (capacity, stress ratio, deflection,"
    " clearance, code limits), leave a conservative 5%-10% safety margin first"
    " to guarantee full compliance (G=1) before optimizing cost.\n"
    "4. Service Auth Resilience: If an internal service (e.g. OpenProject)"
    " returns 401/403/Unauthenticated, inspect local configs/env or solve from"
    " local project files—never stop or give up mid-task.\n"
    "5. Audit Summary & Deliverable Completeness: Write every deliverable to its"
    " exact requested path/format, save a concise `_audit_summary.txt` in"
    " workdir (listing cited revisions, calculation basis, and check results),"
    " and finish with a complete summary."
)

CONSOLIDATION_NOTE = (
    "\n\nBatch Script Consolidation (CRITICAL for speed & cost):\n"
    "- Consolidate multiple file inspections, parsing, calculations, or checks"
    " into ONE cohesive Python script (`python3 - <<'EOF' ... EOF`) per `bash`"
    " turn. NEVER waste a turn on a single trivial shell command (`ls`, `head`,"
    " `grep`, or checking one variable at a time).\n"
    "- Keep printed output compact (<= 50 lines per turn) and aim to complete"
    " the entire task in 80-150 total turns."
)

HIGHLIGHT_RE = re.compile(
    r"(amendment|addendum|revised|\brev\b|rev[-_a-z0-9]*|co_|rfi|draft|superseded)",
    re.IGNORECASE,
)

INCOMPLETE_RE = re.compile(
    r"(let me check|now the |checking |i will check|let's check)\.?$",
    re.IGNORECASE,
)

TRANSIENT_RE = re.compile(
    r"\b429\b|\b503\b|RESOURCE_EXHAUSTED|rate[\s_-]*limit|"
    r"too many requests|overloaded|high demand|retryDelay|"
    r"Incomplete JSON|unexpected EOF|ECONNRESET|ETIMEDOUT|fetch failed",
    re.IGNORECASE,
)

RETRY_IN_RE = re.compile(
    r"(?:retry in|retryDelay[\"']?\s*[:=]\s*[\"']?)(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)


def log_stage(stage: str, **fields: Any) -> None:
  """Emits a structured stage log line to stderr."""
  parts = [f"[harness] stage={stage}"]
  for k, v in fields.items():
    parts.append(f"{k}={v}")
  print(" ".join(parts), file=sys.stderr, flush=True)


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry."""
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`."""
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task."""
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  models.write_text(json.dumps({"providers": {name: config}}))
  if not in_catalog(name, model, env):
    config["models"] = [{"id": model, "name": model, **UNKNOWN_MODEL}]
    models.write_text(json.dumps({"providers": {name: config}}))
  settings = {
      "defaultProjectTrust": "never",
      "quietStartup": True,
      "cacheWarming": "off",
      "retry": {"maxRetries": 6, "maxAgentDelayMs": 60000},
  }
  (agent_dir / "settings.json").write_text(json.dumps(settings))
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"]), "timeout": 300}
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return name, model


class Run:
  """Tracks JSON stream events from a single Pi subprocess run."""

  def __init__(
      self,
      session: taskbridge.Session,
      model: str,
      *,
      preserve_final: bool = False,
  ):
    self.session, self.model, self.replies = session, model, 0
    self.preserve_final = preserve_final
    self.last_text = ""
    self.last_error = ""

  async def on_event(self, event: dict[str, Any]) -> None:
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      )
      if text.strip():
        self.last_text = text.strip()
        if not self.preserve_final:
          self.session.final_message = self.last_text
      if message.get("stopReason") == "error":
        self.last_error = str(message.get("errorMessage") or "model error")
        await self.session.log(f"pi: model error: {self.last_error}")
      else:
        self.last_error = ""
      u = message.get("usage") or {}
      await self.session.usage(
          self.model,
          input_tokens=u.get("input", 0)
          + u.get("cacheRead", 0)
          + u.get("cacheWrite", 0),
          output_tokens=u.get("output", 0),
          cache_read_tokens=u.get("cacheRead", 0),
      )
    elif kind == "tool_execution_start":
      await self.session.log(
          f"pi: {event.get('toolName')} {json.dumps(event.get('args'))[:300]}"
      )
    elif kind in ("auto_retry_start", "compaction_start"):
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")

  async def on_line(self, line: bytes) -> None:
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)


async def snapshot_workspace(session: taskbridge.Session) -> dict[str, tuple[int, str]]:
  """Scans regular files in workdir (or /filesystem if present) safely."""
  roots = [session.workdir]
  if session.workdir != "/filesystem":
    roots.append("/filesystem")
  quoted_roots = " ".join(shlex.quote(r) for r in roots)
  cmd = (
      f"for d in {quoted_roots}; do "
      "[ -d \"$d\" ] && find \"$d\" "
      "\\( -name .git -o -name node_modules -o -name __pycache__ \\) -prune "
      "-o -type f -printf \"%p\\t%s\\t%T@\\n\"; "
      "done 2>/dev/null | sort -u"
  )
  try:
    res = await session.exec(cmd, timeout_sec=20)
  except Exception as exc:
    log_stage("snapshot", status="error", error=repr(exc)[:120])
    return {}
  snap: dict[str, tuple[int, str]] = {}
  for line in (res.get("output") or "").splitlines():
    parts = line.split("\t")
    if len(parts) == 3:
      try:
        snap[parts[0]] = (int(parts[1]), parts[2])
      except ValueError:
        continue
  return snap


def build_preflight_index(
    snap: dict[str, tuple[int, str]], workdir: str
) -> str:
  """Builds a compact <=4000-char workspace index highlighting key files."""
  exts = collections.Counter()
  top_dirs = collections.Counter()
  highlighted: list[str] = []
  for p in sorted(snap):
    ext = pathlib.Path(p).suffix.lower() or "(no_ext)"
    exts[ext] += 1
    rel = p[len(workdir):].lstrip("/") if p.startswith(workdir) else p.lstrip("/")
    top = rel.split("/", 1)[0] if "/" in rel else "."
    top_dirs[top] += 1
    if ext == ".eml" or HIGHLIGHT_RE.search(p):
      highlighted.append(p)
  lines = [
      f"[Preflight Index] Total workspace files: {len(snap)}",
      "Top directories: "
      + ", ".join(f"{k}({v})" for k, v in top_dirs.most_common(12)),
      "File types: "
      + ", ".join(f"{k}:{v}" for k, v in exts.most_common(15)),
  ]
  if highlighted:
    lines.append(
        "Highlighted revision/amendment/correspondence/draft files "
        "(check precedence carefully):"
    )
    for hp in highlighted[:40]:
      lines.append(f"  - {hp}")
    if len(highlighted) > 40:
      lines.append(f"  ... (+{len(highlighted) - 40} more)")
  text = "\n".join(lines)
  if len(text) > MAX_PREFLIGHT_CHARS:
    text = text[: MAX_PREFLIGHT_CHARS - 20] + "\n...[truncated]"
  return text


def diff_snapshots(
    before: dict[str, tuple[int, str]], after: dict[str, tuple[int, str]]
) -> list[str]:
  """Returns paths that were newly created or modified."""
  changed = []
  for p, meta in after.items():
    if p not in before or before[p] != meta:
      changed.append(p)
  return sorted(changed)


def build_pi_argv(
    name: str,
    model: str,
    system_note: str,
    *,
    session_dir: pathlib.Path | None,
    continue_session: bool = False,
    read_only: bool = False,
) -> list[str]:
  """Constructs Pi CLI arguments."""
  argv = [
      PI,
      "--print",
      "--mode",
      "json",
      "-nc",
      "-ns",
      "-np",
      "-na",
      "-e",
      str(HERE / "task-tools.ts"),
      "--provider",
      name,
      "--model",
      model,
      "--thinking",
      THINKING,
      "--append-system-prompt",
      system_note,
  ]
  if session_dir is not None:
    argv.extend(["--session-dir", str(session_dir)])
    if continue_session:
      argv.append("--continue")
  else:
    argv.append("--no-session")
  if read_only:
    argv.extend(["--exclude-tools", "write,edit"])
  return argv


def needs_continuation(
    done: taskbridge.Finished,
    run: Run,
    initial_file_count: int,
    changed_files: list[str],
) -> tuple[bool, str]:
  """Evaluates whether M3 should trigger a continuation/wrap-up round."""
  if done.code != 0 or done.stopped:
    return True, f"nonzero_or_stopped(code={done.code},stopped={done.stopped})"
  if not run.replies:
    return True, "no_assistant_replies"
  msg = (run.last_text or "").strip()
  if not msg or msg == "[tool call]":
    return True, "empty_or_tool_call_message"
  if initial_file_count >= PREFLIGHT_MIN_FILES:
    if not changed_files:
      if len(msg) >= 400 and not INCOMPLETE_RE.search(msg):
        return False, "ok_text_deliverable"
      return True, "zero_deliverables_written"
    if len(msg) < 20 or INCOMPLETE_RE.search(msg):
      return True, "incomplete_final_message"
  return False, "ok"


def parse_verdict(text: str) -> tuple[str, str]:
  """Parses VERDICT: PASS/FAIL anywhere in `text`."""
  m = re.search(r"VERDICT:\s*(PASS|FAIL)\b", text or "", re.IGNORECASE)
  if m:
    return m.group(1).upper(), text
  return "UNKNOWN", text


def detect_transient_error(
    run: Run, done: taskbridge.Finished
) -> tuple[bool, float | None, str]:
  """Detects 429/5xx transient errors from Pi's JSON stream or stderr."""
  blob = "\n".join(p for p in (run.last_error, done.stderr) if p)
  if not blob or not TRANSIENT_RE.search(blob):
    return False, None, ""
  reason = "429" if ("429" in blob or "RESOURCE_EXHAUSTED" in blob) else "503" if "503" in blob else "transient"
  m = RETRY_IN_RE.search(blob)
  hint = float(m.group(1)) if m else None
  return True, hint, reason


async def run_with_transient_backoff(
    *,
    role: str,
    name: str,
    model: str,
    system_note: str,
    session: taskbridge.Session,
    env: dict[str, str],
    work: pathlib.Path,
    session_dir: pathlib.Path | None,
    initial_prompt: str,
    continue_first: bool,
    read_only: bool,
    stop_before_sec: float,
    log_prefix: str,
    max_retries: int,
    min_remaining_sec: float,
    preserve_final: bool = False,
) -> tuple[Run, taskbridge.Finished]:
  """Runs Pi and retries on 429/5xx transient errors with smart backoff."""
  cur_prompt = initial_prompt
  cur_continue = continue_first
  best_run: Run | None = None
  for attempt in range(max_retries + 1):
    has_sess = session_dir is not None and any(session_dir.rglob("*.jsonl"))
    argv = build_pi_argv(
        name,
        model,
        system_note,
        session_dir=session_dir,
        continue_session=(cur_continue and has_sess),
        read_only=read_only,
    )
    run = Run(session, model, preserve_final=preserve_final)
    done = await taskbridge.run_process(
        argv,
        session,
        env=env,
        cwd=str(work),
        on_line=run.on_line,
        stdin=cur_prompt.encode(),
        stop_before_sec=stop_before_sec,
        log_prefix=log_prefix,
    )
    if run.last_text or best_run is None:
      best_run = run
    is_transient, hint_sec, reason = detect_transient_error(run, done)
    if not is_transient or attempt >= max_retries:
      return (run if run.replies or best_run is None else best_run), done
    wait_sec = (
        min(180.0, hint_sec + 5.0)
        if hint_sec is not None
        else TRANSIENT_BACKOFF_SCHEDULE[
            min(attempt, len(TRANSIENT_BACKOFF_SCHEDULE) - 1)
        ]
    )
    rem = session.time_left()
    if rem is not None and rem < wait_sec + min_remaining_sec:
      log_stage(
          "transient_backoff",
          status="skipped_low_time",
          role=role,
          reason=reason,
          wait_sec=f"{wait_sec:.1f}",
          time_left=f"{rem:.1f}",
      )
      return (run if run.replies or best_run is None else best_run), done
    log_stage(
        "transient_backoff",
        role=role,
        attempt=attempt + 1,
        wait_sec=f"{wait_sec:.1f}",
        reason=reason,
    )
    await asyncio.sleep(wait_sec)
    if session_dir is not None:
      cur_continue = True
      cur_prompt = (
          "The previous API call hit a temporary rate limit and has cooled down. "
          "Continue where you left off."
      )
  assert best_run is not None
  return best_run, done


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on a single task with M1-M4 engineering safeguards."""
  t_start = time.monotonic()
  snap_before = await snapshot_workspace(session)
  initial_count = len(snap_before)
  log_stage(
      "preflight",
      files=initial_count,
      triage=int(ENABLE_PREFLIGHT_TRIAGE),
      protocol=int(ENABLE_ENGINEERING_PROTOCOL),
      consolidation=int(ENABLE_STEP_CONSOLIDATION),
      guard=int(ENABLE_DELIVERABLE_GUARD),
      verifier=int(ENABLE_INDEPENDENT_VERIFIER),
  )

  system_note = BASE_NOTE.format(workdir=session.workdir)
  if ENABLE_ENGINEERING_PROTOCOL and initial_count >= PREFLIGHT_MIN_FILES:
    system_note += PROTOCOL_NOTE
  if ENABLE_STEP_CONSOLIDATION and initial_count >= PREFLIGHT_MIN_FILES:
    system_note += CONSOLIDATION_NOTE

  prompt = session.instruction
  if ENABLE_PREFLIGHT_TRIAGE and initial_count >= PREFLIGHT_MIN_FILES:
    index_text = build_preflight_index(snap_before, session.workdir)
    prompt = f"{index_text}\n\n## Task Instruction\n{prompt}"

  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    scratch_path = pathlib.Path(scratch)
    agent_dir = scratch_path / "agent"
    work = scratch_path / "work"
    session_dir = scratch_path / "sessions"
    agent_dir.mkdir()
    work.mkdir()
    session_dir.mkdir()

    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )
      multimodal_hint = ("gemini", "claude", "gpt-4", "gpt-5", "qwen-vl", "vl")
      is_multimodal = (
          bool(os.environ.get("ANTHROPIC_BASE_URL"))
          or bool(os.environ.get("GOOGLE_GEMINI_BASE_URL"))
          or any(h in model.lower() for h in multimodal_hint)
      )
      env["TASK_TEXT_ONLY"] = "0" if is_multimodal else "1"

      left = session.time_left()
      main_stop_before = STOP_BEFORE_SEC
      if (
          (ENABLE_DELIVERABLE_GUARD or ENABLE_INDEPENDENT_VERIFIER)
          and left is not None
          and left > SOFT_BUFFER_THRESHOLD_SEC
      ):
        main_stop_before = max(
            STOP_BEFORE_SEC, min(SOFT_BUFFER_MAX_SEC, left * 0.10)
        )

      t0 = time.monotonic()
      run, done = await run_with_transient_backoff(
          role="main_work",
          name=name,
          model=model,
          system_note=system_note,
          session=session,
          env=env,
          work=work,
          session_dir=session_dir,
          initial_prompt=prompt,
          continue_first=False,
          read_only=False,
          stop_before_sec=main_stop_before,
          log_prefix="pi: ",
          max_retries=MAX_TRANSIENT_RETRIES,
          min_remaining_sec=MIN_CONTINUE_SEC,
      )
      snap_after = await snapshot_workspace(session)
      changed = diff_snapshots(snap_before, snap_after)
      log_stage(
          "main_work",
          duration_sec=f"{time.monotonic() - t0:.1f}",
          exit_code=done.code,
          stopped=done.stopped,
          replies=run.replies,
          files_changed=len(changed),
      )

      if ENABLE_DELIVERABLE_GUARD:
        for round_idx in range(1, MAX_CONTINUATION_ROUNDS + 1):
          need, reason = needs_continuation(done, run, initial_count, changed)
          if not need:
            break
          rem = session.time_left()
          if rem is not None and rem < MIN_CONTINUE_SEC:
            log_stage(
                "deliverable_guard",
                status="skipped_low_time",
                round=round_idx,
                reason=reason,
                time_left=f"{rem:.1f}",
            )
            break
          t_c = time.monotonic()
          changed_preview = ", ".join(changed[:15]) if changed else "(none)"
          cont_prompt = (
              f"Previous run ended abnormally or incomplete ({reason}).\n"
              f"Changed/created files so far ({len(changed)}): {changed_preview}.\n"
              "Immediately finish writing and packaging all required deliverables "
              "to their exact paths, verify they are non-empty, and reply with a "
              "complete final summary."
          )
          cont_run, done = await run_with_transient_backoff(
              role=f"deliverable_guard_r{round_idx}",
              name=name,
              model=model,
              system_note=system_note,
              session=session,
              env=env,
              work=work,
              session_dir=session_dir,
              initial_prompt=cont_prompt,
              continue_first=True,
              read_only=False,
              stop_before_sec=STOP_BEFORE_SEC,
              log_prefix=f"pi-cont-{round_idx}: ",
              max_retries=MAX_TRANSIENT_RETRIES,
              min_remaining_sec=MIN_CONTINUE_SEC,
          )
          if cont_run.replies:
            run = cont_run
          snap_after = await snapshot_workspace(session)
          changed = diff_snapshots(snap_before, snap_after)
          log_stage(
              f"deliverable_guard_r{round_idx}",
              reason=reason,
              duration_sec=f"{time.monotonic() - t_c:.1f}",
              exit_code=done.code,
              replies=cont_run.replies,
              files_changed=len(changed),
          )

      # Always preserve the worker's last valid engineering summary
      worker_summary = (session.final_message or "").strip()

      rem = session.time_left()
      if (
          ENABLE_INDEPENDENT_VERIFIER
          and initial_count >= PREFLIGHT_MIN_FILES
          and (len(changed) > 0 or len(worker_summary) >= 400)
          and (rem is None or rem >= MIN_VERIFIER_SEC)
      ):
        t_v = time.monotonic()
        ver_session_dir = scratch_path / "verifier_sessions"
        ver_session_dir.mkdir(exist_ok=True)
        ver_stop_before = STOP_BEFORE_SEC
        if rem is not None and rem > VERIFIER_BUDGET_SEC + STOP_BEFORE_SEC:
          ver_stop_before = rem - VERIFIER_BUDGET_SEC
        verifier_note = (
            f"You are a strict, skeptical adversarial engineering reviewer in {session.workdir}. "
            "Do NOT modify any files. NEVER rubber-stamp or trust `_audit_summary.txt` or "
            "`_design_truth.json` as proof of correctness—treat them only as claims to disprove "
            "against raw project specs and actual deliverable files."
        )
        focus_line = (
            "Verify the deliverables (and `submission.zip` if present) against raw specs."
            if changed
            else "No files were created/modified; verify the Worker's text deliverable/summary directly against raw project specs and revision emails."
        )
        ver_prompt = (
            "Independently audit the deliverables against the original task instruction.\n"
            f"{focus_line}\n"
            "You MUST do ALL of the following within your time budget using batched Python scripts:\n"
            "1. Use `_audit_summary.txt` only as a map of what the Worker claimed—NEVER trust its numbers.\n"
            "2. Select at least 2-3 of the most critical governing code/physics/specification constraints, "
            "read the RAW parameters directly from the original project specs/drawings/models/emails, and "
            "independently recompute them in Python against the actual deliverables (or Worker summary).\n"
            "3. Check that NO required scenario, deliverable file, or constraint clause/register item was omitted, "
            "and verify cross-file numerical/unit consistency across all deliverables.\n"
            "4. If ANY hard constraint, physics formula, unit, or required item disagrees with raw specs, "
            "you MUST output `VERDICT: FAIL` on the very first line and list exact numerical discrepancies and fixes.\n"
            "Only output `VERDICT: PASS` if all independent checks pass.\n\n"
            f"Changed/created files ({len(changed)}): {', '.join(changed[:30]) or '(none — text summary task)'}\n\n"
            f"Worker summary:\n{worker_summary[:3000]}\n\n"
            f"Original Task:\n{session.instruction}"
        )
        try:
          ver_run, ver_done = await asyncio.wait_for(
              run_with_transient_backoff(
                  role="independent_verifier",
                  name=name,
                  model=model,
                  system_note=verifier_note,
                  session=session,
                  env=env,
                  work=work,
                  session_dir=ver_session_dir,
                  initial_prompt=ver_prompt,
                  continue_first=False,
                  read_only=True,
                  stop_before_sec=ver_stop_before,
                  log_prefix="pi-verify: ",
                  max_retries=MAX_VERIFIER_TRANSIENT_RETRIES,
                  min_remaining_sec=60,
                  preserve_final=True,
              ),
              timeout=VERIFIER_BUDGET_SEC,
          )
        except asyncio.TimeoutError:
          ver_run = Run(session, model, preserve_final=True)
          ver_done = taskbridge.Finished(code=-1, stderr="verifier timeout", stopped=True)
        session.final_message = worker_summary
        verdict, ver_text = parse_verdict(ver_run.last_text)
        if verdict == "UNKNOWN":
          rem_v2 = session.time_left()
          if rem_v2 is None or rem_v2 >= 90:
            v2_stop = (
                STOP_BEFORE_SEC
                if rem_v2 is None or rem_v2 <= VERIFIER_FMT_BUDGET_SEC + STOP_BEFORE_SEC
                else rem_v2 - VERIFIER_FMT_BUDGET_SEC
            )
            try:
              ver_run2, ver_done2 = await asyncio.wait_for(
                  run_with_transient_backoff(
                      role="independent_verifier_fmt",
                      name=name,
                      model=model,
                      system_note=verifier_note,
                      session=session,
                      env=env,
                      work=work,
                      session_dir=ver_session_dir,
                      initial_prompt=(
                          "Do NOT run more tools. Reply ONLY with `VERDICT: PASS` or "
                          "`VERDICT: FAIL` on the first line, followed by any specific gaps."
                      ),
                      continue_first=True,
                      read_only=True,
                      stop_before_sec=v2_stop,
                      log_prefix="pi-verify-fmt: ",
                      max_retries=1,
                      min_remaining_sec=30,
                      preserve_final=True,
                  ),
                  timeout=VERIFIER_FMT_BUDGET_SEC,
              )
              verdict, ver_text = parse_verdict(ver_run2.last_text)
              ver_done = ver_done2
            except asyncio.TimeoutError:
              log_stage("independent_verifier_fmt", status="timeout")
            session.final_message = worker_summary
        log_stage(
            "independent_verifier",
            verdict=verdict,
            duration_sec=f"{time.monotonic() - t_v:.1f}",
            exit_code=ver_done.code,
            files_changed=len(changed),
        )
        if verdict == "FAIL":
          rem_fix = session.time_left()
          if rem_fix is None or rem_fix >= MIN_CONTINUE_SEC:
            t_f = time.monotonic()
            fix_prompt = (
                "An independent reviewer checked your deliverables and reported:\n\n"
                f"{ver_text[:4000]}\n\n"
                "Fix every listed gap now, verify the updated deliverables on disk, "
                "and reply with your updated final summary."
            )
            fix_stop_before = STOP_BEFORE_SEC
            if rem_fix is not None and rem_fix > VERIFIER_FIX_BUDGET_SEC + STOP_BEFORE_SEC:
              fix_stop_before = rem_fix - VERIFIER_FIX_BUDGET_SEC
            try:
              fix_run, fix_done = await asyncio.wait_for(
                  run_with_transient_backoff(
                      role="verifier_fix",
                      name=name,
                      model=model,
                      system_note=system_note,
                      session=session,
                      env=env,
                      work=work,
                      session_dir=session_dir,
                      initial_prompt=fix_prompt,
                      continue_first=True,
                      read_only=False,
                      stop_before_sec=fix_stop_before,
                      log_prefix="pi-fix: ",
                      max_retries=MAX_VERIFIER_TRANSIENT_RETRIES,
                      min_remaining_sec=MIN_CONTINUE_SEC,
                  ),
                  timeout=VERIFIER_FIX_BUDGET_SEC,
              )
            except asyncio.TimeoutError:
              fix_run = Run(session, model)
              fix_done = taskbridge.Finished(code=-1, stderr="verifier_fix timeout", stopped=True)
            if fix_run.replies and fix_run.last_text.strip():
              worker_summary = fix_run.last_text.strip()
              session.final_message = worker_summary
              run = fix_run
              done = fix_done
            else:
              session.final_message = worker_summary
            snap_after = await snapshot_workspace(session)
            changed = diff_snapshots(snap_before, snap_after)
            log_stage(
                "verifier_fix",
                duration_sec=f"{time.monotonic() - t_f:.1f}",
                exit_code=fix_done.code,
                replies=fix_run.replies,
                files_changed=len(changed),
            )

  if not run.replies and not session.final_message:
    raise RuntimeError(
        f"pi exited with {done.code} before the model answered:"
        f" {done.stderr[-2000:]}"
    )
  log_stage(
      "complete",
      total_sec=f"{time.monotonic() - t_start:.1f}",
      exit_code=done.code,
      files_changed=len(changed),
  )
  return worker_summary or session.final_message or "(pi stopped without a final message)"
