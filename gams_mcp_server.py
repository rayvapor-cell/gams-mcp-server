#!/usr/bin/env python3
"""GAMS MCP Server — expose GAMS modeling/solving to MCP-capable clients."""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field, field_validator, ConfigDict
from mcp.server.fastmcp import FastMCP, Context

# ============================================================
# Initialization
# ============================================================
mcp = FastMCP("gams_mcp")

GAMS_DIR = os.environ.get("GAMS_DIR", r"C:\Program Files\GAMS\51")
GAMS_EXE = os.path.join(GAMS_DIR, "gams.exe")
WORK_DIR = os.environ.get(
    "GAMS_WORK_DIR",
    os.path.join(tempfile.gettempdir(), "gams_mcp_work"),
)
DEFAULT_TIMEOUT = 300

os.makedirs(WORK_DIR, exist_ok=True)


# ============================================================
# Helpers
# ============================================================

async def _run_gams_cli(
    args: List[str], timeout: int = DEFAULT_TIMEOUT
) -> tuple[int, str, str]:
    """Run GAMS CLI asynchronously; return (returncode, stdout, stderr)."""
    if not os.path.exists(GAMS_EXE):
        return -1, "", (
            f"Error: GAMS executable not found at '{GAMS_EXE}'. "
            f"Set the GAMS_DIR environment variable to your GAMS install root."
        )

    proc = await asyncio.create_subprocess_exec(
        GAMS_EXE,
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=WORK_DIR,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        try:
            await proc.wait()
        except Exception:
            pass
        return -1, "", (
            f"Error: GAMS execution timed out after {timeout}s. "
            f"Increase the 'timeout' parameter or simplify the model."
        )
    return (
        proc.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


_DANGEROUS_DIRECTIVES = ("$call", "$exec", "execute_unload", "put_utility")


def _sanitize_gams_code(code: str) -> str:
    """Reject GAMS code that contains directives capable of host-side effects."""
    lowered = code.lower()
    for d in _DANGEROUS_DIRECTIVES:
        if d.lower() in lowered:
            raise ValueError(
                f"Security: '{d}' directive is not allowed in sandboxed mode. "
                f"Remove it and use the gams_read_gdx tool to export data instead."
            )
    return code


def _parse_listing_summary(lst_path: str) -> str:
    """Extract Solve Summary section from a GAMS .lst listing file."""
    if not os.path.exists(lst_path):
        return "Listing file not found."

    with open(lst_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.split("\n")
    summary_lines: List[str] = []
    in_summary = False
    for line in lines:
        if "S O L V E" in line and "S U M M A R Y" in line:
            in_summary = True
        if in_summary:
            summary_lines.append(line)
            if len(summary_lines) > 30:
                break

    if summary_lines:
        return "\n".join(summary_lines)

    return "\n".join(lines[-50:])


# ============================================================
# Pydantic input models
# ============================================================

class RunModelInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    gms_code: Optional[str] = Field(
        default=None,
        description="GAMS model code to run. Either gms_code or gms_file must be provided.",
    )
    gms_file: Optional[str] = Field(
        default=None,
        description="Path to an existing .gms file to run (relative to work directory).",
    )
    solver_overrides: Optional[Dict[str, str]] = Field(
        default=None,
        description="Solver overrides, e.g. {'LP': 'CPLEX', 'MIP': 'Gurobi'}",
    )
    timeout: int = Field(
        default=DEFAULT_TIMEOUT,
        description="Maximum execution time in seconds",
        ge=10,
        le=3600,
    )

    @field_validator("gms_code", "gms_file")
    @classmethod
    def _placeholder(cls, v, info):
        return v


class ReadGdxInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    gdx_file: str = Field(
        ...,
        description="Path to the GDX file (relative to work directory)",
        min_length=1,
    )
    symbols: Optional[List[str]] = Field(
        default=None,
        description="Specific symbol names to read. If None, reads all symbols.",
    )
    max_rows: int = Field(
        default=100,
        description="Maximum rows to return per symbol",
        ge=1,
        le=10000,
    )


class WriteGmsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    filename: str = Field(
        ...,
        description="Name for the .gms file (e.g., 'transport.gms')",
        pattern=r"^[\w\-]+\.gms$",
    )
    code: str = Field(
        ...,
        description="GAMS model code content",
        min_length=1,
    )


class ValidateModelInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    gms_code: str = Field(..., description="GAMS code to validate", min_length=1)


# ============================================================
# Tools
# ============================================================

@mcp.tool(
    name="gams_run_model",
    annotations={
        "title": "Run GAMS Model",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
)
async def gams_run_model(params: RunModelInput, ctx: Context) -> str:
    """Run a GAMS optimization model and return the solve summary.

    Provide GAMS code directly via gms_code, or specify an existing .gms file.
    The tool executes the model, captures the listing output, and returns the
    Solve Summary section including model status, solver status, and objective.
    """
    if not params.gms_code and not params.gms_file:
        return (
            "Error: Provide either 'gms_code' (inline GAMS code) or "
            "'gms_file' (path to .gms file)."
        )

    if params.gms_code:
        try:
            code = _sanitize_gams_code(params.gms_code)
        except ValueError as e:
            return str(e)
        gms_path = os.path.join(WORK_DIR, "_mcp_run.gms")
        with open(gms_path, "w", encoding="utf-8") as f:
            f.write(code)
        gms_name = "_mcp_run.gms"
    else:
        gms_name = params.gms_file

    lst_file = gms_name.replace(".gms", ".lst")
    args = [gms_name, f"o={lst_file}", "lo=2", "pw=120", "--noCall"]

    if params.solver_overrides:
        for model_type, solver in params.solver_overrides.items():
            args.append(f"{model_type}={solver}")

    await ctx.report_progress(progress=0.1, total=1.0, message="Starting GAMS execution...")
    rc, stdout, stderr = await _run_gams_cli(args, timeout=params.timeout)
    await ctx.report_progress(progress=0.9, total=1.0, message="Parsing results...")

    lst_path = os.path.join(WORK_DIR, lst_file)
    summary = _parse_listing_summary(lst_path)

    if rc == 0:
        return f"Model solved successfully.\n\n{summary}"
    else:
        return (
            f"GAMS exited with code {rc}.\n\n"
            f"**Listing excerpt:**\n```\n{summary}\n```\n\n"
            f"Hint: Check for undefined symbols, domain errors, or infeasible "
            f"constraints. Use gams_validate_model to check syntax first."
        )


@mcp.tool(
    name="gams_read_gdx",
    annotations={
        "title": "Read GDX Data File",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def gams_read_gdx(params: ReadGdxInput) -> str:
    """Read symbols (sets, parameters, variables) from a GAMS GDX file.

    Uses gams.transfer to parse the GDX file and returns data as JSON.
    """
    try:
        import gams.transfer as gt
    except ImportError:
        return (
            "Error: gams.transfer not available. "
            "Install it with: pip install gamsapi[transfer]. "
            "Make sure GAMS is installed and GAMS_DIR is set."
        )

    gdx_path = os.path.join(WORK_DIR, params.gdx_file)
    if not os.path.exists(gdx_path):
        return (
            f"Error: GDX file not found at '{params.gdx_file}'. "
            f"Available files: {os.listdir(WORK_DIR)}"
        )

    try:
        container = gt.Container(gdx_path)
        result: Dict[str, Any] = {}

        symbols_to_read = params.symbols or [s.name for s in container]

        for sym_name in symbols_to_read:
            if sym_name not in container:
                result[sym_name] = f"Symbol '{sym_name}' not found in GDX."
                continue
            sym = container[sym_name]
            df = sym.records
            if df is not None and not df.empty:
                result[sym_name] = {
                    "type": type(sym).__name__,
                    "description": getattr(sym, "description", ""),
                    "records": df.head(params.max_rows).to_dict(orient="records"),
                    "total_rows": len(df),
                    "truncated": len(df) > params.max_rows,
                }
            else:
                result[sym_name] = {
                    "type": type(sym).__name__,
                    "records": [],
                    "total_rows": 0,
                }

        return json.dumps(result, indent=2, default=str)
    except Exception as e:
        return f"Error reading GDX: {e}"


@mcp.tool(
    name="gams_write_gms",
    annotations={
        "title": "Write GAMS Model File",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def gams_write_gms(params: WriteGmsInput) -> str:
    """Write GAMS model code to a .gms file in the work directory."""
    try:
        code = _sanitize_gams_code(params.code)
    except ValueError as e:
        return str(e)

    file_path = os.path.join(WORK_DIR, params.filename)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(code)

    line_count = code.count("\n") + 1
    return (
        f"Written {line_count} lines to '{params.filename}' in work directory.\n"
        f"Full path: {file_path}"
    )


@mcp.tool(
    name="gams_validate_model",
    annotations={
        "title": "Validate GAMS Syntax",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def gams_validate_model(params: ValidateModelInput) -> str:
    """Compile-only check of GAMS code (action=C); returns errors or success."""
    try:
        code = _sanitize_gams_code(params.gms_code)
    except ValueError as e:
        return str(e)

    gms_path = os.path.join(WORK_DIR, "_validate.gms")
    with open(gms_path, "w", encoding="utf-8") as f:
        f.write(code)

    rc, stdout, stderr = await _run_gams_cli(
        ["_validate.gms", "action=C", "o=_validate.lst", "lo=2"],
        timeout=30,
    )

    if rc == 0:
        return "GAMS syntax is valid. No compilation errors found."

    lst_path = os.path.join(WORK_DIR, "_validate.lst")
    if os.path.exists(lst_path):
        with open(lst_path, "r", encoding="utf-8", errors="replace") as f:
            errors = f.read()
        error_lines = [l for l in errors.split("\n") if "****" in l or "Error" in l]
        return (
            f"Compilation errors found:\n\n"
            f"```\n{chr(10).join(error_lines[:20])}\n```\n\n"
            f"Fix the errors and try again."
        )
    return f"Compilation failed (exit code {rc}). Check your GAMS code."


@mcp.tool(
    name="gams_list_solvers",
    annotations={
        "title": "List Available GAMS Solvers",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def gams_list_solvers() -> str:
    """Run `gams audit` and return system/solver information."""
    rc, stdout, stderr = await _run_gams_cli(["audit", "lo=3"], timeout=15)

    if stdout:
        return f"**GAMS System Information:**\n\n```\n{stdout[:3000]}\n```"

    return (
        f"GAMS directory: {GAMS_DIR}\n"
        f"GAMS executable: {GAMS_EXE}\n"
        f"Exists: {os.path.exists(GAMS_EXE)}\n\n"
        f"To see solvers, check your GAMS license and installation."
    )


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    mcp.run()
