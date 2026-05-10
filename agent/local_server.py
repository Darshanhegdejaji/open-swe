"""Local-mode agent factory for Open SWE.

Runs against a local codebase folder instead of cloning from GitHub.
No GitHub App, no LangSmith sandbox, no cloud auth required.

Exposes:
    get_local_agent(config) -> Pregel   (registered in langgraph.json)

Also provides a FastAPI app with POST /run and GET /status endpoints
so you can trigger tasks programmatically without Slack/Linear/GitHub webhooks.
"""

import logging
import os
import uuid
from typing import Any

from deepagents import create_deep_agent
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents.middleware import ModelCallLimitMiddleware
from langgraph.graph.state import RunnableConfig
from langgraph.pregel import Pregel
from langgraph_sdk import get_client
from pydantic import BaseModel

from .integrations.local import create_local_sandbox
from .middleware import (
    ModelFallbackMiddleware,
    SanitizeToolInputsMiddleware,
    ToolErrorMiddleware,
    ensure_no_empty_msg,
)
from .prompt import construct_local_system_prompt
from .tools import fetch_url, http_request, web_search
from .utils.model import ModelKwargs, fallback_model_id_for, make_model
from .utils.sandbox_paths import aresolve_sandbox_work_dir
from .utils.sandbox_state import SANDBOX_BACKENDS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LLM_MODEL_ID = os.environ.get("LLM_MODEL_ID", "ollama:qwen2.5-coder:14b")
DEFAULT_LLM_MAX_TOKENS = 8_192
DEFAULT_RECURSION_LIMIT = 9_999
MODEL_CALL_RECURSION_LIMIT = 5_000

LANGGRAPH_URL = os.environ.get("LANGGRAPH_URL") or os.environ.get(
    "LANGGRAPH_URL_PROD", "http://localhost:2025"
)

# ---------------------------------------------------------------------------
# Agent factory (registered in langgraph.json)
# ---------------------------------------------------------------------------


async def get_local_agent(config: RunnableConfig) -> Pregel:
    """LangGraph agent factory for local-codebase mode.

    Skips GitHub auth, LangSmith sandbox creation, and cloud token resolution.
    Uses LocalShellBackend pointed at the codebase path from config or env.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    config["recursion_limit"] = DEFAULT_RECURSION_LIMIT

    # Determine codebase path (per-run override > env var > cwd)
    codebase_path: str = (
        config.get("configurable", {}).get("codebase_path")
        or os.environ.get("LOCAL_SANDBOX_ROOT_DIR", "")
        or os.getcwd()
    )
    codebase_path = codebase_path.replace("\\", "/")

    if not thread_id:
        logger.info("No thread_id provided, returning stub agent")
        return create_deep_agent(system_prompt="", tools=[]).with_config(config)

    # Create / reuse local sandbox
    if thread_id in SANDBOX_BACKENDS:
        sandbox_backend = SANDBOX_BACKENDS[thread_id]
        logger.info("Reusing local sandbox for thread %s at %s", thread_id, codebase_path)
    else:
        logger.info("Creating local sandbox for thread %s at %s", thread_id, codebase_path)
        sandbox_backend = create_local_sandbox(root_dir=codebase_path)
        SANDBOX_BACKENDS[thread_id] = sandbox_backend

    work_dir = await aresolve_sandbox_work_dir(sandbox_backend)

    # Model setup
    model_id = os.environ.get("LLM_MODEL_ID", DEFAULT_LLM_MODEL_ID)
    model_kwargs: ModelKwargs = {"max_tokens": DEFAULT_LLM_MAX_TOKENS}

    fallback_model_id = fallback_model_id_for(model_id)
    fallback_middleware: list[Any] = []
    if fallback_model_id and fallback_model_id != model_id:
        fallback_kwargs: ModelKwargs = {"max_tokens": DEFAULT_LLM_MAX_TOKENS}
        fallback_middleware.append(
            ModelFallbackMiddleware(make_model(fallback_model_id, **fallback_kwargs))
        )
        logger.info("Configured model fallback %s -> %s", model_id, fallback_model_id)

    def backend_factory(_runtime: object, _tid: str = thread_id) -> Any:
        return SANDBOX_BACKENDS.get(_tid, sandbox_backend)

    logger.info("Returning local agent for thread %s (model=%s)", thread_id, model_id)
    return create_deep_agent(
        model=make_model(model_id, **model_kwargs),
        system_prompt=construct_local_system_prompt(working_dir=work_dir),
        tools=[http_request, fetch_url, web_search],
        backend=backend_factory,
        middleware=[
            SanitizeToolInputsMiddleware(),
            ModelCallLimitMiddleware(run_limit=MODEL_CALL_RECURSION_LIMIT, exit_behavior="end"),
            ToolErrorMiddleware(),
            ensure_no_empty_msg,
            *fallback_middleware,
        ],
    ).with_config(config)


# ---------------------------------------------------------------------------
# Simple REST trigger (mounted via langgraph.json "http.app")
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Open SWE — Local Mode",
    description="Trigger the Open SWE agent against a local codebase folder.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    task: str
    codebase_path: str = ""
    thread_id: str = ""


class RunResponse(BaseModel):
    thread_id: str
    status: str
    message: str


async def _start_agent_run(thread_id: str, task: str, codebase_path: str) -> None:
    """Background task: create a LangGraph run for the local agent."""
    langgraph_client = get_client(url=LANGGRAPH_URL)
    try:
        await langgraph_client.threads.create(
            thread_id=thread_id,
            if_exists="do_nothing",
            metadata={"codebase_path": codebase_path, "source": "local"},
        )
        await langgraph_client.runs.create(
            thread_id=thread_id,
            assistant_id="local_agent",
            input={"messages": [{"role": "user", "content": task}]},
            config={
                "configurable": {
                    "codebase_path": codebase_path,
                    "source": "local",
                }
            },
            if_not_exists="create",
        )
        logger.info("Started local agent run on thread %s", thread_id)
    except Exception:
        logger.exception("Failed to start local agent run for thread %s", thread_id)


@app.post("/run", response_model=RunResponse, tags=["agent"])
async def trigger_run(request: RunRequest, background_tasks: BackgroundTasks) -> RunResponse:
    """Trigger the Open SWE agent on a local codebase.

    Supply `codebase_path` as an absolute path to your project root.
    If omitted, falls back to the `LOCAL_SANDBOX_ROOT_DIR` env var.
    """
    codebase_path = (
        request.codebase_path
        or os.environ.get("LOCAL_SANDBOX_ROOT_DIR", "")
        or os.getcwd()
    ).replace("\\", "/")

    if not os.path.isdir(codebase_path):
        raise HTTPException(
            status_code=400,
            detail=f"codebase_path does not exist or is not a directory: {codebase_path}",
        )

    thread_id = request.thread_id or str(uuid.uuid4())

    background_tasks.add_task(_start_agent_run, thread_id, request.task, codebase_path)

    logger.info(
        "Queued local agent run: thread=%s path=%s task=%r",
        thread_id,
        codebase_path,
        request.task[:80],
    )
    return RunResponse(
        thread_id=thread_id,
        status="accepted",
        message=(
            f"Task queued on thread {thread_id}. "
            f"Track progress at http://localhost:2024/threads/{thread_id}/runs"
        ),
    )


@app.get("/status/{thread_id}", tags=["agent"])
async def get_thread_status(thread_id: str) -> dict:
    """Get the status of a running agent thread."""
    langgraph_client = get_client(url=LANGGRAPH_URL)
    try:
        thread = await langgraph_client.threads.get(thread_id)
        runs = await langgraph_client.runs.list(thread_id=thread_id, limit=5)
        return {
            "thread_id": thread_id,
            "status": thread.get("status", "unknown"),
            "recent_runs": [
                {
                    "run_id": r.get("run_id"),
                    "status": r.get("status"),
                    "created_at": r.get("created_at"),
                }
                for r in (runs if isinstance(runs, list) else [])
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/health", tags=["system"])
async def health() -> dict:
    """Health check."""
    return {
        "status": "ok",
        "model": os.environ.get("LLM_MODEL_ID", DEFAULT_LLM_MODEL_ID),
        "sandbox": "local",
        "codebase": os.environ.get("LOCAL_SANDBOX_ROOT_DIR", os.getcwd()),
    }
