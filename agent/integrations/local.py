import os

from deepagents.backends import LocalShellBackend


def create_local_sandbox(sandbox_id: str | None = None, root_dir: str | None = None):
    """Create a local shell sandbox with no isolation.

    WARNING: This runs commands directly on the host machine with no sandboxing.
    Only use for local development with human-in-the-loop enabled.

    The root directory is resolved in this priority order:
    1. ``root_dir`` argument (per-run override)
    2. ``LOCAL_SANDBOX_ROOT_DIR`` env var
    3. Current working directory

    Args:
        sandbox_id: Ignored for local sandboxes; accepted for interface compatibility.
        root_dir: Optional directory to use as the sandbox root. Overrides env var.

    Returns:
        LocalShellBackend instance implementing SandboxBackendProtocol.
    """
    resolved_root = root_dir or os.getenv("LOCAL_SANDBOX_ROOT_DIR", os.getcwd())
    # Normalize path separators (Windows backslash → forward slash for posix tools)
    resolved_root = resolved_root.replace("\\", "/")

    return LocalShellBackend(
        root_dir=resolved_root,
        inherit_env=True,
    )
