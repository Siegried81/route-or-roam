"""The deployment files describe the same app as the code: routes, port, corpora, secrets.

Dockerfile, docker-compose.yml, render.yaml and the CI workflow are never
imported by the app, so without a test a renamed route, a corpus added to
rr/settings.py or a dropped RR_INGEST_ON_START would break the image or the
Render service silently. Every check here is offline and takes milliseconds.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from api.main import app
from rr import settings

ROOT = Path(__file__).resolve().parent.parent
API_ROUTES = {r.path for r in app.routes if getattr(r, "path", "").startswith("/api")}


def _yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def _dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_render_blueprint_matches_the_app():
    """One Docker web service, health-checked on a real route, indexes built at start, no secret value."""
    (service,) = _yaml("render.yaml")["services"]
    assert service["runtime"] == "docker"
    assert (ROOT / service["dockerfilePath"]).is_file()
    assert service["healthCheckPath"] in API_ROUTES
    env = {var["key"]: var for var in service["envVars"]}
    # Free plan, no disk: without this the service starts with nothing to search.
    assert env["RR_INGEST_ON_START"]["value"] == "1"
    for var in env.values():
        # sync: false means "set it in the dashboard"; such a variable must carry no value.
        assert not (var.get("sync") is False and "value" in var), f"{var['key']} would leak a secret"


def test_dockerfile_runs_unprivileged_with_a_real_healthcheck():
    text = _dockerfile()
    assert "USER app" in text, "the server must not run as root"
    assert "HEALTHCHECK" in text and "/api/health" in text and "/api/health" in API_ROUTES
    assert 'ENTRYPOINT ["entrypoint.sh"]' in text and "docker/entrypoint.sh" in text
    assert (ROOT / "docker" / "entrypoint.sh").is_file()


def test_entrypoint_builds_every_configured_corpus():
    """A corpus added to rr/settings.py must also be indexed at container start-up."""
    script = (ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
    match = re.search(r"RR_CORPORA:=([^}]+)\}", script)
    assert match, "entrypoint.sh must declare a default for RR_CORPORA"
    assert set(match.group(1).split()) == set(settings.CORPORA)


@pytest.mark.skipif(shutil.which("sh") is None, reason="no sh on this machine")
def test_entrypoint_starts_the_server_when_the_index_build_fails(tmp_path):
    """An embedder outage must not take the whole site down."""
    stub = tmp_path / "python"
    stub.write_text('#!/bin/sh\nif [ "$1" = cli.py ]; then mkdir -p "index/$4"; echo "{" > "index/$4/store.json"; exit 1; fi\n'
                    'echo "started $*"\n', encoding="utf-8", newline="\n")
    stub.chmod(0o755)
    env = os.environ | {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GROUNDED_RAG_PATH": tmp_path.as_posix(),
        "RR_INGEST_ON_START": "1",
        "RR_CORPORA": " ".join(settings.CORPORA),
    }
    script = (ROOT / "docker" / "entrypoint.sh").as_posix()
    result = subprocess.run(["sh", script], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "started -m uvicorn" in result.stdout
    assert result.stderr.count("index build failed") == len(settings.CORPORA)
    # A half-written store.json would pass for a finished index at the first question.
    assert len(list(tmp_path.glob("index/*"))) == len(settings.CORPORA)
    assert not list(tmp_path.glob("index/*/store.json"))


def test_compose_persists_the_index_where_the_image_expects_it():
    compose = _yaml("docker-compose.yml")
    index_dir = re.search(r"GROUNDED_RAG_PATH=(\S+)", _dockerfile()).group(1) + "/index"
    api = compose["services"]["api"]
    assert index_dir in [mount.split(":")[1] for mount in api["volumes"]]
    assert "8001:8001" in api["ports"]


def test_image_and_ci_use_the_same_grounded_rag_commit():
    """The tests, the CI image and the published image must all build one grounded-rag commit."""
    ci_ref = _yaml(".github/workflows/ci.yml")["env"]["GROUNDED_RAG_REF"]
    docker_ref = re.search(r"ARG GROUNDED_RAG_REF=(\S+)", _dockerfile()).group(1)
    assert docker_ref == ci_ref and re.fullmatch(r"[0-9a-f]{40}", docker_ref)


def test_a_fetched_checkout_uses_the_tested_grounded_rag_commit():
    """Streamlit Cloud downloads grounded-rag (RR_FETCH_GROUNDED_RAG=1): same commit as CI.

    A branch name there would let the deployed app retrieve with code no run measured.
    The default is read from the source: the imported value may come from a .env.
    """
    ci_ref = _yaml(".github/workflows/ci.yml")["env"]["GROUNDED_RAG_REF"]
    source = (ROOT / "rr" / "settings.py").read_text(encoding="utf-8")
    assert re.search(r"""getenv\(\s*["']GROUNDED_RAG_REF["']\s*,\s*["'](\w+)["']""", source).group(1) == ci_ref
    deploy = (ROOT / "docs" / "deploy.md").read_text(encoding="utf-8")
    assert re.findall(r'GROUNDED_RAG_REF = "(\w+)"', deploy) == [ci_ref]
    # A copied .env.example must not pin another ref (a branch would move under the app).
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert set(re.findall(r"^#?\s*GROUNDED_RAG_REF=(\S+)", example, re.M)) == {ci_ref}


def test_image_ci_and_lock_use_one_python():
    """The image, the CI tests and the lock target the same Python minor version.

    Otherwise the image runs an interpreter that no test covers, and installs a lock
    resolved for another one. Dependabot moves the image on its own, so this pins them.
    """
    minor = r"(\d+\.\d+)"
    images = set(re.findall(rf"^FROM python:{minor}[.\w-]*", _dockerfile(), re.M))
    assert images, "no `FROM python:X.Y...` line in the Dockerfile"
    ci_values = [
        str(step.get("with", {}).get("python-version"))
        for job in _yaml(".github/workflows/ci.yml")["jobs"].values()
        for step in job.get("steps", [])
        if "setup-python" in step.get("uses", "")
    ]
    assert ci_values, "no setup-python step in ci.yml"
    # A matrix expression or python-version-file can't be compared here, so it fails loudly.
    assert all(re.match(minor, v) for v in ci_values), f"ci.yml python-version must be literal X.Y: {ci_values}"
    ci = {re.match(minor, v).group(1) for v in ci_values}
    lock_text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    lock = re.search(rf"--python-version[ =]{minor}", lock_text)
    assert lock, "requirements.lock header has no --python-version X.Y (see docs/deploy.md)"
    versions = {"image": images, "CI": ci, "lock": {lock.group(1)}}
    assert len(set().union(*versions.values())) == 1, f"Python versions disagree: {versions}"


def _normalized(name):
    """PEP 503 name, so `rank_bm25` in a requirements file matches `rank-bm25` in the lock."""
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _locked_versions():
    """{name: version} for every pin in requirements.lock, ignoring markers and hashes."""
    lock = {}
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, rest = line.split("==", 1)
            lock[_normalized(name)] = re.split(r"[\s;\\]", rest.strip())[0]
    return lock


LOCK_TARGET = {
    "python_version": "3.12",
    "python_full_version": "3.12.0",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "extra": "",
}


def _declared(text):
    """The requirements a file declares itself, skipping comments and `-r`/`-c` lines."""
    from packaging.requirements import Requirement

    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            req = Requirement(line)
            # The lock is resolved for Linux and Python 3.12; a requirement whose
            # marker excludes that target is rightly absent from it.
            if req.marker is None or req.marker.evaluate(LOCK_TARGET):
                yield req


def _assert_locked(text, source, optional=frozenset()):
    """Every requirement in `text` is locked at a version it accepts; `optional` names may be absent."""
    lock = _locked_versions()
    for req in _declared(text):
        name = _normalized(req.name)
        if name in optional and name not in lock:
            continue
        assert name in lock, (
            f"{req.name} ({source}) is not in requirements.lock; if it is a test-only tool, add it to TEST_ONLY"
        )
        assert req.specifier.contains(lock[name]), f"{req.name}=={lock[name]} breaks {req} ({source})"


def test_lock_satisfies_every_declared_requirement():
    """A floor raised in requirements.txt (Dependabot does this) must be followed by a new lock.

    Regenerate with the command in docs/deploy.md.
    """
    _assert_locked((ROOT / "requirements.txt").read_text(encoding="utf-8"), "requirements.txt")


def test_lock_satisfies_grounded_rag_requirements():
    """The lock is compiled from grounded-rag's requirements too, so its floors bind it as well.

    The file is read at GROUNDED_RAG_REF with `git show`, not from the working tree, so
    a local grounded-rag checkout on another commit gives the same answer as CI.
    Skipped locally when git or that commit is missing; on CI (CI is set) a skip
    would hide a stale lock, so it fails instead.
    """
    ref = _yaml(".github/workflows/ci.yml")["env"]["GROUNDED_RAG_REF"]
    try:
        result = subprocess.run(
            ["git", "-C", str(settings.GROUNDED_RAG_PATH), "show", f"{ref}:requirements.txt"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        found = result.returncode == 0
    except OSError:
        found = False
    if not found:
        reason = f"grounded-rag {ref[:7]} not available at {settings.GROUNDED_RAG_PATH}"
        if os.getenv("CI"):
            pytest.fail(reason)
        pytest.skip(reason)
    _assert_locked(result.stdout, f"grounded-rag {ref[:7]}")


# Test tools that are not runtime dependencies, so the lock does not hold them.
TEST_ONLY = frozenset({"pytest"})


def test_lock_satisfies_the_test_floors_it_shares():
    """CI installs the lock and requirements-dev.txt in one pip call, so they must agree.

    httpx and pyyaml are both test tools and runtime dependencies of langchain-core:
    a floor raised in requirements-dev.txt above the locked version makes that pip
    call unresolvable. Only the names in TEST_ONLY may be missing from the lock.
    """
    lines = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
    command = next((line for line in lines if "pip compile" in line), "")
    assert re.search(r"\s-c\s+requirements-dev\.txt(\s|$)", command), (
        "regenerate the lock with the command in docs/deploy.md, -c requirements-dev.txt included"
    )
    _assert_locked(
        (ROOT / "requirements-dev.txt").read_text(encoding="utf-8"), "requirements-dev.txt", TEST_ONLY
    )


def test_actions_are_pinned_to_commits():
    for name in ("ci.yml", "publish.yml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        for ref in re.findall(r"uses:\s*\S+@(\S+)", text):
            assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{name}: {ref} is a movable tag"


def test_ci_workflow_covers_tests_web_and_docker():
    workflow = _yaml(".github/workflows/ci.yml")
    jobs = workflow["jobs"]
    # The tests run against a fixed grounded-rag commit, so a change there cannot
    # turn this repo's CI red on its own (see the comment in the workflow).
    assert re.fullmatch(r"[0-9a-f]{40}", workflow["env"]["GROUNDED_RAG_REF"])
    assert {"tests", "web", "docker"} <= jobs.keys()
    steps = " ".join(str(step) for step in jobs["tests"]["steps"])
    assert "grounded-rag" in steps, "the tests need grounded-rag checked out next to the repo"


def _reincluded_runs(name: str) -> set[str]:
    """The `!runs/*.jsonl` lines of an ignore file: the runs it lets through."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return {line[1:] for line in lines if line.startswith("!runs/") and line.endswith(".jsonl")}


def test_image_ships_the_published_runs():
    """Render has no runs volume: the Results tab shows only the runs baked into the image."""
    published = _reincluded_runs(".gitignore")
    assert published, ".gitignore should keep the cited runs in the repository"
    assert _reincluded_runs(".dockerignore") == published
    assert all((ROOT / run).is_file() for run in published)
    assert "COPY --chown=app:app runs/ ./runs/" in _dockerfile()
    # equal mtimes, so list_runs orders them by name and opens on the latest run
    assert re.search(r"find /app/runs -name '\*\.jsonl' -exec touch -d \"@\$\{now\}\"", _dockerfile())
