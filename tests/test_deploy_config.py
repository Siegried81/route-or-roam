"""The deployment files describe the same app as the code: routes, port, corpora, secrets.

Dockerfile, docker-compose.yml, render.yaml and the CI workflow are never
imported by the app, so without a test a renamed route, a corpus added to
rr/settings.py or a dropped RR_INGEST_ON_START would break the image or the
Render service silently. Every check here is offline and takes milliseconds.
"""

from __future__ import annotations

import re
from pathlib import Path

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


def test_image_ci_and_lock_use_one_python():
    """The image, the CI tests and the lock target the same Python minor version.

    Otherwise the image runs an interpreter that no test covers, and installs a lock
    resolved for another one. Dependabot moves the image on its own, so this pins them.
    """
    minor = r"(\d+\.\d+)"
    images = set(re.findall(rf"^FROM python:{minor}[.\w-]*", _dockerfile(), re.M))
    assert images, "no `FROM python:X.Y...` line in the Dockerfile"
    ci = {
        re.match(minor, str(step["with"]["python-version"])).group(1)
        for job in _yaml(".github/workflows/ci.yml")["jobs"].values()
        for step in job.get("steps", [])
        if "setup-python" in step.get("uses", "")
    }
    assert ci, "no setup-python step in ci.yml"
    lock = re.search(rf"--python-version {minor}", (ROOT / "requirements.lock").read_text(encoding="utf-8"))
    assert lock, "requirements.lock header has no --python-version"
    versions = {"image": images, "CI": ci, "lock": {lock.group(1)}}
    assert len(set().union(*versions.values())) == 1, f"Python versions disagree: {versions}"


def test_lock_satisfies_every_declared_requirement():
    """A floor raised in requirements.txt (Dependabot does this) must be followed by a new lock.

    Regenerate with the command at the top of requirements.lock.
    """
    from packaging.requirements import Requirement

    lock = {}
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, version = line.split("==")
            lock[re.sub(r"[-_.]+", "-", name.strip().lower())] = version.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        name = re.sub(r"[-_.]+", "-", req.name.lower())
        assert name in lock, f"{req.name} is not in requirements.lock"
        assert req.specifier.contains(lock[name]), f"{req.name}=={lock[name]} breaks {req}"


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
