"""Tests for tools/check_commit.py. Every command goes to a fake `subprocess.run`, so nothing is built here."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import check_commit

DEBUG_PRESET, RELEASE_PRESET = check_commit.host_cpu_presets()
HEADER_CHECK_FILE = "header_check/fluidity/a.h.cc"

PINNED_VERSIONS = {"clang-format": "23.1.5", "clang-tidy": "23.1.4"}
PYPROJECT_TEXT = '[dependency-groups]\ndev = [\n  "clang-format==23.1.5",\n  "clang-tidy==23.1.4",\n]\n'
# What each tool prints for --version, with the version in braces.
VERSION_TEXT = {
    "clang-format": "clang-format version {}\n",
    "clang-tidy": "LLVM (http://llvm.org/):\n  LLVM version {}\n  Optimized build.\n",
}

PAPER_TEXT = "= Conventions <sec-conventions>\n\nSee @sec-conventions.\n\n```cpp\n#include <expected>\n```\n"

HEADER_WITH_KNOWN_LABELS = (
    "// A thing.\n"
    "//\n"
    "// Read:    docs/method-paper/fluidity-method.typ <sec-conventions>, <sec-conventions>\n"
    "\n"
    "#pragma once\n"
)


def header_check_path(header: str, extension: str = ".cc", preset: str = "linux-release-cuda-one-arch") -> str:
    """The container path of the header-alone file the CUDA build of `preset` (the one-architecture preset, which
    the commit speed builds, unless given) compiles for `header` (src/<include path>)."""
    return f"/out/build/{preset}/header_check/{header.removeprefix('src/')}{extension}"


class FakeRun:
    """Stands in for subprocess.run. Records each command and answers with a chosen exit code.

    `tracked` is what `git ls-files` lists, `status` what `git status --porcelain` prints, and `timing_out` names
    commands that raise subprocess.TimeoutExpired."""

    def __init__(
        self,
        failing=None,
        missing_programs=(),
        tracked=None,
        status="",
        trees=("tree-at-start",),
        timing_out=None,
        versions=None,
        compiled=None,
        rules_output="",
        changed=(),
        untracked=(),
        unpushed=(),
        test_times=(("Fast.Unit", "base;cpu;unit", 0.01),),
        vm_memory_bytes=6 * 1024**3,
        docker_run_exit_code=0,
        docker_run_text="",
    ):
        self.commands = []
        self._failing = failing or (lambda command: False)
        self._missing_programs = set(missing_programs)
        self._tracked = tracked if tracked is not None else ["src/fluidity/a.h", "src/fluidity/a.cc"]
        # `status` and `trees` are one answer for every call, or a list of answers, one per call (the last repeats).
        self._statuses = [status] if isinstance(status, str) else list(status)
        self._trees = list(trees)
        self.status_calls = 0
        self.tree_calls = 0
        self._timing_out = timing_out or (lambda command: False)
        self._versions = versions if versions is not None else dict(PINNED_VERSIONS)
        # What the CUDA build compiles, as container paths; by default every tracked .cc and .cu file, and the
        # header-alone file of every tracked header.
        # The header-alone files of the default are written under the preset that the container script builds.
        self._compiled_by_default = compiled is None
        self._compiled = compiled if compiled is not None else [
            f"/src/{path}" for path in self._tracked if path.endswith((".cc", ".cu"))
        ]
        self._rules_output = rules_output
        self._changed = list(changed)
        self._untracked = list(untracked)
        # What `git rev-list @{upstream}..HEAD` lists; empty is the answer of a branch with nothing to push.
        self._unpushed = list(unpushed)
        # What ctest writes to the JUnit file: (test name, `;`-joined labels, seconds) for each test it ran.
        self._test_times = list(test_times)
        # What `docker info --format {{.MemTotal}}` prints, and how the container run of the cuda step ends: its exit
        # code, and text printed after the `compiled:` lines.
        self._vm_memory_bytes = vm_memory_bytes
        self._docker_run_exit_code = docker_run_exit_code
        self._docker_run_text = docker_run_text

    def junit_text(self):
        cases = "".join(
            f'<testcase name="{name}" classname="{name}" time="{seconds}" status="run"><properties>'
            f'<property name="cmake_labels" value="{labels}"/></properties></testcase>'
            for name, labels, seconds in self._test_times
        )
        return f'<?xml version="1.0"?><testsuite name="(empty)" tests="{len(self._test_times)}">{cases}</testsuite>'

    def __call__(self, command, **kwargs):
        self.commands.append(list(command))
        if Path(command[0]).name in self._missing_programs:
            raise FileNotFoundError(command[0])
        if self._timing_out(command):
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))
        output = ""
        if command[:2] == ["git", "ls-files"]:
            output = "".join(f"{path}\n" for path in self._tracked)
        if command[:3] == ["git", "ls-files", "--others"]:
            output = "".join(f"{path}\0" for path in self._untracked)
        if command[:2] == ["git", "rev-list"]:
            output = "".join(f"{commit}\n" for commit in self._unpushed)
        if command[:3] == ["git", "diff", "--name-only"]:
            output = "".join(f"{path}\0" for path in self._changed)
        if command[:2] == ["git", "status"]:
            output = self._statuses[min(self.status_calls, len(self._statuses) - 1)]
            self.status_calls += 1
        if command[:2] == ["git", "write-tree"]:
            output = self._trees[min(self.tree_calls, len(self._trees) - 1)] + "\n"
            self.tree_calls += 1
        if command[1:] == ["--version"] and Path(command[0]).name in self._versions:
            output = VERSION_TEXT[Path(command[0]).name].format(self._versions[Path(command[0]).name])
        if command[:3] == ["lake", "env", "lean"]:
            output = "".join(
                f"'Fluidity.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
                for name in check_commit.PROOF_THEOREMS
            )
        if command[:2] == ["docker", "info"]:
            output = f"{self._vm_memory_bytes}\n"
        if command[:2] == ["docker", "run"]:
            compiled = list(self._compiled)
            if self._compiled_by_default:
                is_one_arch = "--preset linux-release-cuda-one-arch" in command[-1]
                preset = "linux-release-cuda-one-arch" if is_one_arch else "linux-release-cuda"
                compiled += [
                    header_check_path(path, preset=preset) for path in self._tracked if path.endswith((".h", ".cuh"))
                ]
            output = "".join(f"compiled: {path}\n" for path in compiled) + self._docker_run_text
        if command[0] == "ctest" and "--output-junit" in command:
            Path(command[command.index("--output-junit") + 1]).write_text(self.junit_text(), encoding="utf-8")
        if any(Path(part).name == "check_rules.py" for part in command):
            output = self._rules_output
        return_code = 1 if self._failing(command) else 0
        if command[:2] == ["docker", "run"] and self._docker_run_exit_code:
            return_code = self._docker_run_exit_code
        return subprocess.CompletedProcess(command, return_code, stdout=output, stderr=None)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for module in ("base", "grid", "contact"):
        (tmp_path / "src" / "fluidity" / module).mkdir(parents=True)
    (tmp_path / "src" / "fluidity" / "a.h").write_text(HEADER_WITH_KNOWN_LABELS, encoding="utf-8")
    (tmp_path / "docs" / "method-paper").mkdir(parents=True)
    (tmp_path / "docs" / "method-paper" / "fluidity-method.typ").write_text(PAPER_TEXT, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(PYPROJECT_TEXT, encoding="utf-8")
    build_folder = tmp_path / "out" / "build" / DEBUG_PRESET
    build_folder.mkdir(parents=True)
    entries = [
        {"directory": str(build_folder), "file": str(tmp_path / "src" / "fluidity" / "a.cc"), "command": "c++"},
        {"directory": str(build_folder), "file": str(build_folder / HEADER_CHECK_FILE), "command": "c++"},
    ]
    (build_folder / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
    return tmp_path


def run_gate(monkeypatch, capsys, repo, fake, *arguments):
    monkeypatch.setattr(check_commit.subprocess, "run", fake)
    exit_code = check_commit.main(list(arguments), repo_root=repo)
    return exit_code, capsys.readouterr().out.splitlines()


def test_all_steps_pass_exits_zero(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun())
    assert exit_code == 0
    assert lines == [
        "PASS format",
        "PASS rules",
        "PASS message",
        check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG,
        f"PASS cpu {DEBUG_PRESET}",
        f"PASS cpu {RELEASE_PRESET}",
        "PASS tidy",
        "PASS paper",
        "PASS proof",
        DEFERRED_CUDA_LINE,
    ]


def test_rules_step_lints_the_workflow_files(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    assert ["actionlint"] in fake.commands


def test_failing_actionlint_fails_the_rules_step(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command == ["actionlint"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    assert exit_code == 1
    assert lines[0].startswith("FAIL rules: `actionlint")


def test_read_line_with_unknown_label_fails_paper_step(monkeypatch, capsys, repo):
    header = repo / "src" / "fluidity" / "b.h"
    header.write_text("// B.\n//\n// Read:    docs/method-paper/fluidity-method.typ <sec-missing>\n", encoding="utf-8")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: src/fluidity/b.h:3 cites <sec-missing>, which the paper does not define"]


def test_read_lines_with_known_labels_pass(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 0
    assert lines == ["PASS paper"]


def test_label_inside_paper_code_is_not_a_definition(monkeypatch, capsys, repo):
    paper = repo / "docs" / "method-paper" / "fluidity-method.typ"
    paper.write_text(PAPER_TEXT + "```text\n<sec-in-code>\n```\n", encoding="utf-8")
    header = repo / "src" / "fluidity" / "b.h"
    header.write_text("// B.\n//\n// Read:    docs/method-paper/fluidity-method.typ <sec-in-code>\n", encoding="utf-8")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: src/fluidity/b.h:3 cites <sec-in-code>, which the paper does not define"]


@pytest.mark.parametrize("text", ["<expected>", "<first author> <year>", "<a.h>"])
def test_angle_brackets_that_are_not_a_label_are_not_a_citation(monkeypatch, capsys, repo, text):
    header = repo / "src" / "fluidity" / "b.h"
    header.write_text(f"// B.\n//\n// Read:    docs/method-paper/fluidity-method.typ {text}\n", encoding="utf-8")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 0
    assert lines == ["PASS paper"]


def test_first_failure_is_reported_and_exit_is_nonzero(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: any(Path(part).name == "check_rules.py" for part in command))
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake)
    assert exit_code == 1
    assert lines[0] == "PASS format"
    assert lines[1].startswith("FAIL rules: ")
    assert lines[2:] == [
        "NOT RUN message",
        f"NOT RUN cpu {DEBUG_PRESET}",
        f"NOT RUN cpu {RELEASE_PRESET}",
        "NOT RUN tidy",
        "NOT RUN paper",
        "NOT RUN proof",
        "NOT RUN cuda",
    ]


def test_failed_step_writes_its_log(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[0] == "clang-format")
    run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert (repo / "out" / "check-commit" / "format.log").exists()


def test_docker_not_running_fails_cuda_step(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[:2] == ["docker", "info"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines[-1] == "FAIL cuda: Docker is not running (start it with: colima start)"


def test_only_flag_runs_one_step(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 0
    assert lines == ["PASS format"]
    assert all(command[0] in ("git", "clang-format") for command in fake.commands)


def test_cuda_is_never_reported_skipped(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(missing_programs={"docker"}), "--only", "cuda")
    output = "\n".join(lines)
    assert exit_code == 1
    assert "FAIL cuda" in output
    assert "SKIP" not in output


def test_cuda_step_mounts_the_repository_read_only(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    docker_run = next(command for command in fake.commands if command[:2] == ["docker", "run"])
    assert f"{repo}:/src:ro" in docker_run
    assert f"{check_commit.cuda_out_volume(repo)}:/out" in docker_run


def test_cuda_volume_name_depends_on_the_repository_path(tmp_path):
    first = check_commit.cuda_out_volume(tmp_path / "one")
    second = check_commit.cuda_out_volume(tmp_path / "two")
    assert first != second
    assert first == check_commit.cuda_out_volume(tmp_path / "one")
    assert first.startswith("fluidity-cuda-out-")
    assert all(character.isalnum() or character in "-_." for character in first)


def test_source_missing_from_the_cuda_build_fails_cuda(monkeypatch, capsys, repo):
    tracked = ["src/fluidity/a.cc", "src/fluidity/b_gpu.cu", "src/fluidity/c.test.cc", "src/fluidity/a.h"]
    fake = FakeRun(tracked=tracked, compiled=["/src/src/fluidity/a.cc"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines == [
        "FAIL cuda: not compiled by the CUDA build: src/fluidity/b_gpu.cu, src/fluidity/c.test.cc, "
        "src/fluidity/a.h"
    ]


def test_header_without_a_header_alone_file_fails_cuda_by_name(monkeypatch, capsys, repo):
    tracked = ["src/fluidity/a.cc", "src/fluidity/a.h", "src/fluidity/orphan.h"]
    compiled = ["/src/src/fluidity/a.cc", header_check_path("src/fluidity/a.h")]
    fake = FakeRun(tracked=tracked, compiled=compiled)
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: not compiled by the CUDA build: src/fluidity/orphan.h"]


def test_cuda_header_compiled_alone_as_a_cu_file_passes_cuda(monkeypatch, capsys, repo):
    tracked = ["src/fluidity/a.cu", "src/fluidity/launch.cuh"]
    compiled = ["/src/src/fluidity/a.cu", header_check_path("src/fluidity/launch.cuh", ".cu")]
    fake = FakeRun(tracked=tracked, compiled=compiled)
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 0
    assert lines == ["PASS cuda"]


def test_headers_in_a_testing_folder_need_no_header_alone_file(monkeypatch, capsys, repo):
    tracked = [
        "src/fluidity/base/testing/base_support.h",
        "src/fluidity/grid/testing/cell_size_rule_runner_gpu.h",
        "src/fluidity/base/latest.h",
    ]
    fake = FakeRun(tracked=tracked, compiled=[header_check_path("src/fluidity/base/latest.h")])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 0
    assert lines == ["PASS cuda"]


def test_header_with_test_in_its_name_outside_a_testing_folder_needs_a_header_alone_file(monkeypatch, capsys, repo):
    tracked = ["src/fluidity/base/test_helpers.h"]
    fake = FakeRun(tracked=tracked, compiled=[])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: not compiled by the CUDA build: src/fluidity/base/test_helpers.h"]


def test_header_in_a_testing_folder_at_another_depth_needs_a_header_alone_file(monkeypatch, capsys, repo):
    tracked = ["src/testing/x.h", "src/fluidity/grid/tables/testing/y.h"]
    fake = FakeRun(tracked=tracked, compiled=[])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: not compiled by the CUDA build: src/testing/x.h, src/fluidity/grid/tables/testing/y.h"]


def test_container_tidies_the_sources_only_the_cuda_build_compiles(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    script = next(command for command in fake.commands if command[:2] == ["docker", "run"])[-1]
    assert "clang-tidy -p" in script
    assert "gpu_only_sources.txt" in script


def container_script(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    return next(command for command in fake.commands if command[:2] == ["docker", "run"])[-1]


def test_container_tidies_the_host_files_that_name_the_gpu_macro_with_the_cache_of_run_tidy(monkeypatch, capsys, repo):
    script = container_script(monkeypatch, capsys, repo)
    assert "FLUIDITY_HAS_GPU /src/src /src/tests" in script
    assert "--include='*.cc'" in script
    assert (
        "python /src/tools/run_tidy.py --build-folder /out/build/linux-release-cuda-one-arch --repository /src"
        in script
    )
    assert "--cache-folder /out/tidy-cache" in script


def test_container_leaves_out_of_the_gpu_branch_run_the_files_it_tidies_already(monkeypatch, capsys, repo):
    script = container_script(monkeypatch, capsys, repo)
    assert "grep -vxFf /out/build/linux-release-cuda-one-arch/gpu_only_sources.txt" in script


def test_container_stops_when_the_search_for_gpu_branch_files_fails_and_not_when_it_finds_none(monkeypatch, capsys, repo):
    script = container_script(monkeypatch, capsys, repo)
    assert script.count('|| [ "$?" -eq 1 ]') == 2
    assert "set -euo pipefail" in script


def test_container_passes_the_known_findings_file_that_the_repository_has(monkeypatch, capsys, repo):
    script = container_script(monkeypatch, capsys, repo)
    assert "--known-findings /src/tools/gpu_tidy_known_findings.txt" in script
    assert (check_commit.REPO_ROOT / "tools" / "gpu_tidy_known_findings.txt").is_file()


def test_the_gpu_branch_tidy_is_part_of_the_cuda_step_and_not_of_the_quick_speed(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert "NOT RUN cuda (quick)" in lines
    assert not any(command[:2] == ["docker", "run"] for command in fake.commands)


def test_clang_format_version_other_than_pinned_fails_format(monkeypatch, capsys, repo):
    fake = FakeRun(versions={"clang-format": "19.1.5", "clang-tidy": "23.1.4"})
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 1
    assert lines == ["FAIL format: clang-format 19.1.5 runs, but pyproject.toml pins 23.1.5 (run: uv sync --frozen)"]
    assert not any(command[:2] == ["clang-format", "--dry-run"] for command in fake.commands)


def test_clang_tidy_version_other_than_pinned_fails_tidy(monkeypatch, capsys, repo):
    fake = FakeRun(versions={"clang-format": "23.1.5", "clang-tidy": "23.1.0"})
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    assert exit_code == 1
    assert lines == ["FAIL tidy: clang-tidy 23.1.0 runs, but pyproject.toml pins 23.1.4 (run: uv sync --frozen)"]


def test_rules_step_prints_the_notes_of_staged_lines(monkeypatch, capsys, repo):
    note = "src/fluidity/a.cc:3: NOTE one-sense-word 'row' is banned in one sense only: alone"
    fake = FakeRun(rules_output=note + "\n")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    rules_command = next(command for command in fake.commands if any(Path(part).name == "check_rules.py" for part in command))
    assert "--notes-on-staged-lines" in rules_command
    assert exit_code == 0
    assert lines == [f"rules note: {note}", "PASS rules"]


def test_container_runs_cpu_and_no_gpu_tests_by_exact_label(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    docker_run = next(command for command in fake.commands if command[:2] == ["docker", "run"])
    assert any("-L '^(cpu|no_gpu)$' --no-tests=error" in part for part in docker_run)


def test_container_always_fetches_the_conan_packages(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    script = next(command for command in fake.commands if command[:2] == ["docker", "run"])[-1]
    conan_line = next(line for line in script.splitlines() if "conan install" in line)
    assert not conan_line.startswith(" ")
    assert "if [" not in script


def test_docker_info_timeout_fails_as_not_running(monkeypatch, capsys, repo):
    fake = FakeRun(timing_out=lambda command: command[:2] == ["docker", "info"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: Docker is not running (start it with: colima start)"]


@pytest.mark.parametrize(
    ("machine", "expected"),
    [("arm64", "linux/arm64"), ("aarch64", "linux/arm64"), ("x86_64", "linux/amd64"), ("AMD64", "linux/amd64")],
)
def test_container_platform_follows_the_machine(monkeypatch, machine, expected):
    monkeypatch.setattr(check_commit.platform, "machine", lambda: machine)
    assert check_commit.container_platform() == expected


def test_cpu_step_always_fetches_the_conan_packages(monkeypatch, capsys, repo):
    toolchain = repo / "out" / "conan" / DEBUG_PRESET / "conan_toolchain.cmake"
    toolchain.parent.mkdir(parents=True)
    toolchain.write_text("", encoding="utf-8")
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    debug_conan_runs = [c for c in fake.commands if c[:2] == ["conan", "install"] and f"out/conan/{DEBUG_PRESET}" in c]
    assert len(debug_conan_runs) == 1


def test_missing_compile_commands_fails_tidy(monkeypatch, capsys, repo):
    (repo / "out" / "build" / DEBUG_PRESET / "compile_commands.json").unlink()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "tidy")
    assert exit_code == 1
    assert lines == [
        f"FAIL tidy: out/build/{DEBUG_PRESET}/compile_commands.json is missing; run the cpu step first"
    ]


def tidy_commands(fake):
    """The commands that run tools/run_tidy.py, which runs clang-tidy over the files it is given."""
    return [command for command in fake.commands if any(Path(part).name == "run_tidy.py" for part in command)]


def test_tidy_checks_each_header_alone(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    tidied = [part for command in tidy_commands(fake) for part in command]
    assert "src/fluidity/a.cc" in tidied
    assert any(part.endswith(HEADER_CHECK_FILE) for part in tidied)


def test_tidy_leaves_a_file_outside_the_cpu_build_to_the_cuda_step(monkeypatch, capsys, repo):
    fake = FakeRun(tracked=["src/fluidity/a.cc", "src/fluidity/b.gpu.test.cc"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    tidied = [part for command in tidy_commands(fake) for part in command]
    assert exit_code == 0
    assert lines == ["PASS tidy"]
    assert "src/fluidity/b.gpu.test.cc" not in tidied


def test_dirty_tree_stops_every_step(monkeypatch, capsys, repo):
    fake = FakeRun(status=" M src/fluidity/a.h\0?? src/fluidity/new.h\0M  src/fluidity/a.cc\0")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 1
    assert lines == [
        "FAIL tree: unstaged or untracked: src/fluidity/a.h, src/fluidity/new.h",
        "NOT RUN format",
    ]
    assert not any(command[0] == "clang-format" for command in fake.commands)


def test_dirty_path_with_a_space_is_printed_unquoted(monkeypatch, capsys, repo):
    fake = FakeRun(status="?? src/fluidity/new file.h\0 M src/fluidity/caf\u00e9.h\0")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 1
    assert lines[0] == "FAIL tree: unstaged or untracked: src/fluidity/new file.h, src/fluidity/caf\u00e9.h"


def test_malformed_compile_commands_fails_tidy_with_a_reason(monkeypatch, capsys, repo):
    compile_commands = repo / "out" / "build" / DEBUG_PRESET / "compile_commands.json"
    compile_commands.write_text(json.dumps([{"file": "a.cc"}]), encoding="utf-8")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "tidy")
    assert exit_code == 1
    assert lines[0].startswith(f"FAIL tidy: out/build/{DEBUG_PRESET}/compile_commands.json is malformed")


def test_staged_changes_are_a_clean_tree(monkeypatch, capsys, repo):
    renamed = "R  src/fluidity/b.h\0src/fluidity/old.h\0"
    fake = FakeRun(status="M  src/fluidity/a.cc\0A  src/fluidity/new.h\0" + renamed)
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 0
    assert lines == ["PASS format"]


def test_allow_dirty_notes_and_continues(monkeypatch, capsys, repo):
    fake = FakeRun(status="?? src/fluidity/new.h\0")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format", "--allow-dirty")
    assert exit_code == 0
    assert lines == ["NOTE tree: unstaged or untracked files are being tested", "PASS format"]


def test_read_label_wrapped_onto_the_next_comment_line_is_checked(monkeypatch, capsys, repo):
    header = repo / "src" / "fluidity" / "b.h"
    header.write_text(
        "// B.\n//\n// Read:    docs/method-paper/fluidity-method.typ <sec-conventions>,\n//          <sec-wrapped>\n",
        encoding="utf-8",
    )
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: src/fluidity/b.h:4 cites <sec-wrapped>, which the paper does not define"]


@pytest.mark.parametrize("comment", ["// a note <sec-commented>\n", "/* a note\n<sec-commented> */\n"])
def test_label_inside_paper_comment_is_not_a_definition(monkeypatch, capsys, repo, comment):
    paper = repo / "docs" / "method-paper" / "fluidity-method.typ"
    paper.write_text(PAPER_TEXT + comment, encoding="utf-8")
    header = repo / "src" / "fluidity" / "b.h"
    header.write_text(
        "// B.\n//\n// Read:    docs/method-paper/fluidity-method.typ <sec-commented>\n", encoding="utf-8"
    )
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: src/fluidity/b.h:3 cites <sec-commented>, which the paper does not define"]


def without_junit(command):
    """`command` without the `--output-junit <file>` pair that the debug run adds."""
    if "--output-junit" not in command:
        return list(command)
    index = command.index("--output-junit")
    return list(command[:index]) + list(command[index + 2 :])


def test_cpu_step_runs_ctest_with_one_job_per_core(monkeypatch, capsys, repo):
    monkeypatch.setattr(check_commit.os, "cpu_count", lambda: 7)
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu", "--speed", "full")
    ctest_runs = [without_junit(command) for command in fake.commands if command[0] == "ctest"]
    assert ctest_runs == [
        ["ctest", "--preset", DEBUG_PRESET, "--parallel", "7"],
        ["ctest", "--preset", RELEASE_PRESET, "--parallel", "7"],
    ]
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    ctest_runs = [without_junit(command) for command in fake.commands if command[0] == "ctest"]
    assert ctest_runs == [
        ["ctest", "--preset", DEBUG_PRESET, "--parallel", "7", "-L", "^unit$"],
        ["ctest", "--preset", RELEASE_PRESET, "--parallel", "7"],
    ]


def test_cpu_step_runs_ctest_with_one_job_when_the_core_count_is_unknown(monkeypatch, capsys, repo):
    monkeypatch.setattr(check_commit.os, "cpu_count", lambda: None)
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--speed", "full", "--only", "cpu")
    assert ["ctest", "--preset", DEBUG_PRESET, "--parallel", "1"] in [without_junit(c) for c in fake.commands]


def test_container_runs_its_tests_on_every_core(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    script = next(command for command in fake.commands if command[:2] == ["docker", "run"])[-1]
    ctest_line = next(line for line in script.splitlines() if line.startswith("ctest"))
    assert '--parallel "$(nproc)"' in ctest_line


def test_tidy_runs_one_command_that_may_use_the_cache(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    (command,) = tidy_commands(fake)
    assert "--no-cache" not in command
    assert command[command.index("--build-folder") + 1] == f"out/build/{DEBUG_PRESET}"


def test_no_cache_flag_reaches_the_tidy_command(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy", "--no-cache")
    (command,) = tidy_commands(fake)
    assert "--no-cache" in command


def test_failing_tidy_fails_the_step_with_its_log(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: any(Path(part).name == "run_tidy.py" for part in command))
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    assert exit_code == 1
    assert lines[0].startswith("FAIL tidy:")
    assert "out/check-commit/tidy.log" in lines[0]


DEFERRED_CUDA_LINE = f"DEFERRED cuda ({check_commit.CUDA_DEFERRED_REASON})"

ALL_STEP_LINES = [
    "PASS format",
    "PASS rules",
    "PASS message",
    f"PASS cpu {DEBUG_PRESET}",
    f"PASS cpu {RELEASE_PRESET}",
    "PASS tidy",
    "PASS paper",
    "PASS proof",
    "PASS cuda",
]


# What the default speed prints: the same lines, and the note that the debug preset did not run the functional tests.
COMMIT_STEP_LINES = [
    *ALL_STEP_LINES[:3],
    check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG,
    *ALL_STEP_LINES[3:-1],
    DEFERRED_CUDA_LINE,
]


def ctest_commands(fake, preset=DEBUG_PRESET):
    return [command for command in fake.commands if command[:3] == ["ctest", "--preset", preset]]


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (["src/fluidity/grid/a.cc"], frozenset({"grid"})),
        (["src/fluidity/grid/a.cc", "src/fluidity/base/b.h"], frozenset({"grid", "base"})),
        (["src/fluidity/grid/testing/grid_support.h"], frozenset({"grid"})),
        (["src/fluidity/contact/testing/contact_cases.h", "src/fluidity/base/a.test.cc"], frozenset({"contact", "base"})),
        (["docs/design/x.md", "tools/check_commit.py", "AGENTS.md"], frozenset()),
        ([], frozenset()),
        (["src/fluidity/grid/a.cc", "src/fluidity/CMakeLists.txt"], None),
        (["src/CMakeLists.txt"], None),
        (["cmake/fluidity_targets.cmake"], None),
        (["CMakeLists.txt"], None),
        (["CMakePresets.json"], None),
        (["conanfile.py"], None),
        (["conan.lock"], None),
        (["pyproject.toml"], None),
        (["uv.lock"], None),
        (["docs/CMakeLists.txt"], frozenset()),
        (["tests/grid/build_grid.test.cc"], frozenset({"grid"})),
        (["tests/grid/CMakeLists.txt", "src/fluidity/base/a.h"], frozenset({"grid", "base"})),
        (["tests/CMakeLists.txt"], None),
        (["tests/README.md"], None),
    ],
)
def test_modules_of_changes(changed, expected):
    assert check_commit.modules_of_changes(changed) == expected


def test_commit_is_the_default_speed_and_runs_every_step(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun())
    assert exit_code == 0
    assert lines == COMMIT_STEP_LINES


def test_commit_speed_runs_unit_tests_in_debug_and_every_test_in_release(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/grid/a.cc"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "commit")
    (debug_ctest,) = ctest_commands(fake)
    assert debug_ctest[debug_ctest.index("-L") :] == ["-L", "^unit$"]
    (release_ctest,) = ctest_commands(fake, RELEASE_PRESET)
    assert "-L" not in release_ctest
    assert lines.count(check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG) == 1
    assert "--no-cache" not in tidy_commands(fake)[0]


def test_the_not_run_line_names_the_speed_that_runs_the_functional_tests_and_comes_before_the_debug_result(
    monkeypatch, capsys, repo
):
    _, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "cpu")
    assert check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG == (
        "NOT RUN functional tests in debug (commit speed; run by --speed full)"
    )
    assert lines == [check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG, f"PASS cpu {DEBUG_PRESET}", f"PASS cpu {RELEASE_PRESET}"]


def test_only_cpu_follows_the_speed(monkeypatch, capsys, repo):
    for speed, debug_runs_unit_only in (("commit", True), ("full", False), ("quick", False)):
        fake = FakeRun()
        _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", speed, "--only", "cpu")
        (debug_ctest,) = ctest_commands(fake)
        assert ("-L" in debug_ctest) is debug_runs_unit_only
        assert (check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG in lines) is debug_runs_unit_only
        (release_ctest,) = ctest_commands(fake, RELEASE_PRESET)
        assert "-L" not in release_ctest


def test_full_speed_runs_every_step_and_ignores_the_tidy_cache(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full")
    assert exit_code == 0
    assert lines == ["PASS cuda build", *ALL_STEP_LINES]
    assert "--no-cache" in tidy_commands(fake)[0]
    assert all("-L" not in command for preset in (DEBUG_PRESET, RELEASE_PRESET) for command in ctest_commands(fake, preset))
    assert check_commit.FUNCTIONAL_TESTS_NOT_RUN_IN_DEBUG not in lines


def test_quick_runs_the_debug_tests_of_the_changed_modules_and_names_what_it_left_out(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/grid/a.cc"], untracked=["src/fluidity/contact/new.h"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 3
    assert lines == [
        "PASS format",
        check_commit.NOT_RUN_TOOLS_TESTS,
        "PASS rules",
        "NOT RUN message (quick)",
        "NOTE modules: contact, grid",
        f"PASS cpu {DEBUG_PRESET}",
        f"NOT RUN cpu {RELEASE_PRESET} (quick)",
        "PASS tidy",
        "NOT RUN paper (quick)",
        "NOT RUN proof (quick)",
        "NOT RUN cuda (quick)",
        "QUICK ONLY: not the commit gate",
    ]
    (debug_ctest,) = ctest_commands(fake)
    assert debug_ctest[debug_ctest.index("-L") + 1] == "^(contact|grid)$"
    assert "^unit$" in debug_ctest and "^functional$" not in debug_ctest
    assert ctest_commands(fake, RELEASE_PRESET) == []
    assert not any(command[:2] == ["docker", "build"] or command[0] == "typst" for command in fake.commands)
    assert ["cmake", "--build", "--preset", DEBUG_PRESET] in fake.commands
    assert ["cmake", "--build", "--preset", RELEASE_PRESET] not in fake.commands


def test_quick_runs_every_module_for_a_change_outside_a_module_folder(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["cmake/fluidity_targets.cmake"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert "NOTE modules: all" in lines
    (debug_ctest,) = ctest_commands(fake)
    assert debug_ctest[debug_ctest.index("-L") + 1] == "^unit$"
    assert "^functional$" not in debug_ctest


def test_quick_runs_no_test_when_only_docs_and_tools_changed(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["docs/design/x.md", "tools/check_commit.py"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 3
    assert "NOTE modules: none" in lines
    assert ctest_commands(fake) == []
    assert ["cmake", "--build", "--preset", DEBUG_PRESET] in fake.commands


def test_quick_runs_every_module_when_git_cannot_list_the_changes(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[:3] == ["git", "diff", "--name-only"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert "NOTE modules: all" in lines


def test_a_failure_in_quick_still_says_what_it_left_out(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[0] == "clang-format")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 1
    assert lines[0].startswith("FAIL format")
    assert lines[1:] == [
        "NOT RUN rules",
        "NOT RUN message (quick)",
        f"NOT RUN cpu {DEBUG_PRESET}",
        f"NOT RUN cpu {RELEASE_PRESET} (quick)",
        "NOT RUN tidy",
        "NOT RUN paper (quick)",
        "NOT RUN proof (quick)",
        "NOT RUN cuda (quick)",
    ]


@pytest.mark.parametrize("speed", ["quick", "commit", "full"])
def test_only_runs_one_step_at_every_speed(monkeypatch, capsys, repo, speed):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--speed", speed, "--only", "paper")
    assert exit_code == (3 if speed == "quick" else 0)
    assert lines == ["PASS paper", *(["QUICK ONLY: not the commit gate"] if speed == "quick" else [])]


@pytest.mark.parametrize("speed", ["commit", "full"])
def test_commit_and_full_speed_exit_zero_when_every_check_passes(monkeypatch, capsys, repo, speed):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--speed", speed)
    assert exit_code == 0
    assert "QUICK ONLY: not the commit gate" not in lines


def test_a_quick_pass_never_exits_zero_and_ends_with_the_quick_only_line(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--speed", "quick")
    assert exit_code == check_commit.EXIT_QUICK_ONLY == 3
    assert lines[-1] == "QUICK ONLY: not the commit gate"


def test_a_failed_quick_run_exits_one_and_not_three(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[0] == "clang-format")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 1
    assert "QUICK ONLY: not the commit gate" not in lines


def test_the_help_text_names_the_exit_codes(capsys):
    with pytest.raises(SystemExit):
        check_commit.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "0 = commit, gpu or full speed" in help_text
    assert "3 = quick speed" in help_text
    assert "QUICK ONLY: not the commit gate" in help_text


def test_quick_with_only_runs_the_named_step_in_full(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/grid/a.cc"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick", "--only", "cpu")
    assert exit_code == 3
    assert lines[:2] == [f"PASS cpu {DEBUG_PRESET}", f"PASS cpu {RELEASE_PRESET}"]
    assert all("-L" not in command for command in ctest_commands(fake))


def test_quick_lists_a_moved_file_under_its_old_and_new_path(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/grid/a.cc"])
    run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    (diff_command,) = [command for command in fake.commands if command[:3] == ["git", "diff", "--name-only"]]
    assert "--no-renames" in diff_command


def test_a_change_under_a_testing_folder_selects_the_functional_tests_of_its_module():
    changed = ["src/fluidity/grid/testing/grid_support.cc", "src/fluidity/base/a.h", "src/fluidity/contact/testing/x.h"]
    assert check_commit.modules_with_changed_functional_tests(changed) == frozenset({"grid", "contact"})
    assert check_commit.modules_with_changed_functional_tests(["src/fluidity/grid/a.test.cc"]) == frozenset()


def test_modules_with_changed_functional_tests_are_those_with_a_change_under_tests():
    changed = ["tests/grid/a.test.cc", "src/fluidity/base/a.h", "tests/contact/CMakeLists.txt", "tests/CMakeLists.txt"]
    assert check_commit.modules_with_changed_functional_tests(changed) == frozenset({"grid", "contact"})
    assert check_commit.modules_with_changed_functional_tests(["src/fluidity/base/a.h"]) == frozenset()


def test_quick_runs_the_functional_tests_of_a_module_whose_tests_changed_in_the_release_build(
    monkeypatch, capsys, repo
):
    fake = FakeRun(changed=["tests/grid/a.test.cc", "src/fluidity/base/a.h"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert "NOTE modules: base, grid" in lines
    assert "NOTE functional tests: grid (release build; debug takes over 20 s)" in lines
    assert f"NOT RUN cpu {RELEASE_PRESET} (quick)" not in lines
    (unit_run,) = ctest_commands(fake)
    assert unit_run[unit_run.index("-L") + 1] == "^(base|grid)$" and "^unit$" in unit_run
    assert "^functional$" not in unit_run
    (functional_run,) = ctest_commands(fake, RELEASE_PRESET)
    assert functional_run[functional_run.index("-L") + 1] == "^(grid)$" and "^functional$" in functional_run
    assert "^unit$" not in functional_run and "--output-junit" not in functional_run


@pytest.mark.parametrize("changed", ["tests/gird/a.test.cc", "tests/gird/b/c.cc"])
def test_quick_fails_on_a_changed_file_under_a_tests_folder_that_is_not_a_module(monkeypatch, capsys, repo, changed):
    fake = FakeRun(changed=[changed, "src/fluidity/base/a.h"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 1
    assert (
        f"FAIL cpu {DEBUG_PRESET}: changed files under tests/gird/, which is not a module folder of src/fluidity/; "
        "no test would be selected"
    ) in lines
    assert ctest_commands(fake) == []


def test_unknown_test_modules_lists_only_folders_without_a_module(repo):
    changed = ["tests/grid/a.cc", "tests/zzz/a.cc", "tests/CMakeLists.txt", "src/fluidity/yyy/a.h", "tests/aaa/b/c.cc"]
    assert check_commit.unknown_test_modules(changed, repo) == ["aaa", "zzz"]


def test_quick_runs_no_functional_test_when_only_src_changed(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/grid/a.cc"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert not any(line.startswith("NOTE functional tests") for line in lines)
    assert all("^functional$" not in command for command in ctest_commands(fake))


def test_commit_speed_times_the_debug_run_only(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--speed", "commit")
    assert "--output-junit" in ctest_commands(fake)[0]
    assert "--output-junit" not in ctest_commands(fake, RELEASE_PRESET)[0]


def test_unit_test_over_200_ms_fails_the_debug_run_and_is_named(monkeypatch, capsys, repo):
    fake = FakeRun(test_times=[("Fast.Unit", "base;cpu;unit", 0.01), ("Slow.Case", "grid;cpu;unit", 0.25)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full", "--only", "cpu")
    assert exit_code == 1
    assert lines[0] == f"FAIL cpu {DEBUG_PRESET}: unit tests over 200 ms: Slow.Case (250 ms in the run, 250 ms alone)"


class RerunTimes(FakeRun):
    """A FakeRun whose ctest runs of one test alone (`-R`) report the given times, one per run, the last repeating."""

    def __init__(self, alone_times, **kwargs):
        super().__init__(**kwargs)
        self._alone_times = list(alone_times)
        self.alone_runs = 0

    def __call__(self, command, **kwargs):
        if command[0] == "ctest" and "-R" in command and "--output-junit" in command:
            name = command[command.index("-R") + 1].strip("^$").replace("\\", "")
            seconds = self._alone_times[min(self.alone_runs, len(self._alone_times) - 1)]
            self.alone_runs += 1
            self.commands.append(list(command))
            Path(command[command.index("--output-junit") + 1]).write_text(
                f'<testsuite><testcase name="{name}" time="{seconds}"/></testsuite>', encoding="utf-8"
            )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=None)
        return super().__call__(command, **kwargs)


def alone_commands(fake):
    return [command for command in fake.commands if command[0] == "ctest" and "-R" in command]


def test_unit_test_over_the_limit_under_load_and_under_it_alone_passes_with_a_note(monkeypatch, capsys, repo):
    fake = RerunTimes([0.05], test_times=[("Death.Case", "base;cpu;unit", 0.226)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert "NOTE unit test over 200 ms under load, 50 ms alone: Death.Case" in lines
    assert f"PASS cpu {DEBUG_PRESET}" in lines
    assert len(alone_commands(fake)) == 1


def test_unit_test_over_the_limit_alone_as_well_fails_with_both_times(monkeypatch, capsys, repo):
    fake = RerunTimes([0.3, 0.26], test_times=[("Slow.Case", "grid;cpu;unit", 0.4)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 1
    assert f"FAIL cpu {DEBUG_PRESET}: unit tests over 200 ms: Slow.Case (400 ms in the run, 260 ms alone)" in lines
    assert len(alone_commands(fake)) == 2


def test_the_second_rerun_decides_when_it_is_faster(monkeypatch, capsys, repo):
    fake = RerunTimes([0.3, 0.1], test_times=[("Slow.Case", "grid;cpu;unit", 0.4)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert "NOTE unit test over 200 ms under load, 100 ms alone: Slow.Case" in lines
    assert len(alone_commands(fake)) == 2


def test_each_of_several_slow_unit_tests_is_run_alone(monkeypatch, capsys, repo):
    fake = RerunTimes(
        [0.05, 0.3, 0.3],
        test_times=[("A.One", "base;cpu;unit", 0.3), ("B.Two", "grid;cpu;unit", 0.25), ("Fine.Case", "base;cpu;unit", 0.01)],
    )
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 1
    assert "NOTE unit test over 200 ms under load, 50 ms alone: A.One" in lines
    assert f"FAIL cpu {DEBUG_PRESET}: unit tests over 200 ms: B.Two (250 ms in the run, 300 ms alone)" in lines
    assert [command[command.index("-R") + 1] for command in alone_commands(fake)] == ["^A\\.One$", "^B\\.Two$", "^B\\.Two$"]


def test_the_rerun_command_runs_one_test_by_its_exact_name_with_one_job(monkeypatch, capsys, repo):
    fake = RerunTimes([0.05], test_times=[("Suite/Case.Name", "base;cpu;unit", 0.3)])
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    (command,) = alone_commands(fake)
    assert command[:3] == ["ctest", "--preset", DEBUG_PRESET]
    assert command[3:7] == ["-R", "^Suite/Case\\.Name$", "--parallel", "1"]
    assert "--output-junit" in command


def test_a_test_at_or_under_the_limit_is_not_run_again(monkeypatch, capsys, repo):
    fake = RerunTimes([0.05], test_times=[("Exactly.Limit", "grid;cpu;unit", 0.2)])
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert alone_commands(fake) == []


def test_unit_test_between_50_and_200_ms_gets_a_note_and_passes(monkeypatch, capsys, repo):
    fake = FakeRun(test_times=[("Middling.Case", "grid;cpu;unit", 0.08), ("Exactly.Limit", "grid;cpu;unit", 0.2)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert "NOTE unit test over 50 ms: Middling.Case (80 ms)" in lines
    assert "NOTE unit test over 50 ms: Exactly.Limit (200 ms)" in lines
    assert f"PASS cpu {DEBUG_PRESET}" in lines


def test_functional_test_may_take_any_time(monkeypatch, capsys, repo):
    fake = FakeRun(test_times=[("Long.Run", "grid;cpu;functional", 30.0)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert not any(line.startswith("NOTE unit test") for line in lines)


def test_unreadable_junit_file_fails_the_debug_run(monkeypatch, capsys, repo):
    class NoJunit(FakeRun):
        def junit_text(self):
            return "not xml"

    exit_code, lines = run_gate(monkeypatch, capsys, repo, NoJunit(), "--speed", "full", "--only", "cpu")
    assert exit_code == 1
    assert lines[0].startswith(f"FAIL cpu {DEBUG_PRESET}: the JUnit file of ctest cannot be read")


def test_slow_unit_tests_reads_labels_and_times_from_the_junit_text():
    fake = FakeRun(test_times=[("A.One", "base;cpu;unit", 0.3), ("B.Two", "base;cpu;functional", 9.0), ("C.Three", "base;cpu;unit", 0.06)])
    over_limit, over_note = check_commit.slow_unit_tests(fake.junit_text())
    assert over_limit == [("A.One", 0.3)]
    assert over_note == [("C.Three", 0.06)]


def test_count_functional_tests_adds_up_the_tests_of_every_report():
    first = '<?xml version="1.0"?><testsuites tests="40" failures="0"><testsuite name="A" tests="40"/></testsuites>'
    second = '<?xml version="1.0"?><testsuites tests="2" failures="0"><testsuite name="B" tests="2"/></testsuites>'
    assert check_commit.count_functional_tests([first, second]) == 42
    assert check_commit.count_functional_tests([]) == 0


def test_functional_program_entries_are_not_timed_and_their_tests_are_counted(monkeypatch, capsys, repo):
    class WritesReports(FakeRun):
        def __call__(self, command, **kwargs):
            if command[0] == "ctest" and "--output-junit" in command:
                reports = repo / "out" / "build" / DEBUG_PRESET / "gtest_reports"
                reports.mkdir(parents=True, exist_ok=True)
                for name, count in (("grid_functional_test", 30), ("contact_functional_test", 12)):
                    (reports / f"{name}.xml").write_text(
                        f'<?xml version="1.0"?><testsuites tests="{count}" failures="0"/>', encoding="utf-8"
                    )
            return super().__call__(command, **kwargs)

    fake = WritesReports(test_times=[("grid_functional_test", "cpu;grid;functional", 90.0)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert "NOTE functional tests run: 42 gtest tests in 2 programs (one ctest entry each)" in lines
    assert not any(line.startswith("NOTE unit test") for line in lines)


def test_the_functional_count_note_is_printed_for_each_preset_that_ran_the_functional_tests(monkeypatch, capsys, repo):
    class WritesReports(FakeRun):
        def __call__(self, command, **kwargs):
            if command[0] == "ctest":
                reports = repo / "out" / "build" / command[2] / "gtest_reports"
                reports.mkdir(parents=True, exist_ok=True)
                (reports / "grid_functional_test.xml").write_text(
                    '<?xml version="1.0"?><testsuites tests="5" failures="0"/>', encoding="utf-8"
                )
            return super().__call__(command, **kwargs)

    note = "NOTE functional tests run: 5 gtest tests in 1 programs (one ctest entry each)"
    _, full_lines = run_gate(monkeypatch, capsys, repo, WritesReports(), "--speed", "full", "--only", "cpu")
    assert full_lines.count(note) == 2
    # At commit speed the debug run has no functional test to count: the release run alone prints the note.
    class WritesReleaseReports(WritesReports):
        def __call__(self, command, **kwargs):
            if command[:3] == ["ctest", "--preset", DEBUG_PRESET]:
                return FakeRun.__call__(self, command, **kwargs)
            return super().__call__(command, **kwargs)

    _, commit_lines = run_gate(monkeypatch, capsys, repo, WritesReleaseReports(), "--only", "cpu")
    assert commit_lines.count(note) == 1
    assert commit_lines.index(note) > commit_lines.index(f"PASS cpu {DEBUG_PRESET}")


def test_test_without_a_tier_label_fails_the_debug_run(monkeypatch, capsys, repo):
    fake = FakeRun(test_times=[("Fine.Case", "grid;cpu;unit", 0.01), ("Plain.Case", "grid;cpu", 0.01)])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full", "--only", "cpu")
    assert exit_code == 1
    assert lines[0] == f"FAIL cpu {DEBUG_PRESET}: tests without a tier label (unit or functional): Plain.Case"


def test_missing_junit_file_fails_the_debug_run(monkeypatch, capsys, repo):
    class DeletesJunit(FakeRun):
        def __call__(self, command, **kwargs):
            result = super().__call__(command, **kwargs)
            if command[0] == "ctest" and "--output-junit" in command:
                Path(command[command.index("--output-junit") + 1]).unlink()
            return result

    exit_code, lines = run_gate(monkeypatch, capsys, repo, DeletesJunit(), "--speed", "full", "--only", "cpu")
    assert exit_code == 1
    assert lines[0].startswith(f"FAIL cpu {DEBUG_PRESET}: the JUnit file of ctest cannot be read")


def test_rules_step_covers_src_and_tests(monkeypatch, capsys, repo):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    rules_command = next(c for c in fake.commands if any(Path(part).name == "check_rules.py" for part in c))
    assert str(repo / "src") in rules_command and str(repo / "tests") in rules_command


def test_tidy_and_the_cuda_check_cover_tests_as_they_cover_src(monkeypatch, capsys, repo):
    fake = FakeRun(tracked=["src/fluidity/a.h", "src/fluidity/a.cc", "tests/grid/b.test.cc"])
    run_gate(monkeypatch, capsys, repo, fake, "--only", "tidy")
    listings = [c for c in fake.commands if c[:2] == ["git", "ls-files"]]
    assert any("tests/*.cc" in listing for listing in listings)
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(tracked=["src/fluidity/a.h", "src/fluidity/a.cc", "tests/grid/b.test.cc"], compiled=[header_check_path("src/fluidity/a.h"), "/src/src/fluidity/a.cc"]), "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: not compiled by the CUDA build: tests/grid/b.test.cc"]


def test_paper_check_reads_the_read_lines_of_tests_too(monkeypatch, capsys, repo):
    (repo / "tests" / "grid").mkdir(parents=True)
    (repo / "tests" / "grid" / "a.test.cc").write_text("// Read:    docs/method-paper/fluidity-method.typ <sec-nowhere>\n", encoding="utf-8")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: tests/grid/a.test.cc:1 cites <sec-nowhere>, which the paper does not define"]


def test_the_paper_step_makes_the_folder_of_the_pdf(monkeypatch, capsys, repo):
    assert not (repo / "out" / "paper").exists()
    exit_code, _ = run_gate(monkeypatch, capsys, repo, FakeRun(), "--only", "paper")
    assert exit_code == 0
    assert (repo / "out" / "paper").is_dir()


def message_commands(fake):
    return [command for command in fake.commands if any(Path(part).name == "check_message.py" for part in command)]


def test_message_step_checks_the_message_of_head_when_the_tree_has_no_change(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "message")
    assert exit_code == 0
    assert lines == ["PASS message"]
    assert message_commands(fake)[0][-1] == "HEAD"


def test_message_step_checks_every_unpushed_commit(monkeypatch, capsys, repo):
    fake = FakeRun(unpushed=["aaaa111", "bbbb222"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "message")
    assert exit_code == 0
    assert lines == ["PASS message"]
    assert ["git", "rev-list", "@{upstream}..HEAD"] in fake.commands
    assert message_commands(fake)[0][-2:] == ["--range", "@{upstream}..HEAD"]


@pytest.mark.parametrize("fake", [FakeRun(changed=["src/fluidity/a.cc"]), FakeRun(untracked=["src/fluidity/b.h"])])
def test_message_step_is_not_run_with_uncommitted_changes(monkeypatch, capsys, repo, fake):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "commit", "--allow-dirty")
    assert "NOT RUN message (uncommitted changes)" in lines
    assert message_commands(fake) == []


@pytest.mark.parametrize("fake", [FakeRun(changed=["src/fluidity/a.cc"]), FakeRun(untracked=["src/fluidity/b.h"])])
def test_only_message_with_uncommitted_changes_is_a_failure(monkeypatch, capsys, repo, fake):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "message", "--allow-dirty")
    assert exit_code == 1
    assert lines[-1] == "NOT RUN message (uncommitted changes)"
    assert message_commands(fake) == []


def test_failing_message_fails_the_gate(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: any(Path(part).name == "check_message.py" for part in command))
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "message")
    assert exit_code == 1
    assert lines[0].startswith("FAIL message: ")


def test_quick_leaves_the_message_step_out(monkeypatch, capsys, repo):
    fake = FakeRun()
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert "NOT RUN message (quick)" in lines
    assert message_commands(fake) == []


class NotesWriter(FakeRun):
    """A FakeRun whose check_rules.py writes `count` notes to the --json path it is given, as the real one does."""

    def __init__(self, count, **kwargs):
        super().__init__(**kwargs)
        self._count = count

    def __call__(self, command, **kwargs):
        if "--also-notes-json" in command:
            destination = Path(command[command.index("--also-notes-json") + 1])
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps([{}] * self._count), encoding="utf-8")
        return super().__call__(command, **kwargs)


def test_rules_step_prints_the_count_of_doubtful_lines_and_the_command_that_lists_them(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, NotesWriter(3), "--only", "rules")
    assert exit_code == 0
    assert lines == [
        "NOTE 3 doubtful lines: uv run python tools/check_rules.py --notes-since HEAD~1 --json out/check-commit/notes.json",
        "PASS rules",
    ]


def test_with_staged_changes_the_doubtful_lines_are_the_staged_lines_only(monkeypatch, capsys, repo):
    fake = NotesWriter(3, changed=["src/fluidity/a.cc"])
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    (scan,) = [command for command in fake.commands if any(Path(part).name == "check_rules.py" for part in command)]
    assert scan[scan.index("--also-notes-since") :][:2] == ["--also-notes-since", "HEAD"]
    assert lines[0] == (
        "NOTE 3 doubtful lines: uv run python tools/check_rules.py --notes-since HEAD --json out/check-commit/notes.json"
    )


def test_on_a_clean_tree_the_doubtful_lines_are_those_of_head(monkeypatch, capsys, repo):
    fake = NotesWriter(1)
    run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    (scan,) = [command for command in fake.commands if any(Path(part).name == "check_rules.py" for part in command)]
    assert scan[scan.index("--also-notes-since") :][:2] == ["--also-notes-since", "HEAD~1"]


def test_rules_step_prints_no_doubtful_line_line_for_zero_notes(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, NotesWriter(0), "--only", "rules")
    assert exit_code == 0
    assert lines == ["PASS rules"]


def test_doubtful_lines_never_fail_the_gate_and_a_failed_listing_prints_nothing(monkeypatch, capsys, repo):
    fake = NotesWriter(2, failing=lambda command: command[:2] == ["git", "rev-parse"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    assert exit_code == 0
    assert lines == ["PASS rules"]
    assert not any("--also-notes-since" in command for command in fake.commands)


def test_the_tree_check_and_the_doubtful_lines_come_from_one_scan(monkeypatch, capsys, repo):
    fake = NotesWriter(1)
    run_gate(monkeypatch, capsys, repo, fake, "--only", "rules")
    scans = [command for command in fake.commands if any(Path(part).name == "check_rules.py" for part in command)]
    assert len(scans) == 1
    assert ["--also-notes-since", "HEAD~1"] == scans[0][scans[0].index("--also-notes-since") :][:2]
    assert not any("--notes-since" in command for command in scans)


def test_quick_does_not_list_doubtful_lines(monkeypatch, capsys, repo):
    fake = NotesWriter(2)
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert not any("doubtful" in line for line in lines)


# The tests of tools/ in a quick run -------------------------------------------------------------------------


def pytest_commands(fake):
    return [command for command in fake.commands if command[1:3] == ["-m", "pytest"]]


@pytest.fixture
def tools_with_two_test_files(repo):
    (repo / "tools").mkdir()
    for name in ("one_test.py", "two_test.py", "helper.py"):
        (repo / "tools" / name).write_text("", encoding="utf-8")
    return repo


def test_the_tools_tests_run_one_pytest_for_each_test_file(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--only", "rules")
    tested = sorted(Path(command[-1]).name for command in pytest_commands(fake))
    assert tested == ["one_test.py", "two_test.py"]


def test_the_rules_step_runs_one_pytest_for_each_reference_test_file(monkeypatch, capsys, tools_with_two_test_files):
    folder = tools_with_two_test_files / "reference" / "transfer"
    folder.mkdir(parents=True)
    (folder / "x_test.py").write_text("", encoding="utf-8")
    (tools_with_two_test_files / "reference" / "test_top.py").write_text("", encoding="utf-8")
    fake = FakeRun()
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--only", "rules")
    tested = sorted(Path(command[-1]).name for command in pytest_commands(fake))
    assert tested == ["one_test.py", "test_top.py", "two_test.py", "x_test.py"]


def test_the_rules_step_runs_none_without_the_reference_folder(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--only", "rules")
    assert not any("reference" in command[-1] for command in pytest_commands(fake))


def test_a_changed_reference_file_defeats_the_unchanged_skip(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun(changed=["reference/transfer/x_test.py"])
    _, lines = run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick")
    assert len(pytest_commands(fake)) == 2
    assert check_commit.NOT_RUN_TOOLS_TESTS not in lines


def test_a_failing_tools_test_file_fails_the_rules_step_and_the_others_still_run(
    monkeypatch, capsys, tools_with_two_test_files
):
    fake = FakeRun(failing=lambda command: command[-1].endswith("one_test.py"))
    exit_code, lines = run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--only", "rules")
    assert exit_code == 1
    assert lines[0].startswith("FAIL rules:")
    assert len(pytest_commands(fake)) == 2
    assert ["actionlint"] not in fake.commands


def test_quick_leaves_the_tools_tests_out_when_no_tool_changed(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun(changed=["src/fluidity/grid/a.h", "docs/design/programme.md", "README.md"])
    _, lines = run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick")
    assert pytest_commands(fake) == []
    assert lines[1:3] == ["NOT RUN tools tests (quick, tools unchanged)", "PASS rules"]
    assert ["actionlint"] in fake.commands


@pytest.mark.parametrize(
    "changed",
    [
        "tools/check_rules.py",
        "tools/new_test.py",
        "cmake/fluidity_targets.cmake",
        ".github/workflows/checks.yml",
        "CMakeLists.txt",
        "pyproject.toml",
        "uv.lock",
        "AGENTS.md",
        "docs/glossary.md",
    ],
)
def test_quick_runs_the_tools_tests_when_a_file_they_read_changed(monkeypatch, capsys, tools_with_two_test_files, changed):
    fake = FakeRun(changed=[changed])
    _, lines = run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick")
    assert len(pytest_commands(fake)) == 2
    assert check_commit.NOT_RUN_TOOLS_TESTS not in lines


def test_the_files_that_check_rules_reads_by_default_are_inputs_of_the_tools_tests():
    import check_rules

    for path in (check_rules.DEFAULT_GLOSSARY_PATH, check_rules.DEFAULT_AGENTS_PATH):
        assert check_commit.affects_tools_tests(path.relative_to(check_rules.REPO_ROOT).as_posix())


def test_quick_runs_the_tools_tests_for_an_untracked_tool_file(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun(untracked=["tools/new_tool.py"])
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick", "--allow-dirty")
    assert len(pytest_commands(fake)) == 2


def test_quick_runs_the_tools_tests_when_git_cannot_list_the_changes(monkeypatch, capsys, tools_with_two_test_files):
    fake = FakeRun(failing=lambda command: command[:3] == ["git", "diff", "--name-only"])
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick")
    assert len(pytest_commands(fake)) == 2


@pytest.mark.parametrize("speed", ["commit", "full"])
def test_commit_and_full_always_run_the_tools_tests(monkeypatch, capsys, tools_with_two_test_files, speed):
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    _, lines = run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", speed, "--only", "rules")
    assert len(pytest_commands(fake)) == 2
    assert check_commit.NOT_RUN_TOOLS_TESTS not in lines


def test_quick_with_only_rules_still_follows_the_quick_rule_for_the_tools_tests(
    monkeypatch, capsys, tools_with_two_test_files
):
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    run_gate(monkeypatch, capsys, tools_with_two_test_files, fake, "--speed", "quick", "--only", "rules")
    assert len(pytest_commands(fake)) == 2


# Quick: Conan, configure and the build of only what the changed modules test -------------------------------------

PROGRAMS_TEXT = (
    "base unit base_test\n"
    "grid unit grid_test\n"
    "grid unit grid_corners_test\n"
    "grid functional grid_big_functional_test\n"
    "contact unit contact_test\n"
    "contact functional contact_big_functional_test\n"
)
SETUP_FILES = {
    "conanfile.py": "# conan\n",
    "conan.lock": "{}\n",
    "CMakePresets.json": "{}\n",
    "CMakeLists.txt": "project(x)\n",
    "src/fluidity/grid/CMakeLists.txt": "# grid\n",
    "cmake/fluidity_targets.cmake": "# targets\n",
}


def conan_runs(fake) -> list[list[str]]:
    return [command for command in fake.commands if command[:2] == ["conan", "install"]]


def configure_runs(fake) -> list[list[str]]:
    return [command for command in fake.commands if command[:2] == ["cmake", "--preset"]]


def build_runs(fake) -> list[list[str]]:
    return [command for command in fake.commands if command[:3] == ["cmake", "--build", "--preset"]]


@pytest.fixture
def configured(repo):
    """A repository whose debug build folder was configured by a successful run: the files Conan and CMake read, the
    files they leave, the stored hash and the list of test programs."""
    for name, text in SETUP_FILES.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    build_folder = repo / "out" / "build" / DEBUG_PRESET
    (build_folder / "CMakeCache.txt").write_text("# cache\n", encoding="utf-8")
    (build_folder / "test_programs.txt").write_text(PROGRAMS_TEXT, encoding="utf-8")
    release_folder = repo / "out" / "build" / RELEASE_PRESET
    release_folder.mkdir(parents=True, exist_ok=True)
    (release_folder / "test_programs.txt").write_text(PROGRAMS_TEXT, encoding="utf-8")
    toolchain = repo / "out" / "conan" / DEBUG_PRESET / "conan_toolchain.cmake"
    toolchain.parent.mkdir(parents=True)
    toolchain.write_text("# toolchain\n", encoding="utf-8")
    (build_folder / check_commit.CONFIGURE_STATE_FILE).write_text(configure_state_text(repo), encoding="utf-8")
    return repo


def configure_state_text(repo, preset=DEBUG_PRESET, inputs_preset=None):
    """What a passed configure stores: the inputs hash, and the hash of the CMakeCache.txt it left."""
    cache = check_commit.Gate(repo).configure_cache_hash(preset)
    return check_commit.configure_inputs_hash(repo, inputs_preset or preset) + "\n" + cache + "\n"


def quick_cpu(monkeypatch, capsys, repo, fake, *extra):
    return run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick", "--allow-dirty", *extra)


def test_quick_runs_conan_and_configure_when_the_build_folder_has_no_stored_hash(monkeypatch, capsys, repo):
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, repo, fake)
    assert len(conan_runs(fake)) == 1
    assert configure_runs(fake) == [["cmake", "--preset", DEBUG_PRESET]]


def test_a_passed_cpu_step_stores_the_hash_and_the_next_quick_run_skips_conan_and_configure(monkeypatch, capsys, repo):
    for name, text in SETUP_FILES.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    (repo / "out" / "conan" / DEBUG_PRESET).mkdir(parents=True)
    (repo / "out" / "conan" / DEBUG_PRESET / "conan_toolchain.cmake").write_text("#\n", encoding="utf-8")
    (repo / "out" / "build" / DEBUG_PRESET / "CMakeCache.txt").write_text("#\n", encoding="utf-8")
    first = FakeRun()
    run_gate(monkeypatch, capsys, repo, first, "--only", "cpu")
    assert len(conan_runs(first)) == 2 and len(configure_runs(first)) == 2
    second = FakeRun()
    _, lines = quick_cpu(monkeypatch, capsys, repo, second)
    assert conan_runs(second) == [] and configure_runs(second) == []
    assert "NOTE conan and configure: not run (their files are unchanged)" in lines
    assert [["conan", "profile", "detect", "--exist-ok"]] != [c for c in second.commands if c[:1] == ["conan"]]


@pytest.mark.parametrize(
    "name",
    [
        "conanfile.py",
        "conan.lock",
        "CMakePresets.json",
        "CMakeLists.txt",
        "src/fluidity/grid/CMakeLists.txt",
        "cmake/fluidity_targets.cmake",
        "cmake/new_helper.cmake",
        "src/fluidity/base/CMakeLists.txt",
        "CMakeUserPresets.json",
        "pyproject.toml",
        "uv.lock",
    ],
)
def test_a_changed_or_new_file_that_conan_or_configure_reads_runs_both_again(monkeypatch, capsys, configured, name):
    path = configured / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(path.read_text(encoding="utf-8") + "# changed\n" if path.exists() else "# new\n", encoding="utf-8")
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert len(conan_runs(fake)) == 1
    assert configure_runs(fake) == [["cmake", "--preset", DEBUG_PRESET]]


def test_a_touched_but_identical_file_that_conan_reads_does_not_run_them_again(monkeypatch, capsys, configured):
    for name in ("conan.lock", "CMakeLists.txt"):
        path = configured / name
        path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert conan_runs(fake) == [] and configure_runs(fake) == []


def test_a_change_to_a_source_file_does_not_run_conan_or_configure(monkeypatch, capsys, configured):
    (configured / "src" / "fluidity" / "a.h").write_text("// edited\n", encoding="utf-8")
    fake = FakeRun(changed=["src/fluidity/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert conan_runs(fake) == [] and configure_runs(fake) == []


@pytest.mark.parametrize("missing", ["out/build/{preset}/CMakeCache.txt", "out/conan/{preset}/conan_toolchain.cmake"])
def test_a_missing_file_of_the_last_configure_runs_conan_and_configure_again(monkeypatch, capsys, configured, missing):
    (configured / missing.format(preset=DEBUG_PRESET)).unlink()
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert len(conan_runs(fake)) == 1 and len(configure_runs(fake)) == 1


def test_a_changed_cmake_cache_runs_conan_and_configure_again(monkeypatch, capsys, configured):
    (configured / "out" / "build" / DEBUG_PRESET / "CMakeCache.txt").write_text("# a hand-run cmake -D\n", encoding="utf-8")
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert len(conan_runs(fake)) == 1 and len(configure_runs(fake)) == 1


def test_a_state_file_without_the_cache_hash_runs_conan_and_configure_again(monkeypatch, capsys, configured):
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    state.write_text(check_commit.configure_inputs_hash(configured, DEBUG_PRESET) + "\n", encoding="utf-8")
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert len(conan_runs(fake)) == 1 and len(configure_runs(fake)) == 1


def test_the_stored_state_holds_the_hash_of_the_cache_the_configure_left(monkeypatch, capsys, configured):
    class WritesCache(FakeRun):
        def __call__(self, command, **kwargs):
            if command[0] == "cmake" and command[1] == "--preset":
                (configured / "out" / "build" / DEBUG_PRESET / "CMakeCache.txt").write_text("# new\n", encoding="utf-8")
            return super().__call__(command, **kwargs)

    (configured / "conan.lock").write_text("{ }\n", encoding="utf-8")
    quick_cpu(monkeypatch, capsys, configured, WritesCache())
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    assert state.read_text(encoding="utf-8") == configure_state_text(configured)
    assert "# new" in (configured / "out" / "build" / DEBUG_PRESET / "CMakeCache.txt").read_text(encoding="utf-8")
    again = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, again)
    assert configure_runs(again) == []


def test_a_stored_hash_of_another_preset_does_not_count(monkeypatch, capsys, configured):
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    state.write_text(configure_state_text(configured, inputs_preset=RELEASE_PRESET), encoding="utf-8")
    fake = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert len(conan_runs(fake)) == 1


@pytest.mark.parametrize("speed", ["commit", "full"])
def test_commit_and_full_speed_run_conan_and_configure_whatever_is_stored(monkeypatch, capsys, configured, speed):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, configured, fake, "--speed", speed, "--only", "cpu")
    assert len(conan_runs(fake)) == 2 and len(configure_runs(fake)) == 2


def test_quick_with_only_cpu_runs_conan_and_configure_whatever_is_stored(monkeypatch, capsys, configured):
    fake = FakeRun()
    run_gate(monkeypatch, capsys, configured, fake, "--speed", "quick", "--only", "cpu")
    assert len(conan_runs(fake)) == 2 and len(configure_runs(fake)) == 2


@pytest.mark.parametrize("failing", ["conan", "cmake"])
def test_a_failed_conan_or_configure_removes_the_stored_hash(monkeypatch, capsys, configured, failing):
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    (configured / "conan.lock").write_text("{ }\n", encoding="utf-8")
    fake = FakeRun(failing=lambda command: command[0] == failing and command[1] in ("install", "--preset"))
    exit_code, _ = quick_cpu(monkeypatch, capsys, configured, fake)
    assert exit_code == 1
    assert not state.exists()
    again = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, again)
    assert len(conan_runs(again)) == 1


def test_quick_builds_only_the_unit_test_programs_of_the_changed_module(monkeypatch, capsys, configured):
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    _, lines = quick_cpu(monkeypatch, capsys, configured, fake)
    debug_builds = [command for command in build_runs(fake) if command[3] == DEBUG_PRESET]
    assert debug_builds == [["cmake", "--build", "--preset", DEBUG_PRESET, "--target", "grid_corners_test", "grid_test"]]
    assert "NOTE built: 2 test programs" in lines


def test_quick_builds_the_functional_programs_of_a_module_whose_tests_changed(monkeypatch, capsys, configured):
    fake = FakeRun(changed=["tests/grid/a.test.cc", "src/fluidity/contact/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    debug_build, release_build = build_runs(fake)
    assert debug_build[3:] == [DEBUG_PRESET, "--target", "contact_test", "grid_corners_test", "grid_test"]
    assert release_build[3:] == [RELEASE_PRESET, "--target", "grid_big_functional_test"]


class ConfigureWritesPrograms(FakeRun):
    """A FakeRun whose configure writes the list of test programs, as CMake does, and may edit a file while it runs."""

    def __init__(self, programs_text, edit=None, **kwargs):
        super().__init__(**kwargs)
        self._programs_text = programs_text
        self._edit = edit

    def __call__(self, command, **kwargs):
        if command[:2] == ["cmake", "--preset"]:
            listing = Path(kwargs["cwd"]) / "out" / "build" / command[2] / check_commit.TEST_PROGRAMS_FILE
            listing.write_text(self._programs_text, encoding="utf-8")
            if self._edit is not None:
                self._edit()
        return super().__call__(command, **kwargs)


def test_quick_reads_the_list_of_test_programs_after_the_configure_that_rewrites_it(monkeypatch, capsys, configured):
    path = configured / "src" / "fluidity" / "grid" / "CMakeLists.txt"
    path.write_text("fluidity_add_test(grid_new_test)\n", encoding="utf-8")
    fake = ConfigureWritesPrograms(PROGRAMS_TEXT + "grid unit grid_new_test\n", changed=["src/fluidity/grid/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    (build,) = [command for command in build_runs(fake) if command[3] == DEBUG_PRESET]
    assert "grid_new_test" in build


def test_quick_builds_everything_when_a_selected_module_makes_a_program_the_list_lacks(monkeypatch, capsys, configured):
    (configured / "src" / "fluidity" / "grid" / "CMakeLists.txt").write_text(
        "fluidity_add_test(\n  grid_unlisted_test\n  SOURCES a.cc\n)\n", encoding="utf-8"
    )
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    state.write_text(configure_state_text(configured), encoding="utf-8")
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert configure_runs(fake) == []
    assert build_runs(fake) == [["cmake", "--build", "--preset", DEBUG_PRESET]]


def test_a_program_of_an_unselected_module_missing_from_the_list_does_not_widen_the_build(monkeypatch, capsys, configured):
    (configured / "src" / "fluidity" / "contact").mkdir(exist_ok=True)
    (configured / "src" / "fluidity" / "contact" / "CMakeLists.txt").write_text("fluidity_add_test(contact_new_test)\n")
    state = configured / "out" / "build" / DEBUG_PRESET / check_commit.CONFIGURE_STATE_FILE
    state.write_text(configure_state_text(configured), encoding="utf-8")
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert "--target" in build_runs(fake)[0]


def test_the_stored_hash_is_that_of_the_files_before_the_configure_ran(monkeypatch, capsys, configured):
    def edit_the_lockfile():
        (configured / "conan.lock").write_text("{ \"edited\": true }\n", encoding="utf-8")

    (configured / "conan.lock").write_text("{ \"first\": true }\n", encoding="utf-8")
    fake = ConfigureWritesPrograms(PROGRAMS_TEXT, edit=edit_the_lockfile)
    quick_cpu(monkeypatch, capsys, configured, fake)
    again = FakeRun()
    quick_cpu(monkeypatch, capsys, configured, again)
    assert len(conan_runs(again)) == 1


def test_quick_builds_everything_when_a_change_selects_every_module(monkeypatch, capsys, configured):
    fake = FakeRun(changed=["src/fluidity/shared.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert build_runs(fake) == [["cmake", "--build", "--preset", DEBUG_PRESET]]


def test_quick_builds_everything_when_git_cannot_list_the_changes(monkeypatch, capsys, configured):
    fake = FakeRun(failing=lambda command: command[:3] == ["git", "diff", "--name-only"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert build_runs(fake) == [["cmake", "--build", "--preset", DEBUG_PRESET]]


def test_quick_builds_nothing_when_no_module_changed(monkeypatch, capsys, configured):
    fake = FakeRun(changed=["docs/design/x.md"])
    _, lines = quick_cpu(monkeypatch, capsys, configured, fake)
    assert build_runs(fake) == []
    assert "NOTE modules: none" in lines


@pytest.mark.parametrize("programs", [None, "", "grid unit\n", "grid unit grid_test extra\n"])
def test_quick_builds_everything_when_the_program_list_is_missing_or_malformed(
    monkeypatch, capsys, configured, programs
):
    listing = configured / "out" / "build" / DEBUG_PRESET / check_commit.TEST_PROGRAMS_FILE
    if programs is None:
        listing.unlink()
    else:
        listing.write_text(programs, encoding="utf-8")
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    quick_cpu(monkeypatch, capsys, configured, fake)
    assert build_runs(fake) == [["cmake", "--build", "--preset", DEBUG_PRESET]]


def test_quick_with_only_builds_every_program_and_the_release_preset_is_never_narrowed(monkeypatch, capsys, configured):
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    run_gate(monkeypatch, capsys, configured, fake, "--speed", "quick", "--only", "cpu", "--allow-dirty")
    assert build_runs(fake) == [
        ["cmake", "--build", "--preset", DEBUG_PRESET],
        ["cmake", "--build", "--preset", RELEASE_PRESET],
    ]


@pytest.mark.parametrize("speed", ["commit", "full"])
def test_commit_and_full_speed_build_everything(monkeypatch, capsys, configured, speed):
    fake = FakeRun(changed=["src/fluidity/grid/a.h"])
    run_gate(monkeypatch, capsys, configured, fake, "--speed", speed, "--only", "cpu", "--allow-dirty")
    assert all("--target" not in command for command in build_runs(fake))


def test_test_programs_to_build_reads_modules_and_tiers():
    pick = check_commit.test_programs_to_build
    assert pick(PROGRAMS_TEXT, frozenset({"grid"}), frozenset()) == ["grid_corners_test", "grid_test"]
    assert pick(PROGRAMS_TEXT, frozenset({"grid", "base"}), frozenset({"grid"})) == [
        "base_test",
        "grid_big_functional_test",
        "grid_corners_test",
        "grid_test",
    ]
    assert pick(PROGRAMS_TEXT, frozenset({"other"}), frozenset()) == []


TREE_CHANGED = "FAIL tree: changed while the gate ran"


def tree_lines(lines):
    return [line for line in lines if line.startswith("FAIL tree")]


def test_a_file_modified_during_a_step_fails_the_gate_whatever_the_steps_printed(monkeypatch, capsys, repo):
    fake = FakeRun(status=["", " M src/fluidity/a.h\0"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 1
    assert "PASS format" in lines
    assert lines[-1] == f"{TREE_CHANGED} (unstaged or untracked: src/fluidity/a.h)"


def test_a_file_added_during_a_step_fails_the_gate(monkeypatch, capsys, repo):
    fake = FakeRun(status=["", "?? src/fluidity/new.h\0"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "paper")
    assert exit_code == 1
    assert lines[-1] == f"{TREE_CHANGED} (unstaged or untracked: src/fluidity/new.h)"


def test_a_change_of_the_index_during_a_step_fails_the_gate(monkeypatch, capsys, repo):
    fake = FakeRun(trees=["tree-at-start", "tree-later"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 1
    assert lines[-1] == f"{TREE_CHANGED} (the index tree is tree-later, it was tree-at-start)"


def test_a_tree_that_does_not_change_passes_with_no_tree_line(monkeypatch, capsys, repo):
    fake = FakeRun(status="M  src/fluidity/a.h\0")
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "format")
    assert exit_code == 0
    assert tree_lines(lines) == []


def test_a_change_during_a_quick_run_fails_it_with_exit_one(monkeypatch, capsys, repo):
    fake = FakeRun(status=["", " M src/fluidity/a.h\0"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "quick")
    assert exit_code == 1
    assert len(tree_lines(lines)) == 1
    assert "QUICK ONLY: not the commit gate" not in lines


def test_a_change_just_before_the_cuda_container_runs_stops_the_step(monkeypatch, capsys, repo):
    # Calls of `git status`: the start, right before the container, right after it, after the last step.
    fake = FakeRun(status=["", " M src/fluidity/a.h\0"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert len(tree_lines(lines)) == 1
    assert not any(command[:2] == ["docker", "run"] for command in fake.commands)
    assert "PASS cuda" not in lines


def test_a_change_while_the_cuda_container_runs_fails_instead_of_passing(monkeypatch, capsys, repo):
    fake = FakeRun(status=["", "", " M src/fluidity/a.h\0"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 1
    assert any(command[:2] == ["docker", "run"] for command in fake.commands)
    assert len(tree_lines(lines)) == 1
    assert "PASS cuda" not in lines


OVERFLOW_COMPILE_OUTPUT = (
    "error: assertion failed: a block leaves the text area:\n"
    "page 31: equation (4) is 381 pt wide, and the text area is 300 pt\n"
    "page 9: figure 3 is 325 pt wide, and the text area is 300 pt\n"
    "   ┌─ overflow_check.typ:86:4\n"
)


class TypstFailsWith(FakeRun):
    """A FakeRun whose typst compile fails with the given output."""

    def __init__(self, typst_output, **kwargs):
        super().__init__(**kwargs)
        self._typst_output = typst_output

    def __call__(self, command, **kwargs):
        completed = super().__call__(command, **kwargs)
        if command[0] == "typst":
            self.commands.append(list(command))
            return subprocess.CompletedProcess(command, 1, stdout=self._typst_output, stderr=None)
        return completed


def test_a_block_outside_the_text_area_fails_the_paper_step_naming_the_first_one(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(
        monkeypatch, capsys, repo, TypstFailsWith(OVERFLOW_COMPILE_OUTPUT), "--only", "paper"
    )
    assert exit_code == 1
    assert lines == [
        "FAIL paper: page 31: equation (4) is 381 pt wide, and the text area is 300 pt (and 1 more; all are in the log)"
    ]


def test_one_block_outside_the_text_area_is_named_without_a_count(monkeypatch, capsys, repo):
    output = "error: assertion failed: a block leaves the text area:\npage 2: figure 1 is 723 pt tall, and the text area is 672 pt\n"
    exit_code, lines = run_gate(monkeypatch, capsys, repo, TypstFailsWith(output), "--only", "paper")
    assert exit_code == 1
    assert lines == ["FAIL paper: page 2: figure 1 is 723 pt tall, and the text area is 672 pt"]


def test_the_log_of_the_paper_step_keeps_every_block_outside_the_text_area(monkeypatch, capsys, repo):
    run_gate(monkeypatch, capsys, repo, TypstFailsWith(OVERFLOW_COMPILE_OUTPUT), "--only", "paper")
    log = (repo / "out" / "check-commit" / "paper.log").read_text(encoding="utf-8")
    assert "page 31: equation (4)" in log
    assert "page 9: figure 3" in log


def test_another_typst_error_fails_the_paper_step_as_before(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(
        monkeypatch, capsys, repo, TypstFailsWith("error: unknown variable: x\n"), "--only", "paper"
    )
    assert exit_code == 1
    assert len(lines) == 1
    assert lines[0].startswith("FAIL paper: `typst compile docs/method-paper/fluidity-method.typ")


def test_the_overflow_findings_are_read_only_from_whole_lines():
    output = "see page 1: x is 5 pt wide, and the text area is 300 pt\npage 7: table is 454 pt wide, and the text area is 300 pt\n"
    assert check_commit.block_overflow_findings(output) == ["page 7: table is 454 pt wide, and the text area is 300 pt"]


def test_proof_step_is_listed_after_paper(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun())
    assert exit_code == 0
    assert lines.index("PASS proof") == lines.index("PASS paper") + 1


def test_proof_step_builds_checks_and_audits_in_the_proofs_folder(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "proof")
    assert exit_code == 0
    assert lines == ["PASS proof"]
    lake_commands = [command for command in fake.commands if command[0] == "lake"]
    assert lake_commands[0] == ["lake", "build"]
    assert lake_commands[1] == ["lake", "env", "leanchecker", "Fluidity.Merge"]
    assert lake_commands[2] == ["lake", "env", "leanchecker", "Fluidity.PressureEquations"]
    assert lake_commands[3][:3] == ["lake", "env", "lean"]


def test_missing_lake_fails_the_proof_step(monkeypatch, capsys, repo):
    exit_code, lines = run_gate(monkeypatch, capsys, repo, FakeRun(missing_programs=["lake"]), "--only", "proof")
    assert exit_code == 1
    assert lines == ["FAIL proof: lake is not installed"]


def test_failing_leanchecker_fails_the_proof_step(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: "leanchecker" in command)
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "proof")
    assert exit_code == 1
    assert lines[0].startswith("FAIL proof: `lake env leanchecker")


def test_axiom_beyond_the_three_fails_the_proof_audit():
    output = "".join(
        f"'Fluidity.{name}' depends on axioms: [propext, myAxiom]\n" for name in check_commit.PROOF_THEOREMS
    )
    outcome = check_commit.proof_axiom_outcome(output)
    assert not outcome.passed
    assert "myAxiom" in outcome.reason


def test_sorry_axiom_fails_the_proof_audit_without_lake():
    output = "".join(
        f"'Fluidity.{name}' depends on axioms: [propext, sorryAx, Classical.choice, Quot.sound]\n"
        for name in check_commit.PROOF_THEOREMS
    )
    outcome = check_commit.proof_axiom_outcome(output)
    assert not outcome.passed
    assert "sorryAx" in outcome.reason


def test_wrapped_axiom_line_is_read_whole_by_the_proof_audit():
    names = check_commit.PROOF_THEOREMS
    wrapped = "".join(
        f"'Fluidity.{name}' depends on axioms: [propext,\n  Classical.choice,\n  Quot.sound]\n" for name in names
    )
    assert check_commit.proof_axiom_outcome(wrapped).passed
    wrapped_sorry = "".join(
        f"'Fluidity.{name}' depends on axioms: [propext,\n  Classical.choice,\n  sorryAx,\n  Quot.sound]\n"
        for name in names
    )
    outcome = check_commit.proof_axiom_outcome(wrapped_sorry)
    assert not outcome.passed
    assert "sorryAx" in outcome.reason


def test_theorem_without_axiom_line_fails_the_proof_audit():
    outcome = check_commit.proof_axiom_outcome("")
    assert not outcome.passed
    assert "are not printed" in outcome.reason


LEAN_PROJECT_LAKEFILE = 'name = "tiny"\ndefaultTargets = ["Fluidity"]\n\n[[lean_lib]]\nname = "Fluidity"\n'
LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0\n"


def write_tiny_lean_project(repo: Path, first_theorem_proof: str) -> None:
    """A project of a few lines that has the module and the theorem names the proof step looks for."""
    project = repo / "proofs"
    (project / "Fluidity").mkdir(parents=True)
    (project / "lakefile.toml").write_text(LEAN_PROJECT_LAKEFILE, encoding="utf-8")
    (project / "lean-toolchain").write_text(LEAN_TOOLCHAIN, encoding="utf-8")
    (project / "Fluidity.lean").write_text("import Fluidity.Merge\nimport Fluidity.PressureEquations\n", encoding="utf-8")
    (project / "Fluidity" / "Merge.lean").write_text(
        f"theorem Fluidity.merge_preserves_moments_and_bounds_energy : 1 = 1 := {first_theorem_proof}\n"
        "theorem Fluidity.merge_preserves_volume_inventories : 1 = 1 := rfl\n",
        encoding="utf-8",
    )
    pressure_names = [name for name in check_commit.PROOF_THEOREMS if name.startswith("pressure_")]
    (project / "Fluidity" / "PressureEquations.lean").write_text(
        "".join(f"theorem Fluidity.{name} : 1 = 1 := rfl\n" for name in pressure_names),
        encoding="utf-8",
    )


@pytest.mark.skipif(shutil.which("lake") is None, reason="lake is not installed")
def test_sorry_fails_the_proof_step_on_a_real_project(repo):
    write_tiny_lean_project(repo, "sorry")
    outcome = check_commit.Gate(repo).check_proof()
    assert not outcome.passed
    assert "sorryAx" in outcome.reason


@pytest.mark.skipif(shutil.which("lake") is None, reason="lake is not installed")
def test_theorem_without_sorry_passes_the_proof_step_on_a_real_project(repo):
    write_tiny_lean_project(repo, "rfl")
    outcome = check_commit.Gate(repo).check_proof()
    assert outcome.passed, outcome.reason


def write_source(repo: Path, path: str, text: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8")



def test_cuda_preset_is_one_architecture_at_commit_and_gpu_speed_and_four_at_full_speed():
    assert check_commit.cuda_preset("commit") == "linux-release-cuda-one-arch"
    assert check_commit.cuda_preset("gpu") == "linux-release-cuda-one-arch"
    assert check_commit.cuda_preset("full") == "linux-release-cuda"


def test_the_one_architecture_preset_has_its_own_tree_and_the_oldest_architecture():
    presets = json.loads((Path(check_commit.__file__).parent.parent / "CMakePresets.json").read_text(encoding="utf-8"))
    configure = {preset["name"]: preset for preset in presets["configurePresets"]}
    one_arch = configure["linux-release-cuda-one-arch"]
    assert one_arch["inherits"] == "linux-release-cuda"
    assert one_arch["cacheVariables"]["CMAKE_CUDA_ARCHITECTURES"] == "86-real"
    assert "binaryDir" not in one_arch
    assert configure["base"]["binaryDir"] == "${sourceDir}/out/build/${presetName}"
    assert configure["linux-release-cuda"]["cacheVariables"]["CMAKE_CUDA_ARCHITECTURES"].count(";") == 3
    for kind in ("buildPresets", "testPresets"):
        assert "linux-release-cuda-one-arch" in {preset["name"] for preset in presets[kind]}


def container_presets(fake) -> str:
    """The script of the last container run: at full speed the cuda step, after the build-only run that warms the tree."""
    return docker_run_commands(fake)[-1][-1]


def docker_run_commands(fake):
    return [command for command in fake.commands if command[:2] == ["docker", "run"]]


def test_gpu_speed_builds_the_one_architecture_preset(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["src/fluidity/a.cu"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    script = container_presets(fake)
    assert exit_code == 0
    assert "cmake --preset linux-release-cuda-one-arch -B /out/build/linux-release-cuda-one-arch" in script
    assert "cmake --preset linux-release-cuda -B" not in script
    assert "ctest --test-dir /out/build/linux-release-cuda-one-arch " in script


def test_only_cuda_at_commit_speed_builds_the_one_architecture_preset(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["docs/glossary.md"])
    run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert "cmake --preset linux-release-cuda-one-arch -B" in container_presets(fake)


@pytest.mark.parametrize("arguments", [("--speed", "full"), ("--speed", "full", "--only", "cuda")])
def test_full_speed_builds_the_four_architecture_preset_in_its_own_tree(monkeypatch, capsys, repo, arguments):
    fake = FakeRun(changed=["docs/glossary.md"])
    run_gate(monkeypatch, capsys, repo, fake, *arguments)
    script = container_presets(fake)
    assert "cmake --preset linux-release-cuda -B /out/build/linux-release-cuda " in script
    assert "ctest --test-dir /out/build/linux-release-cuda " in script
    assert "--build-folder /out/build/linux-release-cuda --repository /src" in script
    assert "linux-release-cuda-one-arch" not in script


def test_both_speeds_use_the_same_volume_and_image(monkeypatch, capsys, repo):
    commands = []
    for arguments in (("--speed", "gpu"), ("--speed", "full")):
        fake = FakeRun(changed=["src/fluidity/a.cu"])
        run_gate(monkeypatch, capsys, repo, fake, *arguments)
        commands.append(next(command for command in fake.commands if command[:2] == ["docker", "run"]))
    volume = f"{check_commit.cuda_out_volume(repo)}:/out"
    assert all(volume in command and check_commit.CUDA_BUILD_IMAGE in command for command in commands)


def test_full_speed_checks_the_header_alone_files_of_its_own_tree(monkeypatch, capsys, repo):
    fake = FakeRun(
        tracked=["src/fluidity/a.h", "src/fluidity/a.cc"],
        compiled=[header_check_path("src/fluidity/a.h"), "/src/src/fluidity/a.cc"],
    )
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full", "--only", "cuda")
    assert exit_code == 1
    assert lines == ["FAIL cuda: not compiled by the CUDA build: src/fluidity/a.h"]


@pytest.mark.parametrize(
    "path", ["src/fluidity/a.cu", "src/fluidity/a.cuh", "src/fluidity/a_gpu.cc", "tests/pressure/CMakeLists.txt", "AGENTS.md"]
)
def test_commit_speed_defers_cuda_whatever_changed_and_still_passes(monkeypatch, capsys, repo, path):
    write_source(repo, path, "// text\n")
    fake = FakeRun(changed=[path])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake)
    assert exit_code == 0
    assert lines[-1] == DEFERRED_CUDA_LINE
    assert lines[-1].startswith("DEFERRED cuda")
    assert not any(command[0] == "docker" for command in fake.commands)


def test_a_cu_file_still_goes_through_the_format_step_at_commit_speed(monkeypatch, capsys, repo):
    fake = FakeRun(tracked=["src/fluidity/a.h", "src/fluidity/a.cu"], changed=["src/fluidity/a.cu"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "commit", "--only", "format")
    assert exit_code == 0
    assert lines == ["PASS format"]
    clang_format = next(command for command in fake.commands if Path(command[0]).name == "clang-format" and "--dry-run" in command)
    assert "src/fluidity/a.cu" in clang_format


def test_speed_gpu_runs_the_cuda_step_alone_on_the_one_architecture_preset(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["docs/glossary.md"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    script = container_presets(fake)
    assert exit_code == 0
    assert lines == ["PASS cuda"]
    assert "cmake --preset linux-release-cuda-one-arch -B /out/build/linux-release-cuda-one-arch" in script
    assert "cmake --preset linux-release-cuda -B" not in script
    assert not any(Path(command[0]).name in {"clang-format", "ctest"} for command in fake.commands)


def test_speed_gpu_does_not_take_another_step_by_name(monkeypatch, capsys, repo):
    monkeypatch.setattr(check_commit.subprocess, "run", FakeRun())
    with pytest.raises(SystemExit):
        check_commit.main(["--speed", "gpu", "--only", "format"], repo_root=repo)


def test_full_speed_never_skips_cuda(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["docs/glossary.md"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full")
    assert exit_code == 0
    assert lines[-1] == "PASS cuda"
    assert not any(line.startswith("DEFERRED") for line in lines)


def test_only_cuda_runs_for_a_commit_of_documents(monkeypatch, capsys, repo):
    fake = FakeRun(changed=["docs/glossary.md"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cuda")
    assert exit_code == 0
    assert lines == ["PASS cuda"]


def test_a_failure_before_cuda_still_exits_one_when_cuda_is_deferred(monkeypatch, capsys, repo):
    fake = FakeRun(
        changed=["docs/glossary.md"],
        failing=lambda command: command[0] == "clang-format",
    )
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake)
    assert exit_code == 1
    assert lines[-1] == "NOT RUN cuda"


def test_proof_audit_covers_the_merge_and_pressure_modules():
    assert check_commit.PROOF_MODULES == ("Fluidity.Merge", "Fluidity.PressureEquations")
    assert "pressure_equations_positive_semidefinite" in check_commit.PROOF_THEOREMS


def test_the_macos_libcxx_check_finds_a_name_that_ci_lacks_and_names_the_place(monkeypatch, capsys, repo):
    write_source(repo, "tests/pressure/b.test.cc", "#include <numeric>\n\nvoid F() {\n  std::ranges::iota(order, 0U);\n}\n")
    fake = FakeRun(tracked=["src/fluidity/a.h", "tests/pressure/b.test.cc"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 1
    assert lines[0] == (
        f"FAIL cpu {DEBUG_PRESET}: not in CI's macOS libc++ ({check_commit.MACOS_CI_IMAGE}): "
        "std::ranges::iota at tests/pressure/b.test.cc:4"
    )
    assert not any(command[:2] == ["conan", "install"] for command in fake.commands)


def test_the_macos_libcxx_check_passes_a_clean_tree(monkeypatch, capsys, repo):
    write_source(repo, "tests/pressure/b.test.cc", "// std::ranges::iota is not used here\nvoid F() { std::iota(a, b, 0); }\n")
    fake = FakeRun(tracked=["src/fluidity/a.h", "tests/pressure/b.test.cc"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--only", "cpu")
    assert exit_code == 0
    assert f"PASS cpu {DEBUG_PRESET}" in lines


def test_the_macos_libcxx_check_reads_code_and_not_comments():
    text = "// std::ranges::iota\nauto x = 1;  // std::ranges::iota\nstd::ranges::iota(v, 0);\nmy::std::ranges::iota(v);\n"
    assert check_commit.names_missing_from_macos_libcxx(text) == [(3, "std::ranges::iota")]


GIB = 1024**3
FULL_PRESET = check_commit.CUDA_FULL_PRESET
ONE_ARCH_PRESET = check_commit.CUDA_COMMIT_PRESET


@pytest.mark.parametrize(
    ("memory_gib", "four_architectures", "one_architecture"),
    [
        (64, 2, 3),
        (6, 2, 3),
        (5.8, 2, 3),
        (5, 2, 3),
        (4, 1, 2),
        (3, 1, 2),
        (2, 1, 1),
        (0.5, 1, 1),
    ],
)
def test_the_build_jobs_come_from_the_memory_of_the_virtual_machine_with_a_cap_and_a_floor(
    memory_gib, four_architectures, one_architecture
):
    memory_bytes = int(memory_gib * GIB)
    assert check_commit.cuda_build_jobs(FULL_PRESET, memory_bytes) == four_architectures
    assert check_commit.cuda_build_jobs(ONE_ARCH_PRESET, memory_bytes) == one_architecture


@pytest.mark.parametrize("memory_bytes", [None, 0, -1])
def test_the_build_uses_one_job_when_the_memory_is_unknown(memory_bytes):
    assert check_commit.cuda_build_jobs(FULL_PRESET, memory_bytes) == 1
    assert check_commit.cuda_build_jobs(ONE_ARCH_PRESET, memory_bytes) == 1


def test_the_container_builds_the_heavy_files_alone_first_and_then_the_tree_with_the_cap():
    script = check_commit.container_script(FULL_PRESET, 2)
    heavy = " ".join(check_commit.CUDA_HEAVY_OBJECTS)
    heavy_build = f"cmake --build /out/build/{FULL_PRESET} --parallel 1 --target {heavy}"
    tree_build = f"cmake --build /out/build/{FULL_PRESET} --parallel 2\n"
    assert "export CMAKE_BUILD_PARALLEL_LEVEL=2" in script
    assert script.index(heavy_build) < script.index(tree_build)
    assert script.index("cmake --preset") < script.index(heavy_build)
    assert script.index(tree_build) < script.index("ctest --test-dir")


def test_the_first_heavy_file_is_the_distance_to_surface_compile_test_and_it_exists():
    root = Path(check_commit.__file__).parent.parent
    (heavy,) = check_commit.CUDA_HEAVY_OBJECTS
    folder, _, rest = heavy.partition("/CMakeFiles/")
    target, _, object_name = rest.partition(".dir/")
    source = f"{folder}/{object_name.removesuffix('.o')}"
    assert source == "src/fluidity/pressure/distance_to_surface_steps.shared.gpu_compile.test.cu"
    assert (root / source).is_file()
    assert target in (root / folder / "CMakeLists.txt").read_text(encoding="utf-8")


def test_a_build_only_container_script_stops_after_the_build():
    script = check_commit.container_script(FULL_PRESET, 2, build_only=True)
    assert f"cmake --build /out/build/{FULL_PRESET} --parallel 2" in script
    assert "ctest" not in script
    assert "clang-tidy" not in script
    assert check_commit.COMPILED_MARKER not in script


def test_the_cuda_step_passes_the_job_count_of_the_memory_the_machine_has(monkeypatch, capsys, repo):
    fake = FakeRun(vm_memory_bytes=4 * GIB)
    run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    assert "--parallel 2\n" in container_presets(fake)
    assert ["docker", "info", "--format", "{{.MemTotal}}"] in fake.commands


def test_full_speed_builds_the_four_architecture_tree_before_any_test(monkeypatch, capsys, repo):
    fake = FakeRun()
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full")
    assert exit_code == 0
    assert lines[0] == "PASS cuda build"
    first_run, second_run = docker_run_commands(fake)
    assert f"--preset {FULL_PRESET} " in first_run[-1]
    assert "ctest" not in first_run[-1]
    assert "ctest --test-dir" in second_run[-1]
    first_test = next(index for index, command in enumerate(fake.commands) if command[:1] == ["ctest"])
    assert fake.commands.index(first_run) < first_test


def test_full_speed_stops_before_the_tests_when_the_warming_build_fails(monkeypatch, capsys, repo):
    fake = FakeRun(failing=lambda command: command[:2] == ["docker", "run"])
    exit_code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full")
    assert exit_code == 1
    assert lines[0].startswith("FAIL cuda build:")
    assert "NOT RUN format" in lines
    assert not any(command[:1] == ["ctest"] for command in fake.commands)


@pytest.mark.parametrize("arguments", [(), ("--speed", "gpu"), ("--only", "cuda"), ("--speed", "quick")])
def test_no_other_speed_builds_cuda_before_the_tests(monkeypatch, capsys, repo, arguments):
    fake = FakeRun()
    _, lines = run_gate(monkeypatch, capsys, repo, fake, *arguments)
    assert "PASS cuda build" not in lines
    assert len(docker_run_commands(fake)) <= 1


@pytest.mark.parametrize(
    ("exit_code", "text"),
    [
        (137, ""),
        (2, "c++: fatal error: Killed signal terminated program cc1plus"),
        (2, "bash: line 9: 55 Killed  ninja"),
        (1, "nvcc error   : 'cicc' died due to signal 9 (Kill signal)\nninja: build stopped: subcommand failed."),
        (1, "nvcc error   : 'ptxas' died due to signal 9 (Kill signal)"),
    ],
)
def test_a_build_killed_for_lack_of_memory_fails_naming_the_kill_and_the_job_count(
    monkeypatch, capsys, repo, exit_code, text
):
    fake = FakeRun(vm_memory_bytes=6 * GIB, docker_run_exit_code=exit_code, docker_run_text=f"build jobs: 1\nbuild jobs: 2\n{text}\n")
    code, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "full", "--only", "cuda")
    assert code == 1
    assert len(lines) == 1
    assert lines[0].startswith(f"FAIL cuda: out-of-memory kill in the CUDA build of {FULL_PRESET} with 2 build jobs")
    assert "6.0 GiB" in lines[0]


def test_a_kill_during_the_heavy_phase_names_one_job(monkeypatch, capsys, repo):
    fake = FakeRun(docker_run_exit_code=137, docker_run_text="build jobs: 1\n")
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    assert lines[0].startswith(f"FAIL cuda: out-of-memory kill in the CUDA build of {ONE_ARCH_PRESET} with 1 build jobs")


@pytest.mark.parametrize("exit_code", [1, 137])
def test_a_failure_after_the_build_finished_is_not_reported_as_a_memory_kill(monkeypatch, capsys, repo, exit_code):
    text = "build jobs: 1\nbuild jobs: 2\nbuild finished\n[ RUN ] RunOnCall.Fails\nout of memory\nKilled\n"
    fake = FakeRun(docker_run_exit_code=exit_code, docker_run_text=text)
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    assert lines[0].startswith(f"FAIL cuda: `docker run --rm ...` exited with {exit_code}")
    assert "out-of-memory" not in lines[0]


def test_the_container_script_prints_the_finished_marker_after_the_last_build_phase():
    script = check_commit.container_script(ONE_ARCH_PRESET, 3)
    assert script.index("build jobs: 3") < script.index('echo "build finished"') < script.index("ctest")


def test_an_ordinary_compile_failure_is_not_reported_as_a_memory_kill(monkeypatch, capsys, repo):
    fake = FakeRun(docker_run_exit_code=1, docker_run_text="build jobs: 2\nerror: expected a ;\n")
    _, lines = run_gate(monkeypatch, capsys, repo, fake, "--speed", "gpu")
    assert lines[0].startswith("FAIL cuda: `docker run --rm ...` exited with 1")
    assert "out-of-memory" not in lines[0]
