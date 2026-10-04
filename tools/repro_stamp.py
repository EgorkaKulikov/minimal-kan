#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""repro_stamp.py — штамп воспроизводимости окружения для отчёта эксперимента.

Инструмент собирает машинно-проверяемый снимок окружения, в котором получен
численный результат: коммит кода с флагом чистоты рабочего дерева, версии
интерпретатора и библиотек, платформу и число ядер, переменные числа потоков
BLAS, sha256 файлов результатов. Снимок вставляется в раздел
«Фиксация окружения» отчёта (`templates/experiment-report.md`): позиции
таблицы повторяют шаблон дословно.

Собираемые поля делятся на две группы с разной доказательной силой:

* ИЗМЕРЕНИЯ — снимаются скриптом с работающей машины: `timestamp_utc`,
  git HEAD / ветка / `dirty`, `python`, `packages`, `java`, `platform`,
  `blas_threads`, `files` (sha256, размер);
* ДЕКЛАРАЦИИ АВТОРА — `--seeds` и `--command` записываются как есть, без
  проверки: скрипт не знает, какие seeds и какая команда реально
  использовались. Их согласованность с front-matter заметок о
  воспроизводимости проверяет `tools/check_ml_experiment.py`, а не этот
  инструмент.

Штамп фиксирует, ГДЕ и ЧЕМ получен результат; он не подтверждает
правильность самого результата — это предмет независимой валидации
(`rules/numerical-validation-rules.md`).

Использование:
    python3 tools/repro_stamp.py [--repo PATH] [--extra-repo NAME=PATH ...]
                                 [--packages a,b,c] [--java]
                                 [--files F ...] [--seeds S] [--command "..."]
                                 [--json] [--quiet] [--out FILE]

    --repo PATH        корень репозитория проекта; по умолчанию —
                       `git rev-parse --show-toplevel` от текущего каталога;
    --extra-repo N=P   дополнительный репозиторий (например, внешний код
                       численного метода); флаг можно повторять;
    --packages a,b,c   имена дистрибутивов Python; версия берётся из
                       importlib.metadata, модуль стандартной библиотеки
                       помечается `builtin`, отсутствующий — `not installed`;
    --java             дополнительно снять `java -version` (обязателен: нет —
                       `unavailable`, штамп частичный) и `kotlinc -version`
                       (опционален: отсутствие в PATH записывается как `not found`
                       и на код возврата не влияет);
    --files F ...      файлы результатов: sha256, размер, относительный путь;
                       несуществующий файл — ошибка (штамп без файла бесполезен);
    --seeds S          декларация seeds (строка, как есть);
    --command "..."    декларация команды запуска (строка, как есть);
    --json             полный словарь JSON вместо Markdown;
    --quiet            ничего не печатать (только код возврата; `--out`
                       при этом записывается);
    --out FILE         записать вывод в файл вместо stdout.

Коды возврата:
    0 — штамп собран полностью;
    1 — ошибка аргументов, несуществующий файл в `--files`, ошибка записи `--out`;
    2 — частичный сбор: git или java (при `--java`) недоступны — штамп
        выдан, недоступные поля помечены `unavailable` с указанием причины;
        отсутствие kotlinc штамп частичным не делает.

Скрипт работает только на стандартной библиотеке Python 3.10+ и не требует
pip-зависимостей (см. tools/README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

# --- Коды возврата ----------------------------------------------------------
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PARTIAL = 2

# --- Константы --------------------------------------------------------------
BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Заголовок и позиции таблицы — дословно из templates/experiment-report.md
# §«Фиксация окружения»; при изменении шаблона менять синхронно.
TABLE_HEADER = ("| Позиция | Значение |", "|---|---|")
ROW_LIBS = "Версии библиотек"
ROW_SEED = "Seed"
ROW_GIT = "git SHA"
ROW_CPU = "Архитектура CPU"
ROW_BLAS = "Число потоков BLAS"

UNSET = "unset"
NOT_INSTALLED = "not installed"
NOT_FOUND = "not found"
BUILTIN = "builtin"
UNAVAILABLE = "unavailable"

# Инструменты `--java`, недоступность которых делает штамп частичным;
# kotlinc в список не входит — он опционален.
JAVA_REQUIRED_TOOLS = ("java",)

# kotlinc поднимает JVM; таймаут в секундах.
SUBPROCESS_TIMEOUT = 60


class StampError(Exception):
    """Ошибка, делающая штамп бесполезным (код возврата 1)."""


# --- Внешние команды --------------------------------------------------------
def _run(cmd: list[str], cwd: str | None = None,
         timeout: int = SUBPROCESS_TIMEOUT) -> tuple[int, str, str]:
    """Запуск команды; возвращает (код, stdout, stderr) без концевых пробелов.

    Поднимает OSError / subprocess.TimeoutExpired — вызывающий решает,
    считать ли это `unavailable`.
    """
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _git(path: str, *args: str) -> tuple[int, str, str]:
    return _run(["git", "-C", path, *args])


# --- git --------------------------------------------------------------------
def default_repo_root() -> str:
    """Корень git-репозитория от cwd; при неудаче — сам cwd (git-сбор тогда
    пометит его `unavailable`)."""
    cwd = os.getcwd()
    if shutil.which("git") is None:
        return cwd
    try:
        rc, out, _ = _git(cwd, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.TimeoutExpired):
        return cwd
    return out if rc == 0 and out else cwd


def collect_git(path: str) -> dict:
    """HEAD (полный и короткий), ветка, флаг `dirty` по `status --porcelain`.

    Любая невозможность снять данные — поле `unavailable` с причиной;
    исключения наружу не выходят.
    """
    info: dict = {"path": os.path.abspath(path)}
    if shutil.which("git") is None:
        info[UNAVAILABLE] = "git не найден в PATH"
        return info
    if not os.path.isdir(path):
        info[UNAVAILABLE] = f"каталог не существует: {path}"
        return info
    try:
        rc, out, err = _git(path, "rev-parse", "--show-toplevel")
        if rc != 0:
            info[UNAVAILABLE] = f"не git-репозиторий: {err or path}"
            return info
        info["toplevel"] = out
        info["name"] = os.path.basename(out.rstrip(os.sep)) or out

        rc, head, err = _git(path, "rev-parse", "HEAD")
        if rc != 0:
            info[UNAVAILABLE] = f"нет HEAD (репозиторий без коммитов?): {err}"
            return info
        info["head"] = head
        rc, short, _ = _git(path, "rev-parse", "--short", "HEAD")
        info["head_short"] = short if rc == 0 and short else head[:7]

        rc, branch, _ = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
        # detached HEAD даёт литерал "HEAD" — так и записываем.
        info["branch"] = branch if rc == 0 and branch else UNAVAILABLE

        rc, status, err = _git(path, "status", "--porcelain")
        if rc != 0:
            info["dirty"] = UNAVAILABLE
            info["status_error"] = err
        else:
            changed = [ln for ln in status.splitlines() if ln.strip()]
            info["dirty"] = bool(changed)
            info["changed_paths"] = len(changed)
    except (OSError, subprocess.TimeoutExpired) as exc:
        info[UNAVAILABLE] = f"git не запустился: {exc}"
    return info


def parse_extra_repos(items: list[str]) -> dict[str, str]:
    repos: dict[str, str] = {}
    for item in items:
        name, sep, path = item.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name or not path:
            raise StampError(f"--extra-repo ожидает NAME=PATH, получено: {item!r}")
        if name in repos:
            raise StampError(f"--extra-repo: имя повторяется: {name}")
        repos[name] = path
    return repos


# --- Python и пакеты --------------------------------------------------------
def collect_python() -> dict:
    return {
        "version": sys.version,
        "version_short": platform.python_version(),
        "executable": sys.executable,
        "implementation": platform.python_implementation(),
    }


def parse_packages(spec: str | None) -> list[str]:
    if not spec:
        return []
    return [p.strip() for p in spec.split(",") if p.strip()]


def collect_packages(names: list[str]) -> dict[str, str]:
    """Версия дистрибутива через importlib.metadata; модуль стандартной
    библиотеки — `builtin`; иначе `not installed`."""
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    result: dict[str, str] = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
            continue
        except importlib.metadata.PackageNotFoundError:
            pass
        top = name.split(".")[0]
        if top in stdlib or top in sys.builtin_module_names:
            result[name] = BUILTIN
        else:
            result[name] = NOT_INSTALLED
    return result


# --- Java / Kotlin ----------------------------------------------------------
def _tool_version(exe: str, *args: str, optional: bool = False) -> str:
    """Первая непустая строка версии (`java -version` пишет в stderr);
    отсутствие в PATH или сбой — строка, начинающаяся с `unavailable`.
    Для опционального инструмента отсутствие в PATH — `not found`."""
    if shutil.which(exe) is None:
        marker = NOT_FOUND if optional else UNAVAILABLE
        return f"{marker}: {exe} не найден в PATH"
    try:
        rc, out, err = _run([exe, *args])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{UNAVAILABLE}: {exe} не запустился: {exc}"
    text = "\n".join(s for s in (err, out) if s)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if rc != 0 or not lines:
        return f"{UNAVAILABLE}: {exe} завершился с кодом {rc}"
    return lines[0]


def collect_java() -> dict[str, str]:
    """`java` обязателен (влияет на `partial`), `kotlinc` опционален."""
    return {
        "java": _tool_version("java", "-version"),
        "kotlinc": _tool_version("kotlinc", "-version", optional=True),
    }


# --- Платформа и BLAS -------------------------------------------------------
def collect_platform() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or UNAVAILABLE,
        "cpu_count": os.cpu_count(),
    }


def collect_blas_threads() -> dict[str, str]:
    return {var: os.environ.get(var, UNSET) for var in BLAS_THREAD_VARS}


# --- Файлы результатов ---------------------------------------------------------
def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(paths: list[str], base: str) -> list[dict]:
    """sha256, размер и путь относительно `base` (если файл вне `base` —
    абсолютный). Отсутствующий файл — StampError."""
    base_abs = os.path.abspath(base)
    entries: list[dict] = []
    for p in paths:
        if not os.path.isfile(p):
            raise StampError(f"файл результатов не найден: {p}")
        p_abs = os.path.abspath(p)
        try:
            rel = os.path.relpath(p_abs, base_abs)
        except ValueError:  # разные диски на Windows
            rel = p_abs
        if rel.startswith(os.pardir):
            rel = p_abs
        try:
            entries.append({
                "path": rel.replace(os.sep, "/"),
                "size": os.path.getsize(p_abs),
                "sha256": sha256_of(p_abs),
            })
        except OSError as exc:
            raise StampError(f"не удалось прочитать {p}: {exc}") from exc
    return entries


# --- Сборка штампа ------------------------------------------------------------
def build_stamp(repo: str, extra_repos: dict[str, str], packages: list[str],
                want_java: bool, files: list[str], seeds: str | None,
                command: str | None) -> dict:
    stamp: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": collect_git(repo),
        "extra_repos": {name: collect_git(path)
                        for name, path in extra_repos.items()},
        "python": collect_python(),
        "packages": collect_packages(packages),
        "java": collect_java() if want_java else None,
        "platform": collect_platform(),
        "blas_threads": collect_blas_threads(),
        "files": collect_files(files, repo),
        # Декларации автора, не измерения (см. докстринг).
        "seeds": seeds,
        "command": command,
    }
    stamp["partial"] = is_partial(stamp)
    return stamp


def is_partial(stamp: dict) -> bool:
    """True, если хотя бы одно обязательное измерение (git, java) помечено
    `unavailable`; состояние опционального kotlinc не учитывается."""
    repos = [stamp["repo"], *stamp["extra_repos"].values()]
    if any(UNAVAILABLE in r or r.get("dirty") == UNAVAILABLE for r in repos):
        return True
    java = stamp.get("java")
    if java and any(java.get(tool, "").startswith(UNAVAILABLE)
                    for tool in JAVA_REQUIRED_TOOLS):
        return True
    return False


# --- Markdown ---------------------------------------------------------------
def _fmt_repo(label: str | None, info: dict) -> str:
    name = label or info.get("name") or os.path.basename(info["path"])
    if UNAVAILABLE in info:
        return f"{name}: {UNAVAILABLE} ({info[UNAVAILABLE]})"
    branch = info.get("branch", UNAVAILABLE)
    dirty = info.get("dirty")
    if dirty is True:
        tree = f"dirty, {info.get('changed_paths', '?')} paths"
    elif dirty is False:
        tree = "clean"
    else:
        tree = f"dirty={UNAVAILABLE}"
    return f"{name}: {info['head_short']} ({info['head']}; {branch}; {tree})"


def _cell(text: str) -> str:
    """Экранирование вертикальной черты и переносов в ячейке Markdown-таблицы."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(stamp: dict) -> str:
    py = stamp["python"]
    libs = [f"{py['implementation']} {py['version_short']}"]
    libs += [f"{name} {ver}" for name, ver in stamp["packages"].items()]
    if stamp.get("java"):
        libs += [f"{k}: {v}" for k, v in stamp["java"].items()]

    seeds = stamp.get("seeds")
    seed_cell = seeds if seeds else "не указан (`--seeds`)"

    repos = [_fmt_repo(None, stamp["repo"])]
    repos += [_fmt_repo(name, info)
              for name, info in stamp["extra_repos"].items()]

    pl = stamp["platform"]
    cpu = f"{pl['machine']}; {pl['platform']}; ядер: {pl['cpu_count']}"
    if pl["processor"] != UNAVAILABLE and pl["processor"] != pl["machine"]:
        cpu = f"{pl['machine']} ({pl['processor']}); {pl['platform']}; ядер: {pl['cpu_count']}"

    blas = "; ".join(f"{k}={v}" for k, v in stamp["blas_threads"].items())

    lines = [
        *TABLE_HEADER,
        f"| {ROW_LIBS} | {_cell('; '.join(libs))} |",
        f"| {ROW_SEED} | {_cell(seed_cell)} |",
        f"| {ROW_GIT} | {_cell('; '.join(repos))} |",
        f"| {ROW_CPU} | {_cell(cpu)} |",
        f"| {ROW_BLAS} | {_cell(blas)} |",
        "",
    ]

    if stamp["files"]:
        lines += [
            "sha256 файлов результатов:",
            "",
            "| Файл | Байт | sha256 |",
            "|---|---|---|",
        ]
        lines += [f"| `{_cell(f['path'])}` | {f['size']} | `{f['sha256']}` |"
                  for f in stamp["files"]]
        lines.append("")
    else:
        lines += ["sha256 файлов результатов: не запрошены (`--files`).", ""]

    command = stamp.get("command")
    lines.append(f"- timestamp_utc: {stamp['timestamp_utc']}")
    lines.append("- Команда запуска (декларация автора): "
                 + (f"`{command}`" if command else "не указана (`--command`)"))
    if stamp["partial"]:
        lines.append("- Штамп частичный: есть поля `unavailable` (код возврата 2).")
    return "\n".join(lines) + "\n"


# --- CLI --------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Штамп воспроизводимости окружения: git HEAD и чистота дерева, версии "
            "языка и библиотек, платформа, потоки BLAS, sha256 файлов результатов."
        ),
    )
    parser.add_argument("--repo", default=None,
                        help="корень репозитория проекта (по умолчанию — "
                             "git rev-parse --show-toplevel от cwd)")
    parser.add_argument("--extra-repo", action="append", default=[],
                        metavar="NAME=PATH",
                        help="дополнительный репозиторий; можно повторять")
    parser.add_argument("--packages", default=None,
                        help="имена Python-дистрибутивов через запятую")
    parser.add_argument("--java", action="store_true",
                        help="снять java -version (обязателен) и kotlinc -version "
                             "(опционален: отсутствие — not found, не код 2)")
    parser.add_argument("--files", nargs="*", default=[], metavar="F",
                        help="файлы результатов для sha256")
    parser.add_argument("--seeds", default=None,
                        help="декларация seeds (записывается как есть)")
    parser.add_argument("--command", default=None,
                        help="декларация команды запуска (записывается как есть)")
    parser.add_argument("--json", action="store_true",
                        help="машиночитаемый вывод JSON")
    parser.add_argument("--quiet", action="store_true",
                        help="не печатать в stdout (--out при этом записывается)")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="записать вывод в файл вместо stdout")
    args = parser.parse_args(argv)

    def fail(msg: str) -> int:
        if not args.quiet:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_ERROR

    repo = args.repo if args.repo is not None else default_repo_root()
    try:
        extra = parse_extra_repos(args.extra_repo)
        stamp = build_stamp(
            repo=repo,
            extra_repos=extra,
            packages=parse_packages(args.packages),
            want_java=args.java,
            files=args.files,
            seeds=args.seeds,
            command=args.command,
        )
    except StampError as exc:
        return fail(str(exc))

    if args.json:
        text = json.dumps(stamp, ensure_ascii=False, indent=2) + "\n"
    else:
        text = render_markdown(stamp)

    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as exc:
            return fail(f"не удалось записать {args.out}: {exc}")
    elif not args.quiet:
        sys.stdout.write(text)

    return EXIT_PARTIAL if stamp["partial"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
