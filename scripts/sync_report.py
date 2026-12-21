"""Sync committed report sources with the Overleaf project configured in local Git."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

BASE = "refs/overleaf/report-base"
TIP = "refs/overleaf/report-tip"


def git(*args, data=None, env=None):
    return subprocess.run(["git", *args], input=data, stdout=subprocess.PIPE,
                          check=True, env=env).stdout


def value(*args, **kwargs):
    return git(*args, **kwargs).decode().strip()


def stop(message):
    raise SystemExit(message)


def sources(tree, local=False):
    files = {}
    for entry in git("ls-tree", "-rz", tree).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        name = os.fsdecode(path)
        if local and name in (".gitignore", "main.pdf"):
            continue
        if (not meta.startswith(b"100644 blob ") or name == "main.pdf"
                or any(p.startswith(".") or p == "build" for p in name.split("/"))):
            stop(f"Review unsupported report path or mode: {name!r}")
        files[name] = meta
    if "main.tex" not in files:
        stop("Missing main.tex. Check the project and branch.")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "init", "pull", "push"], default="status", nargs="?")
    action = parser.parse_args().action
    os.chdir(Path(__file__).resolve().parents[1])
    branch = value("config", "--local", "--get", "report.branch")
    url = value("config", "--local", "--get", "report.url")
    if value("branch", "--show-current") != branch:
        stop(f"Switch to {branch} before syncing.")
    if git("status", "--porcelain", "--untracked-files=all", "--", "report"):
        stop("Commit or stash pending report edits first.")
    git("fetch", "--no-tags", "--no-write-fetch-head", url, "+HEAD:" + TIP)
    tip = value("rev-parse", TIP)
    local = sources("HEAD:report", local=True)
    remote = sources(tip)
    base = value("for-each-ref", "--format=%(objectname)", BASE)
    if local == remote:
        if action == "init" or base and action != "status":
            git("update-ref", BASE, tip, base)
        print("Sources match.", "Run init to record the baseline." if not base and action != "init" else "")
        return
    if not base:
        stop("No shared baseline. Compare HEAD:report and refs/overleaf/report-tip before initializing.")
    old = sources(base)
    for label, files in [("Local branch", local), ("Overleaf", remote)]:
        for path in sorted(old.keys() | files.keys()):
            if old.get(path) != files.get(path):
                print(label, repr(path))
    if local != old and remote != old:
        stop("Both sides changed. Reconcile manually before syncing. No files changed.")
    needed = "pull" if remote != old else "push"
    if action == "status":
        print("Next action:", needed)
        return
    if action != needed:
        stop(f"Use {needed} to avoid overwriting changes.")
    if action == "pull":
        patch = git("diff", "--binary", "--no-renames", "--no-ext-diff", "--no-textconv", base, tip)
        git("apply", "--index", "--directory=report", data=patch)
        print("Staged report changes. Review, rebuild the PDF, commit, then run init and push to GitHub.")
        # Keep the previous baseline until the user accepts the staged changes.
        return
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("read-tree", "HEAD:report", env=env)
        git("update-index", "--force-remove", "--", ".gitignore", "main.pdf", env=env)
        tree = value("write-tree", env=env)
    if sources(tree) != local:
        stop("Unexpected outgoing tree.")
    commit = value("commit-tree", tree, "-p", tip, "-m", "Sync report from " + value("rev-parse", "HEAD"))
    head = value("ls-remote", "--symref", url, "HEAD").splitlines()[0]
    if not head.startswith("ref: refs/heads/"):
        stop("Cannot determine the Overleaf branch.")
    git("push", "--no-follow-tags", url, commit + ":" + head.split()[1])
    git("update-ref", BASE, commit, base)
    print("Pushed report sources to Overleaf.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        stop(f"Git {error.cmd[1]} failed. Check the message above and the local report configuration.")
