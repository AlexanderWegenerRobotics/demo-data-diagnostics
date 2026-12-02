# planning/ — how this folder works

This folder is committed to the repo so it travels with every worktree and machine. It is the shared memory between chats working on this project. Commit and push planning changes like code, and pull before reading when working on another machine.

## Roles

- **Planning chat** (the one that wrote this): owns the project goal, scope, task board, and decisions. Updates `02_plan.md`, `04_tasks.md`, `05_decisions.md`.
- **Implementation chats**: pick a brief from `briefs/`, implement, test, and report back. They may edit the status line of their task in `04_tasks.md` and append to `05_decisions.md` if they had to make a call. They do not change scope.

## Reading order for a new chat

1. `01_context.md` — what the project is, the research questions, the data, the literature. Read fully.
2. `03_conventions.md` — repo layout, results schema, code style. Read fully.
3. `04_tasks.md` — find your task and its status.
4. `briefs/<task-id>.md` — the brief for that task. Everything you need to start should be there; if not, say so instead of guessing.
5. `05_decisions.md` — skim for anything touching your task.

## Rules

- **Git:** each task runs in its own worktree that Alex creates (`git worktree add ../ddd-<task> -b <branch>`). Commit on that branch only. Never checkout another branch, merge, rebase, or push to main; Alex merges. If git refuses something, stop and report instead of forcing.
- **Required output of every task:** `planning/results/<ID>_results.md` (what was done, numbers, corrections to the brief, open questions) plus the row update in `04_tasks.md`.
- **One chat per task ID, started fresh.** Read the results write-ups of the tasks you depend on.

- One task per chat. Finish it, write the result into `results/` per the schema, update the status line, stop.
- Never collect new demos or launch multi-hour training runs unless the brief says so; those are scheduled by the planning chat because they are the critical path.
- When something in a brief turns out to be wrong (a path, an assumption about the data), fix the brief and note it in `05_decisions.md`.
- Code style: no inline code comments. Docstrings only where a function is non-obvious.
