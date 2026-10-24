# Process artifacts

Know them and know when to use them:

| Record | Path | Purpose and contents |
| --- | --- | --- |
| Task | `tasks/YYYY-MM-DD-slug.md` | Always create before substantive implementation or review; track authorized scope, progress, remaining work and outcome. |
| Discovered bug | `discovered-bugs/YYYY-MM-DD--slug.md` | Concrete failure found during implementation or review, even outside task scope; record expected/actual behavior, reproduction or evidence, and impact. |
| Reported bug | `reported-bugs/YYYY-MM-DD-slug.md` | Failure reported by a user or agent; preserve symptoms and context, and track investigation and confirmation status. |
| Known issue | `known-issues/slug.md` | Confirmed failure with an established cause; link its report and record impact, any workaround and resolution status. |
| Note | `notes/YYYY-MM-DD-slug.md` | Durable context, observations or constraints not obvious from code; record sources and implications. |
| Decision | `decisions/YYYY-MM-DD-slug.md` | Accepted choice guiding future work; record the choice, rationale, consequences and any decision it supersedes. |
| Idea | `ideas/slug.md` | Potential improvement outside task scope; state the problem, expected benefit and possible approach. |
| Handoff | `handoffs/YYYY-MM-DD--slug.md` | Work stops unfinished; record current state, completed/remaining work, blockers, relevant paths and exact next actions for another agent. |
| Plan | `plans/YYYY-MM-DD-slug.md` | When requested, propose an implementation: scope, steps, dependencies, risks and acceptance criteria. |
| Review | `reviews/YYYY-MM-DD-slug.md` | When requested, assess a defined target; record findings with evidence, severity, impact and recommended actions. |
| Research | `research/YYYY-MM-DD-slug.md` | Investigate a question; record the question, sources, findings, uncertainties and recommendation. |
| Nightly task | `nightly-tasks/slug.md` | Explicitly requested overnight work; define objective, allowed actions, limits, stopping conditions and outcome. The record does not schedule execution. |
| Prompt | `prompts/slug.md` | Reusable instructions for a recurring activity; define the goal, required inputs, constraints and expected output. |


- Paths are relative to `.process/`. Don't add files directly to it.
- User instructions take precedence.
- Reuse records for continuations. 
- Recording a bug or idea or plan..etc. does not authorize work beyond the active task's scope.
- Keep records brief; include applicable status, scope and next steps. Link related records and cite sources or file/line evidence.
- Omit secrets and large raw output. 
- Label predictions and record unavailable checks honestly.
- Mark tasks & bugs done after completing scope and checks; completed work needs no handoff.
- Keep exact check commands and concise results in tasks. No verification folders or separate stores of logs, snapshots, diffs, hash manifests or fixtures. Required checks still apply.
