# Decisions

1. GitHub setup: `gh` CLI is not installed on this machine. The private repository was already created at `https://github.com/DhruvKithany/NFLDefensivePredictor` and linked as `origin` on branch `main`. Commits will be pushed directly using `git push`.
2. Virtual environment: Created a local Python 3.13 virtual environment at `.venv/` to isolate dependencies without polluting global Python.
3. Kaggle token storage: Configured `KAGGLE_API_TOKEN` in the runtime environment and `~/.kaggle/access_token` outside the repo so no credentials exist inside the workspace.
