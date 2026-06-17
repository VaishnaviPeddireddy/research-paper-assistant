# Upload to GitHub

Follow these steps to publish this project to your GitHub account:
[VaishnaviPeddireddy](https://github.com/VaishnaviPeddireddy)

---

## Step 1: Create the Repository on GitHub

1. Go to: **https://github.com/new**
2. Set **Repository name** to: `research-paper-assistant`
3. Set **Description** (optional):
   ```
   AI-powered research assistant for PDF upload, summarization, Q&A, and paper comparison using local embeddings and ChromaDB.
   ```
4. Choose **Public**
5. **Do NOT** check "Add a README" (we already have one)
6. Click **Create repository**

---

## Step 2: Log in to GitHub from Terminal (one time only)

Open terminal in the project folder and run:

```bash
gh auth login
```

Choose:
- **GitHub.com**
- **HTTPS**
- **Login with a web browser** (easiest)

Follow the prompts in the browser to sign in.

---

## Step 3: Push the Code

In the terminal:

```bash
cd C:\Users\peddi\research-paper-assistant
git push -u origin main
```

---

## Alternative: Push Without GitHub CLI

If you prefer not to use `gh`, after creating the repo on GitHub (Step 1), run:

```bash
cd C:\Users\peddi\research-paper-assistant
git push -u origin main
```

GitHub will ask for your username and a **Personal Access Token** (not your password).

To create a token:
1. Go to **https://github.com/settings/tokens**
2. Click **Generate new token (classic)**
3. Check **repo** scope
4. Copy the token and use it as your password when pushing

---

## After Upload

Your project will be live at:

**https://github.com/VaishnaviPeddireddy/research-paper-assistant**

---

## Files Included

| File | Purpose |
|------|---------|
| `app.py` | Streamlit dashboard |
| `RUNNING.md` | Beginner running instructions |
| `README.md` | Project overview |
| `requirements.txt` | Python dependencies |
| `src/` | Core Python modules |

**Not uploaded** (excluded by `.gitignore`):
- `venv/` — virtual environment (too large)
- `chroma_db/` data — generated at runtime
- Uploaded PDFs in `papers/`
