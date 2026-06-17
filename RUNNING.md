# How to Run — AI Research Paper Assistant

Simple step-by-step guide for beginners.

---

## What You Need

- Python 3.10 or newer installed
- A web browser (Chrome, Edge, Firefox)
- A research paper PDF to upload

---

## Step 1: Open the Terminal

**In Cursor (recommended):**
1. Open the project folder in Cursor
2. Go to **Terminal → New Terminal**
3. A panel opens at the bottom — that is your terminal

**On Windows:**
1. Press the **Windows key**
2. Type **PowerShell**
3. Click **Windows PowerShell**

---

## Step 2: Go to the Project Folder

Copy and paste this command, then press **Enter**:

```bash
cd C:\Users\peddi\research-paper-assistant
```

---

## Step 3: Create a Virtual Environment (first time only)

```bash
python -m venv venv
```

---

## Step 4: Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

You should see `(venv)` at the start of the line.

**Mac/Linux:**
```bash
source venv/bin/activate
```

---

## Step 5: Install Dependencies (first time only)

```bash
pip install -r requirements.txt
```

This may take a few minutes. The embedding model (~80MB) downloads on first use.

---

## Step 6: Start the App

```bash
streamlit run app.py
```

Wait until you see:

```text
Local URL: http://localhost:8501
```

---

## Step 7: Open in Browser

Open this link: **http://localhost:8501**

If the browser does not open automatically, copy and paste the URL manually.

---

## Step 8: Use the App

1. In the **sidebar**, click **Upload PDF**
2. Select a research paper PDF
3. Click **Process & Index Papers**
4. Use the tabs:
   - **Paper Summary** — get an overview
   - **Ask Questions** — e.g. "What dataset was used?"
   - **Paper Comparison** — compare multiple papers
   - **Research Gaps** — find future work ideas
   - **Keyword Search** — search for topics like "Transformer"

---

## Streamlit Email Prompt (first time only)

When you run Streamlit for the first time, it may ask for an email.

- **You can skip it** — leave it blank and press Enter
- It is optional and not required for this app

---

## Stop the App

In the terminal, press:

```text
Ctrl + C
```

The browser will show "connection failed" — that is normal. The app is stopped.

---

## Start the App Again

If the terminal is still open and `(venv)` is showing:

```bash
streamlit run app.py
```

If you closed the terminal, run Steps 2, 4, and 6 again.

---

## Troubleshooting

### "Connection failed" in browser
The app is not running. Run `streamlit run app.py` again and keep the terminal open.

### "streamlit is not recognized"
Activate the virtual environment first:
```bash
venv\Scripts\activate
```

### "No module named ..."
Install dependencies:
```bash
pip install -r requirements.txt
```

### App is slow on first run
The embedding model downloads on first use (~80MB). Later runs are faster.

---

## Quick Reference

| Action | Command |
|--------|---------|
| Go to project | `cd C:\Users\peddi\research-paper-assistant` |
| Activate venv | `venv\Scripts\activate` |
| Install packages | `pip install -r requirements.txt` |
| Start app | `streamlit run app.py` |
| Stop app | `Ctrl + C` |
| Open app | http://localhost:8501 |
