# SETUP — from a blank laptop to a running demo

Written for Windows first (most common), with macOS/Linux notes where they differ.
Follow in order. Don't skip ahead to a later step because it looks more interesting —
step 5 depends on step 2 working.

Total time: about 2 hours for the first five phases, then however long your data takes.

---

## Phase 0 — Install four programs

You have nothing installed. Here is everything you need, and nothing else.

### 0.1 VS Code (your code editor)

1. Go to https://code.visualstudio.com
2. Click the big blue **Download for Windows**.
3. Run the installer. Accept the defaults.
4. On the "Select Additional Tasks" screen, tick **"Add to PATH"** and
   **"Open with Code"** (right-click menu). These save time later.

**Check it worked:** press `Windows key`, type `code`, press Enter. A window opens.

### 0.2 Python 3.11 or 3.12

Do **not** install 3.13 — some packages lag behind it.

1. Go to https://www.python.org/downloads/
2. Download **Python 3.12.x** for Windows.
3. Run the installer.
4. **Critical:** on the first screen, tick **"Add python.exe to PATH"** at the
   bottom. If you miss this, nothing else works and the error messages are confusing.
5. Click **Install Now**.

**Check it worked.** Open a *new* terminal (PowerShell) and type:

```powershell
python --version
```

You should see `Python 3.12.x`. If you see "not recognized", the PATH box was
missed — re-run the installer, choose **Modify**, and tick it.

### 0.3 Node.js (needed for React)

1. Go to https://nodejs.org
2. Download the **LTS** version (currently 20.x or 22.x).
3. Run the installer, accept defaults.

**Check it worked:**

```powershell
node --version
npm --version
```

Two version numbers should appear.

### 0.4 Git (optional but recommended)

Only needed if you want to put the project on GitHub. Skip if you're short on time.

1. https://git-scm.com/downloads
2. Install with defaults.

### macOS / Linux notes

- **macOS:** install Python from python.org the same way. Node from nodejs.org.
  If `python3 --version` works but `python` doesn't, use `python3` and `pip3`
  everywhere below.
- **Linux (Ubuntu/Debian):** `sudo apt install python3 python3-venv python3-pip nodejs npm`

**Restart your computer** after installing these. It saves an hour of
"why doesn't the terminal see it" debugging.

---

## Phase 1 — Get the project onto your computer

You have the files in a workspace. Download them as a ZIP:

1. In this chat, use the **download source** option.
2. Save the ZIP to your Desktop.
3. Right-click the ZIP → **Extract All** → extract to `C:\Users\<you>\Desktop\project`.
4. **Do not run anything from inside the ZIP.** Windows shows a fake folder;
   files appear to exist but tools can't write to them.

### Open it in VS Code

1. Open VS Code.
2. **File → Open Folder** → pick the `project` folder.
3. You should see folders: `src`, `backend`, `frontend`, `docs`.

### Open a terminal inside VS Code

**Terminal → New Terminal**. A panel appears at the bottom, already inside your
project folder. Use this terminal for everything below.

Confirm you're in the right place:

```powershell
dir
```

You should see `backend`, `frontend`, `src`.

---

## Phase 2 — Test the code with no data and no internet

This step exists so that when something breaks later, you know whether the bug
is in the code or in your data.

```powershell
python -m venv .venv
```

That creates a private Python environment. Now activate it:

```powershell
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

Your prompt gains a `(.venv)` prefix. That prefix is how you know it worked.

Install the modelling dependencies:

```powershell
pip install numpy pandas scikit-learn matplotlib
```

Run the self-test:

```powershell
python -m src.selftest
```

**Expected result:** `[PASS] synthetic pipeline ran end to end for ct and cxr`

It takes about 20 seconds. If you see `[PASS]`, your Python works and the
project code works. If you see an error, the problem is the install, not the code.

> Skip installing `torch` for now. It's 500MB and only needed in Phase 6.

---

## Phase 3 — Create your database (Supabase)

You need a free account. No credit card.

1. Go to https://supabase.com → **Start your project** → sign in with GitHub or email.
2. **New project**.
   - Name: `lung-assistant`
   - Database password: click **Generate** and save it in a text file. You
     won't need it for this project, but you'll want it later.
   - Region: pick the one nearest you.
3. Wait ~2 minutes while it provisions.

### Create the tables

1. In the left sidebar, click **SQL Editor**.
2. Click **New query**.
3. Open `backend/sql/schema.sql` in VS Code, select all (`Ctrl+A`), copy.
4. Paste into the Supabase SQL editor.
5. Click **Run** (or press `Ctrl+Enter`).

**Expected:** "Success. No rows returned." If you see a red error, read it —
usually it's the `vector` extension. Go to **Database → Extensions**, search
`vector`, enable it, and re-run.

### Create the file storage bucket

1. Sidebar → **Storage** → **New bucket**.
2. Name it exactly: `scans`
3. **Leave "Public bucket" OFF.** This is important — CT scans are private.
4. Save.

### Copy your three keys

Sidebar → **Project Settings** (gear icon) → **API**. You need:

| What to copy | Looks like |
|---|---|
| Project URL | `https://abcdefgh.supabase.co` |
| `anon` `public` key | a long string starting `eyJ...` |
| `service_role` `secret` key | a long string starting `eyJ...` |

Click the eye icon to reveal, then copy.

**Warning, and this is the one that matters:** the `service_role` key ignores
every security rule. It must stay on your computer, in a file that never goes
to GitHub. Never paste it into React, never into a screenshot, never into a chat.

---

## Phase 4 — Put the keys in the right files

### Backend

1. In VS Code's file list, open `backend/.env.example`.
2. **File → Save As** → name it exactly `.env` (no `.example`). Same folder.
3. Fill in the values:

```
FLASK_SECRET_KEY=any-long-random-text-you-make-up
ALLOWED_ORIGINS=http://localhost:5173
SUPABASE_URL=https://abcdefgh.supabase.co
SUPABASE_ANON_KEY=eyJ...your anon key...
SUPABASE_SERVICE_ROLE_KEY=eyJ...your service role key...
GEMINI_API_KEY=leave-blank-for-now
MODEL_PATH=
TRUST_PATH=
TRUST_Q=0.05
SCAN_BUCKET=scans
```

Nothing in quotes. No spaces around `=`.

### Frontend

1. Open `frontend/.env.example`.
2. Save As → `.env` in the same folder.
3. Fill in:

```
VITE_API_BASE=http://localhost:5000/api
VITE_SUPABASE_URL=https://abcdefgh.supabase.co
VITE_SUPABASE_ANON_KEY=eyJ...your anon key...
```

Only two keys here. If you ever find yourself typing the service role key
into this file, stop.

---

## Phase 5 — Start both halves and log in

You need **two terminals**. In VS Code: **Terminal → New Terminal**, then click
the **split** icon (two panels) so both are visible.

### Terminal 1 — backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m tests.smoke
```

**Expected:** 18 lines of `PASS` and `[PASS] backend smoke test`.

Now start it:

```powershell
python run.py
```

Leave this terminal running. It prints a URL: `http://127.0.0.1:5000`.

### Terminal 2 — frontend

```powershell
cd frontend
npm install
npm run dev
```

Wait for `Local: http://localhost:5173`. `npm install` takes a minute the first time.

### Check it works

1. Open http://localhost:5173 in your browser.
2. Click **New here?** → enter an email and a password (6+ characters) → **Create account**.
3. Supabase emails you a confirmation link by default. Click it.
4. Sign in.
5. You should see two panels: **CT scan check** and **Ask a health question**.

If the page loads but sign-in fails, open the browser console (`F12`) and read
the error. A common one is `Invalid API key` — that means a key was copied
with a trailing space.

### Make yourself admin (optional, do it now)

In Terminal 1 (stop the server with `Ctrl+C` first):

```powershell
cd backend
.venv\Scripts\activate
python seed_admin.py your@email.com
```

Then start the server again, and **sign out and back in** in the browser.
The role is stored in the token, so it only appears on a fresh login.

---

## Phase 6 — Train on your own scans

Back in the root terminal (activate `.venv` again if needed).

### 6.1 Organise your files

The scripts read labels from folder names. Arrange them like this:

```
project/
  data/
    ct/
      malignant/     <- put malignant CT files here
      benign/        <- put benign CT files here
    cxr/
      malignant/
      benign/
```

If your labels are already in a spreadsheet instead, skip to 6.3.

### 6.2 Build the manifest

```powershell
python -m src.manifest --root data/ct --modality ct --out manifests/ct.csv
python -m src.manifest --root data/cxr --modality cxr --out manifests/cxr.csv
```

**Read the output carefully.** It prints counts and warnings. Two things to look for:

- `patient_key_source=filename_guess` — the script guessed which scans belong
  to the same patient. Verify a few by hand, because a wrong guess invalidates
  your results.
- `[fatal] only one class found` — the folder names didn't match what it expects.
  Use the `--labels` option in section 6.3.

**This is the step where you decide whether your numbers are real.** Do not rush it.

### 6.3 If your labels are in a CSV

```powershell
python -m src.manifest --root data/ct --modality ct --labels data/my_labels.csv --out manifests/ct.csv
```

Your CSV needs columns `path,label` (and `patient_id` if you have it).

### 6.4 Split by patient

```powershell
python -m src.splits --manifest manifests/ct.csv --out manifests/ct.csv
```

**Expected:** `patients in more than one split: 0`

If that number is not zero, stop and fix it. Two images from one patient in
both training and test is how student projects get fake 99% accuracy.

### 6.5 Extract features (needs torch)

```powershell
pip install torch torchvision
python -m src.features --manifest manifests/ct.csv --out cache/ct
```

This is the slow step: 5–15 minutes for 2000 images on a laptop. It caches, so
you only run it once.

### 6.6 Train and evaluate

```powershell
python -m src.model   --cache cache/ct --out runs/ct_head
python -m src.trust   --cache cache/ct --model runs/ct_head --out runs/ct_trust
python -m src.figures --cache cache/ct --model runs/ct_head --trust runs/ct_trust --out reports/ct
```

Open `reports/ct/` in VS Code. You now have four figures and `summary.md`
with the numbers written out in sentences. Those go in your report.

Repeat 6.2–6.6 for `cxr`.

### 6.7 Connect the model to the web app

In `backend/.env`:

```
MODEL_PATH=../runs/ct_head/model.joblib
TRUST_PATH=../runs/ct_trust/trust.joblib
```

Restart the backend. Visit `http://127.0.0.1:5000/api/health` — it should say
`"model_loaded": true`.

---

## Phase 7 — Turn on the chatbot

1. Go to https://aistudio.google.com/apikey
2. Sign in with a Google account, click **Create API key**.
3. Copy it into `backend/.env` as `GEMINI_API_KEY=...`
4. Restart the backend.

Test it in the browser. Two behaviours to verify:

- Ask: *"age 21, mild fever, cough"* → you get diet/prevention information.
- Add the word *"breathlessness"* → the answer changes to an urgent-care
  message with **no** diet plan. That's the triage rules firing before Gemini,
  and it's the safety feature to demonstrate.

---

## Phase 8 — What to show your teacher

Run in this order; it tells a story instead of listing features.

1. **Sign in** — show that scans and chats are private to the account.
2. **The figures** — open `reports/ct/risk_coverage.png`. Say: *"accuracy rises
   from X to Y as we answer fewer, more confident cases."*
3. **A confident scan** — show the percentage and the disclaimer.
4. **An uncertain scan** — show that it says **inconclusive with no percentage**.
   This is the strongest thing in the project. Explain that a number the model
   can't support is worse than no number.
5. **The urgent chat** — type breathlessness, show the refusal.
6. **Admin** — visit `/api/admin/scans` as a patient (403), then as admin (data).

---

## When something breaks

| Symptom | Cause | Fix |
|---|---|---|
| `python` not recognized | PATH unticked during install | Re-run installer → Modify → tick "Add to PATH" |
| `pip` not recognized | same | same |
| `(.venv)` missing from prompt | not activated | Re-run the activate command |
| `No module named 'flask'` | venv not active, or wrong folder | Activate, then `pip install -r requirements.txt` |
| `Invalid API key` on sign in | key copied with a space or newline | Re-copy exactly |
| `supabase` import error | backend deps not installed | `pip install -r requirements.txt` in `backend` |
| Port 5000 already in use | another process | `python run.py` uses 5000; stop the other server, or change the port |
| `npm` errors | Node not installed or old | `node --version` should be 20+ |
| Blank white page in React | build error | Look at Terminal 2 and the browser console (`F12`) |
| `model_loaded: false` | `MODEL_PATH` wrong or file missing | Use a relative path from `backend/`: `../runs/ct_head/model.joblib` |
| Sign-up works, sign-in fails | email not confirmed | Check your inbox and spam; click the link |

---

## Rules that keep you out of trouble

1. **Never commit `.env`.** It's already in `.gitignore`. Verify before pushing.
2. **The service role key never leaves the backend.** Not React, not a screenshot.
3. **Never claim it diagnoses cancer.** It estimates risk on a held-out cohort.
4. **Always show the abstain state** in a demo. Don't hide it to look better.
5. **Say what your data is.** Binary labels → no staging. Two cohorts → no
   end-to-end cascade claim.

---

## If you only have one day

Do Phase 0 → 1 → 2 → 3 → 4 → 5, then section 6.1 → 6.2 → 6.4 → 6.5 → 6.6 for
**CT only**. Skip the CXR half, skip the Gemini key (the chat degrades
honestly rather than inventing a plan). You still have: login, private data,
a trained model, figures, the abstain behaviour, and triage rules. That is a
complete project.
