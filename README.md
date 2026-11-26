# Environment Setup

Requires Python 3.10 or newer. Check with `python --version` (use `python3` on Mac/Linux if needed).

## 1. Clone the repo

```bash
git clone <REPO_URL>
cd <REPO_NAME>
```

## 2. Create a virtual environment

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

Your prompt should now start with `(venv)`.

## 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Download NLTK data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## 5. Verify the setup

```bash
python -c "import datasets, pandas, numpy, sklearn, nltk; print('OK')"
```

## 6. Register the environment as a Jupyter kernel (optional)

```bash
pip