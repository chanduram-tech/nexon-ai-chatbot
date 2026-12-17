# ============================================================
#  Ram's Nexon AI  -  environment repair and launch
# ============================================================
#
#  Why this is PowerShell and not a .bat:
#  the batch file this replaces has to be authored with Windows
#  CRLF line endings or cmd.exe mis-parses labels, "call :sub"
#  and multi-line if(...) blocks -- which is exactly why
#  double-clicking it did nothing. PowerShell parses LF-only
#  files correctly, so all the real logic lives here and the
#  .bat is reduced to a two-line hand-off.

param([switch]$Rebuild)

$ErrorActionPreference = 'Continue'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Write-Head($text) {
    Write-Host ''
    Write-Host '============================================================' -ForegroundColor Cyan
    Write-Host "  $text" -ForegroundColor Cyan
    Write-Host '============================================================' -ForegroundColor Cyan
}

Write-Head "Nexon AI  -  repairing the Python environment"
Write-Host "Folder: $root"

# ------------------------------------------------------------
# 0. Fast path
# ------------------------------------------------------------
# Rebuilding the venv takes a couple of minutes, and this script
# doubles as the everyday launcher -- so if the existing venv can
# already import streamlit and the Gemini SDK, skip straight to
# the app. Pass -Rebuild to force the full repair.

$vpyExisting = Join-Path $root 'venv\Scripts\python.exe'
$venvOk = $false

if ((Test-Path $vpyExisting) -and -not $Rebuild) {
    & $vpyExisting -c 'import streamlit; from google import genai' 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $venvOk = $true }
}

if ($venvOk) {
    Write-Host 'Environment already healthy - skipping the rebuild.' -ForegroundColor Green
    Write-Head 'Launching at http://localhost:8501   (Ctrl+C here to stop)'
    & $vpyExisting -m streamlit run App.py
    Write-Host ''
    Write-Host 'The app has stopped.'
    Read-Host 'Press Enter to close'
    exit 0
}

# ------------------------------------------------------------
# 1. Find a Python that actually runs
# ------------------------------------------------------------
# Each candidate is *executed*, not merely tested for existence.
# That distinction matters here: the old Python 3.13 entry is
# still on PATH but its install folder is gone, so it passes a
# file check and then fails to launch.

function Test-Python($exe) {
    if ([string]::IsNullOrWhiteSpace($exe)) { return $false }
    try {
        & $exe -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,9) else 1)' 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
    "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
    "$env:ProgramFiles\Python312\python.exe"
    "$env:ProgramFiles\Python311\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
)

# Anything already on PATH goes in too.
foreach ($name in @('python', 'python3', 'py')) {
    $found = Get-Command $name -ErrorAction SilentlyContinue
    if ($found) { $candidates += $found.Source }
}

$py = $null
foreach ($candidate in $candidates) {
    if (Test-Python $candidate) { $py = $candidate; break }
}

if (-not $py) {
    Write-Host ''
    Write-Host '  *** No working Python found on this PC. ***' -ForegroundColor Red
    Write-Host ''
    Write-Host '  Install Python 3.12 from https://www.python.org/downloads/'
    Write-Host '  and tick [x] Add python.exe to PATH on the first screen,'
    Write-Host '  then run this again.'
    Write-Host ''
    Read-Host 'Press Enter to close'
    exit 1
}

Write-Host ''
Write-Host "[1/5] Using Python: $py" -ForegroundColor Green
& $py --version

# ------------------------------------------------------------
# 2. Remove the dead venv
# ------------------------------------------------------------
if (Test-Path 'venv') {
    Write-Host '[2/5] Removing the broken venv...' -ForegroundColor Green
    Remove-Item -Recurse -Force 'venv' -ErrorAction SilentlyContinue
    if (Test-Path 'venv') {
        # Something still has a handle on it -- most often another
        # terminal with the venv activated. Renaming is enough to get
        # out of the way; .gitignore already covers venv_broken_*.
        $parked = "venv_broken_$(Get-Random)"
        Write-Host "      Locked. Renaming it to $parked instead." -ForegroundColor Yellow
        Rename-Item 'venv' $parked -ErrorAction SilentlyContinue
    }
} else {
    Write-Host '[2/5] No old venv to remove.' -ForegroundColor Green
}

# ------------------------------------------------------------
# 3. Fresh venv
# ------------------------------------------------------------
Write-Host '[3/5] Creating a fresh venv...' -ForegroundColor Green
& $py -m venv venv

$vpy = Join-Path $root 'venv\Scripts\python.exe'
if (-not (Test-Path $vpy)) {
    Write-Host ''
    Write-Host '  *** The venv was not created. ***' -ForegroundColor Red
    Write-Host '  Try right-clicking this file and choosing Run as Administrator.'
    Write-Host ''
    Read-Host 'Press Enter to close'
    exit 1
}

# ------------------------------------------------------------
# 4. Install dependencies
# ------------------------------------------------------------
# Split into two phases on purpose. "pip install -r" is
# all-or-nothing: one package with no wheel for this Python
# aborts the whole run and leaves an empty venv. So the core the
# app cannot start without is installed as one atomic group, and
# each optional extra is installed on its own, where a failure
# costs one feature rather than the entire app.

Write-Host '[4/5] Installing the core (streamlit, Gemini SDK, video)...' -ForegroundColor Green
Write-Host '      This takes a minute or two the first time.'

& $vpy -m pip install --upgrade pip --quiet --disable-pip-version-check

$core = @(
    'streamlit>=1.41'
    'requests>=2.31'
    'pillow>=10.0'
    'pandas>=2.0'
    'google-genai>=1.0.0'
    'numpy>=1.24'
    'imageio>=2.31'
    'imageio-ffmpeg>=0.4.9'
)

& $vpy -m pip install --upgrade --disable-pip-version-check @core

if ($LASTEXITCODE -ne 0) {
    Write-Host ''
    Write-Host '  *** The core install failed - the app cannot start. ***' -ForegroundColor Red
    Write-Host '  This is nearly always no internet, or a proxy blocking PyPI.'
    Write-Host '  The pip output above says which package and why.'
    Write-Host ''
    Read-Host 'Press Enter to close'
    exit 1
}

Write-Host ''
Write-Host '      Optional extras (a skip here just disables one feature):'

$extras = [ordered]@{
    'ollama>=0.3.0'               = 'local phi3:mini fallback engine'
    'pymupdf>=1.23'               = 'PDF upload support'
    'python-docx>=1.1'            = 'Word upload support'
    'python-pptx>=0.6.23'         = 'PowerPoint upload support'
    'openpyxl>=3.1'               = 'Excel upload support'
    'streamlit-mic-recorder>=0.0.8' = 'microphone input'
    'pyttsx3>=2.90'               = 'offline speaking voice'
}

foreach ($spec in $extras.Keys) {
    & $vpy -m pip install --upgrade --quiet --disable-pip-version-check $spec 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Host ("        [ ok ] " + $extras[$spec]) -ForegroundColor DarkGray
    } else {
        Write-Host ("        [skip] " + $extras[$spec]) -ForegroundColor Yellow
    }
}

# ------------------------------------------------------------
# 5. Verify, then launch
# ------------------------------------------------------------
Write-Host ''
Write-Host '[5/5] Verifying...' -ForegroundColor Green

& $vpy -c 'import streamlit; print("      streamlit    ", streamlit.__version__)'
if ($LASTEXITCODE -ne 0) { Write-Host '      streamlit     MISSING' -ForegroundColor Red }

& $vpy -c 'from google import genai; print("      google-genai  ready (Gemini text/image/voice)")' 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host '      google-genai  MISSING - Gemini engine stays greyed out' -ForegroundColor Yellow }

& $vpy -c 'import imageio_ffmpeg; print("      ffmpeg        ready (real .mp4 video)")' 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host '      ffmpeg        missing - video falls back to GIF' -ForegroundColor Yellow }

# Compile before launching so a syntax error shows up as one clear
# line here instead of a Streamlit traceback in the browser.
Write-Host ''
Write-Host '      Compiling App.py...'
& $vpy -m py_compile 'App.py'
if ($LASTEXITCODE -ne 0) {
    Write-Host ''
    Write-Host '  *** App.py failed to compile - the error is above. ***' -ForegroundColor Red
    Write-Host '  Send me that message; your environment is otherwise fine.'
    Write-Host ''
    Read-Host 'Press Enter to close'
    exit 1
}
Write-Host '      App.py compiles cleanly.' -ForegroundColor Green

$haveKey = $false
if (Test-Path '.env') {
    if (Select-String -Path '.env' -Pattern '^GEMINI_API_KEY=.' -Quiet) { $haveKey = $true }
}
if ($env:GEMINI_API_KEY) { $haveKey = $true }

Write-Host ''
if ($haveKey) {
    Write-Host '      Gemini key found - skipping the local model warm-up.'
} else {
    Write-Host '      No Gemini key yet. The app still runs, but for accurate' -ForegroundColor Yellow
    Write-Host '      current-year answers, real images and a natural voice,' -ForegroundColor Yellow
    Write-Host '      get a free key at https://aistudio.google.com/apikey and' -ForegroundColor Yellow
    Write-Host '      paste it into the box at the TOP of the sidebar.' -ForegroundColor Yellow
    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        Write-Host ''
        Write-Host '      Warming up phi3:mini as an offline fallback...'
        Start-Process -NoNewWindow ollama -ArgumentList 'run', 'phi3:mini', 'ok' -ErrorAction SilentlyContinue
    }
}

Write-Head 'Launching at http://localhost:8501   (Ctrl+C here to stop)'

& $vpy -m streamlit run App.py

Write-Host ''
Write-Host 'The app has stopped.'
Read-Host 'Press Enter to close'
