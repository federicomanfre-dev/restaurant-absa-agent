@echo off
echo ============================================
echo  Setup ambiente - Restaurant ABSA Agent
echo ============================================
echo.

echo [1/4] Creazione ambiente conda...
call conda create -n absa python=3.11 -y
call conda activate absa

echo.
echo [2/4] Installazione dipendenze...
pip install -r requirements.txt

echo.
echo [3/4] Download dati NLTK...
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

echo.
echo [4/4] Build indice embedding...
python scripts/build_index.py

echo.
echo ============================================
echo  Ora esegui: python scripts/run_absa.py
echo  (ci vogliono pochi minuti, solo una volta)
echo ============================================
pause
