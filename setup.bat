@echo off
echo ============================================
echo  Setup ambiente - Restaurant ABSA Agent
echo ============================================
echo.

echo [1/4] Creazione ambiente virtuale...
python -m venv absa
call absa\Scripts\activate

echo.
echo [2/4] Installazione dipendenze...
pip install -r requirements.txt

echo.
echo [3/4] Build indice embedding...
python scripts/build_index.py

echo.
echo [4/4] Pre-calcolo ABSA...
python scripts/run_absa.py

echo.
echo ============================================
echo  Setup completato! Per avviare il chatbot:
echo  Doppio click su avvia.bat
echo ============================================
pause
