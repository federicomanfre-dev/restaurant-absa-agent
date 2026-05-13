@echo off
echo Avvio Ollama in background...
start "" ollama serve

echo Attendi qualche secondo...
timeout /t 3 /nobreak >nul

echo Avvio chatbot...
call absa\Scripts\activate
python scripts/run_agent.py
