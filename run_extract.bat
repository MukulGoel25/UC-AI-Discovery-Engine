@echo off
cd /d C:\Users\AUW\Desktop\uc-discovery-engine
echo ===== %date% %time% ===== >> extract_log.txt
.venv\Scripts\python.exe -u pipeline.py extract --budget 200000 >> extract_log.txt 2>&1
