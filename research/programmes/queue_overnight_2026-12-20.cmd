@echo off
set HF_HOME=E:\Qualia\hf_cache
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
set PY=E:\Qualia\.venv\Scripts\python.exe
cd /d E:\Qualia\research\programmes\C_orbits
echo C1 start %TIME% > E:\Qualia\research\runs\queue.log
%PY% -u c1_huginn_spectrum.py --out E:\Qualia\research\runs > E:\Qualia\research\runs\C1_huginn.log 2>&1
echo C1 done %ERRORLEVEL% %TIME% >> E:\Qualia\research\runs\queue.log
cd /d E:\Qualia\research\programmes\A_introspection
for %%S in (10 11) do (
  echo B-confirm seed %%S start %TIME% >> E:\Qualia\research\runs\queue.log
  %PY% -u a1_run.py --pilot --controls-b --arm R --seed %%S --out E:\Qualia\research\runs > E:\Qualia\research\runs\confirmB_seed%%S.log 2>&1
  echo B-confirm seed %%S done %ERRORLEVEL% %TIME% >> E:\Qualia\research\runs\queue.log
)
for %%S in (20 21 22) do (
  echo C-confirm seed %%S start %TIME% >> E:\Qualia\research\runs\queue.log
  %PY% -u a1_run.py --pilot --variant-c --arm R --seed %%S --out E:\Qualia\research\runs > E:\Qualia\research\runs\confirmC_seed%%S.log 2>&1
  echo C-confirm seed %%S done %ERRORLEVEL% %TIME% >> E:\Qualia\research\runs\queue.log
)
echo QUEUE COMPLETE %TIME% >> E:\Qualia\research\runs\queue.log
