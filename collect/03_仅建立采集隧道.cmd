@echo off
echo Keep this window open. No output after login is normal.
ssh -N -o ExitOnForwardFailure=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -R 127.0.0.1:19002:127.0.0.1:9002 cat@192.168.137.20
pause
