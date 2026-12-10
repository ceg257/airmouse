"""Interactive SSH forward and foreground stream; no saved password or remote install."""
import socket
import subprocess
import sys

HOST = 'cat@192.168.137.20'
# Board loopback 19002 -> Windows loopback 9002. Keep SSH open during capture.
REMOTE = '''
set -e
if pgrep -x rk_stream >/dev/null; then
  echo 'An rk_stream is already running. Stop the old cursor/stream first, then retry.'
  pgrep -a -x rk_stream
  exit 2
fi
test -x "$HOME/airmouse/sdk/rk_stream" || { echo 'rk_stream missing'; exit 3; }
echo 'Connecting wristband; close the phone BLE app first.'
if ! bluetoothctl info AD:9F:4A:EC:76:17 | grep -q 'Connected: yes'; then
  bluetoothctl --timeout 8 scan le || true
  bluetoothctl connect AD:9F:4A:EC:76:17
fi
bluetoothctl info AD:9F:4A:EC:76:17 | grep -q 'Connected: yes' || { echo 'Band disconnected. Check power/pairing.'; exit 4; }
echo 'Streaming EMG 500 Hz / IMU 200 Hz. Ctrl+C stops the foreground stream.'
exec sudo "$HOME/airmouse/sdk/rk_stream" --server 127.0.0.1 --port 19002 --address AD:9F:4A:EC:76:17 --sensor both --emg-hz 500 --imu-hz 200
'''

def main():
    try:
        with socket.create_connection(('127.0.0.1', 9002), timeout=2):
            pass
    except OSError:
        print('Start 01 GUI first. It must be listening on port 9002.')
        return 1
    print('Connecting to board over Ethernet. Keep this window open during capture.')
    print('If sudo requests a password, enter the board password (input is hidden).')
    command = ['ssh', '-tt', '-o', 'ConnectTimeout=5', '-o', 'ExitOnForwardFailure=yes',
               '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3',
               '-R', '127.0.0.1:19002:127.0.0.1:9002', HOST, REMOTE]
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 130
    except FileNotFoundError:
        print('Windows OpenSSH client is missing.')
        return 1

if __name__ == '__main__':
    sys.exit(main())
