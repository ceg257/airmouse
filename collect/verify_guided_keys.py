"""Exercise timed capture, replay label saving, and session naming with demo data."""
import csv, json, os, re, sys, tempfile, time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = Path(__file__).resolve().parent
# Works both in the tool checkout (test_artifacts/) and at the repo root.
ROOT = HERE if (HERE / 'studio_qt.py').is_file() else HERE.parent
sys.path.insert(0, str(ROOT))

from PySide6 import QtCore, QtGui
from PySide6.QtWidgets import QApplication, QMessageBox

import guided_capture
import replay_labels
from studio_qt import Window
from wave_core import Engine

ARTIFACTS = ROOT / 'test_artifacts'
ARTIFACTS.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix='verify_guided_keys_', dir=ARTIFACTS))
os.environ['WAVE_STUDIO_SETTINGS'] = str(WORK / 'settings.json')

app = QApplication([])
checks = []
prompts = []
spawns = []


def check(name, condition, detail=''):
    checks.append((name, bool(condition), detail))
    print(('PASS ' if condition else 'FAIL ') + name + (('  ' + str(detail)) if detail else ''), flush=True)
    if not condition:
        raise SystemExit('VERIFY FAILED: ' + name)


def pump(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(.005)


def wait_for(fn, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if fn():
            return True
        time.sleep(.01)
    return False


def wait_writers(engine, seconds=10.0):
    end = time.monotonic() + seconds
    while any(w.thread.is_alive() for w in list(engine.writers)) and time.monotonic() < end:
        time.sleep(.02)


def send_space(widget, press, autorep=False):
    kind = QtCore.QEvent.Type.KeyPress if press else QtCore.QEvent.Type.KeyRelease
    QApplication.sendEvent(widget, QtGui.QKeyEvent(kind, QtCore.Qt.Key_Space, QtCore.Qt.NoModifier, ' ', autorep))


# ---------- non-interactive UI: answer every question with "No", never spawn ----------
def fake_question(parent, title, text, *args, **kwargs):
    prompts.append((title, text))
    return QMessageBox.StandardButton.No


def fake_popen(command, *args, **kwargs):
    spawns.append(command)


QMessageBox.question = fake_question
guided_capture.subprocess.Popen = fake_popen

# =====================================================================
# Timed trial with key presses in all three phases
# =====================================================================
w = Window(Namespace(port=0, demo=True, replay=None))
w.show()
w.config['output'] = str(WORK / 'recordings')
check('demo engine receives data', wait_for(lambda: w.engine.latest > 0 and w.engine.connected, 8), round(w.engine.latest, 2))
g = w.guide
g.show()
pump(.25)
check('guide dialog visible + focused filter installed', g.isVisible() and g._key_filter)
g.actions.setText('pinch')
g.reps.setValue(1)
for field, seconds in zip(g.durations, (1, 3, 1)):
    field.setValue(seconds)
g.begin()
check('guide recording started', g.active and g.rec is not None, g.rec.path)
check('key hint visible', '空格' in g.key_hint.text(), g.key_hint.text())
check('phase 0 painted/deadline set', wait_for(lambda: g.deadline is not None, 3), g.phase)

send_space(g, True); pump(.05); send_space(g, False)
check('phase 0 continues after space', g.phase == 0, g.phase)

check('phase 1 painted', wait_for(lambda: g.phase == 1 and g.deadline is not None, 4), g.phase)
send_space(g, True); pump(.1)
send_space(g, True, autorep=True); pump(.1)
send_space(g, False, autorep=True); pump(.05)
send_space(g.actions, False)  # Exercise the event filter with another widget as receiver.
check('phase 1 continues after space', g.phase == 1, g.phase)

check('phase 2 painted', wait_for(lambda: g.phase == 2 and g.deadline is not None, 4), g.phase)
send_space(g, True); pump(.05); send_space(g, False)

check('recording completes', wait_for(lambda: not g.active, 10), (g.phase, g.rec.path))
pump(.4)
folder = Path(g.rec.path)
check('recording does not write edited labels', not (folder / 'events.edited.csv').exists(), folder.name)
check('replay offered with folder path',
      any('现在打开回放核对吗？' in msg and folder.name in msg for _, msg in prompts),
      [text[:40] for _, text in prompts])
check('no editor window spawned when answering No', not spawns, spawns)

rows = list(csv.DictReader((folder / 'events.csv').open(encoding='utf-8', newline='')))
check('events.csv schema unchanged',
      list(rows[0].keys()) == ['host_unix_ns', 'host_monotonic_ns', 'timeline_s', 'segment', 'label', 'event'],
      list(rows[0].keys()))
key_rows = [r for r in rows if r['event'] in ('guide_key_onset', 'guide_key_offset')]
check('three key pairs recorded, auto-repeat ignored',
      [r['event'] for r in key_rows] == ['guide_key_onset', 'guide_key_offset'] * 3, len(key_rows))
payloads = [json.loads(r['label']) for r in key_rows]
check('key payload has trial/attempt/action/key/source/in_execute',
      all({'trial', 'attempt', 'action', 'key', 'source', 'in_execute'} <= set(p) for p in payloads))
check('key payload says Space / key', all(p['key'] == 'Space' and p['source'] == 'key' for p in payloads))
check('in_execute mirrors phase==1',
      all(bool(p['in_execute']) == (p['phase'] == 1) for p in payloads),
      [(p['phase'], p['in_execute']) for p in payloads])
check('key pairs belong to the three phases', [p['phase'] for p in payloads] == [0, 0, 1, 1, 2, 2])

origin = replay_labels.timeline_origin(folder)
expected_start = float(key_rows[2]['timeline_s']) - origin
expected_end = float(key_rows[3]['timeline_s']) - origin
loaded, info = replay_labels.load(folder)
check('replay starts from original events', info.get('truth') == 'events.csv' and not info.get('edited'))
check('only the execution-phase pair refines the trial interval',
      len(loaded) == 1 and loaded[0]['label'] == 'pinch' and loaded[0]['source'] == 'key'
      and abs(loaded[0]['start'] - expected_start) < 1e-4
      and abs(loaded[0]['end'] - expected_end) < 1e-4, loaded)

original = (folder / 'events.csv').read_bytes()
edited, backup = replay_labels.save(folder, loaded)
check('explicit save backs up and preserves the raw events', backup.read_bytes() == original
      and (folder / 'events.csv').read_bytes() == original)
with edited.open(encoding='utf-8', newline='') as handle:
    reader = csv.DictReader(handle)
    check('edited event fields', reader.fieldnames == replay_labels.EDIT_FIELDS, reader.fieldnames)
    check('one saved interval', len(list(reader)) == 1)
saved, info = replay_labels.load(folder)
check('replay prefers the explicit edit', info.get('truth') == 'events.edited.csv' and info.get('edited')
      and len(saved) == 1 and saved[0]['source'] == 'key'
      and abs(saved[0]['start'] - expected_start) < 1e-4, saved)

names = {r['event'] for r in rows}
check('existing guide events preserved',
      {'guide_session_start', 'guide_cue_requested', 'guide_cue_painted', 'guide_trial_complete',
       'guide_session_end'} <= names, sorted(names))
check('session_end reason is completed',
      any(r['event'] == 'guide_session_end' and json.loads(r['label'])['reason'] == 'completed' for r in rows))

meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
check('folder name = <subject>_<date>_<time_us>',
      bool(re.fullmatch(r'P01_wear01_\d{8}_\d{6}_\d{6}', folder.name)), folder.name)
check('metadata.session_name = folder name', meta.get('session_name') == folder.name, meta.get('session_name'))
check('metadata.capture_date = YYYY-MM-DD', meta.get('capture_date') == time.strftime('%Y-%m-%d'), meta.get('capture_date'))
check('metadata old fields unchanged',
      meta.get('schema') == 3 and meta.get('source') == 'SIMULATED' and meta.get('subject_wear') == 'P01_wear01'
      and meta.get('rates_hz') == {'16': 500, '17': 200} and meta.get('units') == 'raw int16' and meta.get('complete'))
check('folder under configured output', folder.parent == Path(w.config['output']), folder.parent)

# ---------- Stopping during a trial leaves no label for that attempt ----------
prompts.clear()
for field in g.durations:
    field.setValue(1)
g.begin()
ok = wait_for(lambda: g.phase == 1 and g.deadline is not None, 6)
if not ok and g.active and g.waiting:      # rare: paint deadline missed under load -> retry cue
    g.continue_trial(); ok = wait_for(lambda: g.phase == 1 and g.deadline is not None, 6)
check('second session started', g.active and ok,
      (g.active, g.waiting, g.phase, g.deadline, g.owner.engine.recorder is g.rec, g.owner.engine.status))
send_space(g, True); pump(.2); send_space(g, False); pump(.1)
g.finish('user_stop')
pump(.3)
folder2 = Path(g.rec.path)
check('user_stop keeps original events without writing edits', folder2 != folder
      and (folder2 / 'events.csv').exists() and not (folder2 / 'events.edited.csv').exists(), folder2.name)
check('user_stop offers replay', any('现在打开回放核对吗？' in text for _, text in prompts), prompts)
partial, _ = replay_labels.load(folder2)
check('stopped attempt yields no replay interval', not partial, partial)
rows2 = list(csv.DictReader((folder2 / 'events.csv').open(encoding='utf-8', newline='')))
check('user_stop keeps session_end and marks trial invalid',
      any(r['event'] == 'guide_session_end' and json.loads(r['label'])['reason'] == 'user_stop' for r in rows2)
      and any(r['event'] == 'guide_trial_invalid' and json.loads(r['label'])['reason'] == 'user_stop' for r in rows2),
      [r['event'] for r in rows2][-4:])

g.close()
check('key filter released on close', not g._key_filter)
w.close()
check('window closes after recording', wait_for(lambda: not w.engine.busy(), 10))

# =====================================================================
# R3: subject sanitising / empty subject / uniqueness (pure wave_core)
# =====================================================================
rec_root = WORK / 'r3_recordings'
e = Engine(source='SIMULATED')
e.start()
check('r3 demo engine connected', wait_for(lambda: e.connected and e.last_receive > 0, 8))
first = e.start_record(str(rec_root), ' P/0:1 *"wear 02 ')
time.sleep(.3)
e.end_record(); wait_writers(e)
second = e.start_record(str(rec_root), '   ')
time.sleep(.3)
e.end_record(); wait_writers(e)
check('subject sanitised: / \\ : * ? " < > | and whitespace dropped',
      first.name.startswith('P01wear02_') and bool(re.fullmatch(r'P01wear02_\d{8}_\d{6}_\d{6}', first.name)), first.name)
check('empty subject falls back to plain timestamp', bool(re.fullmatch(r'\d{8}_\d{6}_\d{6}', second.name)), second.name)
check('two records never overwrite each other', first != second and first.is_dir() and second.is_dir(), (first.name, second.name))
meta_first = json.loads((first / 'metadata.json').read_text(encoding='utf-8'))
check('r3 metadata session_name/capture_date',
      meta_first.get('session_name') == first.name and meta_first.get('capture_date') == time.strftime('%Y-%m-%d'),
      (meta_first.get('session_name'), meta_first.get('capture_date')))
check('r3 metadata keeps subject_wear as typed', meta_first.get('subject_wear') == ' P/0:1 *"wear 02 ',
      repr(meta_first.get('subject_wear')))
e.shutdown(); wait_writers(e)

# =====================================================================
# Replay / last-session restore must accept the new folder names
# =====================================================================
w2 = Window(Namespace(port=None, demo=False, replay=str(folder)))
w2.show()
check('new-style folder replays', wait_for(lambda: w2.engine.source == 'REPLAY' and w2.engine.latest >= 0, 8), w2.engine.replay)
check('replay loads the key interval', wait_for(lambda: w2.table.rowCount() == 1, 5), w2.table.rowCount())
w2.close()
check('replay window closes', wait_for(lambda: not w2.engine.busy(), 10))

w3 = Window(Namespace(port=None, demo=False, replay=None))
w3.show(); pump(.6)
check('last replay restored with new-style folder name',
      w3.engine.source == 'REPLAY' and Path(w3.engine.replay) == folder, (w3.engine.source, w3.engine.replay))
check('restore note visible', '已恢复上次回放' in w3.footer.text(), w3.footer.text())
w3.close()
check('restored window closes', wait_for(lambda: not w3.engine.busy(), 10))

print('\nALL %d CHECKS PASSED; artifacts in %s' % (len(checks), WORK))
