"""Verification for R1/R2/R3: space-key action marks, final labels, session naming.

Offscreen end-to-end drive of the real Wave Studio demo engine (no board needed):

  R1  space press/release -> guide_key_onset/offset events (auto-repeat ignored)
  R2  finish('completed') + "no fine-tune" -> events.edited.csv with source=key,
      times = event timeline_s minus the first EMG row (replay-clock seconds)
  R3  folder = <subject>_<YYYYmmdd_HHMMSS_%f>, metadata.session_name/capture_date

Run from Windows采集工具:

    .venv-wave\\Scripts\\python.exe test_artifacts\\verify_guided_keys.py
"""
import csv, json, os, re, shutil, sys, time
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
for old in ARTIFACTS.glob('verify_guided_keys_*'):
    shutil.rmtree(old, ignore_errors=True)
WORK = ARTIFACTS / ('verify_guided_keys_' + time.strftime('%Y%m%d_%H%M%S'))
WORK.mkdir(parents=True, exist_ok=True)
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
# R1 + R2: one trial, space in phase 0/1/2, second phase-1 pair wins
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

send_space(g, True); pump(.05); send_space(g, False); pump(.05)          # phase 0 pair (recorded, not paired)
check('phase 0 reached and its keys recorded', g.phase == 0 and len(g.key_marks) == 2, len(g.key_marks))

check('phase 1 reached', wait_for(lambda: g.phase == 1, 4), g.phase)
send_space(g, True); pump(.1)                                            # first phase-1 onset
send_space(g, True, autorep=True); pump(.1)                              # auto-repeat: ignored
send_space(g, False, autorep=True); pump(.05)                            # auto-repeat release: ignored
send_space(g.actions, False); pump(.2)                                   # focus escaped: event-filter path
send_space(g, True); pump(.3)                                            # last phase-1 onset (wins)
send_space(g, False); pump(.1)                                           # first offset after it
check('auto-repeat ignored (6 real marks)', len(g.key_marks) == 6, [m['kind'] for m in g.key_marks])

check('phase 2 reached', wait_for(lambda: g.phase == 2, 4), g.phase)
send_space(g, True); pump(.05); send_space(g, False); pump(.05)           # phase 2 pair (recorded, not paired)
check('phase 2 keys recorded too', len(g.key_marks) == 8, len(g.key_marks))

check('recording completes', wait_for(lambda: not g.active, 10), (g.phase, g.rec.path))
pump(.4)
folder = Path(g.rec.path)
check('edited labels written on the "no fine-tune" path', (folder / 'events.edited.csv').exists(), folder.name)
check('micro-tune question asked with folder path',
      any('是否微调动作起止' in text for _, text in prompts) and any(str(folder.name) in text for _, text in prompts),
      [text[:40] for _, text in prompts])
check('no editor window spawned when answering No', not spawns, spawns)

rows = list(csv.DictReader((folder / 'events.csv').open(encoding='utf-8', newline='')))
check('events.csv schema unchanged',
      list(rows[0].keys()) == ['host_unix_ns', 'host_monotonic_ns', 'timeline_s', 'segment', 'label', 'event'],
      list(rows[0].keys()))
key_rows = [r for r in rows if r['event'] in ('guide_key_onset', 'guide_key_offset')]
check('key events written in pairs', len(key_rows) == 8, len(key_rows))
payloads = [json.loads(r['label']) for r in key_rows]
check('key payload has trial/attempt/action/key/source/in_execute',
      all({'trial', 'attempt', 'action', 'key', 'source', 'in_execute'} <= set(p) for p in payloads))
check('key payload says Space / key', all(p['key'] == 'Space' and p['source'] == 'key' for p in payloads))
check('in_execute mirrors phase==1',
      all(bool(p['in_execute']) == (p['phase'] == 1) for p in payloads),
      [(p['phase'], p['in_execute']) for p in payloads])
execute_onsets = [r for r in key_rows if r['event'] == 'guide_key_onset' and json.loads(r['label'])['in_execute']]
check('two phase-1 onsets recorded', len(execute_onsets) == 2, len(execute_onsets))

edited_rows = list(csv.DictReader((folder / 'events.edited.csv').open(encoding='utf-8', newline='')))
check('events.edited.csv fields match replay_labels.save', list(edited_rows[0].keys()) == replay_labels.EDIT_FIELDS, list(edited_rows[0].keys()))
check('exactly one final interval', len(edited_rows) == 1, len(edited_rows))
origin = replay_labels.timeline_origin(folder)
onset_row = execute_onsets[-1]                       # the LAST phase-1 onset wins
onset_pos = key_rows.index(onset_row)
offset_row = next(r for r in key_rows[onset_pos + 1:] if r['event'] == 'guide_key_offset')
first_start = float(execute_onsets[0]['timeline_s']) - origin
expected_start = float(onset_row['timeline_s']) - origin
expected_end = float(offset_row['timeline_s']) - origin
interval = edited_rows[0]
check('last phase-1 onset is the one paired (not the first)',
      abs(float(interval['start_timeline_s']) - expected_start) < 1e-4
      and abs(float(interval['start_timeline_s']) - first_start) > 1e-3,
      (interval['start_timeline_s'], expected_start, first_start))
check('final label is the trial action', interval['label'] == 'pinch', interval['label'])
check('final label source=key', interval['source'] == 'key', interval['source'])
check('final interval uses key timeline_s in replay clock',
      abs(float(interval['start_timeline_s']) - expected_start) < 1e-4 and
      abs(float(interval['end_timeline_s']) - expected_end) < 1e-4,
      (interval['start_timeline_s'], interval['end_timeline_s'], expected_start, expected_end))
check('final interval is non-empty', float(interval['end_timeline_s']) > float(interval['start_timeline_s']))
backups = sorted(folder.glob('events.csv.bak_*'))
check('events.csv backed up, original schema untouched', len(backups) == 1 and backups[0].read_bytes() == (folder / 'events.csv').read_bytes(),
      [b.name for b in backups])

loaded, info = replay_labels.load(folder)
check('replay reader treats edited as truth', info.get('truth') == 'events.edited.csv' and info.get('edited'))
check('replay reader sees one key interval',
      len(loaded) == 1 and loaded[0]['label'] == 'pinch' and loaded[0]['source'] == 'key'
      and abs(loaded[0]['start'] - expected_start) < 1e-3, loaded)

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

# ---------- R2 also fires for reason='user_stop' ----------
prompts.clear()
for field in g.durations:
    field.setValue(1)
g.begin()
ok = wait_for(lambda: g.phase == 1, 6)
if not ok and g.active and g.waiting:      # rare: paint deadline missed under load -> retry cue
    g.continue_trial(); ok = wait_for(lambda: g.phase == 1, 6)
check('second session started', g.active and ok,
      (g.active, g.waiting, g.phase, g.deadline, g.owner.engine.recorder is g.rec, len(g.key_marks), g.owner.engine.segment, getattr(g, 'trial_segment', None), g.owner.engine.status))
send_space(g, True); pump(.2); send_space(g, False); pump(.1)
g.finish('user_stop')
pump(.3)
folder2 = Path(g.rec.path)
check('user_stop writes key labels too', folder2 != folder and (folder2 / 'events.edited.csv').exists(), folder2.name)
check('user_stop asks the micro-tune question', any('是否微调动作起止' in text for _, text in prompts), prompts)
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
