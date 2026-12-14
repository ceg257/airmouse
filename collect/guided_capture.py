"""Non-blocking guided cues. Events are cue observations, NOT action truth.

Timed cues can collect optional Space marks. Space-controlled target sessions
save completed presses as ordinary start/end intervals in events.csv.
"""
import re
import json, logging, random, subprocess, sys, time
from pathlib import Path
from PySide6 import QtCore, QtWidgets as W
from capture_protocol import PRESETS, describe

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger('wave')
SPACE_HINT = ('跟屏幕做即可，空格可不按。需要打点时，在「现在做」出现后，'
              '动作开始按下空格，动作结束松开。空格不控制倒计时。')
SPACE_CONTROL_HINT = '准备好后，随动作按下空格，做完松开。松开后显示下一轮，没有倒计时。'

BLOCKS = {
    'click_still': ('同佩戴 · 静止单双击','target','index_click,index_double_click',30,2),
    'click_move': ('同佩戴 · 移动单双击','target','index_click,index_double_click',30,2),
    'cal_bg': ('多用户 · 背景校准','distractor','other_arm_move,other_wrist_turn,other_grip_adjust',1,20),
    'cal_target': ('多用户 · 动作校准','target','',5,2),
    'test_still': ('多用户 · 静止测试','target','',5,2),
    'test_move': ('多用户 · 移动测试','target','index_click,index_double_click',10,2),
    'test_bg': ('多用户 · 独立背景','distractor','other_arm_move,other_wrist_turn,other_grip_adjust,other_forearm_rotate',1,60),
}

class Cue(W.QLabel):
    painted = QtCore.Signal()
    pending = False
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pending:
            self.pending = False
            self.painted.emit()

class Guide(W.QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner=owner; self.active=False; self.rec=None; self.deadline=None; self.waiting=False
        self.space_onset=None
        self.setWindowTitle('引导采集 · 提示时间 ≠ 动作起点'); self.resize(620,390)
        lay=W.QVBoxLayout(self)
        self.mode=W.QComboBox()
        for title, key in [('目标手势','target'), ('常见干扰','distractor'),
                           ('明确静息','rest')]:
            self.mode.addItem(title,key)
        for key, spec in BLOCKS.items():
            self.mode.addItem(spec[0],key)
        lay.addWidget(self.mode)
        row=W.QHBoxLayout()
        self.identity=W.QLineEdit()
        self.identity.setPlaceholderText('设置中的编号或输入 P02_wear01')
        self.sixth=W.QLineEdit()
        self.sixth.setPlaceholderText('可选第六类  英文码=中文动作说明')
        row.addWidget(W.QLabel('受试者及佩戴'))
        row.addWidget(self.identity)
        row.addWidget(self.sixth)
        lay.addLayout(row)
        self.timing=W.QComboBox()
        self.timing.addItem('定时引导（目标默认 2 / 2 / 3 秒）','timed')
        self.timing.addItem('空格控制（按下开始，松开结束）','space')
        timing_row=W.QHBoxLayout()
        timing_row.addWidget(W.QLabel('动作步进'))
        timing_row.addWidget(self.timing,1)
        lay.addLayout(timing_row)
        self.actions=W.QLineEdit()
        lay.addWidget(W.QLabel('事件代码（逗号分隔，可删减）')); lay.addWidget(self.actions)
        form=W.QFormLayout(); self.reps=W.QSpinBox(); self.reps.setRange(1,100); self.reps.setValue(5); form.addRow('每类次数',self.reps)
        self.durations=[]
        for name,limit in [('准备秒',30),('执行 / 记录秒',600),('释放与回位秒',30)]:
            w=W.QSpinBox(); w.setRange(1,limit); self.durations.append(w); form.addRow(name,w)
        lay.addLayout(form)
        self.plan=W.QLabel(); self.plan.setWordWrap(True); lay.addWidget(self.plan)
        self.mode.currentIndexChanged.connect(self.apply_preset)
        self.timing.currentIndexChanged.connect(self.update_plan)
        self.actions.textChanged.connect(self.update_plan)
        for field in [self.reps,*self.durations]:
            field.valueChanged.connect(self.update_plan)
        self.sixth.textChanged.connect(self.update_plan)
        self.apply_preset()
        self.cue=Cue('开始前确认已连接，九通道波形正常'); self.cue.setWordWrap(True); self.cue.setStyleSheet('font-size:24px;padding:18px;color:#53d9c0'); lay.addWidget(self.cue)
        self.key_hint=W.QLabel(SPACE_HINT)
        self.key_hint.setWordWrap(True); self.key_hint.setStyleSheet('color:#eac267;'); lay.addWidget(self.key_hint)
        self.status=W.QLabel('引导按设置的准备、执行、回位时间自动前进。'); self.status.setWordWrap(True); lay.addWidget(self.status)
        row=W.QHBoxLayout(); lay.addLayout(row)
        self.start=W.QPushButton('开始引导'); self.pause=W.QPushButton('暂停 / 重做本轮'); self.resume=W.QPushButton('继续（从准备重来）'); self.stop=W.QPushButton('结束引导')
        for b in (self.start,self.pause,self.resume,self.stop): row.addWidget(b)
        self.start.clicked.connect(self.begin); self.pause.clicked.connect(lambda:self.suspend('manual_pause')); self.resume.clicked.connect(self.continue_trial); self.stop.clicked.connect(lambda:self.finish('user_stop'))
        self.cue.painted.connect(self.on_painted)
        self.timer=QtCore.QTimer(self); self.timer.setTimerType(QtCore.Qt.PreciseTimer); self.timer.timeout.connect(self.tick); self.timer.start(25)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._key_filter=False

    def action_codes(self):
        return list(dict.fromkeys(code.strip() for code in self.actions.text().split(',') if code.strip()))

    def uses_space(self):
        return self.mode.currentData()=='target' and self.timing.currentData()=='space'

    def update_plan(self):
        count=(len(self.action_codes())+int(self.mode.currentData() in ('cal_target','test_still') and bool(self.sixth.text().strip())))*self.reps.value()
        self.timing.setEnabled(not self.active and self.mode.currentData()=='target')
        for field in self.durations:
            field.setEnabled(not self.active and not self.uses_space())
        if self.uses_space():
            self.plan.setText(f'{count} 次 · {SPACE_CONTROL_HINT}')
            return
        seconds=count*sum(field.value() for field in self.durations)
        self.plan.setText(f'{count} 次 · 提示计划 {seconds // 60} 分 {seconds % 60} 秒 · '
                          '若做错或误做目标，可暂停并重做本次')

    def apply_preset(self):
        role=self.mode.currentData()
        self.sixth.setEnabled(role in ('cal_target','test_still'))
        if role!='target':
            self.timing.setCurrentIndex(0)
        if role in BLOCKS:
            _,kind,codes,repetitions,duration=BLOCKS[role]
            codes=codes.split(',') if codes else PRESETS[kind][0]
            times=(2,duration,3)
        else:
            codes,repetitions,times=PRESETS[role]
        self.actions.setReadOnly(role in BLOCKS)
        self.actions.setText(','.join(codes))
        self.reps.setValue(repetitions)
        for field,value in zip(self.durations,times):
            field.setValue(value)
        self.update_plan()

    def lock_fields(self,locked):
        self.sixth.setEnabled(not locked and self.mode.currentData() in ('cal_target','test_still'))
        for field in [self.mode,self.actions,self.reps,self.identity]:
            field.setEnabled(not locked)
        self.start.setEnabled(not locked)
        self.update_plan()

    def emit_event(self,kind,**extra):
        e=self.owner.engine
        with e.lock:
            if not self.rec or e.recorder is not self.rec: return False
            payload=dict(trial=self.index+1,attempt=self.attempt,action=self.order[self.index],
                         phase=self.phase,review='unreviewed',capture_mode=self.capture_mode,block_role=self.role,**extra)
            if self.uses_space():
                prefix='space_'
            else:
                prefix='guide_' if self.capture_mode=='target' else 'capture_'
            timeline=float(e.latest)
            # A plain-text header selects the existing manual interval reader.
            label='space_control' if prefix=='space_' and kind=='session_start' else json.dumps(payload,ensure_ascii=False)
            self.rec.put(('event',[time.time_ns(),time.monotonic_ns(),timeline,e.segment,label,prefix+kind]))
            return not self.rec.error
    def healthy(self):
        e=self.owner.engine
        return e.recorder is self.rec and not self.rec.error and e.connected and time.monotonic()-e.last_by_kind[16]<1
    # ---------- R1: space key start/end ----------
    def _install_key_filter(self):
        app=W.QApplication.instance()
        if app and not self._key_filter:
            app.installEventFilter(self); self._key_filter=True
    def _release_keys(self):
        app=W.QApplication.instance()
        if app and self._key_filter:
            try: app.removeEventFilter(self)
            finally: self._key_filter=False
    def showEvent(self,event):
        super().showEvent(event)
        self._install_key_filter(); self.setFocus()
    def hideEvent(self,event):
        self._release_keys(); super().hideEvent(event)
    def changeEvent(self,event):
        super().changeEvent(event)
        if (event.type()==QtCore.QEvent.Type.ActivationChange and not self.isActiveWindow()
                and self.space_onset is not None):
            self.suspend('space_focus_lost')
    def eventFilter(self,obj,event):
        # Application-wide fallback: focus often stays on a spin box / the main
        # window even after the dialog is shown (the dialog is not modal).
        if event.type() in (QtCore.QEvent.Type.KeyPress,QtCore.QEvent.Type.KeyRelease) and event.key()==QtCore.Qt.Key_Space:
            if not self.isVisible():
                return super().eventFilter(obj,event)
            modal=W.QApplication.activeModalWidget()
            if modal is not None and modal is not self:
                return super().eventFilter(obj,event)   # e.g. the post-recording question box
            if obj is self:
                return False                      # keyPressEvent/keyReleaseEvent handle it
            if self.active or isinstance(obj,W.QAbstractButton):
                # Never let space activate a focused button while the guide is up.
                if not event.isAutoRepeat(): self._on_space(event.type()==QtCore.QEvent.Type.KeyPress)
                event.accept(); return True
        return super().eventFilter(obj,event)
    def keyPressEvent(self,event):
        if event.key()==QtCore.Qt.Key_Space:
            if not event.isAutoRepeat(): self._on_space(True)
            event.accept(); return
        super().keyPressEvent(event)
    def keyReleaseEvent(self,event):
        if event.key()==QtCore.Qt.Key_Space:
            if not event.isAutoRepeat(): self._on_space(False)
            event.accept(); return
        super().keyReleaseEvent(event)
    def _on_space(self,pressed):
        if not self.active or self.waiting or self.capture_mode!='target': return False
        if self.uses_space():
            return self._record_space_interval(pressed)
        in_execute=self.phase==1 and self.deadline is not None and time.monotonic()<self.deadline
        if not self.emit_event('key_onset' if pressed else 'key_offset',
                               key='Space',source='key',in_execute=in_execute):
            return False
        if pressed and not in_execute:
            self.key_hint.setText('刚才的按下只留日志。看到「现在做」后可重新按键，或直接跟随提示。')
        return True

    def _record_space_interval(self,pressed):
        engine=self.owner.engine
        with engine.lock:
            timeline=engine.ends.get(16)
            if timeline is None or not self.healthy() or engine.segment!=self.trial_segment:
                self.suspend('emg_stale_or_segment_changed')
                return False
            mark=[time.time_ns(),time.monotonic_ns(),timeline,engine.segment,self.order[self.index]]
            if pressed:
                if self.space_onset is not None: return False
                if engine.counts[16]==self.space_initial_samples:
                    self.status.setText('等待本轮录制的第一包肌电，收到后再按空格。')
                    return False
                self.space_onset=(mark+['start'],engine.emg_gaps)
                self.cue.setText('记录中 · '+describe(self.order[self.index]))
                self.status.setText(f'第 {self.index+1}/{len(self.order)} 轮 · 动作结束时松开空格')
                return True
            pending=self.space_onset
            self.space_onset=None
            if pending is None: return False
            onset,emg_gaps=pending
            if engine.emg_gaps!=emg_gaps:
                self.suspend('emg_gap_during_space')
                return False
            if mark[2]-onset[2]<0.02:
                self.set_phase(0)
                self.status.setText('此次按键间没有足够的肌电样本，请重新做这轮。')
                return False
            self.rec.put(('event_pair',(onset,mark+['end'])))
            if self.rec.error: return False
        self.advance_trial()
        return True
    def begin(self):
        if self.active: return
        e=self.owner.engine
        try:
            if e.source=='REPLAY': raise ValueError('回放不能用于引导采集')
            if e.recorder: raise ValueError('请先结束当前保存，再开始独立引导记录')
            if any(w.thread.is_alive() for w in e.writers): raise ValueError('等待上一份文件写完')
            self.role=self.mode.currentData()
            self.capture_mode=BLOCKS[self.role][1] if self.role in BLOCKS else self.role
            subject=self.identity.text().strip() or self.owner.config['subject']
            if self.role in BLOCKS and not self.identity.text().strip():
                raise ValueError('首次使用专用预设请填写受试者和佩戴编号，例如 P02_wear01')
            if self.role in BLOCKS or self.role=='rest':
                if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*_wear[0-9]+',subject):
                    raise ValueError('编号示例 P02_wear01，每次摘戴请更新 wear')
            actions=self.action_codes()
            self.extra={}
            if self.role in BLOCKS:
                expected=BLOCKS[self.role][2]
                if actions != (expected.split(',') if expected else list(PRESETS[self.capture_mode][0])):
                    raise ValueError('专用采集块的动作列表固定，自定义请选目标手势')
            if self.role in ('cal_target','test_still') and self.sixth.text().strip():
                code,_,hint=self.sixth.text().strip().partition('=')
                if not re.fullmatch('[a-z][a-z0-9_]{1,40}',code) or code in actions or not hint.strip():
                    raise ValueError('第六类需使用独立英文码=中文动作说明')
                self.extra[code]=hint.strip()
                actions.append(code)
            if not actions: raise ValueError('至少填写一种动作')
            allowed=PRESETS[self.capture_mode][0]
            if self.capture_mode=='target':
                wrong={code for code in actions if code in {'rest','other','free','background_use','review_needed'}
                       or code.startswith(('rest_','other_','background_'))}
            else:
                wrong=set(actions)-allowed.keys()
            if wrong:
                raise ValueError('事件代码与录制类型不匹配：'+', '.join(sorted(wrong)))
            self.order=actions*self.reps.value(); random.shuffle(self.order)
            self.times=[w.value() for w in self.durations]; self.index=0; self.attempt=1; self.phase=0
            self.space_onset=None
            with e.lock:
                e.start_record(self.owner.config['output'],subject); self.rec=e.recorder
                self.rec.meta.update(protocol='pilot_v1',planned_order=self.order,block_role=self.role,extra_actions=self.extra)
                self.space_initial_samples=e.counts[16]
            self.active=True; self.waiting=False
            self._install_key_filter(); self.setFocus()
            self.emit_event('session_start',order=self.order,durations=self.times,clock='host_monotonic_ns',timing='paint callback; no display/BLE latency correction')
            self.lock_fields(True)
            self.set_phase(0)
        except Exception as exc: W.QMessageBox.warning(self,'无法开始',str(exc))
    def set_phase(self,phase):
        self.phase=phase; self.deadline=None; self.requested=time.monotonic_ns()
        action=self.order[self.index]
        if phase==0:
            self.trial_segment=self.owner.engine.segment
        if self.uses_space():
            self.cue.pending=False
            self.cue.setText('本轮动作 · '+describe(action))
            self.key_hint.setText(SPACE_CONTROL_HINT)
            self.status.setText(f'第 {self.index+1}/{len(self.order)} 轮 · 准备好后按下空格')
            return
        self.key_hint.setText(SPACE_HINT if self.capture_mode=='target' else '跟随屏幕提示，本模式无需空格。')
        description=self.extra.get(action,describe(action))
        if self.role in ('click_move','test_move'):
            description='缓慢移动手腕，同时'+description
        self.cue.setText(['准备 · 保持当前姿势，等下一条提示：'+description,
                          '现在做 · '+description,
                          '结束动作，回到自然姿势'][phase])
        self.emit_event('cue_requested')
        self.cue.pending=True; self.cue.update()
    def on_painted(self):
        if not self.active or self.waiting: return
        self.emit_event('cue_painted',request_to_paint_ms=(time.monotonic_ns()-self.requested)/1e6)
        self.deadline=time.monotonic()+self.times[self.phase]
    def suspend(self,reason):
        if not self.active or self.waiting: return
        self.emit_event('trial_invalid',reason=reason)
        self.space_onset=None
        self.waiting=True; self.deadline=None; self.cue.pending=False; self.cue.setText('已暂停 · 本次尝试作废')
        self.status.setText('原始数据继续保存；恢复后重新准备当前动作。')
    def continue_trial(self):
        if self.active and self.waiting and self.healthy():
            self.attempt+=1; self.waiting=False; self.set_phase(0)

    def advance_trial(self):
        self.emit_event('trial_complete')
        if self.index+1==len(self.order):
            self.finish('completed')
        else:
            self.index+=1; self.attempt=1; self.set_phase(0)
    def tick(self):
        if not self.active: return
        try:
            if not self.healthy():
                self.suspend('emg_stale_or_recording_lost')
                if self.owner.engine.recorder is not self.rec or self.rec.error: self.finish('recording_lost')
                return
            if not self.waiting and self.owner.engine.segment!=self.trial_segment:
                self.suspend('segment_changed')
                return
            if self.waiting or self.deadline is None: return
            now=time.monotonic()
            self.status.setText(f'第 {self.index+1}/{len(self.order)} 轮 · 尝试 {self.attempt} · 剩余 {max(0,self.deadline-now):.1f}s')
            if now<self.deadline: return
            if now-self.deadline>.25: self.suspend('ui_deadline_missed'); return
            if self.phase<2: self.set_phase(self.phase+1)
            else: self.advance_trial()
        except Exception as exc:
            self.suspend('callback_error'); self.status.setText(str(exc))
    def finish(self,reason):
        self._release_keys()
        if not self.active: return
        engine=self.owner.engine
        try:
            if reason!='completed': self.emit_event('trial_invalid',reason=reason)
            self.emit_event('session_end',reason=reason)
        except Exception:
            LOG.exception('guide session_end emit failed')
        finally:
            self.active=False; self.deadline=None; self.cue.pending=False
            self.space_onset=None
            self._release_keys()
        path=getattr(self.rec,'path',None)
        try:
            if engine.recorder is self.rec: engine.end_record()
        except Exception as exc:
            LOG.exception('guided end_record failed'); self.flash('结束保存失败：'+str(exc),12)
        self.lock_fields(False); self.cue.setText('引导结束：'+reason)
        self.status.setText('数据目录：'+str(path))
        if reason in ('completed','user_stop') and path is not None:
            try: self.finalize_labels(path)
            except Exception as exc:
                LOG.exception('guided finalize failed')
                self.flash('保存提示或标签失败：'+str(exc),14)
    # ---------- R2: post-recording prompt + final labels ----------
    def flash(self,text,seconds=10):
        try:
            self.status.setText(text)
            owner=getattr(self,'owner',None)
            if owner is not None and hasattr(owner,'flash'): owner.flash(text,seconds)
        except Exception: LOG.exception('guided flash failed')
    def ask(self,title,text):
        return W.QMessageBox.question(self,title,text,
            W.QMessageBox.StandardButton.Yes|W.QMessageBox.StandardButton.No,
            W.QMessageBox.StandardButton.No)
    def wait_for_writers(self,engine,timeout=15.0):
        """Pump the UI while the recorder thread flushes the CSVs (bounded wait)."""
        end=time.monotonic()+timeout
        app=W.QApplication.instance()
        while any(w.thread.is_alive() for w in list(engine.writers)):
            if time.monotonic()>=end: return False
            if app is not None: app.processEvents()
            time.sleep(.02)
        return True
    def open_editor(self,folder):
        command=[sys.executable,str(ROOT/'studio_qt.py'),'--replay',str(folder)]
        try:
            with open(ROOT/'guided_editor_windows.log','a',encoding='utf-8') as log:
                subprocess.Popen(command,cwd=str(ROOT),stdout=log,stderr=log,close_fds=True)
        except Exception as exc:
            LOG.exception('guided replay editor launch failed')
            self.flash('打开微调窗口失败：'+str(exc),14); return False
        self.flash('已打开微调窗口：改完点「保存标签」即为最终结果',14)
        return True
    def finalize_labels(self,path):
        folder=Path(path)
        recorder=self.rec
        if not self.wait_for_writers(self.owner.engine):
            self.flash('文件仍在落盘，请稍后打开回放',12)
            return
        if recorder.error:
            self.flash('录制写入失败：'+str(recorder.error),14)
            return
        try:
            report=recorder.quality
            if not report:
                raise ValueError('请检查日志后单独运行 session_qc.py')
            summary=report['status']+' '+ ' / '.join(map(str,report['issues'][:3]))
        except Exception as exc:
            LOG.exception('quality check failed')
            summary='质检未完成 '+str(exc)
        answer=self.ask('记录已保存',f'自动质检 {summary}\n记录已保存到 {folder}。\n'
                        '回放会显示已完成的引导试次和有效的空格起止。现在打开回放核对吗？')
        if answer==W.QMessageBox.StandardButton.Yes:
            self.open_editor(folder)
    def closeEvent(self,event):
        try: self.finish('window_closed')
        finally: self._release_keys()
        event.accept()
