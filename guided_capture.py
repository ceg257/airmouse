"""Non-blocking guided cues. Events are cue observations, NOT action truth.

Space key (R1): while recording, keyPress = action start / keyRelease = action end
are written as ``<prefix>key_onset`` / ``<prefix>key_offset`` events (prefix is
``guide_`` for target mode, ``capture_`` otherwise).  Auto-repeat is ignored.
The paired (phase==1) intervals become the final labels (R2):
``events.edited.csv`` in the replay clock = seconds since the first EMG row.
"""
import json, logging, random, subprocess, sys, time
from pathlib import Path
from PySide6 import QtCore, QtWidgets as W
from capture_protocol import PRESETS, describe
import replay_labels

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger('wave')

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
        self.setWindowTitle('引导采集 · 提示时间 ≠ 动作起点'); self.resize(620,390)
        lay=W.QVBoxLayout(self)
        self.mode=W.QComboBox()
        for title, key in [('目标手势','target'), ('常见干扰','distractor'),
                           ('明确静息','rest'), ('连续使用背景（无目标）','background')]:
            self.mode.addItem(title,key)
        lay.addWidget(self.mode)
        self.actions=W.QLineEdit()
        lay.addWidget(W.QLabel('事件代码（逗号分隔，可删减）')); lay.addWidget(self.actions)
        form=W.QFormLayout(); self.reps=W.QSpinBox(); self.reps.setRange(1,100); self.reps.setValue(5); form.addRow('每类次数',self.reps)
        self.durations=[]
        for name,limit in [('准备秒',30),('执行 / 记录秒',600),('释放与回位秒',30)]:
            w=W.QSpinBox(); w.setRange(1,limit); self.durations.append(w); form.addRow(name,w)
        lay.addLayout(form)
        self.plan=W.QLabel(); self.plan.setWordWrap(True); lay.addWidget(self.plan)
        self.mode.currentIndexChanged.connect(self.apply_preset)
        self.actions.textChanged.connect(self.update_plan)
        for field in [self.reps,*self.durations]:
            field.valueChanged.connect(self.update_plan)
        self.apply_preset()
        self.cue=Cue('开始前确认已连接，九通道波形正常'); self.cue.setWordWrap(True); self.cue.setStyleSheet('font-size:24px;padding:18px;color:#53d9c0'); lay.addWidget(self.cue)
        self.key_hint=W.QLabel('空格键：执行提示出现后按下 = 动作开始，松开 = 动作结束'
                               '（每次按下/松开都会记录；自动重复忽略）')
        self.key_hint.setWordWrap(True); self.key_hint.setStyleSheet('color:#eac267;'); lay.addWidget(self.key_hint)
        self.status=W.QLabel('自动保存原始信号；提示仅作为待审核标签。执行提示出现后：按空格开始 / 松开结束。'); self.status.setWordWrap(True); lay.addWidget(self.status)
        row=W.QHBoxLayout(); lay.addLayout(row)
        self.start=W.QPushButton('开始引导'); self.pause=W.QPushButton('暂停 / 重做本轮'); self.resume=W.QPushButton('继续（从准备重来）'); self.stop=W.QPushButton('结束引导')
        for b in (self.start,self.pause,self.resume,self.stop): row.addWidget(b)
        self.start.clicked.connect(self.begin); self.pause.clicked.connect(lambda:self.suspend('manual_pause')); self.resume.clicked.connect(self.continue_trial); self.stop.clicked.connect(lambda:self.finish('user_stop'))
        self.cue.painted.connect(self.on_painted)
        self.timer=QtCore.QTimer(self); self.timer.setTimerType(QtCore.Qt.PreciseTimer); self.timer.timeout.connect(self.tick); self.timer.start(25)
        # R1: keyboard state. key_marks = in-memory copy of every emitted key event
        # (same timeline_s as its events.csv row) so pairing never depends on disk IO.
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.key_marks=[]; self.last_emit=None; self._key_filter=False

    def action_codes(self):
        return list(dict.fromkeys(code.strip() for code in self.actions.text().split(',') if code.strip()))

    def update_plan(self):
        count=len(self.action_codes())*self.reps.value()
        seconds=count*sum(field.value() for field in self.durations)
        self.plan.setText(f'{count} 次 · 提示计划 {seconds // 60} 分 {seconds % 60} 秒 · '
                          '若做错或误做目标，可暂停并重做本次')

    def apply_preset(self):
        codes,repetitions,times=PRESETS[self.mode.currentData()]
        self.actions.setText(','.join(codes))
        self.reps.setValue(repetitions)
        for field,value in zip(self.durations,times):
            field.setValue(value)
        self.update_plan()

    def lock_fields(self,locked):
        for field in [self.mode,self.actions,self.reps,*self.durations]:
            field.setEnabled(not locked)
        self.start.setEnabled(not locked)

    def emit_event(self,kind,**extra):
        e=self.owner.engine
        with e.lock:
            if not self.rec or e.recorder is not self.rec: return False
            payload=dict(trial=self.index+1,attempt=self.attempt,action=self.order[self.index],
                         phase=self.phase,review='unreviewed',capture_mode=self.capture_mode,**extra)
            # Existing gesture readers only process the guide_ namespace.
            prefix='guide_' if self.capture_mode=='target' else 'capture_'
            timeline=float(e.latest)
            self.rec.put(('event',[time.time_ns(),time.monotonic_ns(),timeline,e.segment,json.dumps(payload,ensure_ascii=False),prefix+kind]))
            self.last_emit=dict(event=prefix+kind,timeline_s=timeline,segment=e.segment,payload=payload)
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
        if not self.active: return False
        in_execute=(self.phase==1)
        if not self.emit_event('key_onset' if pressed else 'key_offset',
                               key='Space',source='key',in_execute=in_execute):
            return False
        last=self.last_emit or {}
        self.key_marks.append(dict(kind='onset' if pressed else 'offset',
                                   timeline_s=last.get('timeline_s'),segment=last.get('segment'),
                                   trial=last.get('payload',{}).get('trial'),attempt=last.get('payload',{}).get('attempt'),
                                   action=last.get('payload',{}).get('action'),phase=self.phase,
                                   in_execute=in_execute))
        self.status.setText(f"第 {self.index+1}/{len(self.order)} 轮 · 尝试 {self.attempt} · "
                            f"已记录按键{'开始' if pressed else '结束'}"
                            + ('（执行相）' if in_execute else '（非执行相，不配对）'))
        return True
    def key_intervals(self):
        """Pair the last phase==1 onset with the first offset after it, per trial/attempt.

        An offset is required: a trial without one yields no interval (never
        synthesised from the cue timing).  Times are events.csv ``timeline_s``.
        """
        groups={}
        for mark in self.key_marks:
            if mark.get('timeline_s') is None: continue
            groups.setdefault((mark.get('segment'),mark.get('trial'),mark.get('attempt')),[]).append(mark)
        intervals=[]
        for marks in groups.values():
            onset_index=None
            for index,mark in enumerate(marks):
                if mark['kind']=='onset' and mark.get('in_execute'): onset_index=index
            if onset_index is None: continue
            onset=marks[onset_index]
            offset=next((mark for mark in marks[onset_index+1:] if mark['kind']=='offset'),None)
            if offset is None: continue
            start=float(onset['timeline_s']); end=float(offset['timeline_s'])
            if end<=start: continue
            intervals.append(dict(label=onset.get('action'),start=start,end=end,source='key',
                                  trial=onset.get('trial'),attempt=onset.get('attempt')))
        intervals.sort(key=lambda item: (item['start'],item['end']))
        return intervals
    def begin(self):
        if self.active: return
        e=self.owner.engine
        try:
            if e.source=='REPLAY': raise ValueError('回放不能用于引导采集')
            if e.recorder: raise ValueError('请先结束当前保存，再开始独立引导记录')
            if any(w.thread.is_alive() for w in e.writers): raise ValueError('等待上一份文件写完')
            self.capture_mode=self.mode.currentData()
            actions=self.action_codes()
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
            self.key_marks=[]; self.last_emit=None
            e.start_record(self.owner.config['output'],self.owner.config['subject']); self.rec=e.recorder
            self.active=True; self.waiting=False
            self._install_key_filter(); self.setFocus()
            self.emit_event('session_start',order=self.order,durations=self.times,clock='host_monotonic_ns',timing='paint callback; no display/BLE latency correction')
            self.lock_fields(True)
            self.set_phase(0)
        except Exception as exc: W.QMessageBox.warning(self,'无法开始',str(exc))
    def set_phase(self,phase):
        self.phase=phase; self.deadline=None; self.requested=time.monotonic_ns()
        action=self.order[self.index]
        if self.capture_mode=='target':
            hold=action in {'pinch','clutch_thumb_ring'}
            execute=('捏合并保持到松开提示：' if hold else '自然点击一次：')+describe(action)
            release='松开，回到自然姿势' if hold else '自然回位，放松'
        else:
            execute=describe(action)
            release='结束本段，回到准备姿势'
        self.cue.setText(['保持准备姿势，等执行提示：'+describe(action),execute,release][phase])
        if phase==0:
            self.trial_segment=self.owner.engine.segment
        self.emit_event('cue_requested')
        self.cue.pending=True; self.cue.update()
    def on_painted(self):
        if not self.active or self.waiting: return
        self.emit_event('cue_painted',request_to_paint_ms=(time.monotonic_ns()-self.requested)/1e6)
        self.deadline=time.monotonic()+self.times[self.phase]
    def suspend(self,reason):
        if not self.active or self.waiting: return
        self.emit_event('trial_invalid',reason=reason)
        self.waiting=True; self.deadline=None; self.cue.pending=False; self.cue.setText('已暂停 · 本次尝试作废')
        self.status.setText('原始数据继续保存；恢复后重新准备当前动作。')
    def continue_trial(self):
        if self.active and self.waiting and self.healthy():
            self.attempt+=1; self.waiting=False; self.set_phase(0)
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
            else:
                self.emit_event('trial_complete')
                if self.index+1==len(self.order): self.finish('completed')
                else: self.index+=1; self.attempt=1; self.set_phase(0)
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
    def save_key_labels(self,folder,intervals):
        """Write key-derived intervals to events.edited.csv in replay-clock seconds.

        events.csv timeline_s is the full display clock; events.edited.csv is in
        seconds since the first EMG row (that is what the replay window and the
        MLP reader expect), so subtract that origin.
        """
        origin=replay_labels.timeline_origin(folder)
        if origin is None:
            raise ValueError('记录中没有 EMG timeline_s 列，无法换算标签时间')
        shifted=[dict(label=item['label'],source='key',
                      start=float(item['start'])-origin,end=float(item['end'])-origin)
                 for item in intervals]
        shifted=[item for item in shifted if item['end']>item['start']]
        if not shifted:
            raise ValueError('按键区间换算后为空')
        return replay_labels.save(folder,shifted)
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
        if not self.wait_for_writers(self.owner.engine):
            self.flash('写盘超时：标签已保存，但文件可能仍在落盘，请稍后检查目录',12)
        intervals=self.key_intervals()
        saved=False
        if intervals:
            try:
                edited,backup=self.save_key_labels(folder,intervals); saved=True
                self.status.setText(f'按键标签已写入 {edited.name} · {len(intervals)} 段'
                                    +(f'（原 events.csv 备份 {backup.name}）' if backup else ''))
            except Exception as exc:
                LOG.exception('key label save failed')
                self.flash('写入按键标签失败：'+str(exc),14)
        if intervals:
            answer=self.ask('记录已保存',f'记录已保存到 {folder}。是否微调动作起止？')
            if answer==W.QMessageBox.StandardButton.Yes:
                self.open_editor(folder)
            elif saved:
                self.flash(f'{len(intervals)} 段按键标签已是最终标签（events.edited.csv），保持现状',14)
        else:
            answer=self.ask('记录已保存',f'记录已保存到 {folder}。未采集到按键起止，是否进入手动标注？')
            if answer==W.QMessageBox.StandardButton.Yes:
                self.open_editor(folder)
            else:
                self.flash('未写 events.edited.csv；events.csv 保持原始事件，可在回放窗口手动标注',14)
    def closeEvent(self,event):
        try: self.finish('window_closed')
        finally: self._release_keys()
        event.accept()
