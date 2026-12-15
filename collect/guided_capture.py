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

import numpy as np
from capture_steps import BLOCKS, TASKS, TITLES, SUBJECT, preset, expected, progress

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
        self.task=W.QComboBox()
        self.setMinimumWidth(660)
        for name,(title,_) in TASKS.items():
            self.task.addItem(title,name)
        self.mode=W.QComboBox()
        self.next_step=W.QPushButton('下一待录项')
        row=W.QHBoxLayout()
        for widget in (self.task,self.mode,self.next_step):
            row.addWidget(widget)
        lay.addLayout(row)
        self.overview=W.QLabel()
        self.overview.setWordWrap(True)
        lay.addWidget(self.overview)
        self.history={}
        self.live_check=0
        self.live_warning=W.QLabel()
        self.live_warning.setStyleSheet('color:#eac267')
        self.live_warning.setWordWrap(True)
        self.live_warning.hide()
        lay.addWidget(self.live_warning)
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
        self.timing_label=W.QLabel('动作步进')
        timing_row.addWidget(self.timing_label)
        timing_row.addWidget(self.timing,1)
        lay.addLayout(timing_row)
        self.actions=W.QLineEdit()
        self.codes_label=W.QLabel('事件代码（逗号分隔，可删减）'); lay.addWidget(self.codes_label); lay.addWidget(self.actions)
        form=W.QFormLayout(); self.reps=W.QSpinBox(); self.reps.setRange(1,100); self.reps.setValue(5); form.addRow('每类次数',self.reps)
        self.durations=[]
        for name,limit in [('准备秒',30),('执行 / 记录秒',600),('释放与回位秒',30)]:
            w=W.QSpinBox(); w.setRange(1,limit); self.durations.append(w); form.addRow(name,w)
        self.parameters=W.QWidget()
        self.parameters.setLayout(form)
        lay.addWidget(self.parameters)
        self.plan=W.QLabel(); self.plan.setWordWrap(True); lay.addWidget(self.plan)
        self.mode.currentIndexChanged.connect(self.apply_preset)
        self.timing.currentIndexChanged.connect(self.update_plan)
        self.actions.textChanged.connect(self.update_plan)
        for field in [self.reps,*self.durations]:
            field.valueChanged.connect(self.update_plan)
        self.sixth.textChanged.connect(self.update_plan)
        self.task.currentIndexChanged.connect(self.change_task)
        self.identity.textChanged.connect(self.refresh_steps)
        self.identity.textChanged.connect(self.select_pending)
        self.identity.textEdited.connect(self.reset_prompt)
        self.sixth.textChanged.connect(self.refresh_steps)
        self.next_step.clicked.connect(self.select_pending)
        self.change_task()
        self.cue=Cue('开始前确认已连接，九通道波形正常'); self.cue.setWordWrap(True); self.cue.setStyleSheet('font-size:24px;padding:18px;color:#53d9c0'); lay.addWidget(self.cue)
        self.key_hint=W.QLabel(SPACE_HINT)
        self.key_hint.setWordWrap(True); self.key_hint.setStyleSheet('color:#eac267;'); lay.addWidget(self.key_hint)
        self.status=W.QLabel('引导按设置的准备、执行、回位时间自动前进。'); self.status.setWordWrap(True); lay.addWidget(self.status)
        row=W.QHBoxLayout(); lay.addLayout(row)
        self.start=W.QPushButton('开始引导'); self.pause=W.QPushButton('暂停 / 重做本轮'); self.resume=W.QPushButton('继续（从准备重来）'); self.stop=W.QPushButton('结束引导')
        for b in (self.start,self.pause,self.resume,self.stop): row.addWidget(b)
        for button in (self.start,self.pause,self.resume,self.stop,self.next_step):
            button.setAutoDefault(False)
        self.start.clicked.connect(self.begin); self.pause.clicked.connect(lambda:self.suspend('manual_pause')); self.resume.clicked.connect(self.continue_trial); self.stop.clicked.connect(lambda:self.finish('user_stop'))
        self.cue.painted.connect(self.on_painted)
        self.timer=QtCore.QTimer(self); self.timer.setTimerType(QtCore.Qt.PreciseTimer); self.timer.timeout.connect(self.tick); self.timer.start(25)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._key_filter=False

    def reset_prompt(self):
        if not self.active:
            self.cue.setText('开始前确认已连接，九通道波形正常')
            self.status.setText('请核对佩戴编号和当前步骤。')

    def change_task(self):
        task=self.task.currentData()
        custom=task=='custom'
        with QtCore.QSignalBlocker(self.mode):
            self.mode.clear()
            for i,role in enumerate(TASKS[task][1],1):
                title='静息校准' if role=='rest' and not custom else TITLES[role]
                self.mode.addItem(title if custom else f'{i} · {title}',role)
        for widget in (self.overview,self.next_step):
            widget.setVisible(not custom)
        for widget in (self.actions,self.codes_label,self.timing_label,self.timing,self.parameters):
            widget.setVisible(custom)
        self.sixth.setVisible(task=='multi')
        self.apply_preset()
        self.refresh_steps()
        self.select_pending()

    def refresh_steps(self):
        task=self.task.currentData()
        if self.active or task=='custom':
            return
        subject=self.identity.text().strip()
        self.history=progress(self.owner.config['output'],subject,task,self.sixth.text().strip(),
                              self.owner.engine.source)
        self.render_steps()

    def remaining(self):
        return [r for r in TASKS[self.task.currentData()][1] if not self.history.get(r,{}).get('done')]

    def select_pending(self):
        if self.task.currentData()!='custom' and self.remaining():
            self.mode.setCurrentIndex(self.mode.findData(self.remaining()[0]))

    def render_steps(self):
        task=self.task.currentData()
        if task=='custom' or self.active:
            return
        roles=TASKS[task][1]
        pending=self.remaining()
        seconds=0
        details=[]
        for i,role in enumerate(roles):
            item=self.history.get(role,{})
            title='静息校准' if role=='rest' else TITLES[role]
            self.mode.setItemText(i,f"{i+1} · {title}  {item.get('state','待录')}")
            if item:
                details.append(item['folder']+'  '+item['state']+'  '+' / '.join(item.get('issues',[])))
            if role in pending:
                counts,times=expected(role,self.sixth.text().strip())
                seconds+=sum(counts.values())*sum(times)
        reviews=[TITLES[r] for r in roles if self.history.get(r,{}).get('state')=='待复核']
        tip='同一次佩戴全程不摘带。'
        if task=='multi':
            tip='建议每人 3 次独立佩戴。摘下重戴后更换 wear 编号。'
        if not SUBJECT.fullmatch(self.identity.text().strip()):
            tip='请先填编号，如 P02_wear01。'+tip
        todo='、'.join('静息校准' if r=='rest' else TITLES[r] for r in pending) if pending else '已录齐，请核对质检和实际动作'
        self.overview.setText(f'{tip}\n已录 {len(roles)-len(pending)}/{len(roles)} 项 · 计划剩余 {seconds//60} 分 {seconds%60:02d} 秒 · '
                              +('待录 '+todo if pending else todo)
                              +('\n待复核  '+'、'.join(reviews) if reviews else ''))
        self.overview.setToolTip('\n'.join(details))
        self.next_step.setEnabled(bool(pending))

    def action_codes(self):
        return list(dict.fromkeys(code.strip() for code in self.actions.text().split(',') if code.strip()))

    def uses_space(self):
        return self.mode.currentData()=='target' and self.timing.currentData()=='space'

    def update_plan(self):
        count=(len(self.action_codes())+int(self.mode.currentData() in ('cal_target','test_still') and bool(self.sixth.text().strip())))*self.reps.value()
        self.timing.setEnabled(not self.active and self.mode.currentData()=='target')
        editable=not self.active and self.task.currentData()=='custom'
        self.reps.setEnabled(editable)
        for field in self.durations:
            field.setEnabled(editable and not self.uses_space())
        if self.uses_space():
            self.plan.setText(f'{count} 次 · {SPACE_CONTROL_HINT}')
            return
        seconds=count*sum(field.value() for field in self.durations)
        if self.task.currentData()!='custom':
            a,b,c=[field.value() for field in self.durations]
            self.plan.setText(f'每类 {self.reps.value()} 次，共 {count} 次 · 准备 {a} 秒 / 执行 {b} 秒 / 回位 {c} 秒 · 本项 {seconds//60} 分 {seconds%60:02d} 秒')
            return
        self.plan.setText(f'{count} 次 · 提示计划 {seconds // 60} 分 {seconds % 60} 秒 · '
                          '若做错或误做目标，可暂停并重做本次')

    def apply_preset(self):
        role=self.mode.currentData()
        self.sixth.setEnabled(role in ('cal_target','test_still'))
        if role!='target':
            self.timing.setCurrentIndex(0)
        codes,repetitions,times=preset(role)
        self.actions.setReadOnly(self.task.currentData()!='custom')
        self.actions.setText(','.join(codes))
        self.reps.setValue(repetitions)
        for field,value in zip(self.durations,times):
            field.setValue(value)
        self.update_plan()
        if hasattr(self,'cue') and not self.active:
            self.cue.setText('开始前确认已连接，九通道波形正常')
            self.status.setText('做错可暂停并重做当前试次。')
            self.key_hint.setText(SPACE_HINT if role=='target' else '请跟随定时提示，无需按空格。')

    def lock_fields(self,locked):
        self.sixth.setEnabled(not locked and self.mode.currentData() in ('cal_target','test_still'))
        self.next_step.setEnabled(not locked and bool(self.remaining()))
        for field in [self.task,self.mode,self.actions,self.reps,self.identity]:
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
        self.refresh_steps()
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
            if self.task.currentData()!='custom' and not self.identity.text().strip():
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
            if self.task.currentData()!='custom':
                self.refresh_steps()
                if self.role in ('cal_target','test_still') and any(
                        item.get('state')=='类别不符' for item in self.history.values()):
                    raise ValueError('同一佩戴的动作类别不一致，请核对第六类的编码和说明')
                if self.history.get(self.role,{}).get('done'):
                    if self.ask('已有完整记录','确认仍在同一次佩戴并重新录制这项？摘戴后请先更换编号。旧文件会保留。')!=W.QMessageBox.StandardButton.Yes:
                        return
            self.order=actions*self.reps.value(); random.shuffle(self.order)
            self.times=[w.value() for w in self.durations]; self.index=0; self.attempt=1; self.phase=0
            self.space_onset=None
            with e.lock:
                e.start_record(self.owner.config['output'],subject); self.rec=e.recorder
                self.rec.meta.update(protocol='pilot_v2' if self.task.currentData()=='multi' else 'pilot_v1',capture_task=self.task.currentData(),phase_seconds=self.times,planned_order=self.order,block_role=self.role,extra_actions=self.extra)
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
        self.key_hint.setText(SPACE_HINT if self.role=='target' else '跟随屏幕提示，本模式无需空格。')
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
    def check_live(self,now):
        if now<self.live_check or self.task.currentData()=='custom':
            return
        self.live_check=now+1
        e=self.owner.engine
        # Inspect live blocks, even if the operator has scrolled the plot back.
        n=int(e.rates[16])
        with e.lock:
            chunks=[]
            length=0
            for _,v,segment,gap in reversed(e.blocks[16]):
                if segment!=e.segment: break
                chunks.append(v)
                length+=len(v)
                if gap or length>=n: break
        if length<n:
            self.live_warning.hide()
            return
        x=np.concatenate(chunks[::-1])[-n:]
        sd=x.std(axis=0)
        mid=np.median(sd)
        bad=(sd==0)|(sd<mid/20)|((mid>0)&(sd>mid*20))
        bad|=((x==32767)|(x==-32768)).mean(axis=0)>=.001
        channels='、'.join('ch'+str(i+1) for i in np.flatnonzero(bad))
        self.live_warning.setText('近 1 秒波动或饱和异常  '+channels+'，请检查接触。录制继续。')
        self.live_warning.setVisible(bool(channels))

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
            if not self.uses_space():
                self.check_live(now)
            left=max(0,self.deadline-now)
            total=int(np.ceil(left+sum(self.times[self.phase+1:])+(len(self.order)-self.index-1)*sum(self.times)))
            self.status.setText(f'第 {self.index+1}/{len(self.order)} 轮 · 尝试 {self.attempt} · 当前阶段 {left:.1f}s · 本项剩余 {total//60}:{total%60:02d}')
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
        self.live_warning.hide()
        self.cue.setText('引导结束：'+reason)
        self.status.setText('数据目录：'+str(path))
        if reason in ('completed','user_stop') and path is not None:
            try: self.finalize_labels(path)
            except Exception as exc:
                LOG.exception('guided finalize failed')
                self.flash('保存提示或标签失败：'+str(exc),14)
        self.lock_fields(False)
        self.refresh_steps()
        if reason=='completed' and path is not None and self.history.get(self.role,{}).get('folder')==Path(path).name and self.role not in self.remaining():
            self.select_pending()
            self.cue.setText(('下一项 · '+self.mode.currentText()+'，准备好后点击开始') if self.remaining()
                             else '本次佩戴已录齐，请检查待复核项')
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
        self.refresh_steps()
        note=''
        if self.task.currentData()!='custom':
            pending=self.remaining()
            note=('待录  '+'、'.join(TITLES[r] for r in pending) if pending else '本次佩戴已录齐')+'\n'
            if self.history.get(self.role,{}).get('folder')!=folder.name:
                note+='本次未计入进度，已保留原文件。\n'
        answer=self.ask('记录已保存',note+f'自动质检 {summary}\n记录已保存到 {folder}。\n'
                        '回放会显示已完成的引导试次和有效的空格起止。现在打开回放核对吗？')
        if answer==W.QMessageBox.StandardButton.Yes:
            self.open_editor(folder)
    def closeEvent(self,event):
        try: self.finish('window_closed')
        finally: self._release_keys()
        event.accept()
