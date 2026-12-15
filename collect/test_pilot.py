import os, json, tempfile
os.environ["QT_QPA_PLATFORM"]="offscreen"
import numpy as np
from PySide6.QtWidgets import QApplication, QWidget, QMessageBox
from guided_capture import Guide, BLOCKS
from wave_core import Engine

def main():
    app=QApplication.instance() or QApplication([])
    owner=QWidget()
    e=owner.engine=Engine(source="SIMULATED")
    e.connected=True
    e.new_segment()
    stamp=0
    def feed():
        nonlocal stamp
        stamp+=24
        e.receive(16,stamp,np.zeros((12,9),dtype=np.int16))
    with tempfile.TemporaryDirectory() as directory:
        owner.config=dict(output=directory,subject="Pilot01_wear01")
        g=Guide(owner)
        g.timer.stop()
        g.ask=lambda *_: QMessageBox.StandardButton.No
        g.identity.setText("Pilot03_wear02")
        g.sixth.setText("custom_test=测试动作")
        for role,n in zip(BLOCKS,[60,60,3,30,30,20,4]):
            g.task.setCurrentIndex(g.task.findData("click" if role.startswith("click") else "multi"))
            g.mode.setCurrentIndex(g.mode.findData(role))
            feed()
            g.begin()
            assert g.active and len(g.order)==n,(role,g.order)
            while g.active:
                for phase in range(3):
                    feed()
                    if phase: g.set_phase(phase)
                    g.on_painted()
                feed()
                g.advance_trial()
            meta=json.loads((g.rec.path/"metadata.json").read_text(encoding="utf8"))
            assert meta["block_role"]==role and meta["subject_wear"]=="Pilot03_wear02"
            qc=json.loads((g.rec.path/"quality.json").read_text(encoding="utf8"))
            assert qc["trials"]["completed"]==n and qc["status"]=="FAIL",qc
            assert not any("试次" in issue for issue in qc["issues"]),qc["issues"]
            print(role,n,"OK")
        e.shutdown()

if __name__=="__main__":
    main()
