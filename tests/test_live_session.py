import sys, tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'infer'),str(ROOT/'tools')]
import f1_double_click_trial as trial
from live_session import Session
from p01_tcn import P01
from live_report import report


class RecordingTest(unittest.TestCase):
    def test_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec=Session(tmp)
            trial.SESSION=rec
            trial.torch.set_num_threads(1)
            try:
                live=trial.TrialLive(P01(recall=True),None,lambda *a:True,.25,(True,True,True))
                for i in range(54):
                    f=SimpleNamespace(kind=16,data=np.arange(108).reshape(9,12),count=12,ts_ms=i*24)
                    rec.frame(f)
                    live.push(f)
                rec.frame(SimpleNamespace(kind=17,data=np.zeros((6,18)),count=18,ts_ms=45))
                trial.trace('mode',state='MOVE')
            finally:
                rec.close()
                trial.SESSION=None
            path=Path((Path(tmp)/'current.txt').read_text())
            rows=[json.loads(l) for l in (path/'session.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['samples'][0][1],12)
            self.assertEqual(len(rows[-4]['scores']),2)
            (path/'game.jsonl').write_text(json.dumps(dict(event='mark',label='index_click',unix_ms=rows[0]['unix_ms']))+'\n')
            stats=report(path)
            self.assertEqual(stats['dropped'],0)
            self.assertEqual(stats['events']['imu_samples'],18)
            self.assertEqual(stats['events']['inference'],54)
            self.assertEqual(stats['warmup_frames'],47)
            self.assertIn('index_click',(path/'attempts.csv').read_text(encoding='utf-8-sig'))
