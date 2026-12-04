"""Offline regression cases for units, missing evidence, excluded flights and event timing."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'draw'))
from phase_features import GROUPS, HZ, KEYS, STEP, WIDTH, extract, feature_block
from phase_scoring import calibrated_groups, evidence, historical, references


class PhaseFeaturesTest(unittest.TestCase):
    def test_gaps_and_phase_edges(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp)/'synth_plane11_20260101_000000_0001.csv'
            t = np.arange(800)/HZ
            t[400:] += .5
            frame = pd.DataFrame(dict(T=[str(pd.Timedelta(seconds=n)).split()[-1] for n in t],
                                      K1=70,K2=70,N_TC=1000,H_p=100))
            frame.to_csv(path,index=False)
            spans = [dict(start=a,end=b,label=p) for a,b,p in
                     [(0,299,'空中爬升'),(300,779,'空中下降'),(780,799,'单发运行')]]
            with patch('phase_features.classify',return_value={'phase':spans}):
                rows,_ = extract(path)
            for r in rows.itertuples():
                self.assertFalse(any(r.起行 < boundary <= r.末行 for boundary in (300,400,780)))
                self.assertLess(r.末行,780)
            self.assertTrue(rows[rows.类型=='短段']['频谱|K1|主频Hz'].isna().all())

    def test_zero_energy_and_coherence(self):
        t = np.arange(1024)/HZ
        x = np.column_stack([np.sin(2*np.pi*2*t),np.sin(2*np.pi*2*t+.5),np.full(len(t), 100)])
        windows = x[np.arange(0,769,STEP)[:,None]+np.arange(WIDTH)]
        f = feature_block(windows)
        self.assertTrue(np.allclose(f['频谱|K1|主频Hz'],2))
        self.assertGreater(f['频谱|K1|1–4Hz占比'][0],.99)
        self.assertTrue(np.isnan(f['频谱|N_TC|主频Hz']).all())
        self.assertTrue(np.isnan(f['关系|双发均值→N_TC|响应时滞秒']).all())
        c = f['关系|K1→K2|1–4Hz相干性']
        self.assertTrue(np.isnan(c[:12]).all())
        self.assertAlmostEqual(c[12],1,places=5)

    def test_injected_cases_trigger_in_the_correct_segment(self):
        rng = np.random.default_rng(23)
        signal = np.repeat(rng.uniform(-2,2,400),8)
        frames = []
        steps = np.arange(0,24*STEP,STEP)
        for run in range(1,8):
            a = 69+signal[:2048]
            b = a.copy()
            cooler = 40000+100*(a-69)
            if run == 5: b[512:1536] = a[480:1504]  # two-second lag
            if run == 6: cooler[512:1536] += 2500*np.sin(2*np.pi*2*np.arange(1024)/HZ)
            if run == 7: cooler[512:1536] -= 4000  # same load, lower response
            x = np.column_stack([a,b,cooler])[steps[:,None]+np.arange(WIDTH)]
            f = feature_block(x)
            meta = pd.DataFrame(dict(zip(KEYS,[run,'空中高度平稳',0,'窗',steps,steps+WIDTH-1,
                steps/HZ,(steps+WIDTH-1)/HZ,0,0,f['水平|K1|中位数'],f['水平|K2|中位数']])))
            frames.append(pd.concat([meta,pd.DataFrame(f)],axis=1))
        rows = pd.concat(frames,ignore_index=True)
        names = list(f)
        order = {i:i for i in range(1,8)}
        center,width,counts,past,hz = references(rows,names,order)
        z = (rows[names].to_numpy()-center)/width
        groups = calibrated_groups(rows,names,z)
        checks = [(5,'关系|K1→K2|响应时滞秒',1),
                  (6,'频谱|N_TC|1–4Hz功率',1),(7,'关系|N_TC~负荷|同负荷转速',-1)]
        for run,name,sign in checks:
            i = rows.index[(rows.轮次==run)&(rows.起行==640)][0]
            j = names.index(name)
            self.assertEqual(counts[i,j],6)
            family = name.split('|')[0]
            self.assertGreater(sign*z[i,j],groups[family][2][i])
            if run==5: self.assertEqual(rows[name].iat[i],2.)
            event = evidence(rows,names,groups,center,width,counts,[family])
            located = event[(event.轮次==run)&(event.起行<1536)&(event.末行>=512)]
            self.assertFalse(located.empty)
            self.assertTrue((located.首次满足秒 >= (512-STEP)/HZ).all())
        self.assertTrue(np.isnan(past[rows.轮次<=3]).all())
        frozen = historical(rows,names,past,hz,order)
        mask = rows.轮次.le(6)
        shorter = rows[mask].copy()
        _,_,_,early,ez = references(shorter,names,{i:i for i in range(1,7)})
        prefix = historical(shorter,names,early,ez,{i:i for i in range(1,7)})
        cols = ['轮次','工况','类型','特征','历史参照残差中位数','正累计','负累计']
        comparable = frozen[frozen.轮次<=6][cols].merge(prefix[cols],on=cols[:4],suffixes=('_a','_b'))
        self.assertTrue(len(comparable)>0)
        for col in cols[4:]: np.testing.assert_allclose(comparable[col+'_a'],comparable[col+'_b'],equal_nan=True)


if __name__ == '__main__':
    unittest.main()

