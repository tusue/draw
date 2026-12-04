"""Regression checks for time alignment, phase hysteresis and causal alarms."""
import unittest

import numpy as np
import pandas as pd

from .monitor_conditions import AIR, GROUND, SOLO, START, UNKNOWN, TARGETS, classify_seconds, seconds
from .monitor_conditions import SELECTED_PHASES, OUTSIDE, selected_seconds
from .monitor import detect, flight_features


def flight(n):
    ticks = np.rint(np.arange(16*n+1) * 62.5).astype(int)
    clock = pd.Timestamp('2026-01-01 23:59:50') + pd.to_timedelta(ticks,unit='ms')
    return pd.DataFrame(dict(T=clock.strftime('%H:%M:%S.%f'),H_p=100.,K1=0.,K2=0.,N_TC=300.))


class ReplayTest(unittest.TestCase):
    def test_ground_air_confirmation_and_inactive_side(self):
        f = flight(70)
        f.loc[17:, 'K1'] = 76
        f.loc[17:32,'K2'] = 2
        f.loc[33:, 'K2'] = 74
        f.loc[16*10+1:16*19, 'H_p'] = 1200
        f.loc[16*25+1:, 'H_p'] = 1200
        f.loc[16*38+1:16*42,'K1'] = 20
        d = classify_seconds(seconds(f))
        self.assertEqual(d.at[2,'phase'], SOLO)
        self.assertTrue((d.loc[3:34,'phase'] == GROUND).all())
        self.assertTrue((d.loc[35:,'phase'] == AIR).all())
        for n in (18,315,552,671):
            part = classify_seconds(seconds(f.iloc[:n]))
            pd.testing.assert_frame_equal(part,d.loc[part.index])

    def test_missing_samples_break_scoring_and_height_is_auxiliary(self):
        f = flight(15)
        f.loc[17:,['K1','K2']] = 74.
        f.loc[33:48,'H_p'] = np.nan
        f.loc[49:64,'N_TC'] = np.nan
        d = classify_seconds(seconds(f.drop(81)))
        self.assertEqual(d.at[3,'phase'],GROUND)
        self.assertEqual(d.at[4,'phase'],GROUND)
        self.assertTrue(np.isnan(d.at[4,'N_TC']))
        self.assertEqual(d.at[6,'phase'],UNKNOWN)
        self.assertNotIn('H_p',TARGETS)

    def test_selected_phases_match_the_original_plot(self):
        frame = flight(13)
        labels = [SELECTED_PHASES[0], *SELECTED_PHASES, '空中缓爬', '单发运行']
        spans = [dict(start=i*16+1, end=(i+1)*16, label=label) for i,label in enumerate(labels)]
        # A single out-of-scope sample inside an otherwise uniform second.
        spans = spans[:1] + [dict(start=17,end=20,label=labels[1]),dict(start=21,end=21,label='无有效读数'),
                             dict(start=22,end=32,label=labels[1])] + spans[2:]
        data = selected_seconds(frame,spans)
        self.assertEqual(data.phase.tolist(),[labels[0],UNKNOWN,*labels[2:11],OUTSIDE,OUTSIDE])
        for target in TARGETS:
            _, _, _, eligible = flight_features(data,target,True,SELECTED_PHASES)
            self.assertEqual(eligible.tolist(),data.phase.isin(SELECTED_PHASES).tolist())
        self.assertEqual(len(SELECTED_PHASES),10)

    def test_start_interruption_and_alarm_clock(self):
        f = flight(20)
        f.loc[17:80,'K1'] = 9
        d = classify_seconds(seconds(f))
        self.assertEqual(d.at[5,'phase'],START)
        self.assertEqual(d.at[6,'interrupted'],'K1')
        d.loc[:,'phase'] = GROUND
        d.loc[:,'side'] = '双侧'
        values = np.array([-2.]*2+[np.nan]+[-2.]*6+[0.]*11)
        est = pd.DataFrame(dict(center=100.,actual=100+values,up=1.,down=1.,score=values,refs=4),index=d.index)
        settings = {(GROUND,'K1'):(3,None)}
        events,*_ = detect(d,est,'K1',settings,True,1.)
        self.assertEqual([(e['start'],e['first'],e['end'],e['recovered']) for e in events],[(4,6,9,12)])
        short,*_ = detect(d.iloc[:6],est.iloc[:6],'K1',settings,True,1.)
        self.assertEqual(short[0]['first'],6)


if __name__ == '__main__':
    unittest.main()

