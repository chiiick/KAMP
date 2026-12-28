"""LightGBM의 새 관측 반영·미래 교란 차단을 실제 제출 CSV로 검사한다."""
from pathlib import Path
import sys,unittest
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data import load_grid
from ml_model import ResidualLightGBM

class OnlineObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid,_=load_grid(ROOT/'data/okm_augumented_2021.csv')
        cls.cutoff=pd.Timestamp('2021-07-31 23:00')
        cls.full=ResidualLightGBM(cls.cutoff).fit(cls.grid)
        cls.prefix=ResidualLightGBM(cls.cutoff).fit(cls.grid.loc[:cls.cutoff])

    def test_new_observations_match_full_history_fit(self):
        for origin in pd.to_datetime(['2021-08-03 23:00','2021-08-08 23:00','2021-09-13 23:00']):
            with self.subTest(origin=origin):
                np.testing.assert_allclose(self.full.predict(self.grid,origin),
                                           self.prefix.predict(self.grid.loc[:origin],origin),rtol=0,atol=1e-10)

    def test_future_values_do_not_change_predictions(self):
        origin=pd.Timestamp('2021-08-03 23:00')
        altered=self.grid.copy()
        altered.loc[altered.index>origin,altered.select_dtypes(include='number').columns]=1234567.
        np.testing.assert_array_equal(self.full.predict(self.grid,origin),self.full.predict(altered,origin))

    def test_missing_origin_observation_is_rejected(self):
        origin=pd.Timestamp('2021-08-03 23:00')
        incomplete=self.grid.loc[:origin].copy()
        incomplete.loc[origin,'power']=np.nan
        with self.assertRaises(ValueError): self.full.predict(incomplete,origin)

if __name__=='__main__':unittest.main()
