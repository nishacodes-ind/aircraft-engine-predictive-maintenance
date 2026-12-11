"""Small synthetic tests validate code plumbing only; they are not NASA results."""
import unittest
import numpy as np
import pandas as pd
from src.preprocessing import ALL_COLS, SENSOR_COLS, add_training_rul, add_test_rul, constant_sensor_report
from src.signal_processing import moving_average, butterworth_lowpass, savitzky_golay, fft_spectrum
from src.features import make_features, FEATURE_COLS
from src.prediction import train_models, predict_test_engines, evaluate_predictions
from src.anomaly import fit_anomaly_detector

def synthetic_frame(engines=8, cycles=12, offset=0):
    rows=[]
    for eid in range(1,engines+1):
        for cycle in range(1,cycles+1):
            row=[eid,cycle,0.1,0.2,0.3]
            row += [float(i + 0.01*cycle + 0.03*eid) for i in range(21)]
            rows.append(row)
    return pd.DataFrame(rows,columns=ALL_COLS)

class PipelineSmokeTests(unittest.TestCase):
    def test_rul_and_feature_shapes(self):
        frame=synthetic_frame()
        labeled=add_training_rul(frame)
        self.assertEqual(labeled.loc[labeled.cycle==12,"rul"].max(),0)
        f=make_features(labeled,window=4,include_target=True)
        self.assertEqual(len(f),len(frame)); self.assertTrue(set(FEATURE_COLS).issubset(f.columns))
        self.assertAlmostEqual(f.iloc[5]["sensor_1_slope"],0.01,places=6)
        test=synthetic_frame(engines=3,cycles=7)
        rul=pd.DataFrame({"actual_rul":[5,8,10]})
        labels=add_test_rul(test,rul)
        self.assertEqual(labels[labels.cycle==7].sort_values("engine_id").rul.tolist(),[5.,8.,10.])

    def test_filters_and_spectrum(self):
        x=np.sin(np.linspace(0,4*np.pi,40))+0.1*np.cos(np.arange(40)*9)
        self.assertEqual(len(moving_average(x,5)),40)
        self.assertEqual(len(butterworth_lowpass(x)),40)
        self.assertEqual(len(savitzky_golay(x,7,2)),40)
        freq,amp=fft_spectrum(x)
        self.assertEqual(len(freq),len(amp)); self.assertGreaterEqual(freq[0],0)

    def test_train_predict_and_anomaly_smoke(self):
        train=add_training_rul(synthetic_frame(engines=10,cycles=12))
        model,metrics,features=train_models(train,window=4)
        self.assertEqual(set(metrics.model),{"Linear Regression","Random Forest"})
        test=synthetic_frame(engines=3,cycles=8)
        predictions=predict_test_engines(model,test,pd.DataFrame({"actual_rul":[2,4,6]}),window=4)
        self.assertEqual(len(predictions),3)
        self.assertIn("MAE",evaluate_predictions(predictions))
        detector=fit_anomaly_detector(features[FEATURE_COLS],contamination=0.05)
        self.assertEqual(len(detector.predict(features[FEATURE_COLS])),len(features))

if __name__=="__main__": unittest.main()
