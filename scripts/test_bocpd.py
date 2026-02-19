"""Quick test of BOCPD detector with synthetic data."""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '.')
from src.regime.bocpd_detector import BOCPDDetector, BOCPDConfig, run_bocpd_on_series

# Generate synthetic weekly returns
np.random.seed(42)
dates = pd.date_range('2020-01-03', periods=200, freq='W-FRI')
r1 = np.random.normal(0.002, 0.01, 100)
r2 = np.random.normal(-0.001, 0.04, 100)
returns = pd.Series(np.concatenate([r1, r2]), index=dates, name='SPY')

print('=== Test 1: BOCPDDetector ===')
config = BOCPDConfig()
detector = BOCPDDetector(config)

regime_out, shift_out = detector.detect(returns, returns.index[99])
print(f'Week 100 (low vol): regime={regime_out.regime_label}, ERL={regime_out.erl:.1f}, cp_prob={regime_out.cp_prob:.4f}')
print(f'  Shift: detected={shift_out.shift_detected}, severity={shift_out.shift_severity}')

regime_out2, shift_out2 = detector.detect(returns, returns.index[110])
print(f'Week 111 (after transition): regime={regime_out2.regime_label}, ERL={regime_out2.erl:.1f}, cp_prob={regime_out2.cp_prob:.4f}')
print(f'  Shift: detected={shift_out2.shift_detected}, severity={shift_out2.shift_severity}')

regime_out3, shift_out3 = detector.detect(returns, returns.index[-1])
print(f'Week 200 (deep high vol): regime={regime_out3.regime_label}, ERL={regime_out3.erl:.1f}, cp_prob={regime_out3.cp_prob:.4f}')
print(f'  Shift: detected={shift_out3.shift_detected}, severity={shift_out3.shift_severity}')

rd = regime_out3.to_dict()
sd = shift_out3.to_dict()
print(f'\nRegime keys: {sorted(rd.keys())}')
print(f'Shift keys: {sorted(sd.keys())}')

print('\n=== Test 2: run_bocpd_on_series ===')
df = run_bocpd_on_series(returns)
print(f'Shape: {df.shape}, Columns: {list(df.columns)}')
print(f'NaN: {df.isna().sum().to_dict()}')

print('\n=== Test 3: get_bocpd_features ===')
features = detector.get_bocpd_features()
print(f'Features: {features}')

print('\nAll tests passed!')
