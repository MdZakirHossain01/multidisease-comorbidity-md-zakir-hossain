| column | role | dtype | missing | unique | invalid_values | note |
|---|---|---|---|---|---|---|
| age | feature | float64 | 0 | 102 | 0 | allowed range 0-120; observed 0.08-80 |
| bmi | feature | float64 | 0 | 4247 | 0 | allowed range 8-100; observed 10.01-95.69 |
| HbA1c_level | feature | float64 | 0 | 18 | 0 | allowed range 2-20; observed 3.5-9 |
| blood_glucose_level | feature | int64 | 0 | 18 | 0 | allowed range 30-700; observed 80-300 |
| gender | feature | str | 0 | 3 | 0 | values: Female; Male; Other |
| smoking_history | feature | str | 0 | 6 | 0 | values: No Info; current; ever; former; never; not current |
| diabetes | target | int64 | 0 | 2 | 0 |  |
| hypertension | target | int64 | 0 | 2 | 0 |  |
| heart_disease | target | int64 | 0 | 2 | 0 |  |
