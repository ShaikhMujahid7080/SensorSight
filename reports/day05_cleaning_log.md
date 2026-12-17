# Day 05 Cleaning Decisions

Synthetic corruption uses fixed seed 202605. Statistical outliers are evaluated against the source `Machine failure` label.

| Column | Problem found | Count | Decision | Why |
| --- | --- | --- | --- | --- |
| UDI / all columns | Duplicate records | 100 | Drop duplicate UDI rows (keep first) | UDI is the unique source-record key; copied rows add no new machine reading. |
| Type | Inconsistent categories | 60 | Strip whitespace, uppercase, map HIGH to H; unknowns become missing | The dataset defines only L, M, and H; aliases and case variants map to those labels. |
| Torque [Nm] | Physically impossible values | 5 | Set values outside [0, 200] to missing | Values beyond broad physical operating limits are data errors, not credible failure signals. |
| Tool wear [min] | Physically impossible values | 5 | Set values outside [0, 500] to missing | Values beyond broad physical operating limits are data errors, not credible failure signals. |
| Rows with >=3 gaps | Too many missing fields | 19 | Drop rows before imputation | Three or more missing sensor/category fields leave too little information for a reliable record. |
| Air temperature [K] | Missing values | 295 | Median imputation (300.1) | Sensor distributions can be skewed; the median is robust to extreme readings. |
| Process temperature [K] | Missing values | 295 | Median imputation (310.1) | Sensor distributions can be skewed; the median is robust to extreme readings. |
| Rotational speed [rpm] | Missing values | 296 | Median imputation (1503) | Sensor distributions can be skewed; the median is robust to extreme readings. |
| Torque [Nm] | Missing values | 319 | Median imputation (40.1) | Sensor distributions can be skewed; the median is robust to extreme readings. |
| Tool wear [min] | Missing values | 302 | Median imputation (108) | Sensor distributions can be skewed; the median is robust to extreme readings. |
| Type | Missing values | 299 | Mode imputation (L) | Product types are categorical; the mode preserves a valid category without inventing a new type. |
| Air temperature [K] | IQR (1.5 x IQR) | 8 | Cap at IQR bounds | Only 0/8 IQR outliers are source-labeled failures (0.00%, below the dataset baseline 3.40%); cap this low-association group, which includes the deliberately injected extremes. |
| Air temperature [K] | Z-score (\|z\| > 3) | 8 | Cap at IQR bounds | Only 0/8 IQR outliers are source-labeled failures (0.00%, below the dataset baseline 3.40%); cap this low-association group, which includes the deliberately injected extremes. |
| Process temperature [K] | IQR (1.5 x IQR) | 10 | Cap at IQR bounds | Only 0/10 IQR outliers are source-labeled failures (0.00%, below the dataset baseline 3.40%); cap this low-association group, which includes the deliberately injected extremes. |
| Process temperature [K] | Z-score (\|z\| > 3) | 8 | Cap at IQR bounds | Only 0/10 IQR outliers are source-labeled failures (0.00%, below the dataset baseline 3.40%); cap this low-association group, which includes the deliberately injected extremes. |
| Rotational speed [rpm] | IQR (1.5 x IQR) | 457 | Keep plausible statistical outliers; do not cap or remove | 35/457 flagged records are source-labeled failures (7.66%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
| Rotational speed [rpm] | Z-score (\|z\| > 3) | 166 | Keep plausible statistical outliers; do not cap or remove | 33/166 flagged records are source-labeled failures (19.88%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
| Torque [Nm] | IQR (1.5 x IQR) | 99 | Keep plausible statistical outliers; do not cap or remove | 70/99 flagged records are source-labeled failures (70.71%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
| Torque [Nm] | Z-score (\|z\| > 3) | 33 | Keep plausible statistical outliers; do not cap or remove | 26/33 flagged records are source-labeled failures (78.79%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
| Tool wear [min] | IQR (1.5 x IQR) | 8 | Keep plausible statistical outliers; do not cap or remove | 1/8 flagged records are source-labeled failures (12.50%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
| Tool wear [min] | Z-score (\|z\| > 3) | 8 | Keep plausible statistical outliers; do not cap or remove | 1/8 flagged records are source-labeled failures (12.50%); this is at/above the 3.40% dataset baseline, so preserve potentially useful failure signals. |
