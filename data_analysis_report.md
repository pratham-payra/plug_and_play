# Traffic Data Analysis Report

This report provides an overview of the traffic datasets located in the `data_folder`. The datasets include traffic speed, flow, and occupancy data from various sources (METR-LA, PEMS-BAY, PEMS04, and PeMS08).

## Summary Table

| Dataset | Sensors | Timesteps | Mean Speed (mph) | Zeros (%) | Data Types |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **METR-LA** | 207 | 34,272 | 53.72 | 8.11% | Speed |
| **PEMS-BAY** | 325 | 52,116 | 62.62 | 0.00% | Speed |
| **PEMS04** | 307 | 16,992 | 63.47 | 0.00% | Speed, Flow, Occupancy |
| **PeMS08** | 170 | 17,856 | 63.76 | 0.00% | Speed, Flow, Occupancy |

---

## Detailed Analysis

### 1. METR-LA (Los Angeles Traffic)
- **Source**: Traffic speed data from Los Angeles.
- **Time Range**: 2012-03-01 00:00:00 to 2012-06-27 23:55:00.
- **Sensor Count**: 207 sensors.
- **Observations**: 
    - Average speed is approximately **53.72 mph**.
    - The dataset has a significant number of zero values (**8.11%**), which likely represent missing data or extreme congestion.
    - Data is recorded at 5-minute intervals.

### 2. PEMS-BAY (SF Bay Area Traffic)
- **Source**: Traffic speed data from the San Francisco Bay Area.
- **Time Range**: 2017-01-01 00:00:00 to 2017-06-30 23:55:00.
- **Sensor Count**: 325 sensors.
- **Observations**:
    - Average speed is **62.62 mph**, notably higher than the METR-LA dataset.
    - No missing values (zeros) were detected in the speed data.
    - Data is recorded at 5-minute intervals.

### 3. PEMS04
- **Source**: Caltrans Performance Measurement System (PeMS) District 4.
- **Timesteps**: 16,992.
- **Sensor Count**: 307 sensors.
- **Features**: Flow, Occupancy, Speed.
- **Observations**:
    - **Mean Speed**: 63.47 mph.
    - **Mean Flow**: 211.70 vehicles per interval.
    - **Mean Occupancy**: 0.0528 (approx. 5.28%).
    - Data is very clean with no zero values for speed.

### 4. PeMS08
- **Source**: Caltrans Performance Measurement System (PeMS) District 8.
- **Timesteps**: 17,856.
- **Sensor Count**: 170 sensors.
- **Features**: Flow, Occupancy, Speed.
- **Observations**:
    - **Mean Speed**: 63.76 mph.
    - **Mean Flow**: 230.68 vehicles per interval.
    - **Mean Occupancy**: 0.0651 (approx. 6.51%).
    - Similar to PEMS04, the data is clean and covers a similar scale of traffic features.

---

## Conclusion

The datasets represent two different types of traffic data collection:
1. **Speed-only datasets** (METR-LA, PEMS-BAY) which are typically used for speed prediction tasks.
2. **Multi-feature datasets** (PEMS04, PeMS08) which include flow and occupancy, providing a more comprehensive view of traffic conditions.

The METR-LA dataset is the only one with a significant amount of missing data (8.11% zeros), while the others are very consistent.
