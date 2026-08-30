# F1 Lap Time Simulator with Physics and Hierarchical Modeling
#### Description:

This project is a Formula 1 lap time simulator that combines a physics-based point-mass vehicle model with a hierarchical regression model to predict qualifying lap times for any driver, team, and circuit. The goal is to provide a realistic, interpretable simulation that captures the effects of aerodynamics, tyres, elevation, and team/driver performance differences. The model is calibrated on real qualifying data from the 2022–2025 F1 seasons, fetched using the FastF1 API.

## Project Overview

The core of the project is a custom physics engine that simulates a lap around a circuit segment by segment. Instead of using a constant friction coefficient and ignoring aerodynamic effects, the model includes:

- **Speed-dependent downforce**: The vertical load on the tyres increases with speed due to aerodynamic downforce, improving grip in high-speed corners.
- **Load-sensitive tyre friction**: The friction coefficient decreases linearly with vertical load, capturing the real behaviour of tyres.
- **Slip-angle saturation**: Lateral force is modelled with a linear-to-saturation curve, so the tyre reaches a peak force at a calibrated slip angle and saturates beyond it.
- **Elevation changes**: Track elevation data is used to adjust acceleration and braking on slopes.
- **Track geometry from official corner data**: Circuits are represented as a sequence of straights and constant-radius corners, built from FastF1 corner coordinates.

These physical parameters are calibrated using a single reference car/driver (Red Bull Racing and VER) to provide a realistic baseline. After calibration, a hierarchical regression model adds multiplicative factors for each team and driver, capturing performance differences not explained by the physics. A track factor is also computed for each circuit to correct for systematic errors in the simplified geometry and model.

The final output is an interactive command-line tool that accepts a driver, team, and circuit (with fuzzy matching for typos) and returns a predicted lap time.

## Physics Formulas

### Distance between consecutive telemetry points
\[
d = \sqrt{(X_i - X_{i-1})^2 + (Y_i - Y_{i-1})^2}
\]

### Cumulative distance along track
\[
D_i = \sum_{k=1}^{i} d_k
\]

### Turn angle between two vectors
\[
\alpha = \arccos\left( \frac{ \vec{v_1} \cdot \vec{v_2} }{ |\vec{v_1}| \, |\vec{v_2}| } \right)
\]

### Corner radius (circumradius of triangle)
\[
R = \frac{abc}{4 \Delta}
\]
where \(a,b,c\) are side lengths and \(\Delta\) is the triangle area.

### Segment length for a corner
\[
L = R \times \theta
\]

### Elevation change across a segment
\[
\Delta z = z_{\text{end}} - z_{\text{start}}
\]

### Speed‑dependent downforce
\[
F_{\text{down}} = \frac{1}{2} \rho \, C_l A \, v^2
\]

### Load‑sensitive tyre friction (simplified Pacejka)
\[
\mu(F_z) = \mu_0 \left( 1 - k \left( \frac{F_z}{F_{\text{ref}}} - 1 \right) \right)
\]

### Slip‑angle saturation model
\[
F_{\text{lat}} =
\begin{cases}
F_{\text{peak}} \cdot \dfrac{\alpha}{\alpha_{\text{peak}}}, & \alpha < \alpha_{\text{peak}} \\[6pt]
F_{\text{peak}}, & \alpha \ge \alpha_{\text{peak}}
\end{cases}
\]

### Top speed on a straight (power balance)
\[
\frac{P}{v} = \frac{1}{2} \rho \, C_d A \, v^2 + C_{rr} m g
\]

### Acceleration on a straight (including slope)
\[
a = \frac{F_{\text{engine}} - F_{\text{drag}} - F_{\text{roll}} - m g \sin\theta}{m}
\]

### Braking deceleration (including downforce and slope)
\[
a_{\text{brake}} = \mu_{\text{long}}(F_z) \left( g \cos\theta + \frac{F_{\text{down}}}{m} \right) + g \sin\theta
\]
capped at \(5g\) (49 m/s²).

### Cornering speed (force balance)
Find \(v\) such that:
\[
F_{\text{available}} = \frac{m v^2}{r}
\]
where \(F_{\text{available}}\) is computed using the slip‑angle and load‑sensitive friction model.

### Objective function for base physics calibration (MAE)
\[
\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} \left| t_{\text{sim},i} - t_{\text{real},i} \right|
\]

### Track factor calculation
\[
\text{track\_factor} = \text{median}\left( \frac{t_{\text{real}}}{t_{\text{base}}} \right)_{\text{reference driver}}
\]

### Ridge regression objective function
\[
\mathcal{L} = \sum_{i=1}^{N} \left( y_i - \beta_0 - \sum_{j} \beta_j X_{ij} \right)^2 + \alpha \sum_{j} \beta_j^2
\]
where:
- \( y_i = \log(t_{\text{real},i}) - \log(t_{\text{base},i} \times \text{track\_factor}_i) \)
- \( X_{ij} \) are one‑hot indicators for team (non‑baseline) and driver (non‑baseline)
- \( \beta_0 \) is the intercept
- \( \beta_j \) are the team and driver coefficients
- \( \alpha \) is the regularization strength (Ridge penalty)

### Multiplicative team factors
For a non‑baseline team \( t \):
\[
\text{team\_factor}_t = \exp(\beta_0 + \beta_t)
\]
For the baseline team:
\[
\text{team\_factor}_{\text{baseline}} = \exp(\beta_0)
\]

### Multiplicative driver factors
For a non‑baseline driver \( d \):
\[
\text{driver\_factor}_d = \exp(\beta_0 + \beta_d)
\]
For the baseline driver:
\[
\text{driver\_factor}_{\text{baseline}} = \exp(\beta_0)
\]

### Final prediction formula
\[
\log(t_{\text{pred}}) = \log(t_{\text{base}}) + \log(\text{track\_factor}) + \beta_0 + \beta_{\text{team}} + \beta_{\text{driver}}
\]
where \( \beta_{\text{team}} \) and \( \beta_{\text{driver}} \) are 0 for baseline entries.

## Code Files

- **`fetch_qualifying.py`** – Downloads qualifying session lap data for a given year and round from FastF1. Saves the fastest lap for each driver to a CSV in `data/raw/`.
- **`fetch_geometry.py`** – Fetches official corner data (X, Y, angle, distance) for a circuit and saves it to `data/circuit/corners/` and updates `circuit_corners.json`.
- **`fetch_elevation.py`** – Fetches track elevation profiles from FastF1 telemetry for a given year and round, saving distance‑elevation pairs as JSON.
- **`build_geometry_from_corners.py`** – Converts raw corner data into straight/corner segments, computes segment lengths and elevation changes using elevation profiles, and outputs `track_geometry_official.json`.
- **`import_qualifying.py`** – Reads all qualifying CSV files and imports them into a SQLite database (`f1_data.db`) with correct circuit names.
- **`calibrate_base_physics.py`** – Optimises the seven base physics parameters on the reference Red Bull/VER data. Results saved to `base_physics.json`.
- **`hierarchical_model_final.py`** – Trains the hierarchical model, computes track factors, fits Ridge regression for team/driver factors, performs leakage-free cross-validation, and saves `model_artifacts.json`.
- **`predict_lap_time.py`** – CLI predictor that loads artifacts, accepts driver/team/circuit input, uses fuzzy matching, and outputs predicted lap time.
- **`physics_utils.py`** – Shared physics functions: speed-dependent downforce, load-sensitive friction, slip-angle model, corner speed solver, straight simulation, and full lap simulator.
- **`requirements.txt`** – Lists Python dependencies.

## Data Files

- **`track_geometry_official.json`** – Processed track segments (with elevation).
- **`base_physics.json`** – Calibrated physics parameters.
- **`model_artifacts.json`** – Trained model coefficients.
- **`hierarchical_final_results.png`** – Plot generated during model evaluation showing predicted vs. real lap times.


## Setup and Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

The `requirements.txt` file includes:

```txt
fastf1
pandas
numpy
matplotlib
scipy
scikit-learn
```

### 2. Fetch qualifying data

```bash
python fetch_qualifying.py YEAR ROUND
```

Example:

```bash
python fetch_qualifying.py 2022 1
```

### 3. Fetch track geometry

```bash
python fetch_geometry.py YEAR ROUND
```

### 4. Fetch elevation data

```bash
python fetch_elevation.py YEAR ROUND
```

### 5. Build track geometry segments

```bash
python build_geometry_from_corners.py
```

This generates `track_geometry_official.json` in the main folder.

### 6. Import qualifying data into SQLite

```bash
python import_qualifying.py
```

### 7. Calibrate base physics parameters

```bash
python calibrate_base_physics.py
```

This uses `physics_utils.py` to simulate laps and optimise the seven physics parameters on the Red Bull/VER reference.

### 8. Train the hierarchical model

```bash
python hierarchical_model_final.py
```

This step:
- Loads the calibrated physics.
- Computes base lap times for all entries.
- Calculates per‑circuit track factors.
- Fits Ridge regression for team and driver factors.
- Performs leakage‑free cross‑validation.
- Saves `model_artifacts.json` and a plot `hierarchical_final_results.png`.

### 9. Run the predictor

```bash
python predict_lap_time.py
```

Example:

```
Driver code (e.g., VER, HAM): VER
Team name (e.g., Red Bull Racing, Ferrari): Red Bull Racing
Circuit (e.g., Silverstone, Monza): Monza
```

Output:

```
📊 Prediction
   Circuit: Italian Grand Prix
   Driver:  VER
   Team:    Red Bull Racing
   Predicted lap time: 85.123 s
```

The CLI supports abbreviations and fuzzy matching (e.g., "mnza" → Monza).

## Design Choices and Rationale

One of the main design decisions was to use **qualifying lap times** instead of race laps. Qualifying laps are set on low fuel, fresh tyres, and in clear air, making them a much cleaner measure of raw car and driver performance. Race laps would introduce noise from fuel load, tyre degradation, and traffic, which would make the model less reliable.

Another important choice was to separate the physics model from the team/driver factors. Initially, we tried calibrating the physics parameters together with driver multipliers, but the optimisation became unstable and produced unrealistic values. By first calibrating the base physics on a single reference (Red Bull/VER) and then fitting the hierarchical factors, we obtained stable and interpretable coefficients.

The track factors were introduced after observing that a single set of physics parameters could not accurately predict lap times across all circuits. The simplified geometry and missing track features (camber, banking, exact corner profiles) cause systematic errors. The track factors act as per-circuit correction terms, allowing the model to achieve a cross-validated mean absolute error of about 3.4 seconds.

For the tyre model, we chose a simplified linear-to-saturation slip-angle dependency rather than a full Pacejka model. This captures the essential behaviour of tyres without requiring proprietary tyre test data. The peak slip angle is treated as a calibratable parameter, but in practice it has a small effect on predictions because the driver is assumed to operate at the peak.

## Cross‑Validation Details

Cross‑validation is performed using `GroupKFold` with groups = `year_round`. This ensures that data from the same race weekend (same year and round) is not split across training and validation folds, preventing information leakage.

We use 5 folds. In each fold:
- The training set is used to compute track factors and fit the Ridge regression.
- The validation set is used to evaluate the model.
- Importantly, the track factors are recomputed **inside each fold** using only the training data, ensuring that no validation information leaks into the model.

The output shows the MAE for each fold, e.g.:
```
Fold 1: MAE = 2.775s
Fold 2: MAE = 3.945s
Fold 3: MAE = 3.552s
Fold 4: MAE = 3.490s
Fold 5: MAE = 3.416s
```
The average of these fold MAEs gives the final cross‑validated MAE (3.435 s), which is a more honest estimate of generalisation to unseen tracks than the in‑sample MAE.

## Optimization Details

### Differential Evolution

`differential_evolution` is a global optimization algorithm that works by maintaining a population of candidate solutions. It evolves the population over multiple generations using mutation and crossover. In the calibration output, each `differential_evolution step` shows the best objective function value (MAE) found so far. For example:

```
differential_evolution step 1: f(x)= 8.431173
differential_evolution step 2: f(x)= 8.431173
...
differential_evolution step 21: f(x)= 8.207225
```

The value decreases over generations, indicating convergence towards better parameter sets. Differential evolution is good at escaping local minima and searching the parameter space broadly.

### L‑BFGS‑B

After differential evolution finds a promising region, `L‑BFGS‑B` is used for local refinement. L‑BFGS‑B is a limited‑memory quasi‑Newton method that uses gradient information to find a local minimum. It is bounded, meaning it respects the parameter bounds. In the output, it appears as:

```
Polishing solution with 'L‑BFGS‑B'
```

The final parameters after this polishing step are the optimized physics coefficients.

## Limitations

The model is still a simplified point-mass representation. It does not include camber, banking, tyre temperature, or exact corner profiles. The team and driver factors are constant across seasons, which may not capture year-to-year performance changes. Track factors are required for new circuits, and the model has not been validated on tracks outside the 2022–2025 dataset.

## Acknowledgements

Data sourced from the FastF1 project (https://github.com/theOehrly/Fast-F1). This project is for educational purposes only.
