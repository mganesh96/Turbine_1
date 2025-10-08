# Windfarm Power Forecasting with Physics-Informed GNN

## Overview

This project implements a physics-informed Graph Neural Network (GNN) for windfarm power forecasting. The system combines deep learning with domain-specific physics constraints (power curves, wind dynamics) to predict power output from weather data. Built with Streamlit for interactive visualization and PyTorch for the GNN model, it processes WRF (Weather Research and Forecasting) data alongside SCADA measurements to generate accurate power predictions while respecting physical turbine limitations.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology Stack**: Streamlit-based web application

The application uses Streamlit for an interactive multi-page interface with real-time model training visualization. The UI is organized into five main pages:

- **Data Loading**: Upload and preprocess WRF weather data and SCADA power measurements
- **Model Configuration**: Configure GNN hyperparameters and physics constraint weights
- **Training**: Real-time training visualization with loss curves and metric tracking
- **Evaluation**: Model performance analysis with interactive plots
- **Inference**: Generate predictions on new data

**Design Decision**: Streamlit was chosen for rapid prototyping and built-in interactivity without requiring separate frontend/backend infrastructure. Session state management enables persistence across page navigation.

### Backend Architecture

**Core Components**:

1. **Data Processing Pipeline** (`data_loader.py`, `preprocessing.py`)
   - Handles windfarm-level WRF weather data (wind speed, direction, temperature, pressure, humidity)
   - Feature engineering for temporal patterns and wind physics
   - Multiple scaler options: RobustScaler for weather data, MinMaxScaler for power output
   - Temporal sequence creation for time series modeling

2. **Physics-Informed GNN Model** (`model.py`)
   - **PhysicsInformedEmbedding**: Fuses WRF features with power curve characteristics
   - **TemporalEncoder**: LSTM-based encoding for time series dependencies
   - Graph-based spatial modeling for turbine interactions
   - Multi-head attention for feature importance learning

3. **Physics Constraints Layer** (`physics_constraints.py`)
   - Implements power curve constraints: P = 0.5 × ρ × A × Cp × v³
   - Enforces cut-in speed (3 m/s), cut-out speed (25 m/s), rated wind speed (12 m/s)
   - Betz limit compliance (max Cp ≈ 0.45)
   - Air density adjustments for temperature/pressure variations

4. **Training System** (`training.py`)
   - **Loss Function**: Combines supervised MSE/MAE with physics-based regularization
   - Physics weight and power curve weight as hyperparameters (default: 0.3 and 0.2)
   - AdamW optimizer with gradient clipping (1.0) and weight decay (1e-5)
   - ReduceLROnPlateau scheduler for adaptive learning rate

5. **Evaluation Utilities** (`utils.py`)
   - Comprehensive metrics: RMSE, MAE, R², MAPE, bias, normalized RMSE
   - Plotly-based interactive visualizations
   - Prediction vs actual scatter plots with metric overlays

**Architecture Rationale**: The physics-informed approach addresses the key challenge of pure data-driven models violating physical constraints. By embedding domain knowledge directly into the model architecture and loss function, predictions remain physically plausible even with limited training data.

**Alternatives Considered**:
- Pure LSTM/Transformer models: Rejected due to lack of physical constraint enforcement
- Separate physics validator: Integrated approach chosen for end-to-end differentiability
- Per-turbine modeling: Windfarm-level chosen to reduce computational complexity

**Trade-offs**:
- Pros: Physically consistent predictions, better generalization, interpretable constraints
- Cons: More complex architecture, additional hyperparameters (physics weights), requires domain expertise

### Data Flow

1. Raw WRF weather data → Feature engineering (temporal + wind physics features)
2. Power curve specifications → Physics constraint initialization
3. Engineered features → GNN embedding → Temporal encoding → Spatial graph propagation
4. Model predictions → Physics constraint validation → Final output
5. Loss calculation: Supervised loss + physics regularization + power curve compliance

### Model Training Pipeline

- **Input**: Windfarm-level WRF features (6D), power curve features, temporal sequences
- **Graph Construction**: Spatial relationships between measurement points
- **Physics Integration**: Power curve constraints applied during forward pass and loss calculation
- **Optimization**: Multi-objective loss balancing prediction accuracy with physical plausibility
- **Validation**: Real-time metric tracking with early stopping capability

## External Dependencies

### Core Libraries

**PyTorch Ecosystem**:
- `torch`: Deep learning framework for GNN implementation
- `torch.nn`: Neural network modules (LSTM, attention, embeddings)
- `torch.utils.data`: DataLoader and Dataset abstractions

**Data Processing**:
- `pandas`: Time series data manipulation and timestamp handling
- `numpy`: Numerical computations and array operations
- `scikit-learn`: Preprocessing (StandardScaler, RobustScaler, MinMaxScaler) and metrics

**Visualization**:
- `streamlit`: Web application framework and UI components
- `plotly`: Interactive plotting (graph_objects, express, subplots)
- `matplotlib`/`seaborn`: Additional plotting utilities

**Utilities**:
- `logging`: Training and debugging logs
- `warnings`: Suppress non-critical warnings
- `traceback`: Error debugging

### Expected Data Sources

**WRF (Weather Research and Forecasting) Model**:
- Format: CSV/DataFrame with timestamp and weather variables
- Required columns: Timestamp, WRF_R03_WS_120m (wind speed), WRF_R03_WD_120m (wind direction), WRF_R03_Temp_120m (temperature), WRF_R03_BP_120m (barometric pressure), WRF_R03_RH_120m (relative humidity)
- Temporal resolution: Typically 10-minute or hourly intervals

**SCADA Data** (implied):
- Actual power measurements for training
- Turbine operational status indicators

**Power Curve Specifications**:
- Turbine model characteristics: rated power, cut-in/cut-out speeds
- Can be hardcoded or loaded from external configuration

### Model Persistence

The system uses session state for in-memory model storage during Streamlit runtime. For production deployment, model checkpointing would use:
- `torch.save()`/`torch.load()` for model weights
- Pickle/JSON for preprocessor scalers and metadata

### Development Tools

- Python 3.x (type hints indicate modern Python)
- No explicit database mentioned (in-memory processing)
- No external APIs (self-contained forecasting system)