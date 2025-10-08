import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class WindfarmDataPreprocessor:
    """
    Preprocessing pipeline for windfarm-level power forecasting data.
    Handles feature engineering, normalization, and temporal sequence creation.
    """
    
    def __init__(self):
        self.wrf_scaler = RobustScaler()
        self.scada_scaler = RobustScaler()
        self.power_scaler = MinMaxScaler(feature_range=(0, 1))
        self.turbine_scaler = StandardScaler()
        self.fitted = False
        self.feature_names = {}
    
    def engineer_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer time-based features from timestamp.
        """
        df_enhanced = df.copy()
        
        if 'timestamp' in df.columns:
            df_enhanced['hour'] = df['timestamp'].dt.hour
            df_enhanced['day_of_week'] = df['timestamp'].dt.dayofweek
            df_enhanced['month'] = df['timestamp'].dt.month
            df_enhanced['is_weekend'] = (df['timestamp'].dt.dayofweek >= 5).astype(int)
            
            # Cyclical encoding
            df_enhanced['hour_sin'] = np.sin(2 * np.pi * df_enhanced['hour'] / 24)
            df_enhanced['hour_cos'] = np.cos(2 * np.pi * df_enhanced['hour'] / 24)
            df_enhanced['month_sin'] = np.sin(2 * np.pi * df_enhanced['month'] / 12)
            df_enhanced['month_cos'] = np.cos(2 * np.pi * df_enhanced['month'] / 12)
        
        return df_enhanced
    
    def engineer_wind_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer wind-related physics features.
        """
        df_enhanced = df.copy()
        
        # Wind vector components
        if 'wind_speed' in df.columns and 'wind_direction' in df.columns:
            df_enhanced['wind_u'] = df['wind_speed'] * np.cos(np.radians(df['wind_direction']))
            df_enhanced['wind_v'] = df['wind_speed'] * np.sin(np.radians(df['wind_direction']))
            
            # Wind power density (proportional to v^3)
            df_enhanced['wind_power_cubic'] = np.power(df['wind_speed'], 3)
            
            # Wind direction cyclical encoding
            df_enhanced['wind_dir_sin'] = np.sin(np.radians(df['wind_direction']))
            df_enhanced['wind_dir_cos'] = np.cos(np.radians(df['wind_direction']))
        
        return df_enhanced
    
    def engineer_physics_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer physics-informed features (air density, etc.).
        """
        df_enhanced = df.copy()
        
        # Air density calculation: ρ = P / (R * T)
        # R = 287 J/(kg·K) for dry air
        if 'temperature' in df.columns and 'pressure' in df.columns:
            temp_kelvin = df['temperature'] + 273.15
            df_enhanced['air_density'] = df['pressure'] / (287 * temp_kelvin)
            
            # Power correction for air density
            # Standard air density at sea level = 1.225 kg/m³
            df_enhanced['density_ratio'] = df_enhanced['air_density'] / 1.225
        
        # Humidity effects (if available)
        if 'humidity' in df.columns:
            # Virtual temperature correction
            if 'temperature' in df.columns:
                temp_kelvin = df['temperature'] + 273.15
                # Approximate mixing ratio from relative humidity
                df_enhanced['humidity_factor'] = 1 - 0.00115 * df['humidity']
        
        return df_enhanced
    
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """
        Create lagged features for temporal modeling.
        """
        df_lagged = df.copy()
        
        for col in columns:
            if col in df.columns:
                for lag in lags:
                    df_lagged[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        # Drop rows with NaN from lagging
        df_lagged = df_lagged.dropna()
        
        return df_lagged
    
    def normalize_features(self, wrf_features: np.ndarray, 
                          scada_features: Optional[np.ndarray],
                          turbine_features: np.ndarray,
                          power_output: Optional[np.ndarray],
                          fit: bool = True) -> Tuple:
        """
        Normalize all features using appropriate scalers.
        """
        if fit:
            wrf_normalized = self.wrf_scaler.fit_transform(wrf_features)
            turbine_normalized = self.turbine_scaler.fit_transform(turbine_features)
            
            if scada_features is not None:
                scada_normalized = self.scada_scaler.fit_transform(scada_features)
            else:
                scada_normalized = None
            
            if power_output is not None:
                power_normalized = self.power_scaler.fit_transform(power_output.reshape(-1, 1)).flatten()
            else:
                power_normalized = None
            
            self.fitted = True
        else:
            if not self.fitted:
                raise ValueError("Scalers not fitted. Call with fit=True first.")
            
            wrf_normalized = self.wrf_scaler.transform(wrf_features)
            turbine_normalized = self.turbine_scaler.transform(turbine_features)
            
            if scada_features is not None:
                scada_normalized = self.scada_scaler.transform(scada_features)
            else:
                scada_normalized = None
            
            if power_output is not None:
                power_normalized = self.power_scaler.transform(power_output.reshape(-1, 1)).flatten()
            else:
                power_normalized = None
        
        return wrf_normalized, scada_normalized, turbine_normalized, power_normalized
    
    def inverse_transform_power(self, power_normalized: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized power predictions.
        """
        if not self.fitted:
            raise ValueError("Scaler not fitted")
        
        return self.power_scaler.inverse_transform(power_normalized.reshape(-1, 1)).flatten()
    
    def prepare_turbine_features(self, turbine_specs: pd.DataFrame) -> np.ndarray:
        """
        Prepare turbine static features for the model.
        """
        # Normalize latitude and longitude to relative coordinates
        lat_mean = turbine_specs['latitude'].mean()
        lon_mean = turbine_specs['longitude'].mean()
        
        features = []
        for _, row in turbine_specs.iterrows():
            turbine_feat = [
                row['latitude'] - lat_mean,  # Relative latitude
                row['longitude'] - lon_mean,  # Relative longitude
                row['elevation'],
                row['rotor_diameter'],
            ]
            features.append(turbine_feat)
        
        return np.array(features)
    
    def process_all_data(self, wrf_df: pd.DataFrame, scada_df: pd.DataFrame,
                        turbine_specs: pd.DataFrame, power_curve_df: pd.DataFrame,
                        is_training: bool = True) -> Dict:
        """
        Complete preprocessing pipeline for all data.
        """
        # Engineer features
        wrf_enhanced = self.engineer_temporal_features(wrf_df)
        wrf_enhanced = self.engineer_wind_features(wrf_enhanced)
        wrf_enhanced = self.engineer_physics_features(wrf_enhanced)
        
        # Prepare feature columns
        wrf_feature_cols = [
            'wind_speed', 'temperature', 'pressure', 'humidity',
            'wind_u', 'wind_v', 'wind_power_cubic',
            'wind_dir_sin', 'wind_dir_cos',
            'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
            'is_weekend'
        ]
        
        # Add air density features if available
        if 'air_density' in wrf_enhanced.columns:
            wrf_feature_cols.extend(['air_density', 'density_ratio'])
        
        if 'humidity_factor' in wrf_enhanced.columns:
            wrf_feature_cols.append('humidity_factor')
        
        # Filter existing columns
        wrf_feature_cols = [col for col in wrf_feature_cols if col in wrf_enhanced.columns]
        
        wrf_features = wrf_enhanced[wrf_feature_cols].values
        
        # SCADA features (only for training)
        if is_training and scada_df is not None:
            scada_feature_cols = ['scada_wind_speed', 'scada_temperature']
            scada_feature_cols = [col for col in scada_feature_cols if col in scada_df.columns]
            scada_features = scada_df[scada_feature_cols].values if scada_feature_cols else None
            
            # Target
            power_output = scada_df['power_output'].values if 'power_output' in scada_df.columns else None
        else:
            scada_features = None
            power_output = None
        
        # Turbine features
        turbine_features = self.prepare_turbine_features(turbine_specs)
        
        # Replicate turbine features for each time step
        num_timesteps = len(wrf_features)
        num_turbines = len(turbine_features)
        
        # For windfarm-level, we broadcast turbine features across all timesteps
        # Shape: (num_timesteps, num_turbines, turbine_feature_dim)
        turbine_features_expanded = np.tile(turbine_features, (num_timesteps, 1, 1))
        
        # Normalize features
        wrf_norm, scada_norm, turbine_norm, power_norm = self.normalize_features(
            wrf_features, scada_features, 
            turbine_features_expanded.reshape(-1, turbine_features.shape[1]),
            power_output, fit=is_training
        )
        
        # Reshape turbine features back
        turbine_norm = turbine_norm.reshape(num_timesteps, num_turbines, -1)
        
        # Store feature names
        self.feature_names['wrf'] = wrf_feature_cols
        if scada_features is not None:
            self.feature_names['scada'] = scada_feature_cols
        
        return {
            'wrf_features': wrf_norm,
            'scada_features': scada_norm,
            'turbine_features': turbine_norm,
            'power_output': power_norm,
            'timestamps': wrf_enhanced['timestamp'].values,
            'power_curve_df': power_curve_df
        }
