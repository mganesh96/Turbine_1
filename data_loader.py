import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional
import warnings
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

class WindfarmDataLoader:
    """
    Data loader for windfarm-level WRF, SCADA, turbine specifications, and power curve data.
    Handles windfarm-level weather and power data (not per-turbine).
    """
    
    def __init__(self):
        self.wrf_scaler = RobustScaler()
        self.power_scaler = MinMaxScaler(feature_range=(0, 1))
        self.fitted = False
        self.logger = logging.getLogger(__name__)
    
    def load_wrf_data(self, wrf_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load windfarm-level WRF weather data.
        Expected columns: Timestamp, WRF_R03_WS_120m, WRF_R03_WD_120m, 
                         WRF_R03_Temp_120m, WRF_R03_BP_120m, WRF_R03_RH_120m
        """
        wrf_clean = wrf_df.copy()
        
        # Standardize column names
        col_mapping = {
            'Timestamp': 'timestamp',
            'WRF_R03_WS_120m': 'wind_speed',
            'WRF_R03_WD_120m': 'wind_direction',
            'WRF_R03_Temp_120m': 'temperature',
            'WRF_R03_BP_120m': 'pressure',
            'WRF_R03_RH_120m': 'humidity'
        }
        wrf_clean = wrf_clean.rename(columns=col_mapping)
        
        # Convert timestamp
        wrf_clean['timestamp'] = pd.to_datetime(wrf_clean['timestamp'])
        
        # Sort by timestamp
        wrf_clean = wrf_clean.sort_values('timestamp').reset_index(drop=True)
        
        # Data validation
        wrf_clean['wind_speed'] = np.clip(wrf_clean['wind_speed'], 0, 50)
        wrf_clean['wind_direction'] = wrf_clean['wind_direction'] % 360
        wrf_clean['temperature'] = np.clip(wrf_clean['temperature'], -50, 60)
        wrf_clean['pressure'] = np.clip(wrf_clean['pressure'], 800, 1100)
        wrf_clean['humidity'] = np.clip(wrf_clean['humidity'], 0, 100)
        
        # Remove inf values
        numeric_cols = ['wind_speed', 'wind_direction', 'temperature', 'pressure', 'humidity']
        for col in numeric_cols:
            wrf_clean[col] = wrf_clean[col].replace([np.inf, -np.inf], np.nan)
        
        self.logger.info(f"WRF data loaded: {wrf_clean.shape}")
        return wrf_clean
    
    def load_scada_data(self, scada_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load windfarm-level SCADA data.
        Expected columns: Date, SCADA_WS_Avg, SCADA_Temp_Avg, 
                         SCADA_Dir_Avg, SCADA_Power_Sum [kwh]
        """
        scada_clean = scada_df.copy()
        
        # Standardize column names
        col_mapping = {
            'Date': 'timestamp',
            'SCADA_WS_Avg': 'scada_wind_speed',
            'SCADA_Temp_Avg': 'scada_temperature',
            'SCADA_Dir_Avg': 'scada_wind_direction',
            'SCADA_Power_Sum [kwh]': 'power_output'
        }
        scada_clean = scada_clean.rename(columns=col_mapping)
        
        # Convert timestamp
        scada_clean['timestamp'] = pd.to_datetime(scada_clean['timestamp'])
        
        # Sort by timestamp
        scada_clean = scada_clean.sort_values('timestamp').reset_index(drop=True)
        
        # Data validation
        scada_clean['power_output'] = np.clip(scada_clean['power_output'], 0, 50000)  # Max windfarm power
        scada_clean['scada_wind_speed'] = np.clip(scada_clean['scada_wind_speed'], 0, 50)
        scada_clean['scada_temperature'] = np.clip(scada_clean['scada_temperature'], -50, 60)
        scada_clean['scada_wind_direction'] = scada_clean['scada_wind_direction'] % 360
        
        # Remove outliers using IQR
        Q1 = scada_clean['power_output'].quantile(0.25)
        Q3 = scada_clean['power_output'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 2.5 * IQR
        upper_bound = Q3 + 2.5 * IQR
        
        outlier_mask = (scada_clean['power_output'] < lower_bound) | (scada_clean['power_output'] > upper_bound)
        scada_clean.loc[outlier_mask, 'power_output'] = np.nan
        
        self.logger.info(f"SCADA data loaded: {scada_clean.shape}")
        return scada_clean
    
    def load_turbine_specs(self, turbine_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load turbine specifications.
        Expected columns: Turbine_ID, Lat, Long, Rotor Dia, Elevation, Model
        """
        turbine_clean = turbine_df.copy()
        
        # Standardize column names
        col_mapping = {
            'Turbine_ID': 'turbine_id',
            'Lat': 'latitude',
            'Long': 'longitude',
            'Rotor Dia': 'rotor_diameter',
            'Elevation': 'elevation',
            'Model': 'turbine_model'
        }
        turbine_clean = turbine_clean.rename(columns=col_mapping)
        
        # Data validation
        turbine_clean['latitude'] = np.clip(turbine_clean['latitude'], -90, 90)
        turbine_clean['longitude'] = np.clip(turbine_clean['longitude'], -180, 180)
        turbine_clean['elevation'] = np.clip(turbine_clean['elevation'], -500, 5000)
        turbine_clean['rotor_diameter'] = np.clip(turbine_clean['rotor_diameter'], 20, 250)
        
        self.logger.info(f"Turbine specs loaded: {turbine_clean.shape}")
        return turbine_clean
    
    def load_power_curve_data(self, power_curve_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load power curve data.
        Expected columns: Model, WS, Power
        """
        pc_clean = power_curve_df.copy()
        
        # Standardize column names
        col_mapping = {
            'Model': 'turbine_model',
            'WS': 'wind_speed',
            'Power': 'power_output'
        }
        pc_clean = pc_clean.rename(columns=col_mapping)
        
        # Sort by model and wind speed
        pc_clean = pc_clean.sort_values(['turbine_model', 'wind_speed']).reset_index(drop=True)
        
        # Data validation
        pc_clean['wind_speed'] = np.clip(pc_clean['wind_speed'], 0, 50)
        pc_clean['power_output'] = np.clip(pc_clean['power_output'], 0, 15000)
        
        self.logger.info(f"Power curve data loaded: {pc_clean.shape}")
        return pc_clean
    
    def align_wrf_scada(self, wrf_df: pd.DataFrame, scada_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align WRF and SCADA data by timestamp (both are windfarm-level).
        """
        # Merge on timestamp
        merged_df = pd.merge(
            wrf_df, scada_df, 
            on='timestamp', 
            how='inner',
            suffixes=('_wrf', '_scada')
        )
        
        self.logger.info(f"Aligned data shape: {merged_df.shape}")
        return merged_df
    
    def handle_missing_data(self, df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        """
        Handle missing data with interpolation or forward fill.
        """
        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                if method == 'interpolate':
                    df_clean[col] = df_clean[col].interpolate(method='linear', limit=24)
                elif method == 'forward_fill':
                    df_clean[col] = df_clean[col].fillna(method='ffill', limit=24)
                
                # Fill remaining NaNs with median
                if df_clean[col].isnull().any():
                    median_val = df_clean[col].median()
                    if not np.isnan(median_val):
                        df_clean[col] = df_clean[col].fillna(median_val)
                    else:
                        df_clean[col] = df_clean[col].fillna(0)
        
        return df_clean
    
    def create_power_curve_features(self, wrf_wind_speed: np.ndarray, 
                                   power_curve_df: pd.DataFrame,
                                   turbine_model: str = 'E110') -> np.ndarray:
        """
        Create power curve expected output based on WRF wind speed.
        """
        model_pc = power_curve_df[power_curve_df['turbine_model'] == turbine_model]
        
        if len(model_pc) == 0:
            self.logger.warning(f"No power curve data for model {turbine_model}")
            return np.zeros_like(wrf_wind_speed)
        
        # Interpolate power curve
        expected_power = np.interp(
            wrf_wind_speed,
            model_pc['wind_speed'].values,
            model_pc['power_output'].values
        )
        
        return expected_power


class WindfarmDataset(Dataset):
    """
    PyTorch Dataset for windfarm power forecasting with temporal sequences.
    """
    
    def __init__(self, 
                 wrf_features: np.ndarray,
                 scada_features: Optional[np.ndarray],
                 turbine_features: np.ndarray,
                 power_curve_features: np.ndarray,
                 targets: Optional[np.ndarray],
                 edge_index: torch.Tensor,
                 timestamps: np.ndarray,
                 sequence_length: int = 6,
                 is_training: bool = True):
        
        self.wrf_features = torch.FloatTensor(np.nan_to_num(wrf_features, nan=0.0))
        self.scada_features = torch.FloatTensor(np.nan_to_num(scada_features, nan=0.0)) if scada_features is not None else None
        self.turbine_features = torch.FloatTensor(np.nan_to_num(turbine_features, nan=0.0))
        self.power_curve_features = torch.FloatTensor(np.nan_to_num(power_curve_features, nan=0.0))
        self.targets = torch.FloatTensor(np.nan_to_num(targets, nan=0.0)) if targets is not None else None
        self.edge_index = edge_index
        self.timestamps = timestamps
        self.sequence_length = sequence_length
        self.is_training = is_training
        
        # Validate
        self._validate_data()
    
    def _validate_data(self):
        """Validate tensor shapes."""
        if torch.isinf(self.wrf_features).any() or torch.isnan(self.wrf_features).any():
            raise ValueError("Invalid values in WRF features")
        
        if self.targets is not None:
            if torch.isinf(self.targets).any() or torch.isnan(self.targets).any():
                raise ValueError("Invalid values in targets")
    
    def __len__(self):
        return len(self.wrf_features) - self.sequence_length
    
    def __getitem__(self, idx):
        # Get sequence
        wrf_seq = self.wrf_features[idx:idx + self.sequence_length]
        pc_seq = self.power_curve_features[idx:idx + self.sequence_length]
        
        batch_data = {
            'wrf_features': wrf_seq,
            'turbine_features': self.turbine_features,
            'power_curve_features': pc_seq,
            'edge_index': self.edge_index,
            'timestamp': self.timestamps[idx + self.sequence_length - 1]
        }
        
        if self.is_training and self.scada_features is not None:
            scada_seq = self.scada_features[idx:idx + self.sequence_length]
            batch_data['scada_features'] = scada_seq
        
        if self.targets is not None:
            batch_data['target'] = self.targets[idx + self.sequence_length - 1]
        
        return batch_data


def create_spatial_graph(turbine_specs: pd.DataFrame, max_distance_km: float = 10.0) -> torch.Tensor:
    """
    Create spatial graph based on turbine locations.
    """
    from math import radians, cos, sin, asin, sqrt
    
    def haversine(lon1, lat1, lon2, lat2):
        """Calculate distance between two points in km."""
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(max(0, min(1, a))))
        return 6371 * c
    
    num_turbines = len(turbine_specs)
    edges = []
    
    for i in range(num_turbines):
        lat1 = turbine_specs.iloc[i]['latitude']
        lon1 = turbine_specs.iloc[i]['longitude']
        
        for j in range(num_turbines):
            if i != j:
                lat2 = turbine_specs.iloc[j]['latitude']
                lon2 = turbine_specs.iloc[j]['longitude']
                
                dist = haversine(lon1, lat1, lon2, lat2)
                
                if dist <= max_distance_km:
                    edges.append([i, j])
    
    # If no edges, create k-nearest neighbors graph
    if not edges:
        k = min(3, num_turbines - 1)
        for i in range(num_turbines):
            lat1 = turbine_specs.iloc[i]['latitude']
            lon1 = turbine_specs.iloc[i]['longitude']
            
            distances = []
            for j in range(num_turbines):
                if i != j:
                    lat2 = turbine_specs.iloc[j]['latitude']
                    lon2 = turbine_specs.iloc[j]['longitude']
                    dist = haversine(lon1, lat1, lon2, lat2)
                    distances.append((j, dist))
            
            distances.sort(key=lambda x: x[1])
            for j, _ in distances[:k]:
                edges.append([i, j])
    
    # Create edge index
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        # Self-loops as fallback
        edge_index = torch.stack([torch.arange(num_turbines), torch.arange(num_turbines)])
    
    return edge_index
