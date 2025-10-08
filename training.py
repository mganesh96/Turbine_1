import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)

class WindfarmTrainer:
    """
    Trainer for physics-informed windfarm power forecasting model.
    Combines supervised loss with physics-based regularization.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 learning_rate: float = 0.001,
                 physics_weight: float = 0.3,
                 power_curve_weight: float = 0.2,
                 grad_clip: float = 1.0,
                 device: str = 'cpu'):
        
        self.model = model.to(device)
        self.device = device
        self.physics_weight = physics_weight
        self.power_curve_weight = power_curve_weight
        self.grad_clip = grad_clip
        
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10)
        
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        
        self.logger = logging.getLogger(__name__)
    
    def compute_combined_loss(self, 
                             predictions: torch.Tensor,
                             targets: torch.Tensor,
                             power_constraint: torch.Tensor,
                             wind_speed: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Compute combined loss: supervised + physics regularization.
        """
        supervised_loss = self.mse_loss(predictions, targets)
        
        mae = self.mae_loss(predictions, targets)
        
        physics_loss = self.model.compute_physics_loss(predictions, power_constraint, wind_speed)
        
        power_curve_loss = self.mse_loss(predictions, power_constraint.squeeze())
        
        total_loss = (
            supervised_loss + 
            self.physics_weight * physics_loss +
            self.power_curve_weight * power_curve_loss
        )
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'supervised_loss': supervised_loss.item(),
            'physics_loss': physics_loss.item(),
            'power_curve_loss': power_curve_loss.item(),
            'mae': mae.item()
        }
        
        return total_loss, loss_dict
    
    def train_epoch(self, train_loader: DataLoader, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch and validate.
        """
        self.model.train()
        train_losses = []
        
        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            self.optimizer.zero_grad()
            
            predictions, power_constraint = self.model(batch)
            
            wind_speed = batch['wrf_features'][:, -1, 0:1]
            targets = batch['target']
            
            total_loss, loss_dict = self.compute_combined_loss(
                predictions, targets, power_constraint, wind_speed
            )
            
            total_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            
            train_losses.append(total_loss.item())
            
            if (batch_idx + 1) % 10 == 0:
                self.logger.info(
                    f"Batch {batch_idx + 1}/{len(train_loader)} - "
                    f"Loss: {total_loss.item():.4f}, "
                    f"Supervised: {loss_dict['supervised_loss']:.4f}, "
                    f"Physics: {loss_dict['physics_loss']:.4f}, "
                    f"MAE: {loss_dict['mae']:.2f}"
                )
        
        avg_train_loss = np.mean(train_losses)
        
        val_loss = self.validate(val_loader)
        
        self.scheduler.step(val_loss)
        
        return avg_train_loss, val_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate the model.
        """
        self.model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                predictions, power_constraint = self.model(batch)
                
                wind_speed = batch['wrf_features'][:, -1, 0:1]
                targets = batch['target']
                
                loss = self.mse_loss(predictions, targets)
                val_losses.append(loss.item())
        
        return np.mean(val_losses)
    
    def evaluate_model(self, test_loader: DataLoader, preprocessor) -> Tuple[Dict, np.ndarray, np.ndarray]:
        """
        Evaluate model and return metrics and predictions.
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                predictions, _ = self.model(batch)
                
                all_predictions.append(predictions.cpu().numpy())
                
                if 'target' in batch:
                    all_targets.append(batch['target'].cpu().numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0) if all_targets else None
        
        predictions_original = preprocessor.inverse_transform_power(predictions)
        targets_original = preprocessor.inverse_transform_power(targets) if targets is not None else None
        
        metrics = {}
        if targets_original is not None:
            mse = np.mean((predictions_original - targets_original) ** 2)
            mae = np.mean(np.abs(predictions_original - targets_original))
            rmse = np.sqrt(mse)
            mape = np.mean(np.abs((targets_original - predictions_original) / (targets_original + 1e-6))) * 100
            
            metrics = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'r2': 1 - (mse / np.var(targets_original))
            }
        
        return metrics, predictions_original, targets_original
    
    def save_checkpoint(self, filepath: str, epoch: int, train_loss: float, val_loss: float):
        """
        Save model checkpoint.
        """
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, filepath)
        
        self.logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load model checkpoint.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.logger.info(f"Checkpoint loaded from {filepath}")
        
        return checkpoint['epoch'], checkpoint['train_loss'], checkpoint['val_loss']
