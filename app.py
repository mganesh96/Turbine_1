import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.graph_objects as go
import plotly.express as px
from torch.utils.data import DataLoader, Subset
import warnings
import traceback
warnings.filterwarnings('ignore')

from data_loader import WindfarmDataLoader, WindfarmDataset, create_spatial_graph
from preprocessing import WindfarmDataPreprocessor
from model import PhysicsInformedTurbineGNN
from training import WindfarmTrainer
from utils import calculate_metrics

st.set_page_config(
    page_title="Windfarm Power Forecasting GNN",
    page_icon="🌪️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌪️ Physics-Informed GNN for Windfarm Power Forecasting")
st.markdown("---")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["Data Loading", "Model Configuration", "Training", "Evaluation", "Inference"]
)

if page == "Data Loading":
    st.header("📊 Data Loading & Preprocessing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Data Files")
        st.markdown("""
        **Required Files:**
        - **WRF Data**: Windfarm-level weather forecasts
        - **SCADA Data**: Windfarm-level power output (training only)
        - **Turbine Specs**: Static turbine specifications
        - **Power Curve**: Turbine model power curves
        """)
        
        # Check if files are already attached
        use_attached = st.checkbox("Use attached data files", value=True)
        
        if use_attached:
            wrf_file = "attached_assets/Future_data_1759922395891.xlsx"
            scada_file = "attached_assets/Past_data_1759922395891.xlsx"
            turbine_file = "attached_assets/LatLong_1759922395891.xlsx"
            power_curve_file = "attached_assets/PC_1759922395891.xlsx"
            
            st.info("Using attached data files")
        else:
            wrf_file = st.file_uploader("Upload WRF Data (Excel)", type=['xlsx'], key="wrf")
            scada_file = st.file_uploader("Upload SCADA Data (Excel)", type=['xlsx'], key="scada")
            turbine_file = st.file_uploader("Upload Turbine Specs (Excel)", type=['xlsx'], key="turbine")
            power_curve_file = st.file_uploader("Upload Power Curve (Excel)", type=['xlsx'], key="pc")
        
        if st.button("Load and Process Data", type="primary"):
            try:
                with st.spinner("Loading data..."):
                    # Load data
                    data_loader = WindfarmDataLoader()
                    
                    if use_attached:
                        wrf_df = pd.read_excel(wrf_file)
                        scada_df = pd.read_excel(scada_file)
                        turbine_df = pd.read_excel(turbine_file)
                        pc_df = pd.read_excel(power_curve_file)
                    else:
                        if not all([wrf_file, scada_file, turbine_file, power_curve_file]):
                            st.error("Please upload all files")
                            st.stop()
                        wrf_df = pd.read_excel(wrf_file)
                        scada_df = pd.read_excel(scada_file)
                        turbine_df = pd.read_excel(turbine_file)
                        pc_df = pd.read_excel(power_curve_file)
                    
                    # Process data
                    wrf_clean = data_loader.load_wrf_data(wrf_df)
                    scada_clean = data_loader.load_scada_data(scada_df)
                    turbine_specs = data_loader.load_turbine_specs(turbine_df)
                    power_curve = data_loader.load_power_curve_data(pc_df)
                    
                    # Align WRF and SCADA
                    merged_df = data_loader.align_wrf_scada(wrf_clean, scada_clean)
                    merged_df = data_loader.handle_missing_data(merged_df)
                    
                    # Preprocessing
                    preprocessor = WindfarmDataPreprocessor()
                    
                    processed_data = preprocessor.process_all_data(
                        merged_df, merged_df, turbine_specs, power_curve, is_training=True
                    )
                    
                    st.session_state.preprocessor = preprocessor
                    st.session_state.processed_data = processed_data
                    st.session_state.turbine_specs = turbine_specs
                    st.session_state.power_curve = power_curve
                    
                    st.success("✅ Data loaded and preprocessed successfully!")
                    
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.code(traceback.format_exc())
    
    with col2:
        st.subheader("Data Statistics")
        
        if st.session_state.processed_data:
            data = st.session_state.processed_data
            
            col2a, col2b, col2c = st.columns(3)
            with col2a:
                st.metric("WRF Features", data['wrf_features'].shape[1])
            with col2b:
                st.metric("Time Steps", data['wrf_features'].shape[0])
            with col2c:
                st.metric("Turbines", data['turbine_features'].shape[1])
            
            # Power distribution
            if data['power_output'] is not None:
                fig = px.histogram(
                    x=data['power_output'], 
                    nbins=50,
                    title='Power Output Distribution',
                    labels={'x': 'Power (normalized)'}
                )
                st.plotly_chart(fig, use_container_width=True)

elif page == "Model Configuration":
    st.header("🔧 Model Configuration")
    
    if not st.session_state.processed_data:
        st.warning("⚠️ Please load data first")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Architecture")
            hidden_dim = st.number_input("Hidden Dimension", 32, 256, 128, 32)
            lstm_hidden = st.number_input("LSTM Hidden Dim", 32, 128, 64, 16)
            num_lstm_layers = st.number_input("LSTM Layers", 1, 4, 2)
            num_gnn_layers = st.number_input("GNN Layers", 1, 5, 3)
            num_heads = st.number_input("Attention Heads", 1, 8, 4)
            sequence_length = st.number_input("Sequence Length", 1, 24, 6)
            dropout = st.slider("Dropout", 0.0, 0.5, 0.1, 0.05)
        
        with col2:
            st.subheader("Training Configuration")
            learning_rate = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")
            batch_size = st.number_input("Batch Size", 8, 128, 32, 8)
            max_epochs = st.number_input("Max Epochs", 10, 200, 50)
            physics_weight = st.slider("Physics Loss Weight", 0.0, 1.0, 0.3, 0.1)
            power_curve_weight = st.slider("Power Curve Weight", 0.0, 1.0, 0.2, 0.1)
        
        if st.button("Initialize Model", type="primary"):
            try:
                data = st.session_state.processed_data
                
                wrf_dim = data['wrf_features'].shape[1]
                scada_dim = data['scada_features'].shape[1] if data['scada_features'] is not None else None
                turbine_dim = data['turbine_features'].shape[2]
                
                model = PhysicsInformedTurbineGNN(
                    wrf_feature_dim=wrf_dim,
                    turbine_feature_dim=turbine_dim,
                    power_curve_feature_dim=1,
                    scada_feature_dim=scada_dim,
                    hidden_dim=hidden_dim,
                    lstm_hidden_dim=lstm_hidden,
                    num_lstm_layers=num_lstm_layers,
                    num_gnn_layers=num_gnn_layers,
                    num_attention_heads=num_heads,
                    sequence_length=sequence_length,
                    dropout=dropout
                )
                
                trainer = WindfarmTrainer(
                    model=model,
                    learning_rate=learning_rate,
                    physics_weight=physics_weight,
                    power_curve_weight=power_curve_weight
                )
                
                st.session_state.model = model
                st.session_state.trainer = trainer
                st.session_state.config = {
                    'batch_size': batch_size,
                    'max_epochs': max_epochs,
                    'sequence_length': sequence_length
                }
                
                st.success("✅ Model initialized!")
                
                total_params = sum(p.numel() for p in model.parameters())
                st.metric("Total Parameters", f"{total_params:,}")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.code(traceback.format_exc())

elif page == "Training":
    st.header("🚀 Model Training")
    
    if not st.session_state.model:
        st.warning("⚠️ Please configure model first")
    else:
        if st.button("Start Training", type="primary"):
            try:
                data = st.session_state.processed_data
                config = st.session_state.config
                turbine_specs = st.session_state.turbine_specs
                
                # Create edge index
                edge_index = create_spatial_graph(turbine_specs, max_distance_km=10.0)
                
                # Create dataset
                dataset = WindfarmDataset(
                    wrf_features=data['wrf_features'],
                    scada_features=data['scada_features'],
                    turbine_features=data['turbine_features'][0],
                    power_curve_features=data['wrf_features'][:, 0:1],
                    targets=data['power_output'],
                    edge_index=edge_index,
                    timestamps=data['timestamps'],
                    sequence_length=config['sequence_length'],
                    is_training=True
                )
                
                # Chronological split (no shuffling for time series)
                train_size = int(0.7 * len(dataset))
                val_size = int(0.15 * len(dataset))
                
                train_indices = list(range(0, train_size))
                val_indices = list(range(train_size, train_size + val_size))
                test_indices = list(range(train_size + val_size, len(dataset)))
                
                train_dataset = Subset(dataset, train_indices)
                val_dataset = Subset(dataset, val_indices)
                test_dataset = Subset(dataset, test_indices)
                
                train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])
                
                # Training loop
                progress_bar = st.progress(0)
                status_text = st.empty()
                metrics_placeholder = st.empty()
                
                st.session_state.training_history = []
                
                for epoch in range(config['max_epochs']):
                    train_loss, val_loss = st.session_state.trainer.train_epoch(train_loader, val_loader)
                    
                    st.session_state.training_history.append({
                        'epoch': epoch + 1,
                        'train_loss': train_loss,
                        'val_loss': val_loss
                    })
                    
                    progress_bar.progress((epoch + 1) / config['max_epochs'])
                    status_text.text(f"Epoch {epoch + 1}/{config['max_epochs']}")
                    
                    with metrics_placeholder.container():
                        col1, col2 = st.columns(2)
                        col1.metric("Train Loss", f"{train_loss:.4f}")
                        col2.metric("Val Loss", f"{val_loss:.4f}")
                    
                    if epoch > 20 and val_loss > st.session_state.training_history[-10]['val_loss']:
                        st.info(f"Early stopping at epoch {epoch + 1}")
                        break
                
                st.success("🎉 Training completed!")
                
                # Plot training curves
                history_df = pd.DataFrame(st.session_state.training_history)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=history_df['epoch'], y=history_df['train_loss'], name='Train Loss'))
                fig.add_trace(go.Scatter(x=history_df['epoch'], y=history_df['val_loss'], name='Val Loss'))
                fig.update_layout(title="Training Progress", xaxis_title="Epoch", yaxis_title="Loss")
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Training error: {str(e)}")
                st.code(traceback.format_exc())

elif page == "Evaluation":
    st.header("📈 Model Evaluation")
    
    if not st.session_state.model or not st.session_state.training_history:
        st.warning("⚠️ Please train model first")
    else:
        st.write("Model evaluation and prediction visualization will be displayed here after training.")
        
        if st.session_state.training_history:
            history_df = pd.DataFrame(st.session_state.training_history)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Best Train Loss", f"{history_df['train_loss'].min():.4f}")
            col2.metric("Best Val Loss", f"{history_df['val_loss'].min():.4f}")
            col3.metric("Total Epochs", len(history_df))

elif page == "Inference":
    st.header("🔮 Inference - WRF-Only Forecasting")
    st.markdown("**This page demonstrates inference using only WRF + Turbine Specs + Power Curve (no SCADA)**")
    
    if not st.session_state.model:
        st.warning("⚠️ Please train model first")
    else:
        st.subheader("Upload WRF Data for Inference")
        
        use_test_data = st.checkbox("Use test portion of loaded data", value=True)
        
        if st.button("Run Inference", type="primary"):
            try:
                if use_test_data and st.session_state.processed_data:
                    data = st.session_state.processed_data
                    turbine_specs = st.session_state.turbine_specs
                    config = st.session_state.config
                    
                    edge_index = create_spatial_graph(turbine_specs, max_distance_km=10.0)
                    
                    # Create inference dataset (NO SCADA)
                    dataset = WindfarmDataset(
                        wrf_features=data['wrf_features'],
                        scada_features=None,  # NO SCADA for inference
                        turbine_features=data['turbine_features'][0],
                        power_curve_features=data['wrf_features'][:, 0:1],
                        targets=None,  # No targets for inference
                        edge_index=edge_index,
                        timestamps=data['timestamps'],
                        sequence_length=config['sequence_length'],
                        is_training=False
                    )
                    
                    # Use last 30% as inference data
                    inference_start = int(0.7 * len(dataset))
                    inference_indices = list(range(inference_start, len(dataset)))
                    inference_dataset = Subset(dataset, inference_indices)
                    
                    inference_loader = DataLoader(inference_dataset, batch_size=config['batch_size'])
                    
                    # Run inference
                    st.session_state.model.eval()
                    predictions = []
                    
                    with torch.no_grad():
                        for batch in inference_loader:
                            pred, _ = st.session_state.model(batch)
                            predictions.append(pred.cpu().numpy())
                    
                    predictions = np.concatenate(predictions, axis=0)
                    
                    # Inverse transform
                    predictions_original = st.session_state.preprocessor.inverse_transform_power(predictions)
                    
                    st.success(f"✅ Inference completed! Generated {len(predictions_original)} predictions")
                    
                    # Visualization
                    st.subheader("Inference Results")
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=predictions_original,
                        mode='lines',
                        name='Predicted Power',
                        line=dict(color='blue')
                    ))
                    fig.update_layout(
                        title="Windfarm Power Predictions (WRF-Only Inference)",
                        xaxis_title="Time Step",
                        yaxis_title="Power Output (kWh)",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Statistics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Mean Prediction", f"{predictions_original.mean():.2f} kWh")
                    col2.metric("Max Prediction", f"{predictions_original.max():.2f} kWh")
                    col3.metric("Min Prediction", f"{predictions_original.min():.2f} kWh")
                    
                    st.info("✅ **Inference Complete**: Model successfully predicted power using only WRF weather data, turbine specifications, and power curve (no SCADA data used)")
                    
            except Exception as e:
                st.error(f"❌ Inference error: {str(e)}")
                st.code(traceback.format_exc())
