#!/usr/bin/env python3
"""
02_analisis_forecasting.py
PROYECTO 1: SALES FORECASTING & SEASONAL TREND ANALYSIS
José Cerda Ocejo - Portfolio Data Science

Ejecutar: python 02_analisis_forecasting.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def main():
    print("📈 PROYECTO 1: SALES FORECASTING & SEASONAL TREND ANALYSIS")
    print("=" * 70)
    print("🎯 Objetivo: Reducir desperdicio de inventario mediante predicción de demanda")
    print("-" * 70)
    
    # Load and prepare data
    sales_data = load_and_prepare_data()
    
    # Exploratory Data Analysis
    perform_eda(sales_data)
    
    # Seasonal Analysis
    seasonal_analysis(sales_data)
    
    # Build forecasting model
    build_forecasting_model(sales_data)
    
    # Business recommendations
    business_recommendations()
    
    print("\n✅ PROYECTO 1 COMPLETADO: Sales Forecasting & Seasonal Analysis")
    print("🚀 Siguiente: python 03_analisis_churn.py")

def load_and_prepare_data():
    """Cargar y preparar datos de ventas"""
    print("\n📊 PASO 1: Cargando y preparando datos")
    print("-" * 40)
    
    try:
        # Load sales data
        sales_data = pd.read_csv('data/sales_data.csv')
        print(f"✅ Datos cargados: {len(sales_data):,} registros")
        
        # Convert date column
        sales_data['date'] = pd.to_datetime(sales_data['date'])
        
        # Basic info
        print(f"📅 Periodo: {sales_data['date'].min().strftime('%Y-%m-%d')} a {sales_data['date'].max().strftime('%Y-%m-%d')}")
        print(f"🥅 Productos: {', '.join(sales_data['product'].unique())}")
        print(f"🗺️ Regiones: {', '.join(sales_data['region'].unique())}")
        
        # Focus on tomatoes for forecasting
        tomato_data = sales_data[sales_data['product'] == 'tomatoes'].copy()
        tomato_data = tomato_data.sort_values('date')
        
        print(f"\n🍅 Enfoque en tomates: {len(tomato_data):,} registros")
        print(f"📊 Ventas promedio diarias: {tomato_data['sales_kg'].mean():,.1f} kg")
        print(f"📈 Ventas totales: {tomato_data['sales_kg'].sum():,.0f} kg")
        
        return tomato_data
        
    except FileNotFoundError:
        print("❌ Error: No se encontró data/sales_data.csv")
        print("🔧 Ejecuta primero: python 01_generar_datos.py")
        return None

def perform_eda(sales_data):
    """Análisis exploratorio de datos"""
    if sales_data is None:
        return
        
    print("\n🔍 PASO 2: Análisis Exploratorio de Datos (EDA)")
    print("-" * 40)
    
    # Statistical summary
    print("📊 Estadísticas descriptivas:")
    stats = sales_data['sales_kg'].describe()
    for stat, value in stats.items():
        print(f"  {stat}: {value:,.1f}")
    
    # Create visualizations
    plt.style.use('default')
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Time series
    plt.subplot(3, 2, 1)
    plt.plot(sales_data['date'], sales_data['sales_kg'], linewidth=1, alpha=0.8)
    plt.title('Ventas de Tomates a lo Largo del Tiempo', fontsize=14, fontweight='bold')
    plt.xlabel('Fecha')
    plt.ylabel('Ventas (kg)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Monthly pattern
    monthly_avg = sales_data.groupby(sales_data['date'].dt.month)['sales_kg'].mean()
    plt.subplot(3, 2, 2)
    months = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
              'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dec']
    bars = plt.bar(range(1, 13), monthly_avg.reindex(range(1, 13), fill_value=0), 
                   color='skyblue', edgecolor='navy', alpha=0.7)
    plt.title('Promedio Mensual de Ventas', fontsize=14, fontweight='bold')
    plt.xlabel('Mes')
    plt.ylabel('Ventas Promedio (kg)')
    plt.xticks(range(1, 13), months, rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 10,
                f'{height:.0f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Weekly pattern
    weekly_avg = sales_data.groupby(sales_data['date'].dt.dayofweek)['sales_kg'].mean()
    plt.subplot(3, 2, 3)
    days = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
    bars = plt.bar(days, weekly_avg, color='lightcoral', edgecolor='darkred', alpha=0.7)
    plt.title('Promedio por Día de la Semana', fontsize=14, fontweight='bold')
    plt.ylabel('Ventas Promedio (kg)')
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{height:.0f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 4: Price vs Sales relationship
    plt.subplot(3, 2, 4)
    plt.scatter(sales_data['price_per_kg'], sales_data['sales_kg'], 
               alpha=0.5, color='green', s=30)
    plt.title('Relación Precio vs Ventas', fontsize=14, fontweight='bold')
    plt.xlabel('Precio por kg')
    plt.ylabel('Ventas (kg)')
    plt.grid(True, alpha=0.3)
    
    # Calculate correlation
    correlation = sales_data['price_per_kg'].corr(sales_data['sales_kg'])
    plt.text(0.05, 0.95, f'Correlación: {correlation:.3f}', 
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # Plot 5: Regional comparison
    regional_avg = sales_data.groupby('region')['sales_kg'].mean().sort_values(ascending=False)
    plt.subplot(3, 2, 5)
    bars = plt.bar(regional_avg.index, regional_avg.values, 
                   color='orange', edgecolor='darkorange', alpha=0.7)
    plt.title('Ventas Promedio por Región', fontsize=14, fontweight='bold')
    plt.ylabel('Ventas Promedio (kg)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Sales distribution
    plt.subplot(3, 2, 6)
    plt.hist(sales_data['sales_kg'], bins=50, color='purple', alpha=0.7, edgecolor='black')
    plt.title('Distribución de Ventas Diarias', fontsize=14, fontweight='bold')
    plt.xlabel('Ventas (kg)')
    plt.ylabel('Frecuencia')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sales_forecasting_eda.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis exploratorio completado")
    print("📊 Gráficos guardados como: sales_forecasting_eda.png")

def seasonal_analysis(sales_data):
    """Análisis de estacionalidad usando decomposición"""
    if sales_data is None:
        return
        
    print("\n🔄 PASO 3: Análisis de Estacionalidad")
    print("-" * 40)
    
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Prepare daily sales series
        daily_sales = sales_data.set_index('date')['sales_kg']
        daily_sales = daily_sales.asfreq('D')  # Ensure daily frequency
        
        print("📈 Realizando descomposición estacional...")
        
        # Seasonal decomposition
        decomposition = seasonal_decompose(daily_sales, model='additive', period=365)
        
        # Plot decomposition
        fig, axes = plt.subplots(4, 1, figsize=(15, 16))
        
        decomposition.observed.plot(ax=axes[0], title='Serie Original', color='blue')
        axes[0].set_ylabel('Ventas (kg)')
        axes[0].grid(True, alpha=0.3)
        
        decomposition.trend.plot(ax=axes[1], title='Tendencia', color='red')
        axes[1].set_ylabel('Tendencia')
        axes[1].grid(True, alpha=0.3)
        
        decomposition.seasonal.plot(ax=axes[2], title='Componente Estacional', color='green')
        axes[2].set_ylabel('Estacionalidad')
        axes[2].grid(True, alpha=0.3)
        
        decomposition.resid.plot(ax=axes[3], title='Residuos', color='orange')
        axes[3].set_ylabel('Residuos')
        axes[3].set_xlabel('Fecha')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('seasonal_decomposition.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Seasonal insights
        seasonal_component = decomposition.seasonal.dropna()
        peak_season = seasonal_component.groupby(seasonal_component.index.month).mean()
        
        print("🔍 Insights estacionales:")
        print(f"  📈 Mes con mayor demanda: {peak_season.idxmax()} ({peak_season.max():+.1f} kg sobre promedio)")
        print(f"  📉 Mes con menor demanda: {peak_season.idxmin()} ({peak_season.min():+.1f} kg bajo promedio)")
        print(f"  🌊 Amplitud estacional: {peak_season.max() - peak_season.min():.1f} kg")
        
        return decomposition
        
    except ImportError:
        print("⚠️ statsmodels no está instalado. Instalando...")
        print("💡 Ejecuta: pip install statsmodels")
        return None

def build_forecasting_model(sales_data):
    """Construir modelo de forecasting"""
    if sales_data is None:
        return
        
    print("\n🤖 PASO 4: Construcción del Modelo de Forecasting")
    print("-" * 40)
    
    try:
        from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
        
        # Prepare time series data
        daily_sales = sales_data.set_index('date')['sales_kg']
        
        # Train/test split (80/20)
        train_size = int(len(daily_sales) * 0.8)
        train_data = daily_sales[:train_size]
        test_data = daily_sales[train_size:]
        
        print(f"📊 División de datos:")
        print(f"  🏋️ Entrenamiento: {len(train_data)} días ({train_data.index[0].strftime('%Y-%m-%d')} a {train_data.index[-1].strftime('%Y-%m-%d')})")
        print(f"  🧪 Prueba: {len(test_data)} días ({test_data.index[0].strftime('%Y-%m-%d')} a {test_data.index[-1].strftime('%Y-%m-%d')})")
        
        # Simple moving average model (baseline)
        print("\n🔄 Modelo 1: Promedio Móvil (Baseline)")
        window_size = 30
        ma_forecast = train_data.rolling(window=window_size).mean().iloc[-1]
        ma_predictions = [ma_forecast] * len(test_data)
        
        ma_mape = mean_absolute_percentage_error(test_data, ma_predictions)
        print(f"  📊 MAPE: {ma_mape:.2%}")
        
        # Seasonal naive model
        print("\n📅 Modelo 2: Seasonal Naive")
        seasonal_period = 365
        if len(train_data) >= seasonal_period:
            seasonal_forecast = []
            for i in range(len(test_data)):
                # Use same day from previous year
                if i < len(train_data):
                    seasonal_forecast.append(train_data.iloc[-(seasonal_period-i)])
                else:
                    seasonal_forecast.append(train_data.iloc[-1])
            
            seasonal_mape = mean_absolute_percentage_error(test_data, seasonal_forecast)
            print(f"  📊 MAPE: {seasonal_mape:.2%}")
        else:
            seasonal_forecast = ma_predictions
            seasonal_mape = ma_mape
            print("  ⚠️ Datos insuficientes para modelo estacional")
        
        # Try ARIMA if statsmodels is available
        try:
            from statsmodels.tsa.arima.model import ARIMA
            
            print("\n🎯 Modelo 3: ARIMA")
            print("  🔄 Ajustando modelo ARIMA(1,1,1)...")
            
            arima_model = ARIMA(train_data, order=(1,1,1))
            fitted_arima = arima_model.fit()
            
            arima_forecast = fitted_arima.forecast(steps=len(test_data))
            arima_mape = mean_absolute_percentage_error(test_data, arima_forecast)
            
            print(f"  📊 MAPE: {arima_mape:.2%}")
            
            # Choose best model
            best_mape = min(ma_mape, seasonal_mape, arima_mape)
            if best_mape == arima_mape:
                best_model = "ARIMA"
                best_forecast = arima_forecast
            elif best_mape == seasonal_mape:
                best_model = "Seasonal Naive"
                best_forecast = seasonal_forecast
            else:
                best_model = "Moving Average"
                best_forecast = ma_predictions
                
        except:
            print("  ⚠️ No se pudo ajustar ARIMA")
            best_model = "Seasonal Naive" if seasonal_mape < ma_mape else "Moving Average"
            best_forecast = seasonal_forecast if seasonal_mape < ma_mape else ma_predictions
            best_mape = min(ma_mape, seasonal_mape)
        
        print(f"\n🏆 Mejor modelo: {best_model}")
        print(f"📊 MAPE final: {best_mape:.2%}")
        
        # Calculate business impact
        baseline_waste = 0.20  # Assume 20% waste without forecasting
        waste_reduction = max(0, baseline_waste - best_mape)
        inventory_improvement = waste_reduction * 100
        
        print(f"\n💼 IMPACTO DE NEGOCIO:")
        print(f"  📉 Reducción de desperdicio estimada: {inventory_improvement:.1f}%")
        print(f"  💰 Mejora en planificación de compras: {waste_reduction:.1%}")
        
        if inventory_improvement >= 10:
            print("  ✅ Meta alcanzada: >10% reducción de desperdicio")
        else:
            print("  ⚠️ Meta parcial: se requiere más optimización")
        
        # Plot results
        plt.figure(figsize=(15, 8))
        
        # Plot training data (last 60 days)
        plt.plot(train_data.index[-60:], train_data[-60:], 
                label='Datos de Entrenamiento', color='blue', linewidth=2)
        
        # Plot test data
        plt.plot(test_data.index, test_data, 
                label='Datos Reales', color='green', linewidth=2)
        
        # Plot forecast
        plt.plot(test_data.index, best_forecast, 
                label=f'Predicción ({best_model})', color='red', linestyle='--', linewidth=2)
        
        plt.title(f'Resultados del Forecasting - MAPE: {best_mape:.2%}', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Fecha')
        plt.ylabel('Ventas (kg)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Add performance text
        plt.text(0.02, 0.98, f'Reducción de desperdicio: {inventory_improvement:.1f}%', 
                transform=plt.gca().transAxes, fontsize=12, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
                verticalalignment='top')
        
        plt.tight_layout()
        plt.savefig('forecasting_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Modelo de forecasting completado")
        print("📊 Resultados guardados como: forecasting_results.png")
        
        return {
            'model_name': best_model,
            'mape': best_mape,
            'waste_reduction': inventory_improvement,
            'forecast': best_forecast
        }
        
    except ImportError as e:
        print(f"⚠️ Error de importación: {e}")
        print("💡 Instala: pip install scikit-learn statsmodels")
        return None

def business_recommendations():
    """Recomendaciones de negocio"""
    print("\n💡 PASO 5: Recomendaciones de Negocio")
    print("-" * 40)
    
    recommendations = [
        "🎯 Implementar forecasting semanal para optimizar compras",
        "📊 Monitorear patrones estacionales para ajustar inventario",
        "🔄 Actualizar predicciones semanalmente con nuevos datos",
        "📈 Considerar factores externos (clima, promociones, eventos)",
        "🚛 Coordinar forecasting con equipo de logística",
        "💰 Establecer KPIs de reducción de desperdicio",
        "🎪 Ajustar stock para temporadas altas (Nov-Feb para tomates)",
        "📱 Desarrollar dashboard para monitoreo en tiempo real"
    ]
    
    print("🚀 RECOMENDACIONES IMPLEMENTACIÓN:")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    print(f"\n🎯 MÉTRICAS CLAVE PARA SEGUIMIENTO:")
    print(f"  • MAPE (Mean Absolute Percentage Error) < 15%")
    print(f"  • Reducción de desperdicio > 10%")
    print(f"  • Accuracy de predicciones > 85%")
    print(f"  • ROI del proyecto > 200%")

if __name__ == "__main__":
    main()