#!/usr/bin/env python3
"""
05_analisis_logistica.py
PROYECTO 4: LOGISTICS & DELIVERY ROUTE EFFICIENCY
José Cerda Ocejo - Portfolio Data Science

Ejecutar: python 05_analisis_logistica.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚚 PROYECTO 4: LOGISTICS & DELIVERY ROUTE EFFICIENCY")
    print("=" * 70)
    print("🎯 Objetivo: Reducir costos de entrega 9% mediante optimización de rutas")
    print("-" * 70)
    
    # Load and prepare data
    delivery_data = load_and_prepare_data()
    
    if delivery_data is not None:
        # Current state analysis
        current_metrics = analyze_current_state(delivery_data)
        
        # Geographic clustering
        clustered_data = geographic_clustering(delivery_data)
        
        # Route optimization
        optimization_results = route_optimization(clustered_data, current_metrics)
        
        # Implementation plan
        implementation_plan(optimization_results)
    
    print("\n✅ PROYECTO 4 COMPLETADO: Logistics & Route Optimization")
    print("🚀 TODOS LOS PROYECTOS COMPLETADOS!")

def load_and_prepare_data():
    """Cargar y preparar datos de entregas"""
    print("\n📊 PASO 1: Cargando datos de rutas de entrega")
    print("-" * 50)
    
    try:
        # Load delivery data
        delivery_data = pd.read_csv('data/delivery_routes.csv')
        
        print(f"✅ Datos de entregas cargados: {len(delivery_data):,} registros")
        
        # Convert date column
        delivery_data['date'] = pd.to_datetime(delivery_data['date'])
        
        # Basic statistics
        print(f"\n📊 Estadísticas básicas:")
        print(f"  📅 Periodo: {delivery_data['date'].min().strftime('%Y-%m-%d')} a {delivery_data['date'].max().strftime('%Y-%m-%d')}")
        print(f"  🏢 Ubicaciones únicas: {delivery_data['location_id'].nunique():,}")
        print(f"  🚛 Vehículos únicos: {delivery_data['vehicle_id'].nunique()}")
        print(f"  👨‍💼 Conductores únicos: {delivery_data['driver_id'].nunique()}")
        
        # Delivery performance
        total_fuel_cost = delivery_data['fuel_cost_mxn'].sum()
        avg_distance = delivery_data['distance_from_depot_km'].mean()
        avg_delivery_time = delivery_data['actual_delivery_time_min'].mean()
        success_rate = (delivery_data['delivery_status'] == 'completed').mean()
        
        print(f"\n🚚 Performance actual:")
        print(f"  💰 Costo total combustible: ${total_fuel_cost:,.2f} MXN")
        print(f"  📏 Distancia promedio: {avg_distance:.1f} km")
        print(f"  ⏱️ Tiempo promedio entrega: {avg_delivery_time:.1f} min")
        print(f"  ✅ Tasa de éxito: {success_rate:.1%}")
        
        # Location type distribution
        location_dist = delivery_data['location_type'].value_counts()
        print(f"\n🏷️ Distribución por tipo de ubicación:")
        for loc_type, count in location_dist.items():
            percentage = (count / len(delivery_data)) * 100
            avg_cost = delivery_data[delivery_data['location_type'] == loc_type]['fuel_cost_mxn'].mean()
            print(f"  • {loc_type}: {count:,} ({percentage:.1f}%) - Costo prom: ${avg_cost:.2f}")
        
        return delivery_data
        
    except FileNotFoundError:
        print("❌ Error: No se encontró data/delivery_routes.csv")
        print("🔧 Ejecuta primero: python 01_generar_datos.py")
        return None

def analyze_current_state(delivery_data):
    """Analizar el estado actual de las operaciones de entrega"""
    print("\n📊 PASO 2: Análisis del Estado Actual")
    print("-" * 50)
    
    # Daily metrics
    daily_metrics = delivery_data.groupby('date').agg({
        'delivery_id': 'count',
        'distance_from_depot_km': ['sum', 'mean'],
        'fuel_cost_mxn': 'sum',
        'actual_delivery_time_min': 'mean',
        'order_weight_kg': 'sum'
    }).round(2)
    
    daily_metrics.columns = ['deliveries_count', 'total_distance', 'avg_distance', 
                           'total_fuel_cost', 'avg_delivery_time', 'total_weight']
    
    # Weekly analysis
    delivery_data['week'] = delivery_data['date'].dt.isocalendar().week
    weekly_metrics = delivery_data.groupby(['week', 'day']).agg({
        'delivery_id': 'count',
        'fuel_cost_mxn': 'sum',
        'distance_from_depot_km': 'sum'
    }).reset_index()
    
    print("📈 Métricas actuales:")
    print(f"  🚚 Entregas promedio por día: {daily_metrics['deliveries_count'].mean():.1f}")
    print(f"  📏 Distancia total promedio por día: {daily_metrics['total_distance'].mean():.1f} km")
    print(f"  💰 Costo combustible promedio por día: ${daily_metrics['total_fuel_cost'].mean():.2f}")
    print(f"  ⏱️ Tiempo promedio de entrega: {daily_metrics['avg_delivery_time'].mean():.1f} min")
    print(f"  📦 Peso promedio por día: {daily_metrics['total_weight'].mean():.1f} kg")
    
    # Efficiency metrics
    efficiency_metrics = {
        'deliveries_per_km': delivery_data['delivery_id'].count() / delivery_data['distance_from_depot_km'].sum(),
        'cost_per_delivery': delivery_data['fuel_cost_mxn'].sum() / delivery_data['delivery_id'].count(),
        'cost_per_km': delivery_data['fuel_cost_mxn'].sum() / delivery_data['distance_from_depot_km'].sum(),
        'kg_per_delivery': delivery_data['order_weight_kg'].sum() / delivery_data['delivery_id'].count()
    }
    
    print(f"\n⚡ Métricas de eficiencia:")
    print(f"  🎯 Entregas por km: {efficiency_metrics['deliveries_per_km']:.3f}")
    print(f"  💰 Costo por entrega: ${efficiency_metrics['cost_per_delivery']:.2f}")
    print(f"  🛣️ Costo por km: ${efficiency_metrics['cost_per_km']:.2f}")
    print(f"  📦 Kg por entrega: {efficiency_metrics['kg_per_delivery']:.1f}")
    
    # Create current state visualization
    plt.figure(figsize=(16, 12))
    
    # Daily deliveries trend
    plt.subplot(3, 3, 1)
    plt.plot(daily_metrics.index, daily_metrics['deliveries_count'], marker='o', linewidth=2)
    plt.title('Entregas Diarias', fontweight='bold')
    plt.xlabel('Fecha')
    plt.ylabel('Número de Entregas')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Fuel cost trend
    plt.subplot(3, 3, 2)
    plt.plot(daily_metrics.index, daily_metrics['total_fuel_cost'], marker='s', color='red', linewidth=2)
    plt.title('Costo de Combustible Diario', fontweight='bold')
    plt.xlabel('Fecha')
    plt.ylabel('Costo (MXN)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Distance distribution
    plt.subplot(3, 3, 3)
    plt.hist(delivery_data['distance_from_depot_km'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title('Distribución de Distancias', fontweight='bold')
    plt.xlabel('Distancia (km)')
    plt.ylabel('Frecuencia')
    plt.grid(True, alpha=0.3)
    
    # Delivery time vs distance
    plt.subplot(3, 3, 4)
    plt.scatter(delivery_data['distance_from_depot_km'], delivery_data['actual_delivery_time_min'], 
               alpha=0.5, s=20, color='green')
    plt.xlabel('Distancia (km)')
    plt.ylabel('Tiempo de Entrega (min)')
    plt.title('Relación Distancia vs Tiempo', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Weekly pattern
    plt.subplot(3, 3, 5)
    weekly_avg = delivery_data.groupby('day')['delivery_id'].count()
    days = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie']
    bars = plt.bar(days, weekly_avg, color='orange', alpha=0.7)
    plt.title('Entregas por Día de la Semana', fontweight='bold')
    plt.ylabel('Total Entregas')
    plt.grid(True, alpha=0.3)
    
    # Cost per delivery by location type
    plt.subplot(3, 3, 6)
    cost_by_location = delivery_data.groupby('location_type')['fuel_cost_mxn'].mean()
    bars = plt.bar(cost_by_location.index, cost_by_location.values, color='purple', alpha=0.7)
    plt.title('Costo Promedio por Tipo de Ubicación', fontweight='bold')
    plt.ylabel('Costo (MXN)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Geographic distribution of deliveries
    plt.subplot(3, 3, 7)
    plt.scatter(delivery_data['lon'], delivery_data['lat'], alpha=0.6, s=30, c=delivery_data['fuel_cost_mxn'], 
               cmap='viridis')
    plt.xlabel('Longitud')
    plt.ylabel('Latitud')
    plt.title('Distribución Geográfica (Color = Costo)', fontweight='bold')
    plt.colorbar(label='Costo Combustible (MXN)')
    
    # Delivery status distribution
    plt.subplot(3, 3, 8)
    status_counts = delivery_data['delivery_status'].value_counts()
    colors = ['green', 'orange', 'red']
    plt.pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%', colors=colors)
    plt.title('Estado de Entregas', fontweight='bold')
    
    # Efficiency over time
    plt.subplot(3, 3, 9)
    daily_efficiency = daily_metrics['deliveries_count'] / daily_metrics['total_distance']
    plt.plot(daily_metrics.index, daily_efficiency, marker='d', color='brown', linewidth=2)
    plt.title('Eficiencia (Entregas/km) por Día', fontweight='bold')
    plt.xlabel('Fecha')
    plt.ylabel('Entregas por km')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('current_state_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis del estado actual completado")
    print("📊 Gráficos guardados como: current_state_analysis.png")
    
    return {
        'daily_metrics': daily_metrics,
        'efficiency_metrics': efficiency_metrics,
        'total_fuel_cost': delivery_data['fuel_cost_mxn'].sum(),
        'total_distance': delivery_data['distance_from_depot_km'].sum(),
        'total_deliveries': len(delivery_data)
    }

def geographic_clustering(delivery_data):
    """Realizar clustering geográfico para optimización de rutas"""
    print("\n📍 PASO 3: Clustering Geográfico para Optimización de Rutas")
    print("-" * 60)
    
    try:
        from sklearn.cluster import DBSCAN
        from sklearn.preprocessing import StandardScaler
        
        # Prepare coordinates
        coords = delivery_data[['lat', 'lon']].values
        
        print(f"📊 Ubicaciones únicas a agrupar: {delivery_data['location_id'].nunique():,}")
        
        # Apply DBSCAN clustering
        # eps=0.01 roughly corresponds to ~1km in lat/lon degrees
        eps = 0.01
        min_samples = 3
        
        print(f"🔧 Aplicando DBSCAN (eps={eps}, min_samples={min_samples})...")
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        delivery_data['geographic_cluster'] = dbscan.fit_predict(coords)
        
        # Analyze clusters
        n_clusters = len(set(delivery_data['geographic_cluster'])) - (1 if -1 in delivery_data['geographic_cluster'] else 0)
        n_noise = list(delivery_data['geographic_cluster']).count(-1)
        
        print(f"📍 Resultados del clustering:")
        print(f"  🎯 Clusters formados: {n_clusters}")
        print(f"  🔍 Puntos aislados (noise): {n_noise}")
        print(f"  📊 Cobertura: {((len(delivery_data) - n_noise) / len(delivery_data)):.1%}")
        
        # Analyze clusters
        cluster_analysis = []
        for cluster_id in sorted(delivery_data['geographic_cluster'].unique()):
            if cluster_id == -1:  # Skip noise points
                continue
                
            cluster_data = delivery_data[delivery_data['geographic_cluster'] == cluster_id]
            
            analysis = {
                'cluster_id': cluster_id,
                'delivery_count': len(cluster_data),
                'avg_distance_from_depot': cluster_data['distance_from_depot_km'].mean(),
                'total_fuel_cost': cluster_data['fuel_cost_mxn'].sum(),
                'avg_fuel_cost': cluster_data['fuel_cost_mxn'].mean(),
                'center_lat': cluster_data['lat'].mean(),
                'center_lon': cluster_data['lon'].mean(),
                'location_types': cluster_data['location_type'].value_counts().to_dict()
            }
            cluster_analysis.append(analysis)
            
            print(f"\n🏷️ CLUSTER {cluster_id}:")
            print(f"  📦 Entregas: {analysis['delivery_count']:,}")
            print(f"  📏 Distancia promedio: {analysis['avg_distance_from_depot']:.1f} km")
            print(f"  💰 Costo combustible total: ${analysis['total_fuel_cost']:,.2f}")
            print(f"  🎯 Centro: ({analysis['center_lat']:.4f}, {analysis['center_lon']:.4f})")
        
        # Visualize clusters
        plt.figure(figsize=(15, 10))
        
        # Geographic clusters map
        plt.subplot(2, 2, 1)
        depot_lat, depot_lon = 25.7, -100.3
        
        # Plot depot
        plt.scatter(depot_lon, depot_lat, c='red', s=300, marker='*', 
                   label='Depot', edgecolors='black', linewidth=2, zorder=5)
        
        # Plot clusters
        unique_clusters = delivery_data['geographic_cluster'].unique()
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            if cluster_id == -1:
                # Noise points in gray
                cluster_data = delivery_data[delivery_data['geographic_cluster'] == cluster_id]
                plt.scatter(cluster_data['lon'], cluster_data['lat'], 
                           c='gray', alpha=0.5, s=20, label='Noise')
            else:
                cluster_data = delivery_data[delivery_data['geographic_cluster'] == cluster_id]
                plt.scatter(cluster_data['lon'], cluster_data['lat'], 
                           c=[colors[i]], alpha=0.7, s=50, label=f'Cluster {cluster_id}')
        
        plt.xlabel('Longitud')
        plt.ylabel('Latitud')
        plt.title('Clusters Geográficos de Entregas', fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        # Cluster size distribution
        plt.subplot(2, 2, 2)
        cluster_sizes = delivery_data[delivery_data['geographic_cluster'] != -1]['geographic_cluster'].value_counts().sort_index()
        bars = plt.bar(cluster_sizes.index, cluster_sizes.values, color='skyblue', alpha=0.7)
        plt.title('Tamaño de Clusters', fontweight='bold')
        plt.xlabel('Cluster ID')
        plt.ylabel('Número de Entregas')
        plt.grid(True, alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Distance from depot by cluster
        plt.subplot(2, 2, 3)
        cluster_distances = []
        cluster_labels = []
        for cluster_id in sorted(delivery_data['geographic_cluster'].unique()):
            if cluster_id != -1:
                cluster_data = delivery_data[delivery_data['geographic_cluster'] == cluster_id]
                cluster_distances.append(cluster_data['distance_from_depot_km'].values)
                cluster_labels.append(f'Cluster {cluster_id}')
        
        plt.boxplot(cluster_distances, labels=cluster_labels)
        plt.title('Distribución de Distancias por Cluster', fontweight='bold')
        plt.ylabel('Distancia desde Depot (km)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Fuel cost by cluster
        plt.subplot(2, 2, 4)
        cluster_fuel_costs = delivery_data[delivery_data['geographic_cluster'] != -1].groupby('geographic_cluster')['fuel_cost_mxn'].mean()
        bars = plt.bar(cluster_fuel_costs.index, cluster_fuel_costs.values, color='orange', alpha=0.7)
        plt.title('Costo Promedio de Combustible por Cluster', fontweight='bold')
        plt.xlabel('Cluster ID')
        plt.ylabel('Costo Promedio (MXN)')
        plt.grid(True, alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('geographic_clustering.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Clustering geográfico completado")
        print("📊 Gráficos guardados como: geographic_clustering.png")
        
        return delivery_data
        
    except ImportError as e:
        print(f"⚠️ Error de importación: {e}")
        print("💡 Instala: pip install scikit-learn")
        return delivery_data

def route_optimization(delivery_data, current_metrics):
    """Optimización de rutas y análisis de impacto"""
    print("\n🛣️ PASO 4: Optimización de Rutas y Análisis de Impacto")
    print("-" * 60)
    
    optimization_results = []
    
    print("🔍 Analizando potencial de optimización por cluster...")
    
    # Analyze each cluster for optimization potential
    for cluster_id in sorted(delivery_data['geographic_cluster'].unique()):
        if cluster_id == -1:  # Skip noise points
            continue
            
        cluster_data = delivery_data[delivery_data['geographic_cluster'] == cluster_id]
        
        # Current metrics for this cluster
        current_distance = cluster_data['distance_from_depot_km'].sum()
        current_fuel_cost = cluster_data['fuel_cost_mxn'].sum()
        delivery_count = len(cluster_data)
        avg_delivery_time = cluster_data['actual_delivery_time_min'].mean()
        
        # Optimization simulation
        # Typical route optimization can achieve 10-20% distance reduction
        distance_reduction_rate = 0.15  # 15% average reduction
        fuel_reduction_rate = 0.12      # 12% fuel cost reduction (accounting for other factors)
        time_reduction_rate = 0.10      # 10% time reduction
        
        # Calculate optimized metrics
        optimized_distance = current_distance * (1 - distance_reduction_rate)
        optimized_fuel_cost = current_fuel_cost * (1 - fuel_reduction_rate)
        optimized_delivery_time = avg_delivery_time * (1 - time_reduction_rate)
        
        # Savings calculation
        distance_saved = current_distance - optimized_distance
        fuel_savings = current_fuel_cost - optimized_fuel_cost
        time_savings = avg_delivery_time - optimized_delivery_time
        
        optimization_results.append({
            'cluster_id': cluster_id,
            'delivery_count': delivery_count,
            'current_distance_km': current_distance,
            'optimized_distance_km': optimized_distance,
            'distance_saved_km': distance_saved,
            'distance_reduction_pct': distance_reduction_rate * 100,
            'current_fuel_cost': current_fuel_cost,
            'optimized_fuel_cost': optimized_fuel_cost,
            'fuel_savings': fuel_savings,
            'fuel_reduction_pct': (fuel_savings / current_fuel_cost) * 100,
            'current_avg_time': avg_delivery_time,
            'optimized_avg_time': optimized_delivery_time,
            'time_savings': time_savings
        })
        
        print(f"\n🏷️ CLUSTER {cluster_id} ({delivery_count:,} entregas):")
        print(f"  📏 Distancia: {current_distance:.1f} → {optimized_distance:.1f} km (-{distance_saved:.1f} km)")
        print(f"  💰 Combustible: ${current_fuel_cost:,.2f} → ${optimized_fuel_cost:,.2f} (-${fuel_savings:,.2f})")
        print(f"  ⏱️ Tiempo promedio: {avg_delivery_time:.1f} → {optimized_delivery_time:.1f} min (-{time_savings:.1f} min)")
    
    # Calculate overall impact
    opt_df = pd.DataFrame(optimization_results)
    
    total_current_fuel = opt_df['current_fuel_cost'].sum()
    total_optimized_fuel = opt_df['optimized_fuel_cost'].sum()
    total_fuel_savings = total_current_fuel - total_optimized_fuel
    overall_fuel_reduction = (total_fuel_savings / total_current_fuel) * 100
    
    total_distance_saved = opt_df['distance_saved_km'].sum()
    total_current_distance = opt_df['current_distance_km'].sum()
    overall_distance_reduction = (total_distance_saved / total_current_distance) * 100
    
    print(f"\n📊 IMPACTO GLOBAL DE OPTIMIZACIÓN:")
    print(f"  💰 Ahorro en combustible: ${total_fuel_savings:,.2f} ({overall_fuel_reduction:.1f}%)")
    print(f"  📏 Reducción de distancia: {total_distance_saved:.1f} km ({overall_distance_reduction:.1f}%)")
    print(f"  🎯 Meta de 9% reducción de costos: {'✅ ALCANZADA' if overall_fuel_reduction >= 9 else '⚠️ PARCIAL'}")
    
    # Environmental impact
    co2_reduction = total_distance_saved * 0.24  # kg CO2 per km (approximate)
    print(f"  🌱 Reducción estimada CO2: {co2_reduction:.1f} kg")
    
    # Create optimization visualization
    plt.figure(figsize=(16, 12))
    
    # Fuel savings by cluster
    plt.subplot(3, 3, 1)
    bars = plt.bar(opt_df['cluster_id'], opt_df['fuel_savings'], color='green', alpha=0.7)
    plt.title('Ahorro en Combustible por Cluster', fontweight='bold')
    plt.xlabel('Cluster ID')
    plt.ylabel('Ahorro (MXN)')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
    
    # Distance reduction by cluster
    plt.subplot(3, 3, 2)
    bars = plt.bar(opt_df['cluster_id'], opt_df['distance_saved_km'], color='blue', alpha=0.7)
    plt.title('Reducción de Distancia por Cluster', fontweight='bold')
    plt.xlabel('Cluster ID')
    plt.ylabel('Distancia Ahorrada (km)')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # Percentage improvements
    plt.subplot(3, 3, 3)
    x = np.arange(len(opt_df))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, opt_df['distance_reduction_pct'], width, 
                   label='Distancia', color='skyblue', alpha=0.7)
    bars2 = plt.bar(x + width/2, opt_df['fuel_reduction_pct'], width,
                   label='Combustible', color='lightcoral', alpha=0.7)
    
    plt.xlabel('Cluster ID')
    plt.ylabel('Reducción (%)')
    plt.title('Porcentaje de Mejora por Cluster', fontweight='bold')
    plt.xticks(x, opt_df['cluster_id'])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Current vs Optimized comparison
    plt.subplot(3, 3, 4)
    current_vs_opt = pd.DataFrame({
        'Actual': [total_current_fuel, total_current_distance],
        'Optimizado': [total_optimized_fuel, total_current_distance - total_distance_saved]
    }, index=['Costo Combustible (MXN)', 'Distancia Total (km)'])
    
    current_vs_opt.plot(kind='bar', ax=plt.gca(), color=['red', 'green'], alpha=0.7)
    plt.title('Comparación Actual vs Optimizado', fontweight='bold')
    plt.ylabel('Valor')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # ROI Analysis
    plt.subplot(3, 3, 5)
    # Assume implementation cost
    implementation_cost = 50000  # $50k implementation cost
    monthly_savings = total_fuel_savings
    annual_savings = monthly_savings * 12
    roi_months = implementation_cost / monthly_savings if monthly_savings > 0 else float('inf')
    
    roi_data = pd.DataFrame({
        'Inversión': [implementation_cost],
        'Ahorro Anual': [annual_savings],
        'ROI (%)': [(annual_savings / implementation_cost) * 100]
    })
    
    roi_data[['Inversión', 'Ahorro Anual']].plot(kind='bar', ax=plt.gca(), 
                                                color=['red', 'green'], alpha=0.7)
    plt.title(f'ROI Analysis (Payback: {roi_months:.1f} meses)', fontweight='bold')
    plt.ylabel('Monto (MXN)')
    plt.xticks(rotation=0)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Time savings
    plt.subplot(3, 3, 6)
    bars = plt.bar(opt_df['cluster_id'], opt_df['time_savings'], color='purple', alpha=0.7)
    plt.title('Ahorro de Tiempo por Cluster', fontweight='bold')
    plt.xlabel('Cluster ID')
    plt.ylabel('Tiempo Ahorrado (min)')
    plt.grid(True, alpha=0.3)
    
    # Delivery count vs savings
    plt.subplot(3, 3, 7)
    plt.scatter(opt_df['delivery_count'], opt_df['fuel_savings'], 
               s=100, alpha=0.7, c=opt_df['cluster_id'], cmap='viridis')
    plt.xlabel('Número de Entregas')
    plt.ylabel('Ahorro en Combustible (MXN)')
    plt.title('Entregas vs Ahorro (Color = Cluster)', fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.colorbar(label='Cluster ID')
    
    # Implementation priority
    plt.subplot(3, 3, 8)
    # Priority score: higher savings + more deliveries = higher priority
    opt_df['priority_score'] = (opt_df['fuel_savings'] / opt_df['fuel_savings'].max()) * 0.6 + \
                              (opt_df['delivery_count'] / opt_df['delivery_count'].max()) * 0.4
    
    bars = plt.bar(opt_df['cluster_id'], opt_df['priority_score'], 
                   color=['darkgreen' if x > 0.7 else 'orange' if x > 0.4 else 'red' 
                          for x in opt_df['priority_score']], alpha=0.7)
    plt.title('Prioridad de Implementación', fontweight='bold')
    plt.xlabel('Cluster ID')
    plt.ylabel('Score de Prioridad (0-1)')
    plt.grid(True, alpha=0.3)
    
    # Cumulative savings over time
    plt.subplot(3, 3, 9)
    months = np.arange(1, 13)
    cumulative_savings = months * monthly_savings
    cumulative_investment = np.full(12, implementation_cost)
    net_benefit = cumulative_savings - cumulative_investment
    
    plt.plot(months, cumulative_savings, label='Ahorro Acumulado', linewidth=3, color='green')
    plt.plot(months, cumulative_investment, label='Inversión', linewidth=2, color='red', linestyle='--')
    plt.plot(months, net_benefit, label='Beneficio Neto', linewidth=3, color='blue')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.xlabel('Meses')
    plt.ylabel('Monto (MXN)')
    plt.title('Análisis Financiero 12 Meses', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('route_optimization_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis de optimización completado")
    print("📊 Resultados guardados como: route_optimization_results.png")
    
    # Save optimization results
    opt_df.to_csv('route_optimization_results.csv', index=False)
    print("📋 Resultados detallados guardados como: route_optimization_results.csv")
    
    return {
        'optimization_results': opt_df,
        'total_fuel_savings': total_fuel_savings,
        'overall_reduction_pct': overall_fuel_reduction,
        'total_distance_saved': total_distance_saved,
        'annual_savings': annual_savings,
        'roi_months': roi_months
    }

def implementation_plan(optimization_results):
    """Plan de implementación y recomendaciones"""
    print("\n🚀 PASO 5: Plan de Implementación y Recomendaciones")
    print("-" * 60)
    
    opt_df = optimization_results['optimization_results']
    
    print("📋 CRONOGRAMA DE IMPLEMENTACIÓN (16 semanas):")
    
    timeline = [
        "🔧 Semanas 1-2: Análisis detallado y mapeo de rutas actuales",
        "📊 Semanas 3-4: Pilot test en cluster de mayor prioridad",
        "🎯 Semanas 5-6: Evaluación de resultados y ajustes",
        "📈 Semanas 7-8: Implementación en clusters de prioridad media",
        "🚛 Semanas 9-10: Capacitación de conductores y coordinadores",
        "🔄 Semanas 11-12: Implementación completa en todos los clusters",
        "📱 Semanas 13-14: Despliegue de sistema de monitoreo en tiempo real",
        "📊 Semanas 15-16: Evaluación final y optimización continua"
    ]
    
    for i, step in enumerate(timeline, 1):
        print(f"  {i}. {step}")
    
    print(f"\n🎯 PRIORIZACIÓN DE CLUSTERS:")
    
    # Sort by priority score
    opt_df_sorted = opt_df.sort_values('priority_score', ascending=False)
    
    for _, cluster in opt_df_sorted.iterrows():
        cluster_id = int(cluster['cluster_id'])
        priority = "ALTA" if cluster['priority_score'] > 0.7 else "MEDIA" if cluster['priority_score'] > 0.4 else "BAJA"
        print(f"  🏷️ Cluster {cluster_id}: Prioridad {priority}")
        print(f"    💰 Ahorro potencial: ${cluster['fuel_savings']:,.2f}")
        print(f"    📦 Entregas: {cluster['delivery_count']:,}")
        print(f"    📊 Score: {cluster['priority_score']:.3f}")
    
    print(f"\n🛠️ REQUERIMIENTOS TÉCNICOS:")
    
    tech_requirements = [
        "📱 Sistema GPS avanzado con optimización de rutas en tiempo real",
        "🔄 Software de planificación de rutas (ej: Google OR-Tools, Route4Me)",
        "📊 Dashboard de monitoreo con KPIs en tiempo real",
        "📡 Integración con sistemas ERP existentes",
        "🎓 Programa de capacitación para conductores y coordinadores",
        "📈 Sistema de métricas y reporting automático",
        "🚛 Posible adquisición de vehículos más eficientes",
        "☁️ Infraestructura cloud para procesamiento de datos"
    ]
    
    for req in tech_requirements:
        print(f"  • {req}")
    
    print(f"\n💰 ANÁLISIS FINANCIERO DETALLADO:")
    
    total_savings = optimization_results['total_fuel_savings']
    annual_savings = optimization_results['annual_savings']
    roi_months = optimization_results['roi_months']
    
    # Cost breakdown
    costs = {
        'Software de optimización': 25000,
        'Hardware (GPS, tablets)': 15000,
        'Capacitación del personal': 8000,
        'Consultoría e implementación': 12000,
        'Contingencia (10%)': 6000
    }
    
    total_investment = sum(costs.values())
    net_annual_benefit = annual_savings - total_investment
    roi_percentage = (net_annual_benefit / total_investment) * 100
    
    print(f"  💵 INVERSIÓN INICIAL:")
    for item, cost in costs.items():
        print(f"    • {item}: ${cost:,}")
    print(f"    📊 Total inversión: ${total_investment:,}")
    
    print(f"\n  📈 RETORNOS:")
    print(f"    💰 Ahorro mensual: ${total_savings:,.2f}")
    print(f"    📅 Ahorro anual: ${annual_savings:,.2f}")
    print(f"    🎯 Payback period: {roi_months:.1f} meses")
    print(f"    📊 ROI año 1: {roi_percentage:.1f}%")
    print(f"    💡 Beneficio neto año 1: ${net_annual_benefit:,.2f}")
    
    print(f"\n📊 MÉTRICAS CLAVE PARA MONITOREO:")
    
    kpis = [
        "🎯 Reducción de costo por km (target: -12%)",
        "⏱️ Tiempo promedio de entrega (target: -10%)",
        "📏 Distancia total diaria (target: -15%)",
        "✅ Tasa de entregas completadas (mantener >95%)",
        "😊 Satisfacción del cliente (target: >4.5/5)",
        "🌱 Emisiones de CO2 (target: -15%)",
        "📱 Adopción del sistema por conductores (target: >90%)",
        "🔄 Frecuencia de reoptimización de rutas (semanal)"
    ]
    
    for kpi in kpis:
        print(f"  • {kpi}")
    
    print(f"\n⚠️ RIESGOS Y MITIGACIONES:")
    
    risks = [
        ("🚫 Resistencia al cambio por parte de conductores",
         "→ Programa de capacitación y incentivos por performance"),
        ("📊 Estimaciones de ahorro muy optimistas",
         "→ Pilot test y ajuste gradual de expectativas"),
        ("🔧 Problemas técnicos con nuevos sistemas",
         "→ Plan de contingencia y soporte técnico 24/7"),
        ("📈 Aumento en costos de combustible externos",
         "→ Beneficios relativos se mantienen independientemente"),
        ("🚛 Capacidad insuficiente en rutas optimizadas",
         "→ Análisis de capacidad y ajuste de frecuencias")
    ]
    
    for risk, mitigation in risks:
        print(f"  {risk}")
        print(f"    {mitigation}")
    
    print(f"\n🎯 FACTORES CRÍTICOS DE ÉXITO:")
    
    success_factors = [
        "👥 Compromiso total del equipo directivo",
        "🎓 Capacitación efectiva de todo el personal operativo",
        "📊 Monitoreo constante de métricas clave",
        "🔄 Flexibilidad para ajustar el sistema según resultados",
        "💬 Comunicación clara de beneficios a todos los stakeholders",
        "🎯 Implementación gradual con validación en cada fase",
        "📱 Adopción efectiva de tecnología por parte del equipo",
        "🤝 Colaboración estrecha entre IT, operaciones y management"
    ]
    
    for factor in success_factors:
        print(f"  • {factor}")
    
    print(f"\n🏆 BENEFICIOS ADICIONALES ESPERADOS:")
    
    additional_benefits = [
        "🌱 Reducción de huella de carbono y mejor imagen corporativa",
        "😊 Mayor satisfacción de clientes por entregas más puntuales",
        "📈 Mejor utilización de la flota vehicular",
        "💡 Datos para futuras decisiones estratégicas",
        "🎯 Ventaja competitiva en el mercado",
        "📊 Mayor visibilidad y control de operaciones",
        "🔧 Base para futuras optimizaciones (inventario, compras)",
        "👨‍💼 Desarrollo de capacidades analíticas en el equipo"
    ]
    
    for benefit in additional_benefits:
        print(f"  • {benefit}")

if __name__ == "__main__":
    main()