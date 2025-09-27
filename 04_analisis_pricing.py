#!/usr/bin/env python3
"""
04_analisis_pricing.py
PROYECTO 3: PRICING & MARGIN OPTIMIZATION
José Cerda Ocejo - Portfolio Data Science

Ejecutar: python 04_analisis_pricing.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def main():
    print("💰 PROYECTO 3: PRICING & MARGIN OPTIMIZATION")
    print("=" * 70)
    print("🎯 Objetivo: Aumentar márgenes 10% mediante optimización de precios")
    print("-" * 70)
    
    # Load and prepare data
    pricing_data = load_and_prepare_data()
    
    if pricing_data is not None:
        # Customer segmentation
        segmented_data = perform_customer_segmentation(pricing_data)
        
        # Price elasticity analysis
        elasticity_results = calculate_price_elasticity(segmented_data)
        
        # Pricing optimization
        optimization_results = pricing_optimization(elasticity_results)
        
        # Business recommendations
        business_recommendations(optimization_results)
    
    print("\n✅ PROYECTO 3 COMPLETADO: Pricing & Margin Optimization")
    print("🚀 Siguiente: python 05_analisis_logistica.py")

def load_and_prepare_data():
    """Cargar y preparar datos de pricing"""
    print("\n📊 PASO 1: Cargando datos de pricing y comportamiento de clientes")
    print("-" * 60)
    
    try:
        # Load pricing data
        pricing_data = pd.read_csv('data/pricing_data.csv')
        
        print(f"✅ Datos de pricing cargados: {len(pricing_data):,} clientes")
        
        # Basic statistics
        print(f"\n📊 Estadísticas básicas:")
        print(f"  💰 Valor promedio de orden: ${pricing_data['avg_order_value'].mean():,.2f}")
        print(f"  📊 Price sensitivity promedio: {pricing_data['price_sensitivity'].mean():.3f}")
        print(f"  🛒 Transacciones promedio (12m): {pricing_data['transaction_count_12m'].mean():.1f}")
        
        # Customer type distribution
        type_dist = pricing_data['customer_type'].value_counts()
        print(f"\n🏷️ Distribución por tipo de cliente:")
        for ctype, count in type_dist.items():
            percentage = (count / len(pricing_data)) * 100
            avg_sensitivity = pricing_data[pricing_data['customer_type'] == ctype]['price_sensitivity'].mean()
            print(f"  • {ctype}: {count:,} ({percentage:.1f}%) - Sensitivity: {avg_sensitivity:.3f}")
        
        return pricing_data
        
    except FileNotFoundError:
        print("❌ Error: No se encontró data/pricing_data.csv")
        print("🔧 Ejecuta primero: python 01_generar_datos.py")
        return None

def perform_customer_segmentation(pricing_data):
    """Realizar segmentación de clientes usando K-Means"""
    print("\n🎯 PASO 2: Segmentación de Clientes con K-Means Clustering")
    print("-" * 60)
    
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        
        # Prepare features for clustering
        clustering_features = ['price_sensitivity', 'avg_order_value', 'total_spent_12m', 'transaction_count_12m']
        X_clustering = pricing_data[clustering_features].copy()
        
        # Handle any missing values
        X_clustering = X_clustering.fillna(X_clustering.mean())
        
        print(f"📊 Features para clustering: {clustering_features}")
        print(f"🔢 Muestras: {len(X_clustering):,}")
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clustering)
        
        # Determine optimal number of clusters using elbow method
        print("\n🔍 Determinando número óptimo de clusters...")
        
        inertias = []
        k_range = range(2, 8)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=(15, 12))
        
        plt.subplot(3, 2, 1)
        plt.plot(k_range, inertias, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Número de Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Método del Codo para K Óptimo', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Apply K-Means with optimal k (let's use k=4)
        optimal_k = 4
        print(f"📍 Usando k={optimal_k} clusters")
        
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        pricing_data['cluster'] = kmeans.fit_predict(X_scaled)
        
        # Analyze clusters
        print(f"\n📊 ANÁLISIS DE CLUSTERS:")
        
        cluster_summary = pricing_data.groupby('cluster').agg({
            'price_sensitivity': ['mean', 'std'],
            'avg_order_value': ['mean', 'std'],
            'total_spent_12m': ['mean', 'std'],
            'transaction_count_12m': ['mean', 'std'],
            'customer_id': 'count'
        }).round(2)
        
        # Flatten column names
        cluster_summary.columns = [
            'price_sens_mean', 'price_sens_std',
            'order_value_mean', 'order_value_std',
            'total_spent_mean', 'total_spent_std',
            'transactions_mean', 'transactions_std',
            'customer_count'
        ]
        
        # Print cluster analysis
        for cluster in range(optimal_k):
            data = cluster_summary.loc[cluster]
            print(f"\n🏷️ CLUSTER {cluster}:")
            print(f"  👥 Clientes: {data['customer_count']:,}")
            print(f"  💰 Valor orden promedio: ${data['order_value_mean']:,.2f} (±${data['order_value_std']:,.2f})")
            print(f"  📊 Price sensitivity: {data['price_sens_mean']:.3f} (±{data['price_sens_std']:.3f})")
            print(f"  🛒 Transacciones: {data['transactions_mean']:.1f} (±{data['transactions_std']:.1f})")
            print(f"  💵 Total gastado: ${data['total_spent_mean']:,.2f} (±${data['total_spent_std']:,.2f})")
        
        # Visualize clusters
        # PCA for 2D visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        plt.subplot(3, 2, 2)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=pricing_data['cluster'], 
                            cmap='viridis', alpha=0.7, s=50)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.title('Customer Segments (PCA)', fontweight='bold')
        plt.colorbar(scatter, label='Cluster')
        plt.grid(True, alpha=0.3)
        
        # Price sensitivity by cluster
        plt.subplot(3, 2, 3)
        sns.boxplot(data=pricing_data, x='cluster', y='price_sensitivity', palette='viridis')
        plt.title('Price Sensitivity por Cluster', fontweight='bold')
        plt.xlabel('Cluster')
        plt.ylabel('Price Sensitivity')
        plt.grid(True, alpha=0.3)
        
        # Order value by cluster
        plt.subplot(3, 2, 4)
        sns.boxplot(data=pricing_data, x='cluster', y='avg_order_value', palette='viridis')
        plt.title('Average Order Value por Cluster', fontweight='bold')
        plt.xlabel('Cluster')
        plt.ylabel('Avg Order Value ($)')
        plt.grid(True, alpha=0.3)
        
        # Customer type distribution by cluster
        plt.subplot(3, 2, 5)
        cluster_type_cross = pd.crosstab(pricing_data['cluster'], pricing_data['customer_type'], normalize='index') * 100
        cluster_type_cross.plot(kind='bar', stacked=True, ax=plt.gca(), 
                               color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title('Distribución Tipo Cliente por Cluster (%)', fontweight='bold')
        plt.xlabel('Cluster')
        plt.ylabel('Porcentaje')
        plt.xticks(rotation=0)
        plt.legend(title='Customer Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Total spent by cluster
        plt.subplot(3, 2, 6)
        cluster_spending = pricing_data.groupby('cluster')['total_spent_12m'].mean()
        bars = plt.bar(cluster_spending.index, cluster_spending.values, 
                      color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:optimal_k])
        plt.title('Total Gastado Promedio por Cluster', fontweight='bold')
        plt.xlabel('Cluster')
        plt.ylabel('Total Gastado ($)')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'${height:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('customer_segmentation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Segmentación completada")
        print("📊 Gráficos guardados como: customer_segmentation.png")
        
        return pricing_data
        
    except ImportError as e:
        print(f"⚠️ Error de importación: {e}")
        print("💡 Instala: pip install scikit-learn")
        return pricing_data

def calculate_price_elasticity(pricing_data):
    """Calcular elasticidad de precios por segmento"""
    print("\n📈 PASO 3: Análisis de Elasticidad de Precios por Segmento")
    print("-" * 60)
    
    elasticity_results = []
    
    print("🔍 Analizando elasticidad por cluster...")
    
    for cluster in sorted(pricing_data['cluster'].unique()):
        cluster_data = pricing_data[pricing_data['cluster'] == cluster]
        
        # Calculate average elasticity for the cluster
        avg_elasticity = cluster_data['price_sensitivity'].mean()
        std_elasticity = cluster_data['price_sensitivity'].std()
        customer_count = len(cluster_data)
        avg_order_value = cluster_data['avg_order_value'].mean()
        
        # Simulate price change impacts
        price_increases = [0.05, 0.10, 0.15, 0.20]  # 5%, 10%, 15%, 20%
        
        impact_analysis = []
        for price_increase in price_increases:
            # Volume change = elasticity × price change
            volume_change = avg_elasticity * price_increase
            
            # Revenue change = (1 + price_increase) × (1 + volume_change) - 1
            revenue_change = (1 + price_increase) * (1 + volume_change) - 1
            
            impact_analysis.append({
                'price_increase': price_increase,
                'volume_change': volume_change,
                'revenue_change': revenue_change
            })
        
        # Determine optimal price increase (maximize revenue)
        best_impact = max(impact_analysis, key=lambda x: x['revenue_change'])
        
        elasticity_results.append({
            'cluster': cluster,
            'customer_count': customer_count,
            'avg_elasticity': avg_elasticity,
            'std_elasticity': std_elasticity,
            'avg_order_value': avg_order_value,
            'optimal_price_increase': best_impact['price_increase'],
            'expected_volume_change': best_impact['volume_change'],
            'expected_revenue_change': best_impact['revenue_change'],
            'impact_analysis': impact_analysis
        })
        
        print(f"\n🏷️ CLUSTER {cluster}:")
        print(f"  👥 Clientes: {customer_count:,}")
        print(f"  📊 Elasticidad promedio: {avg_elasticity:.3f} (±{std_elasticity:.3f})")
        print(f"  💰 Valor orden promedio: ${avg_order_value:,.2f}")
        print(f"  🎯 Aumento óptimo de precio: {best_impact['price_increase']:.1%}")
        print(f"  📈 Cambio esperado en revenue: {best_impact['revenue_change']:+.1%}")
    
    # Create elasticity visualization
    elasticity_df = pd.DataFrame(elasticity_results)
    
    plt.figure(figsize=(15, 10))
    
    # Elasticity by cluster
    plt.subplot(2, 3, 1)
    bars = plt.bar(elasticity_df['cluster'], elasticity_df['avg_elasticity'], 
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(elasticity_df)])
    plt.title('Price Elasticity por Cluster', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Price Elasticity')
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Optimal price increase by cluster
    plt.subplot(2, 3, 2)
    bars = plt.bar(elasticity_df['cluster'], elasticity_df['optimal_price_increase'] * 100,
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(elasticity_df)])
    plt.title('Aumento Óptimo de Precio por Cluster', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Aumento de Precio (%)')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Expected revenue change
    plt.subplot(2, 3, 3)
    bars = plt.bar(elasticity_df['cluster'], elasticity_df['expected_revenue_change'] * 100,
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(elasticity_df)])
    plt.title('Cambio Esperado en Revenue', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Cambio en Revenue (%)')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + (2 if height >= 0 else -2),
                f'{height:+.1f}%', ha='center', va='bottom' if height >= 0 else 'top', 
                fontweight='bold')
    
    # Price sensitivity distribution
    plt.subplot(2, 3, 4)
    for cluster in sorted(pricing_data['cluster'].unique()):
        cluster_data = pricing_data[pricing_data['cluster'] == cluster]
        plt.hist(cluster_data['price_sensitivity'], bins=20, alpha=0.6, 
                label=f'Cluster {cluster}', density=True)
    plt.xlabel('Price Sensitivity')
    plt.ylabel('Density')
    plt.title('Distribución de Price Sensitivity', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Customer count by cluster
    plt.subplot(2, 3, 5)
    bars = plt.bar(elasticity_df['cluster'], elasticity_df['customer_count'],
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(elasticity_df)])
    plt.title('Número de Clientes por Cluster', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Número de Clientes')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    # Price increase simulation for all clusters
    plt.subplot(2, 3, 6)
    price_range = np.linspace(0, 0.25, 100)
    
    for _, result in elasticity_df.iterrows():
        cluster = int(result['cluster'])
        elasticity = result['avg_elasticity']
        
        revenue_changes = []
        for price_inc in price_range:
            volume_change = elasticity * price_inc
            revenue_change = (1 + price_inc) * (1 + volume_change) - 1
            revenue_changes.append(revenue_change * 100)
        
        plt.plot(price_range * 100, revenue_changes, 
                label=f'Cluster {cluster}', linewidth=2, marker='o', markersize=3)
    
    plt.xlabel('Aumento de Precio (%)')
    plt.ylabel('Cambio en Revenue (%)')
    plt.title('Simulación Impacto de Precios', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('price_elasticity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis de elasticidad completado")
    print("📊 Gráficos guardados como: price_elasticity_analysis.png")
    
    return elasticity_results

def pricing_optimization(elasticity_results):
    """Optimización de estrategia de precios"""
    print("\n🎯 PASO 4: Optimización de Estrategia de Precios")
    print("-" * 60)
    
    optimization_results = []
    
    print("💡 RECOMENDACIONES DE PRICING POR SEGMENTO:")
    
    for result in elasticity_results:
        cluster = result['cluster']
        elasticity = result['avg_elasticity']
        customer_count = result['customer_count']
        optimal_increase = result['optimal_price_increase']
        revenue_change = result['expected_revenue_change']
        
        # Classify elasticity level
        if elasticity > -0.5:
            elasticity_level = "Baja (Inelástico)"
            recommendation = "Aumentar precios agresivamente (10-15%)"
            expected_margin_increase = "15-20%"
            risk_level = "Bajo"
        elif elasticity > -1.0:
            elasticity_level = "Media (Moderadamente elástico)"
            recommendation = "Aumento moderado de precios (5-8%)"
            expected_margin_increase = "8-12%"
            risk_level = "Medio"
        else:
            elasticity_level = "Alta (Muy elástico)"
            recommendation = "Foco en descuentos por volumen, aumentos mínimos (2-3%)"
            expected_margin_increase = "3-5%"
            risk_level = "Alto"
        
        optimization_results.append({
            'cluster': cluster,
            'customer_count': customer_count,
            'elasticity': elasticity,
            'elasticity_level': elasticity_level,
            'recommendation': recommendation,
            'optimal_price_increase': optimal_increase,
            'expected_margin_increase': expected_margin_increase,
            'risk_level': risk_level,
            'expected_revenue_change': revenue_change
        })
        
        print(f"\n🏷️ CLUSTER {cluster} ({customer_count:,} clientes):")
        print(f"  📊 Elasticidad: {elasticity:.3f} ({elasticity_level})")
        print(f"  💡 Recomendación: {recommendation}")
        print(f"  📈 Aumento de margen esperado: {expected_margin_increase}")
        print(f"  ⚠️ Nivel de riesgo: {risk_level}")
        print(f"  💰 Cambio en revenue: {revenue_change:+.1%}")
    
    # Calculate overall impact
    total_customers = sum([r['customer_count'] for r in optimization_results])
    weighted_revenue_change = sum([
        (r['customer_count'] / total_customers) * r['expected_revenue_change'] 
        for r in optimization_results
    ])
    
    # Estimate margin improvement (assuming current margin is 25%)
    current_margin = 0.25
    price_impact_on_margin = weighted_revenue_change * 0.8  # Assuming 80% of revenue change flows to margin
    new_margin = current_margin * (1 + price_impact_on_margin)
    margin_improvement = (new_margin - current_margin) / current_margin
    
    print(f"\n💼 IMPACTO GLOBAL DE LA OPTIMIZACIÓN:")
    print(f"  👥 Total clientes analizados: {total_customers:,}")
    print(f"  📈 Cambio ponderado en revenue: {weighted_revenue_change:+.1%}")
    print(f"  💰 Mejora estimada en margen: {margin_improvement:+.1%}")
    
    if margin_improvement >= 0.10:
        print(f"  ✅ Meta alcanzada: Mejora en margen ≥ 10%")
    else:
        print(f"  ⚠️ Meta parcial: Se requiere ajuste adicional")
    
    # Implementation timeline
    print(f"\n📅 CRONOGRAMA DE IMPLEMENTACIÓN SUGERIDO:")
    
    timeline = [
        "🎯 Semana 1-2: Implementar aumentos para Cluster de baja elasticidad",
        "📊 Semana 3-4: Monitorear respuesta y ajustar si es necesario",
        "🎪 Semana 5-6: Implementar cambios para clusters de elasticidad media",
        "💌 Semana 7-8: Programa de retención para clientes de alta elasticidad",
        "📈 Semana 9-12: Evaluación completa y optimización adicional"
    ]
    
    for i, step in enumerate(timeline, 1):
        print(f"  {i}. {step}")
    
    # Create optimization summary visualization
    opt_df = pd.DataFrame(optimization_results)
    
    plt.figure(figsize=(15, 10))
    
    # Expected margin increase by cluster
    plt.subplot(2, 3, 1)
    margin_values = [float(x.split('-')[0]) for x in opt_df['expected_margin_increase']]
    bars = plt.bar(opt_df['cluster'], margin_values,
                   color=['green' if x < 5 else 'orange' if x < 12 else 'red' for x in margin_values])
    plt.title('Aumento Esperado de Margen por Cluster', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Aumento de Margen (%)')
    plt.grid(True, alpha=0.3)
    
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.0f}%', ha='center', va='bottom', fontweight='bold')
    
    # Risk level distribution
    plt.subplot(2, 3, 2)
    risk_counts = opt_df['risk_level'].value_counts()
    colors = {'Bajo': 'green', 'Medio': 'orange', 'Alto': 'red'}
    plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
           colors=[colors[x] for x in risk_counts.index])
    plt.title('Distribución de Nivel de Riesgo', fontweight='bold')
    
    # Customer count by recommendation
    plt.subplot(2, 3, 3)
    recommendation_counts = opt_df.groupby('elasticity_level')['customer_count'].sum()
    bars = plt.bar(range(len(recommendation_counts)), recommendation_counts.values,
                   color=['red', 'orange', 'green'][:len(recommendation_counts)])
    plt.title('Clientes por Nivel de Elasticidad', fontweight='bold')
    plt.xlabel('Nivel de Elasticidad')
    plt.ylabel('Número de Clientes')
    plt.xticks(range(len(recommendation_counts)), 
               [x.split(' ')[0] for x in recommendation_counts.index], rotation=45)
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    # Revenue change vs customer count
    plt.subplot(2, 3, 4)
    scatter = plt.scatter(opt_df['customer_count'], opt_df['expected_revenue_change'] * 100,
                         s=100, alpha=0.7, c=opt_df['cluster'], cmap='viridis')
    plt.xlabel('Número de Clientes')
    plt.ylabel('Cambio Esperado en Revenue (%)')
    plt.title('Revenue Change vs Customer Count', fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.colorbar(scatter, label='Cluster')
    
    # Optimal price increase by cluster
    plt.subplot(2, 3, 5)
    bars = plt.bar(opt_df['cluster'], opt_df['optimal_price_increase'] * 100,
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(opt_df)])
    plt.title('Aumento Óptimo de Precio Recomendado', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Aumento de Precio (%)')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Implementation priority matrix
    plt.subplot(2, 3, 6)
    # Create priority score (high revenue change + low risk = high priority)
    risk_score = {'Bajo': 3, 'Medio': 2, 'Alto': 1}
    opt_df['priority_score'] = opt_df['expected_revenue_change'] * 100 + [risk_score[x] for x in opt_df['risk_level']]
    
    bars = plt.bar(opt_df['cluster'], opt_df['priority_score'],
                   color=['darkgreen' if x > 8 else 'orange' if x > 5 else 'red' for x in opt_df['priority_score']])
    plt.title('Prioridad de Implementación', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Score de Prioridad')
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('pricing_optimization_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Optimización de pricing completada")
    print("📊 Resultados guardados como: pricing_optimization_results.png")
    
    # Save optimization recommendations
    opt_df.to_csv('pricing_recommendations.csv', index=False)
    print("📋 Recomendaciones guardadas como: pricing_recommendations.csv")
    
    return optimization_results

def business_recommendations(optimization_results):
    """Recomendaciones finales de negocio"""
    print("\n💡 PASO 5: Recomendaciones Finales de Negocio")
    print("-" * 60)
    
    print("🚀 ESTRATEGIA DE IMPLEMENTACIÓN:")
    
    strategy_points = [
        "🎯 Implementación escalonada por nivel de riesgo (bajo → alto)",
        "📊 Monitoreo semanal de métricas clave durante 12 semanas",
        "💌 Comunicación proactiva con clientes de alta elasticidad",
        "🎁 Programas de incentivos por volumen para segmentos sensibles",
        "📈 A/B testing antes de implementación completa",
        "🔄 Revisión trimestral de elasticidades y ajuste de precios",
        "📱 Dashboard en tiempo real para tracking de performance",
        "🤝 Coordinación estrecha entre equipos de ventas y marketing"
    ]
    
    for i, point in enumerate(strategy_points, 1):
        print(f"  {i}. {point}")
    
    print(f"\n🎯 MÉTRICAS CLAVE PARA MONITOREO:")
    
    kpis = [
        "📊 Margin improvement por cluster (target: 10%+)",
        "👥 Customer retention rate (maintain >90%)",
        "💰 Revenue per customer (increase 8%+)",
        "🛒 Average order value por segmento",
        "📉 Customer churn rate (keep <15%)",
        "🎪 Price acceptance rate por cluster",
        "📈 Market share evolution",
        "💡 Customer satisfaction scores"
    ]
    
    for kpi in kpis:
        print(f"  • {kpi}")
    
    print(f"\n⚠️ RIESGOS Y MITIGACIONES:")
    
    risks = [
        ("🚨 Pérdida de clientes sensibles al precio", 
         "→ Programa de retención específico y descuentos por volumen"),
        ("📉 Competencia agresiva en precios", 
         "→ Diferenciación en valor y calidad de servicio"),
        ("📊 Estimaciones de elasticidad incorrectas", 
         "→ Pilot testing y ajuste gradual"),
        ("🔄 Resistencia interna al cambio", 
         "→ Training y comunicación clara de beneficios"),
        ("⏰ Timing inadecuado (temporada baja)", 
         "→ Sincronización con ciclos de demanda")
    ]
    
    for risk, mitigation in risks:
        print(f"  {risk}")
        print(f"    {mitigation}")
    
    print(f"\n💰 PROYECCIÓN DE IMPACTO FINANCIERO:")
    
    # Calculate financial projections (example with hypothetical baseline)
    baseline_revenue = 1000000  # $1M monthly revenue
    baseline_margin = 0.25  # 25% margin
    
    total_customers = sum([r['customer_count'] for r in optimization_results])
    weighted_revenue_impact = sum([
        (r['customer_count'] / total_customers) * r['expected_revenue_change'] 
        for r in optimization_results
    ])
    
    new_revenue = baseline_revenue * (1 + weighted_revenue_impact)
    margin_flow_through = 0.80  # 80% of price increase flows to margin
    new_margin_rate = baseline_margin + (weighted_revenue_impact * margin_flow_through)
    new_margin_dollars = new_revenue * new_margin_rate
    baseline_margin_dollars = baseline_revenue * baseline_margin
    margin_improvement_dollars = new_margin_dollars - baseline_margin_dollars
    
    print(f"  💵 Revenue baseline mensual: ${baseline_revenue:,.0f}")
    print(f"  📈 Revenue proyectado: ${new_revenue:,.0f} ({weighted_revenue_impact:+.1%})")
    print(f"  💰 Margen baseline: ${baseline_margin_dollars:,.0f} ({baseline_margin:.1%})")
    print(f"  🎯 Margen proyectado: ${new_margin_dollars:,.0f} ({new_margin_rate:.1%})")
    print(f"  🚀 Mejora en margen: ${margin_improvement_dollars:,.0f} (+{((new_margin_rate/baseline_margin)-1)*100:.1f}%)")
    
    annual_impact = margin_improvement_dollars * 12
    print(f"  📅 Impacto anual estimado: ${annual_impact:,.0f}")

if __name__ == "__main__":
    main()