#!/usr/bin/env python3
"""
03_analisis_churn.py
PROYECTO 2: CUSTOMER RETENTION & CHURN PREDICTION
José Cerda Ocejo - Portfolio Data Science

Ejecutar: python 03_analisis_churn.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🎯 PROYECTO 2: CUSTOMER RETENTION & CHURN PREDICTION")
    print("=" * 70)
    print("🎯 Objetivo: Predecir clientes en riesgo de abandono con 78% accuracy")
    print("-" * 70)
    
    # Load and prepare data
    customers, transactions = load_and_prepare_data()
    
    if customers is not None and transactions is not None:
        # RFM Analysis
        rfm_data = perform_rfm_analysis(customers, transactions)
        
        # Feature Engineering
        features_df = feature_engineering(rfm_data, transactions)
        
        # Build prediction model
        model_results = build_churn_model(features_df)
        
        # Business insights
        business_insights(features_df, model_results)
    
    print("\n✅ PROYECTO 2 COMPLETADO: Customer Retention & Churn Prediction")
    print("🚀 Siguiente: python 04_analisis_pricing.py")

def load_and_prepare_data():
    """Cargar y preparar datos de clientes y transacciones"""
    print("\n📊 PASO 1: Cargando datos de clientes y transacciones")
    print("-" * 50)
    
    try:
        # Load data
        customers = pd.read_csv('data/customer_master.csv')
        transactions = pd.read_csv('data/customer_transactions.csv')
        
        print(f"✅ Clientes cargados: {len(customers):,}")
        print(f"✅ Transacciones cargadas: {len(transactions):,}")
        
        # Convert dates
        customers['signup_date'] = pd.to_datetime(customers['signup_date'])
        transactions['transaction_date'] = pd.to_datetime(transactions['transaction_date'])
        
        # Basic analysis
        unique_customers_in_transactions = transactions['customer_id'].nunique()
        total_revenue = transactions['total_amount'].sum()
        
        print(f"\n📊 Análisis inicial:")
        print(f"  👥 Clientes con transacciones: {unique_customers_in_transactions:,}")
        print(f"  💰 Revenue total: ${total_revenue:,.2f}")
        print(f"  📅 Periodo transacciones: {transactions['transaction_date'].min().strftime('%Y-%m-%d')} a {transactions['transaction_date'].max().strftime('%Y-%m-%d')}")
        
        # Customer type distribution
        customer_type_dist = customers['customer_type'].value_counts()
        print(f"\n🏷️ Distribución por tipo de cliente:")
        for ctype, count in customer_type_dist.items():
            percentage = (count / len(customers)) * 100
            print(f"  {ctype}: {count:,} ({percentage:.1f}%)")
        
        return customers, transactions
        
    except FileNotFoundError as e:
        print(f"❌ Error: No se encontraron los archivos de datos")
        print("🔧 Ejecuta primero: python 01_generar_datos.py")
        return None, None

def perform_rfm_analysis(customers, transactions):
    """Realizar análisis RFM (Recency, Frequency, Monetary)"""
    print("\n🔍 PASO 2: Análisis RFM (Recency, Frequency, Monetary)")
    print("-" * 50)
    
    # Set analysis date
    current_date = transactions['transaction_date'].max()
    print(f"📅 Fecha de análisis: {current_date.strftime('%Y-%m-%d')}")
    
    # Calculate RFM metrics
    rfm_data = transactions.groupby('customer_id').agg({
        'transaction_date': lambda x: (current_date - x.max()).days,  # Recency
        'total_amount': ['count', 'sum', 'mean']  # Frequency & Monetary
    }).round(2)
    
    # Flatten column names
    rfm_data.columns = ['recency_days', 'frequency_count', 'monetary_total', 'monetary_avg']
    rfm_data = rfm_data.reset_index()
    
    # Merge with customer info
    rfm_data = rfm_data.merge(customers[['customer_id', 'customer_type', 'region', 'signup_date']], 
                             on='customer_id', how='left')
    
    # Calculate customer lifetime (days since signup)
    rfm_data['customer_lifetime_days'] = (current_date - rfm_data['signup_date']).dt.days
    
    print(f"✅ RFM calculado para {len(rfm_data):,} clientes")
    
    # RFM Statistics
    print(f"\n📊 Estadísticas RFM:")
    rfm_stats = rfm_data[['recency_days', 'frequency_count', 'monetary_total']].describe()
    print(rfm_stats.round(2))
    
    # Visualize RFM distributions
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Recency distribution
    axes[0,0].hist(rfm_data['recency_days'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0,0].set_title('Distribución de Recency (días)', fontweight='bold')
    axes[0,0].set_xlabel('Días desde última compra')
    axes[0,0].set_ylabel('Frecuencia')
    axes[0,0].grid(True, alpha=0.3)
    
    # Frequency distribution
    axes[0,1].hist(rfm_data['frequency_count'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[0,1].set_title('Distribución de Frequency (transacciones)', fontweight='bold')
    axes[0,1].set_xlabel('Número de transacciones')
    axes[0,1].set_ylabel('Frecuencia')
    axes[0,1].grid(True, alpha=0.3)
    
    # Monetary distribution
    axes[0,2].hist(rfm_data['monetary_total'], bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[0,2].set_title('Distribución de Monetary (total gastado)', fontweight='bold')
    axes[0,2].set_xlabel('Total gastado')
    axes[0,2].set_ylabel('Frecuencia')
    axes[0,2].grid(True, alpha=0.3)
    
    # RFM by customer type
    for i, ctype in enumerate(['retail', 'wholesale', 'distributor']):
        if i < 3:
            subset = rfm_data[rfm_data['customer_type'] == ctype]
            axes[1,i].scatter(subset['recency_days'], subset['monetary_total'], alpha=0.6, s=30)
            axes[1,i].set_title(f'Recency vs Monetary - {ctype.title()}', fontweight='bold')
            axes[1,i].set_xlabel('Recency (días)')
            axes[1,i].set_ylabel('Monetary (total)')
            axes[1,i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rfm_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis RFM completado")
    print("📊 Gráficos guardados como: rfm_analysis.png")
    
    return rfm_data

def feature_engineering(rfm_data, transactions):
    """Ingeniería de características para el modelo de churn"""
    print("\n🔧 PASO 3: Feature Engineering")
    print("-" * 50)
    
    # Start with RFM data
    features_df = rfm_data.copy()
    
    # Calculate recent activity (last 3 months)
    current_date = transactions['transaction_date'].max()
    recent_threshold = current_date - timedelta(days=90)
    
    recent_transactions = transactions[transactions['transaction_date'] >= recent_threshold]
    recent_summary = recent_transactions.groupby('customer_id').agg({
        'total_amount': ['count', 'sum', 'mean'],
        'discount_percent': 'mean'
    }).round(2)
    
    recent_summary.columns = ['recent_frequency', 'recent_monetary', 'recent_avg_order', 'recent_avg_discount']
    recent_summary = recent_summary.reset_index()
    
    # Merge recent activity
    features_df = features_df.merge(recent_summary, on='customer_id', how='left')
    features_df = features_df.fillna(0)
    
    # Calculate trend features
    features_df['frequency_trend'] = np.where(
        features_df['frequency_count'] > 0,
        features_df['recent_frequency'] / (features_df['frequency_count'] / 4),  # Compare to quarterly average
        0
    )
    
    features_df['monetary_trend'] = np.where(
        features_df['monetary_total'] > 0,
        features_df['recent_monetary'] / (features_df['monetary_total'] / 4),
        0
    )
    
    # Handle infinite values
    features_df = features_df.replace([np.inf, -np.inf], 0)
    
    # Product diversity (number of different categories purchased)
    product_diversity = transactions.groupby('customer_id')['product_category'].nunique().reset_index()
    product_diversity.columns = ['customer_id', 'product_diversity']
    features_df = features_df.merge(product_diversity, on='customer_id', how='left')
    features_df['product_diversity'] = features_df['product_diversity'].fillna(1)
    
    # Payment method preference (most used method)
    payment_preference = transactions.groupby('customer_id')['payment_method'].agg(lambda x: x.mode()[0]).reset_index()
    payment_preference.columns = ['customer_id', 'preferred_payment']
    features_df = features_df.merge(payment_preference, on='customer_id', how='left')
    
    # Define churn target (customers who haven't purchased in 90+ days)
    features_df['is_churned'] = (features_df['recency_days'] > 90).astype(int)
    
    print(f"✅ Features creadas para {len(features_df):,} clientes")
    
    # Feature summary
    churn_rate = features_df['is_churned'].mean()
    churned_customers = features_df['is_churned'].sum()
    active_customers = len(features_df) - churned_customers
    
    print(f"\n📊 Análisis de Churn:")
    print(f"  🚨 Tasa de churn: {churn_rate:.2%}")
    print(f"  ❌ Clientes churned: {churned_customers:,}")
    print(f"  ✅ Clientes activos: {active_customers:,}")
    
    # Feature importance preview
    feature_columns = ['recency_days', 'frequency_count', 'monetary_total', 'monetary_avg',
                      'recent_frequency', 'recent_monetary', 'frequency_trend', 'monetary_trend',
                      'product_diversity', 'customer_lifetime_days']
    
    print(f"\n🔍 Features principales creadas:")
    for col in feature_columns:
        if col in features_df.columns:
            print(f"  • {col}: {features_df[col].describe()['mean']:.2f} (promedio)")
    
    return features_df

def build_churn_model(features_df):
    """Construir modelo de predicción de churn"""
    print("\n🤖 PASO 4: Construcción del Modelo de Churn")
    print("-" * 50)
    
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
        
        # Prepare features
        feature_columns = ['recency_days', 'frequency_count', 'monetary_total', 'monetary_avg',
                          'recent_frequency', 'recent_monetary', 'frequency_trend', 'monetary_trend',
                          'product_diversity', 'customer_lifetime_days']
        
        # Add categorical features
        le_region = LabelEncoder()
        le_customer_type = LabelEncoder()
        le_payment = LabelEncoder()
        
        features_df['region_encoded'] = le_region.fit_transform(features_df['region'])
        features_df['customer_type_encoded'] = le_customer_type.fit_transform(features_df['customer_type'])
        features_df['payment_encoded'] = le_payment.fit_transform(features_df['preferred_payment'].fillna('credit'))
        
        feature_columns.extend(['region_encoded', 'customer_type_encoded', 'payment_encoded'])
        
        # Prepare X and y
        X = features_df[feature_columns].fillna(0)
        y = features_df['is_churned']
        
        print(f"📊 Preparación del modelo:")
        print(f"  🔢 Features: {len(feature_columns)}")
        print(f"  👥 Muestras: {len(X):,}")
        print(f"  ⚖️ Balance de clases: {y.value_counts().to_dict()}")
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"  🏋️ Training set: {len(X_train):,} muestras")
        print(f"  🧪 Test set: {len(X_test):,} muestras")
        
        # Train Random Forest model
        print(f"\n🌳 Entrenando Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'  # Handle imbalanced classes
        )
        
        rf_model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = rf_model.predict(X_test_scaled)
        y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\n📊 RESULTADOS DEL MODELO:")
        print(f"  🎯 Accuracy: {accuracy:.2%}")
        print(f"  📈 AUC Score: {auc_score:.3f}")
        
        # Classification report
        print(f"\n📋 Reporte de Clasificación:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        
        # Plot confusion matrix
        plt.subplot(2, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Active', 'Churned'], 
                   yticklabels=['Active', 'Churned'])
        plt.title('Confusion Matrix', fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.subplot(2, 2, 2)
        top_features = feature_importance.head(10)
        sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
        plt.title('Top 10 Feature Importance', fontweight='bold')
        plt.xlabel('Importance')
        
        # ROC Curve
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        
        plt.subplot(2, 2, 3)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve', fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Probability distribution
        plt.subplot(2, 2, 4)
        plt.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='Active', color='blue')
        plt.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Churned', color='red')
        plt.xlabel('Churn Probability')
        plt.ylabel('Frequency')
        plt.title('Probability Distribution', fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('churn_model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\n🔍 TOP 5 FEATURES MÁS IMPORTANTES:")
        for i, (feature, importance) in enumerate(feature_importance.head().values, 1):
            print(f"  {i}. {feature}: {importance:.3f}")
        
        # Business impact calculation
        baseline_churn_cost = 0.30  # Assume 30% of customers churn without intervention
        model_precision = classification_report(y_test, y_pred, output_dict=True)['1']['precision']
        model_recall = classification_report(y_test, y_pred, output_dict=True)['1']['recall']
        
        print(f"\n💼 IMPACTO DE NEGOCIO:")
        print(f"  🎯 Precisión en identificar churners: {model_precision:.1%}")
        print(f"  🔍 Recall (cobertura de churners): {model_recall:.1%}")
        
        if accuracy >= 0.75:
            print(f"  ✅ Meta alcanzada: Accuracy {accuracy:.1%} ≥ 75%")
        else:
            print(f"  ⚠️ Meta parcial: Accuracy {accuracy:.1%} < 75%")
        
        print("✅ Modelo de churn completado")
        print("📊 Resultados guardados como: churn_model_results.png")
        
        return {
            'model': rf_model,
            'scaler': scaler,
            'feature_columns': feature_columns,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'feature_importance': feature_importance,
            'label_encoders': {
                'region': le_region,
                'customer_type': le_customer_type,
                'payment': le_payment
            }
        }
        
    except ImportError as e:
        print(f"⚠️ Error de importación: {e}")
        print("💡 Instala: pip install scikit-learn")
        return None

def business_insights(features_df, model_results):
    """Generar insights de negocio"""
    print("\n💡 PASO 5: Insights de Negocio y Recomendaciones")
    print("-" * 50)
    
    if model_results is None:
        print("⚠️ No se pudieron generar insights sin el modelo")
        return
    
    # Analyze churned vs active customers
    churned = features_df[features_df['is_churned'] == 1]
    active = features_df[features_df['is_churned'] == 0]
    
    print("🔍 ANÁLISIS COMPARATIVO:")
    print("\n📊 Características de clientes churned vs activos:")
    
    metrics = ['recency_days', 'frequency_count', 'monetary_total', 'customer_lifetime_days']
    
    comparison_data = []
    for metric in metrics:
        churned_avg = churned[metric].mean()
        active_avg = active[metric].mean()
        difference = ((churned_avg - active_avg) / active_avg) * 100
        
        comparison_data.append({
            'metric': metric,
            'churned_avg': churned_avg,
            'active_avg': active_avg,
            'difference_pct': difference
        })
        
        print(f"  • {metric}:")
        print(f"    Churned: {churned_avg:.1f}")
        print(f"    Active: {active_avg:.1f}")
        print(f"    Diferencia: {difference:+.1f}%")
    
    # Customer type analysis
    print(f"\n🏷️ CHURN POR TIPO DE CLIENTE:")
    churn_by_type = features_df.groupby('customer_type')['is_churned'].agg(['count', 'sum', 'mean']).round(3)
    churn_by_type.columns = ['total_customers', 'churned_customers', 'churn_rate']
    
    for ctype, row in churn_by_type.iterrows():
        print(f"  • {ctype.title()}:")
        print(f"    Total: {row['total_customers']:,}")
        print(f"    Churned: {row['churned_customers']:,}")
        print(f"    Churn Rate: {row['churn_rate']:.1%}")
    
    # Risk segmentation
    print(f"\n🚨 SEGMENTACIÓN DE RIESGO:")
    
    # Define risk levels based on recency and frequency
    features_df['risk_level'] = 'Low'
    features_df.loc[
        (features_df['recency_days'] > 60) & (features_df['frequency_count'] < 5), 'risk_level'
    ] = 'Medium'
    features_df.loc[
        (features_df['recency_days'] > 90) | (features_df['recent_frequency'] == 0), 'risk_level'
    ] = 'High'
    
    risk_analysis = features_df.groupby('risk_level')['customer_id'].count()
    total_customers = len(features_df)
    
    for risk, count in risk_analysis.items():
        percentage = (count / total_customers) * 100
        print(f"  • {risk} Risk: {count:,} clientes ({percentage:.1f}%)")
    
    # Action recommendations
    print(f"\n🎯 RECOMENDACIONES ACCIONABLES:")
    
    high_risk_customers = features_df[features_df['risk_level'] == 'High']
    medium_risk_customers = features_df[features_df['risk_level'] == 'Medium']
    
    recommendations = [
        f"📧 Contactar inmediatamente a {len(high_risk_customers):,} clientes de alto riesgo",
        f"🎁 Ofrecer incentivos especiales a {len(medium_risk_customers):,} clientes de riesgo medio",
        f"📊 Monitorear semanalmente clientes con recency > 30 días",
        f"🔄 Implementar campaña de reactivación automática",
        f"📞 Programa de llamadas para clientes wholesale en riesgo",
        f"💌 Email marketing personalizado por segmento de riesgo",
        f"🎪 Promociones estacionales para aumentar frequency",
        f"📱 Dashboard en tiempo real para el equipo de ventas"
    ]
    
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    # Expected business impact
    print(f"\n💰 IMPACTO ECONÓMICO ESPERADO:")
    
    # Assumptions for business impact
    avg_customer_value = features_df['monetary_total'].mean()
    high_risk_value = high_risk_customers['monetary_total'].sum()
    
    # Assuming we can save 50% of high-risk customers
    retention_rate = 0.50
    saved_revenue = high_risk_value * retention_rate
    
    print(f"  💵 Valor promedio por cliente: ${avg_customer_value:,.2f}")
    print(f"  🚨 Revenue en riesgo (alto): ${high_risk_value:,.2f}")
    print(f"  💰 Revenue potencial a salvar: ${saved_revenue:,.2f}")
    print(f"  📈 ROI esperado del proyecto: {(saved_revenue / 50000):.1f}x")  # Assuming $50k project cost
    
    # Create risk segmentation visualization
    plt.figure(figsize=(15, 10))
    
    # Risk level distribution
    plt.subplot(2, 3, 1)
    risk_counts = features_df['risk_level'].value_counts()
    colors = ['green', 'orange', 'red']
    plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', colors=colors)
    plt.title('Distribución de Niveles de Riesgo', fontweight='bold')
    
    # Churn rate by customer type
    plt.subplot(2, 3, 2)
    sns.barplot(data=features_df, x='customer_type', y='is_churned', palette='viridis')
    plt.title('Tasa de Churn por Tipo de Cliente', fontweight='bold')
    plt.ylabel('Tasa de Churn')
    plt.xticks(rotation=45)
    
    # Recency vs Monetary (colored by churn)
    plt.subplot(2, 3, 3)
    colors = features_df['is_churned'].map({0: 'blue', 1: 'red'})
    plt.scatter(features_df['recency_days'], features_df['monetary_total'], 
               c=colors, alpha=0.6, s=30)
    plt.xlabel('Recency (días)')
    plt.ylabel('Monetary Total')
    plt.title('Recency vs Monetary (Azul=Activo, Rojo=Churned)', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Frequency distribution by churn status
    plt.subplot(2, 3, 4)
    plt.hist(active['frequency_count'], bins=30, alpha=0.7, label='Active', color='blue')
    plt.hist(churned['frequency_count'], bins=30, alpha=0.7, label='Churned', color='red')
    plt.xlabel('Frequency (transacciones)')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Frequency por Estado', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Customer lifetime vs churn
    plt.subplot(2, 3, 5)
    sns.boxplot(data=features_df, x='is_churned', y='customer_lifetime_days', palette=['blue', 'red'])
    plt.xlabel('Churn Status (0=Active, 1=Churned)')
    plt.ylabel('Customer Lifetime (días)')
    plt.title('Customer Lifetime por Estado de Churn', fontweight='bold')
    
    # Risk level by region
    plt.subplot(2, 3, 6)
    risk_region = pd.crosstab(features_df['region'], features_df['risk_level'], normalize='index') * 100
    risk_region.plot(kind='bar', stacked=True, ax=plt.gca(), color=['green', 'orange', 'red'])
    plt.title('Distribución de Riesgo por Región (%)', fontweight='bold')
    plt.ylabel('Porcentaje')
    plt.xticks(rotation=45)
    plt.legend(title='Risk Level')
    
    plt.tight_layout()
    plt.savefig('churn_business_insights.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Análisis de insights completado")
    print("📊 Insights guardados como: churn_business_insights.png")
    
    # Save high-risk customers for action
    high_risk_customers[['customer_id', 'customer_type', 'region', 'recency_days', 
                        'frequency_count', 'monetary_total']].to_csv(
        'high_risk_customers.csv', index=False
    )
    
    print("📋 Lista de clientes de alto riesgo guardada como: high_risk_customers.csv")

if __name__ == "__main__":
    main()