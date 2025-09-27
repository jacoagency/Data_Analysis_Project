#!/usr/bin/env python3
"""
01_generar_datos.py
Generador de datos CSV para proyectos de análisis de ventas
José Cerda Ocejo - Portfolio Data Science

Ejecutar: python 01_generar_datos.py
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def main():
    print("🔧 Generando datos CSV para proyectos de análisis...")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create output directory
    os.makedirs('data', exist_ok=True)
    
    # Generate all datasets
    generate_sales_data()
    generate_customer_data()
    generate_pricing_data()
    generate_delivery_data()
    create_documentation()
    
    print("\n" + "="*60)
    print("🎉 TODOS LOS ARCHIVOS CSV CREADOS EXITOSAMENTE!")
    print("="*60)
    print("\n📁 Archivos creados en la carpeta 'data/':")
    print("  ✅ sales_data.csv")
    print("  ✅ customer_transactions.csv") 
    print("  ✅ customer_master.csv")
    print("  ✅ pricing_data.csv")
    print("  ✅ delivery_routes.csv")
    print("  ✅ data_dictionary.txt")
    print("\n🚀 Siguiente paso: python 02_analisis_forecasting.py")

def generate_sales_data():
    """Genera datos de ventas con patrones estacionales"""
    print("📈 Generando sales_data.csv...")
    
    # Generate 3 years of daily sales data
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2023, 12, 31)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    def get_product_sales(dates, product_name, base_demand, seasonal_amplitude):
        sales = []
        for date in dates:
            # Base demand
            base = base_demand
            
            # Seasonal pattern
            if product_name == 'tomatoes':
                # Higher in winter months (Nov-Feb)
                seasonal = seasonal_amplitude * np.sin(2 * np.pi * (date.month - 3) / 12)
            elif product_name == 'strawberries':
                # Higher in spring/summer (Mar-Aug)
                seasonal = seasonal_amplitude * np.sin(2 * np.pi * (date.month - 6) / 12)
            else:  # avocados
                # More stable year-round
                seasonal = seasonal_amplitude * 0.3 * np.sin(2 * np.pi * (date.month - 1) / 12)
            
            # Weekly pattern (lower on weekends)
            weekly = -50 if date.weekday() >= 5 else 0
            
            # Random noise
            noise = np.random.normal(0, base * 0.1)
            
            # Holiday boost
            holiday_boost = base * 0.3 if (date.month == 12 and date.day >= 20) else 0
            
            # COVID impact simulation
            covid_impact = -base * 0.2 if date.year == 2021 and date.month <= 6 else 0
            
            total = max(base * 0.1, base + seasonal + weekly + noise + holiday_boost + covid_impact)
            sales.append(total)
        
        return sales
    
    # Product configurations
    products_config = [
        ('tomatoes', 1000, 300),
        ('strawberries', 500, 200),
        ('avocados', 800, 150)
    ]
    
    sales_data = []
    for product, base_demand, seasonal_amp in products_config:
        product_sales = get_product_sales(date_range, product, base_demand, seasonal_amp)
        
        for i, date in enumerate(date_range):
            sales_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'product': product,
                'sales_kg': round(product_sales[i], 2),
                'region': np.random.choice(['North', 'South', 'Central', 'East', 'West']),
                'price_per_kg': round(np.random.normal(2.5 if product == 'tomatoes' else 
                                                     4.0 if product == 'strawberries' else 3.2, 0.3), 2),
                'warehouse_stock': round(product_sales[i] * np.random.uniform(1.2, 2.0), 2),
                'weather_temp': round(np.random.normal(22, 8), 1),
                'promotion_active': np.random.choice([0, 1], p=[0.8, 0.2])
            })
    
    sales_df = pd.DataFrame(sales_data)
    sales_df['revenue'] = sales_df['sales_kg'] * sales_df['price_per_kg']
    sales_df.to_csv('data/sales_data.csv', index=False)
    
    print(f"  ✅ {len(sales_df):,} registros creados")
    print(f"  📅 Periodo: {sales_df['date'].min()} a {sales_df['date'].max()}")

def generate_customer_data():
    """Genera datos de clientes y transacciones"""
    print("\n👥 Generando customer_master.csv y customer_transactions.csv...")
    
    # Generate customer base
    n_customers = 1000
    customers = pd.DataFrame({
        'customer_id': range(1, n_customers + 1),
        'customer_name': [f'Customer_{i:04d}' for i in range(1, n_customers + 1)],
        'customer_type': np.random.choice(['retail', 'wholesale', 'distributor'], 
                                        n_customers, p=[0.6, 0.3, 0.1]),
        'region': np.random.choice(['North', 'South', 'Central', 'East', 'West'], n_customers),
        'signup_date': pd.date_range('2020-01-01', '2023-01-01', periods=n_customers).strftime('%Y-%m-%d'),
        'credit_limit': np.random.choice([5000, 10000, 25000, 50000, 100000], 
                                       n_customers, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    })
    
    customers.to_csv('data/customer_master.csv', index=False)
    
    # Generate transactions
    transactions = []
    current_date = datetime(2024, 1, 1)
    
    for customer_id in customers['customer_id']:
        customer_info = customers[customers['customer_id'] == customer_id].iloc[0]
        signup_date = datetime.strptime(customer_info['signup_date'], '%Y-%m-%d')
        
        # Customer activity based on type
        if customer_info['customer_type'] == 'wholesale':
            transaction_frequency = np.random.poisson(8)
            avg_order_size = np.random.normal(2000, 500)
        elif customer_info['customer_type'] == 'distributor':
            transaction_frequency = np.random.poisson(12)
            avg_order_size = np.random.normal(5000, 1000)
        else:  # retail
            transaction_frequency = np.random.poisson(3)
            avg_order_size = np.random.normal(300, 100)
        
        # Simulate churn
        days_since_signup = (current_date - signup_date).days
        churn_probability = min(0.3, days_since_signup / 2000)
        is_churned = np.random.random() < churn_probability
        
        # Generate transactions for active customers
        if not is_churned:
            n_transactions = max(1, int(transaction_frequency * (days_since_signup / 30)))
            
            for _ in range(min(n_transactions, 50)):
                days_ago = np.random.exponential(60)
                if is_churned:
                    days_ago += 120
                
                transaction_date = current_date - timedelta(days=int(days_ago))
                
                if transaction_date >= signup_date:
                    transactions.append({
                        'transaction_id': len(transactions) + 1,
                        'customer_id': customer_id,
                        'transaction_date': transaction_date.strftime('%Y-%m-%d'),
                        'product_category': np.random.choice(['vegetables', 'fruits', 'grains', 'dairy', 'meat'], 
                                                           p=[0.3, 0.25, 0.2, 0.15, 0.1]),
                        'quantity_kg': max(1, np.random.exponential(avg_order_size / 100)),
                        'unit_price': np.random.normal(2.8, 0.6),
                        'discount_percent': np.random.choice([0, 5, 10, 15, 20], p=[0.5, 0.2, 0.15, 0.1, 0.05]),
                        'payment_method': np.random.choice(['credit', 'cash', 'transfer'], p=[0.6, 0.2, 0.2]),
                        'salesperson': f'Sales_{np.random.randint(1, 11):02d}'
                    })
    
    transactions_df = pd.DataFrame(transactions)
    transactions_df['subtotal'] = transactions_df['quantity_kg'] * transactions_df['unit_price']
    transactions_df['discount_amount'] = transactions_df['subtotal'] * transactions_df['discount_percent'] / 100
    transactions_df['total_amount'] = transactions_df['subtotal'] - transactions_df['discount_amount']
    
    # Merge with customer info
    transactions_with_customers = transactions_df.merge(
        customers[['customer_id', 'customer_type', 'region']], on='customer_id'
    )
    
    transactions_with_customers.to_csv('data/customer_transactions.csv', index=False)
    
    print(f"  ✅ {len(customers):,} clientes creados")
    print(f"  ✅ {len(transactions_with_customers):,} transacciones creadas")

def generate_pricing_data():
    """Genera datos de pricing y sensibilidad al precio"""
    print("\n💰 Generando pricing_data.csv...")
    
    # Load customer and transaction data
    customers = pd.read_csv('data/customer_master.csv')
    transactions = pd.read_csv('data/customer_transactions.csv')
    
    pricing_data = []
    for customer_id in customers['customer_id'][:300]:  # Subset for pricing analysis
        customer_info = customers[customers['customer_id'] == customer_id].iloc[0]
        customer_transactions = transactions[transactions['customer_id'] == customer_id]
        
        if len(customer_transactions) > 0:
            # Calculate customer metrics
            avg_discount_used = customer_transactions['discount_percent'].mean()
            total_spent = customer_transactions['total_amount'].sum()
            transaction_count = len(customer_transactions)
            avg_order_value = total_spent / transaction_count if transaction_count > 0 else 0
            
            # Price sensitivity based on customer type
            if customer_info['customer_type'] == 'retail':
                price_sensitivity = np.random.normal(-1.2, 0.3)
            elif customer_info['customer_type'] == 'wholesale':
                price_sensitivity = np.random.normal(-0.8, 0.2)
            else:  # distributor
                price_sensitivity = np.random.normal(-0.4, 0.1)
            
            pricing_data.append({
                'customer_id': customer_id,
                'customer_type': customer_info['customer_type'],
                'region': customer_info['region'],
                'price_sensitivity': round(price_sensitivity, 3),
                'avg_order_value': round(avg_order_value, 2),
                'total_spent_12m': round(total_spent, 2),
                'transaction_count_12m': transaction_count,
                'avg_discount_used': round(avg_discount_used, 1),
                'credit_limit': customer_info['credit_limit'],
                'preferred_payment': customer_transactions['payment_method'].mode().iloc[0]
            })
    
    pricing_df = pd.DataFrame(pricing_data)
    pricing_df.to_csv('data/pricing_data.csv', index=False)
    
    print(f"  ✅ {len(pricing_df):,} registros de pricing creados")

def generate_delivery_data():
    """Genera datos de rutas de entrega"""
    print("\n🚚 Generando delivery_routes.csv...")
    
    # Generate delivery locations (Monterrey area)
    delivery_locations = pd.DataFrame({
        'location_id': range(1, 151),
        'location_name': [f'Location_{i:03d}' for i in range(1, 151)],
        'lat': np.random.uniform(25.6, 25.8, 150),
        'lon': np.random.uniform(-100.4, -100.2, 150),
        'location_type': np.random.choice(['warehouse', 'retail_store', 'restaurant', 'supermarket'], 
                                        150, p=[0.1, 0.4, 0.3, 0.2]),
        'avg_weekly_orders': np.random.poisson(5, 150)
    })
    
    # Generate delivery routes
    delivery_routes = []
    depot_lat, depot_lon = 25.7, -100.3
    
    for week in range(1, 25):  # 24 weeks
        for day in range(1, 6):  # Monday to Friday
            n_deliveries = np.random.poisson(20)
            selected_locations = delivery_locations.sample(n_deliveries)
            
            for _, location in selected_locations.iterrows():
                # Calculate distance from depot
                distance_km = np.sqrt((location['lat'] - depot_lat)**2 + 
                                    (location['lon'] - depot_lon)**2) * 111
                
                # Delivery time calculation
                base_time = distance_km * 2.5
                traffic_factor = np.random.uniform(1.2, 2.0) if np.random.random() < 0.3 else 1.0
                delivery_time = base_time * traffic_factor + np.random.normal(15, 5)
                
                delivery_routes.append({
                    'delivery_id': len(delivery_routes) + 1,
                    'week': week,
                    'day': day,
                    'date': (datetime(2024, 1, 1) + timedelta(weeks=week-1, days=day-1)).strftime('%Y-%m-%d'),
                    'location_id': location['location_id'],
                    'location_name': location['location_name'],
                    'lat': round(location['lat'], 6),
                    'lon': round(location['lon'], 6),
                    'location_type': location['location_type'],
                    'distance_from_depot_km': round(distance_km, 2),
                    'estimated_delivery_time_min': round(delivery_time, 1),
                    'actual_delivery_time_min': round(delivery_time * np.random.uniform(0.8, 1.3), 1),
                    'fuel_cost_mxn': round(max(15, distance_km * 3.2 + np.random.normal(0, 8)), 2),
                    'order_weight_kg': round(np.random.exponential(45), 1),
                    'driver_id': f'Driver_{np.random.randint(1, 16):02d}',
                    'vehicle_id': f'Vehicle_{np.random.randint(1, 11):02d}',
                    'delivery_status': np.random.choice(['completed', 'delayed', 'failed'], p=[0.85, 0.12, 0.03])
                })
    
    routes_df = pd.DataFrame(delivery_routes)
    routes_df.to_csv('data/delivery_routes.csv', index=False)
    
    print(f"  ✅ {len(routes_df):,} registros de entregas creados")

def create_documentation():
    """Crea la documentación del proyecto"""
    print("\n📚 Creando documentación...")
    
    data_dictionary = """
SALES ANALYTICS DATA DICTIONARY
===============================

1. SALES_DATA.CSV - Datos de ventas con patrones estacionales
---------------------------------------------------------
- date: Fecha de venta (YYYY-MM-DD)
- product: Nombre del producto (tomatoes, strawberries, avocados)
- sales_kg: Cantidad vendida en kilogramos
- region: Región geográfica (North, South, Central, East, West)
- price_per_kg: Precio por kilogramo
- warehouse_stock: Stock disponible en almacén (kg)
- weather_temp: Temperatura promedio (Celsius)
- promotion_active: Si hay promoción activa (0/1)
- revenue: Ingresos totales (sales_kg * price_per_kg)

2. CUSTOMER_TRANSACTIONS.CSV - Transacciones de clientes
------------------------------------------------------
- transaction_id: ID único de transacción
- customer_id: ID único del cliente
- transaction_date: Fecha de transacción (YYYY-MM-DD)
- product_category: Categoría de productos comprados
- quantity_kg: Cantidad comprada en kilogramos
- unit_price: Precio por unidad
- discount_percent: Porcentaje de descuento aplicado
- payment_method: Método de pago (credit, cash, transfer)
- salesperson: ID del representante de ventas
- customer_type: Tipo de cliente (retail, wholesale, distributor)
- region: Región del cliente
- subtotal: Monto antes de descuento
- discount_amount: Descuento aplicado
- total_amount: Monto final pagado

3. CUSTOMER_MASTER.CSV - Información de clientes
-----------------------------------------------
- customer_id: ID único del cliente
- customer_name: Nombre del cliente
- customer_type: Tipo de negocio (retail, wholesale, distributor)
- region: Región geográfica
- signup_date: Fecha de registro (YYYY-MM-DD)
- credit_limit: Límite de crédito

4. PRICING_DATA.CSV - Datos de pricing y sensibilidad
----------------------------------------------------
- customer_id: ID único del cliente
- customer_type: Tipo de negocio
- region: Región geográfica
- price_sensitivity: Coeficiente de elasticidad de precio
- avg_order_value: Valor promedio de pedido
- total_spent_12m: Total gastado en últimos 12 meses
- transaction_count_12m: Número de transacciones en 12 meses
- avg_discount_used: Porcentaje promedio de descuento usado
- credit_limit: Límite de crédito del cliente
- preferred_payment: Método de pago más usado

5. DELIVERY_ROUTES.CSV - Rutas de entrega
-----------------------------------------
- delivery_id: ID único de entrega
- week: Número de semana
- day: Día de la semana (1=Lunes, 5=Viernes)
- date: Fecha de entrega (YYYY-MM-DD)
- location_id: ID único de ubicación
- location_name: Nombre de la ubicación
- lat: Coordenada de latitud
- lon: Coordenada de longitud
- location_type: Tipo de ubicación de entrega
- distance_from_depot_km: Distancia desde depósito central (km)
- estimated_delivery_time_min: Tiempo estimado de entrega (minutos)
- actual_delivery_time_min: Tiempo real de entrega (minutos)
- fuel_cost_mxn: Costo de combustible para entrega (Pesos MXN)
- order_weight_kg: Peso del pedido entregado (kg)
- driver_id: ID del conductor
- vehicle_id: ID del vehículo
- delivery_status: Estado (completed, delayed, failed)

NOTAS DE USO:
- Todas las fechas están en formato YYYY-MM-DD
- Los montos están en moneda local (MXN para México)
- Las coordenadas están en grados decimales
- Los datasets están diseñados para trabajar juntos usando customer_id y location_id
"""
    
    with open('data/data_dictionary.txt', 'w', encoding='utf-8') as f:
        f.write(data_dictionary)
    
    print("  ✅ data_dictionary.txt creado")

if __name__ == "__main__":
    main()