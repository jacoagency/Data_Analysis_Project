#!/usr/bin/env python3
"""
install_requirements.py
Instalador automático de dependencias para proyectos de Data Science
José Cerda Ocejo

Ejecutar: python install_requirements.py
"""

import subprocess
import sys
import importlib

def install_package(package_name):
    """Instalar un paquete usando pip"""
    try:
        print(f"📦 Instalando {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"✅ {package_name} instalado exitosamente")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Error instalando {package_name}")
        return False

def check_package(package_name):
    """Verificar si un paquete está instalado"""
    try:
        importlib.import_module(package_name)
        return True
    except ImportError:
        return False

def main():
    print("🔧 INSTALADOR DE DEPENDENCIAS - PORTFOLIO DATA SCIENCE")
    print("=" * 60)
    
    # Lista de paquetes requeridos
    required_packages = [
        "pandas",
        "numpy", 
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "statsmodels"
    ]
    
    print("📋 Verificando dependencias...")
    
    # Verificar qué paquetes están instalados
    installed = []
    missing = []
    
    for package in required_packages:
        if check_package(package):
            installed.append(package)
            print(f"  ✅ {package}")
        else:
            missing.append(package)
            print(f"  ❌ {package}")
    
    # Mostrar resumen
    print(f"\n📊 RESUMEN:")
    print(f"  ✅ Instalados: {len(installed)}/{len(required_packages)}")
    print(f"  ❌ Faltantes: {len(missing)}")
    
    if not missing:
        print("\n🎉 ¡Todas las dependencias están instaladas!")
        print("🚀 Puedes ejecutar: python run_all_projects.py")
        return
    
    # Instalar paquetes faltantes
    print(f"\n🔧 Instalando paquetes faltantes...")
    
    success_count = 0
    for package in missing:
        if install_package(package):
            success_count += 1
    
    # Resultado final
    print("\n" + "=" * 60)
    if success_count == len(missing):
        print("🎉 ¡TODAS LAS DEPENDENCIAS INSTALADAS EXITOSAMENTE!")
        print("\n🚀 SIGUIENTE PASO:")
        print("   python run_all_projects.py")
    else:
        print(f"⚠️ Se instalaron {success_count}/{len(missing)} paquetes")
        print("\n💡 Si hay errores, intenta:")
        print("   pip install --upgrade pip")
        print("   pip install pandas numpy matplotlib seaborn scikit-learn statsmodels")
    
    print("\n📋 COMANDOS ÚTILES:")
    print("  🔍 Verificar instalación: python -c \"import pandas; print('OK')\"")
    print("  📦 Actualizar pip: python -m pip install --upgrade pip")
    print("  🧹 Limpiar cache: pip cache purge")

if __name__ == "__main__":
    main()