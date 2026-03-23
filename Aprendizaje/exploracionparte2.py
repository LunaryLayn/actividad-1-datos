import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from autoviz.AutoViz_Class import AutoViz_Class


# =========================================================
# 1. CARGA DE DATOS
# =========================================================
def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    """
    Carga el dataset desde un CSV.
    """
    df = pd.read_csv(
        ruta_csv,
        sep=",",
        quotechar='"',
        encoding="utf-8"
    )
    return df


# =========================================================
# 2. PREPROCESAMIENTO + IMPUTACIÓN
# =========================================================
def preprocesar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpia y prepara el dataset:
    - quita espacios
    - convierte precios a numérico
    - normaliza nombres de provincia
    - convierte vacíos en NaN
    - imputa valores nulos automáticamente
    """
    df = df.copy()

    # Limpiar espacios en columnas de texto
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    # Reemplazar textos vacíos o falsos nulos por NaN
    df = df.replace(["", " ", "nan", "None", "NONE", "NaN"], np.nan)

    # Columnas de precios esperadas
    columnas_precio = ["Precio gasolina 95 E5", "Precio gasóleo A"]

    for col in columnas_precio:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = df[col].replace("nan", np.nan)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Código postal a numérico si existe
    if "Código postal" in df.columns:
        df["Código postal"] = pd.to_numeric(df["Código postal"], errors="coerce")

    # Normalizar provincia
    if "Provincia" in df.columns:
        df["Provincia"] = df["Provincia"].astype(str).str.strip().str.upper()
        df.loc[df["Provincia"].isin(["NAN", "NONE", ""]), "Provincia"] = np.nan

    # Detectar columnas numéricas y categóricas
    columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    columnas_categoricas = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Imputación numérica con mediana
    if columnas_numericas:
        imputador_num = SimpleImputer(strategy="median")
        df[columnas_numericas] = imputador_num.fit_transform(df[columnas_numericas])

    # Imputación categórica con moda
    if columnas_categoricas:
        imputador_cat = SimpleImputer(strategy="most_frequent")
        df[columnas_categoricas] = imputador_cat.fit_transform(df[columnas_categoricas])

    return df


# =========================================================
# 3. RESUMEN DE PRECIOS POR PROVINCIA
# =========================================================
def precio_medio_por_provincia(
    df: pd.DataFrame,
    columna_precio: str = "Precio gasolina 95 E5"
) -> pd.DataFrame:
    """
    Devuelve una tabla con estadísticas del precio por provincia.
    Por defecto usa gasolina 95 E5.
    """
    if columna_precio not in df.columns:
        raise ValueError(f"No existe la columna: {columna_precio}")

    if "Provincia" not in df.columns:
        raise ValueError("No existe la columna: Provincia")

    resumen = (
        df.groupby("Provincia", dropna=False)[columna_precio]
        .agg(
            precio_medio="mean",
            precio_min="min",
            precio_max="max",
            num_estaciones="count"
        )
        .sort_values("precio_medio")
        .reset_index()
    )

    return resumen


# =========================================================
# 4. VISUALIZACIÓN AUTOMÁTICA CON AUTOVIZ
# =========================================================
def generar_graficos_autoviz(df: pd.DataFrame, nombre_objetivo: str = "") -> None:
    """
    Genera gráficos automáticos con AutoViz a partir del DataFrame preprocesado.

    nombre_objetivo:
    - Déjalo como "" si no quieres variable objetivo.
    - Puedes poner por ejemplo "Precio gasolina 95 E5" si quieres que AutoViz
      tome esa columna como referencia principal.
    """
    av = AutoViz_Class()

    # AutoViz puede trabajar directamente con un DataFrame usando dfte
    av.AutoViz(
        filename="",
        sep=",",
        depVar=nombre_objetivo,
        dfte=df,
        header=0,
        verbose=2,
        lowess=False,
        chart_format="png"
    )


# =========================================================
# 5. MAIN
# =========================================================
def main():
    ruta = "Aprendizaje/datos.csv"

    df = cargar_datos(ruta)

    print("=== VALORES NULOS ANTES DEL PREPROCESAMIENTO ===")
    print(df.isnull().sum())

    df = preprocesar_datos(df)

    print("\n=== VALORES NULOS DESPUÉS DEL PREPROCESAMIENTO E IMPUTACIÓN ===")
    print(df.isnull().sum())

    resumen_gasolina = precio_medio_por_provincia(df, "Precio gasolina 95 E5")
    print("\n=== PRECIO MEDIO DE GASOLINA 95 E5 POR PROVINCIA ===")
    print(resumen_gasolina)

    resumen_gasoleo = precio_medio_por_provincia(df, "Precio gasóleo A")
    print("\n=== PRECIO MEDIO DE GASÓLEO A POR PROVINCIA ===")
    print(resumen_gasoleo)

    print("\n=== GENERANDO GRÁFICOS AUTOMÁTICOS CON AUTOVIZ ===")
    generar_graficos_autoviz(df, nombre_objetivo="Precio gasolina 95 E5")


if __name__ == "__main__":
    main()