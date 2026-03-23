import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# 1. CARGA DE DATOS
# =========================================================
def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    df = pd.read_csv(
        ruta_csv,
        sep=",",
        quotechar='"',
        encoding="utf-8"
    )
    return df


# =========================================================
# 2. PREPROCESAMIENTO GENERAL
# =========================================================
def preprocesar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza básica del dataset:
    - espacios
    - vacíos a NaN
    - precios a numérico
    - código postal a numérico
    - provincia normalizada
    - latitud/longitud a numérico si existen
    """
    df = df.copy()

    # Limpiar espacios
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    # Reemplazar falsos nulos
    df = df.replace(["", " ", "nan", "None", "NONE", "NaN"], np.nan)

    # Posibles columnas numéricas frecuentes en este dataset
    columnas_numericas_texto = [
        "Precio gasolina 95 E5",
        "Precio gasóleo A",
        "Código postal",
        "Latitud",
        "Longitud",
        "Latitud decimal",
        "Longitud decimal"
    ]

    for col in columnas_numericas_texto:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", ".", regex=False)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalizar provincia
    if "Provincia" in df.columns:
        df["Provincia"] = df["Provincia"].astype(str).str.strip().str.upper()
        df.loc[df["Provincia"].isin(["NAN", "NONE", ""]), "Provincia"] = np.nan

    return df


# =========================================================
# 3. PREPARAR DATOS PARA ML
# =========================================================
def preparar_datos_ml(
    df: pd.DataFrame,
    objetivo: str = "Precio gasolina 95 E5",
    usar_gasoleo_como_predictor: bool = True
):
    """
    Prepara X e y para el modelo.
    - Elimina filas sin variable objetivo
    - Selecciona columnas útiles si existen
    """
    if objetivo not in df.columns:
        raise ValueError(f"No existe la columna objetivo: {objetivo}")

    df = df.copy()

    # Eliminar filas sin objetivo
    df = df[df[objetivo].notna()].copy()

    # Lista de columnas candidatas
    columnas_candidatas = [
        "Provincia",
        "Municipio",
        "Localidad",
        "Código postal",
        "Rótulo",
        "Horario",
        "Latitud",
        "Longitud",
        "Latitud decimal",
        "Longitud decimal",
        "Precio gasóleo A"
    ]

    # Si no quieres usar gasóleo como predictor
    if not usar_gasoleo_como_predictor and "Precio gasóleo A" in columnas_candidatas:
        columnas_candidatas.remove("Precio gasóleo A")

    # Nos quedamos solo con las que existan realmente
    columnas_entrada = [col for col in columnas_candidatas if col in df.columns]

    if not columnas_entrada:
        raise ValueError("No hay columnas de entrada disponibles para entrenar el modelo.")

    X = df[columnas_entrada].copy()
    y = df[objetivo].copy()

    return X, y


# =========================================================
# 4. CREAR PIPELINE
# =========================================================
def crear_pipeline_modelo(X: pd.DataFrame) -> Pipeline:
    """
    Crea un pipeline con:
    - imputación para variables numéricas y categóricas
    - escalado en numéricas
    - one-hot encoding en categóricas
    - RandomForestRegressor
    """
    columnas_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
    columnas_categoricas = X.select_dtypes(exclude=[np.number]).columns.tolist()

    transformador_numerico = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    transformador_categorico = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", transformador_numerico, columnas_numericas),
            ("cat", transformador_categorico, columnas_categoricas)
        ]
    )

    modelo = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocesador),
        ("model", modelo)
    ])

    return pipeline


# =========================================================
# 5. ENTRENAMIENTO Y EVALUACIÓN
# =========================================================
def entrenar_y_evaluar(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2
):
    """
    Divide train/test, entrena el modelo y muestra métricas.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42
    )

    pipeline = crear_pipeline_modelo(X)

    pipeline.fit(X_train, y_train)
    predicciones = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predicciones)
    rmse = np.sqrt(mean_squared_error(y_test, predicciones))
    r2 = r2_score(y_test, predicciones)

    print("\n=== RESULTADOS DEL MODELO ===")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    # Comparativa de ejemplos reales vs predichos
    resultados = pd.DataFrame({
        "Real": y_test.values,
        "Predicho": predicciones
    })

    resultados["Error_abs"] = np.abs(resultados["Real"] - resultados["Predicho"])

    print("\n=== EJEMPLOS DE PREDICCIÓN ===")
    print(resultados.head(10))

    return pipeline, resultados, {"MAE": mae, "RMSE": rmse, "R2": r2}


# =========================================================
# 6. MAIN
# =========================================================
def main():
    ruta = "Aprendizaje/datos.csv"

    print("Cargando datos...")
    df = cargar_datos(ruta)

    print("\n=== COLUMNAS DISPONIBLES ===")
    print(df.columns.tolist())

    print("\nPreprocesando datos...")
    df = preprocesar_datos(df)

    print("\n==============================")
    print("MODELO 1: usando Precio gasóleo A como predictor")
    print("==============================")
    X1, y1 = preparar_datos_ml(
        df,
        objetivo="Precio gasolina 95 E5",
        usar_gasoleo_como_predictor=True
    )
    entrenar_y_evaluar(X1, y1)

    print("\n==============================")
    print("MODELO 2: SIN usar Precio gasóleo A")
    print("==============================")
    X2, y2 = preparar_datos_ml(
        df,
        objetivo="Precio gasolina 95 E5",
        usar_gasoleo_como_predictor=False
    )
    entrenar_y_evaluar(X2, y2)


if __name__ == "__main__":
    main()