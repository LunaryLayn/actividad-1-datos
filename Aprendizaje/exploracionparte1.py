import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer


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
# 4. VISOR INTERACTIVO POR PROVINCIAS
# =========================================================
def visor_provincias_interactivo(df: pd.DataFrame) -> None:
    """
    Abre una ventana de matplotlib para ir cambiando de provincia
    con las flechas izquierda y derecha del teclado.
    """
    provincias = sorted(df["Provincia"].dropna().unique().tolist())

    if not provincias:
        print("No hay provincias disponibles.")
        return

    indice = 0
    fig, ax = plt.subplots(figsize=(10, 6))

    def dibujar():
        ax.clear()

        provincia = provincias[indice]
        datos_prov = df[df["Provincia"] == provincia].copy()

        gasolina = datos_prov["Precio gasolina 95 E5"].dropna()
        gasoleo = datos_prov["Precio gasóleo A"].dropna()

        if len(gasolina) > 0:
            ax.hist(gasolina, bins=15, edgecolor="black")
            media_gasolina = gasolina.mean()
            ax.axvline(media_gasolina, linestyle="--", linewidth=2)
        else:
            media_gasolina = np.nan
            ax.text(
                0.5, 0.5,
                "No hay datos de gasolina 95 E5 en esta provincia",
                ha="center", va="center",
                transform=ax.transAxes,
                fontsize=12
            )

        media_gasoleo = gasoleo.mean() if len(gasoleo) > 0 else np.nan

        ax.set_title(
            f"Provincia: {provincia}\nUsa ← y → para cambiar de provincia",
            fontsize=14
        )
        ax.set_xlabel("Precio gasolina 95 E5")
        ax.set_ylabel("Número de estaciones")

        texto_resumen = f"Estaciones: {len(datos_prov)}\n"

        if pd.notna(media_gasolina):
            texto_resumen += f"Media gasolina 95 E5: {media_gasolina:.3f} €"
        else:
            texto_resumen += "Media gasolina 95 E5: sin datos"

        if pd.notna(media_gasoleo):
            texto_resumen += f"\nMedia gasóleo A: {media_gasoleo:.3f} €"
        else:
            texto_resumen += "\nMedia gasóleo A: sin datos"

        ax.text(
            0.98, 0.98,
            texto_resumen,
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )

        plt.tight_layout()
        fig.canvas.draw_idle()

    def al_pulsar_tecla(event):
        nonlocal indice

        if event.key == "right":
            indice = (indice + 1) % len(provincias)
            dibujar()
        elif event.key == "left":
            indice = (indice - 1) % len(provincias)
            dibujar()

    fig.canvas.mpl_connect("key_press_event", al_pulsar_tecla)
    dibujar()
    plt.show()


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

    visor_provincias_interactivo(df)


if __name__ == "__main__":
    main()