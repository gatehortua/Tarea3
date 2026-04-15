from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, round

# 1. Crear sesión Spark
spark = SparkSession.builder \
    .appName("TeenMentalHealthAnalysis") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# 2. Cargar el dataset
df = spark.read.csv("/home/vboxuser/Teen_Mental_Health_Dataset.csv",
                    header=True, inferSchema=True)

print("=" * 60)
print("DATASET - PRIMERAS 5 FILAS")
print("=" * 60)
df.show(15)

print("=" * 60)
print("ESQUEMA DEL DATASET")
print("=" * 60)
df.printSchema()

print("=" * 60)
print("TOTAL DE REGISTROS:", df.count())
print("=" * 60)

# 3. Limpieza - verificar nulos
print("VALORES NULOS POR COLUMNA:")
from pyspark.sql.functions import isnan, when, count as cnt
df.select([cnt(when(col(c).isNull(), c)).alias(c) for c in df.columns]).show()

# 4. Analisis 1: Promedio de horas en redes por plataforma
print("=" * 60)
print("PROMEDIO DE HORAS EN REDES SOCIALES POR PLATAFORMA")
print("=" * 60)
df.groupBy("platform_usage") \
  .agg(round(avg("daily_social_media_hours"), 2).alias("avg_horas_redes"),
       round(avg("addiction_level"), 2).alias("avg_adiccion")) \
  .orderBy("avg_adiccion", ascending=False) \
  .show()

# 5. Analisis 2: Estres promedio segun horas de sueño
print("=" * 60)
print("NIVEL DE ESTRES PROMEDIO SEGUN HORAS DE SUEÑO")
print("=" * 60)
from pyspark.sql.functions import floor
df.withColumn("rango_sueno", floor(col("sleep_hours")).cast("string")) \
  .groupBy("rango_sueno") \
  .agg(round(avg("stress_level"), 2).alias("avg_estres"),
       round(avg("anxiety_level"), 2).alias("avg_ansiedad")) \
  .orderBy("rango_sueno") \
  .show()

# 6. Analisis 3: Depresion por genero
print("=" * 60)
print("DISTRIBUCION DE DEPRESION POR GENERO")
print("=" * 60)
df.groupBy("gender", "depression_label") \
  .agg(count("*").alias("total")) \
  .orderBy("gender", "depression_label") \
  .show()

# 7. Analisis 4: Plataforma con mayor ansiedad y adiccion
print("=" * 60)
print("ANSIEDAD Y ADICCION PROMEDIO POR PLATAFORMA")
print("=" * 60)
df.groupBy("platform_usage") \
  .agg(round(avg("anxiety_level"), 2).alias("avg_ansiedad"),
       round(avg("addiction_level"), 2).alias("avg_adiccion"),
       round(avg("stress_level"), 2).alias("avg_estres")) \
  .orderBy("avg_adiccion", ascending=False) \
  .show()

# 8. Analisis 5: Impacto del tiempo de pantalla antes de dormir
print("=" * 60)
print("IMPACTO DE PANTALLA ANTES DE DORMIR EN ANSIEDAD")
print("=" * 60)
from pyspark.sql.functions import when
df.withColumn("pantalla_antes_dormir",
    when(col("screen_time_before_sleep") < 1, "menos de 1h")
    .when(col("screen_time_before_sleep") < 2, "1-2h")
    .when(col("screen_time_before_sleep") < 3, "2-3h")
    .otherwise("mas de 3h")) \
  .groupBy("pantalla_antes_dormir") \
  .agg(round(avg("anxiety_level"), 2).alias("avg_ansiedad"),
       round(avg("sleep_hours"), 2).alias("avg_horas_sueno")) \
  .orderBy("avg_ansiedad", ascending=False) \
  .show()

print("=" * 60)
print("ANALISIS COMPLETADO")
print("=" * 60)

spark.stop()