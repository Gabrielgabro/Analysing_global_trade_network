import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from operator import add
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.linalg import Vectors
from pyspark.ml.classification import RandomForestClassifier
from pyspark.sql.functions import col, sum as _sum


# Filväg till Parquet-filen
parquet_path = "enter path here"


# Skapa SparkSession
spark = SparkSession.builder \
    .appName("Atlas Trade Analysis") \
    .master("local[4]") \
    .config("spark.executor.memory", "6g") \
    .config("spark.driver.host", "localhost") \
    .getOrCreate()

# Läs in Parquet med Spark
df = spark.read.parquet(parquet_path)

df.select(
    col("product_id")
).describe().show()
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.sql.functions import col

# Filtrera på vapenindustrins produkt-ID (9301–9307)
df_filtered = df.filter(
    col("product_id").isin([9301, 9302, 9303, 9304, 9305, 9306, 9307])
)



# Läs in landkoderna från Parquet och döp om kolumnerna direkt
country_codes = spark.read.parquet(
    "/Users/gabrielgabro/Hårddisk D/PycharmProjects/Datamining/codes/M49.parquet"
).withColumnRenamed("M49 Code", "m49_code") \
 .withColumnRenamed("Country or Area", "country_name")



# 1. Extrahera data från Spark
edges = df_filtered.select(
    col("country_id").alias("source"),
    col("partner_country_id").alias("target"),
    col("export_value").alias("weight")
).toPandas()

# Behåll topp 20% baserat på 'weight'
threshold = edges['weight'].quantile(0.5)
edges = edges[edges['weight'] > threshold]

iso_map = country_codes.select(
    col("m49_code").alias("country_id"),
    col("ISO-alpha3 Code").alias("iso_code")
).toPandas().set_index('country_id')['iso_code'].to_dict()



##80 biggeest actors
# 1. Räkna ut total handelsvolym (export + import)
total_trade = df_filtered.groupBy("country_id").agg(
    (_sum("export_value") + _sum("import_value")).alias("total_trade")
).orderBy(col("total_trade").desc())

# 2. Behåll topp 80 största aktörer
top_actors = total_trade.limit(20).select("country_id").toPandas()['country_id'].tolist()

# 3. Filtrera baserat på dessa aktörer
edges = edges[
    (edges['source'].isin(top_actors)) &
    (edges['target'].isin(top_actors))
]

edges['source'] = edges['source'].map(iso_map)
edges['target'] = edges['target'].map(iso_map)


# 4. Skapa graf med endast topp 80 aktörer
G = nx.DiGraph()

for _, row in edges.iterrows():
    if row["weight"] > 0:
        G.add_edge(row["source"], row["target"], weight=row["weight"])

# 5. Rita grafen med spring-layout
plt.figure(figsize=(12, 12))
pos = nx.spring_layout(G, seed=42, k=2.0, iterations=100)
nx.draw_networkx_nodes(G, pos, node_size=700, node_color="white", edgecolors="black")
nx.draw_networkx_edges(G, pos, edgelist=G.edges(data=True), edge_color="blue", arrows=True, width=0.8)
nx.draw_networkx_labels(G, pos, font_size=10)

plt.title("Trade Network Graph (Spring Layout)")
plt.show()

import community as community_louvain

# Konvertera till icke-riktad graf för Louvain
G_undirected = nx.Graph(G)

# Skapa Louvain-partitionering
partition = community_louvain.best_partition(G_undirected)

# Färga noderna baserat på deras kluster
node_colors = [partition[node] for node in G_undirected.nodes()]

# Färga noderna baserat på deras kluster
# Färga noderna baserat på deras kluster
node_colors = [partition[node] for node in G_undirected.nodes()]

plt.figure(figsize=(14, 14))
pos = nx.spring_layout(G_undirected, seed=42)

# Rita noder och kanter
nodes = nx.draw_networkx_nodes(G_undirected, pos, node_size=500, node_color=node_colors, cmap=plt.cm.Set3)
nx.draw_networkx_edges(G_undirected, pos, edgelist=G_undirected.edges(data=True), edge_color="blue", width=0.5, alpha=0.6)
nx.draw_networkx_labels(G_undirected, pos, font_size=10)

# 🏆 SKAPA EN KOPPLING TILL COLORBAR
# Skapa en ScalarMappable för att koppla klusterfärgerna till colorbar
sm = plt.cm.ScalarMappable(cmap=plt.cm.Set3, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
sm.set_array([])

# 🚀 Lägg till colorbar på korrekt sätt
plt.gca().add_collection(nodes)  # Kopplar noderna till aktuell Axes
plt.colorbar(sm, label="Cluster", ax=plt.gca())  # Kopplar colorbar till samma Axes

plt.title("Weapon Trade Network Graph with Louvain Clustering")
plt.show()

degree_centrality = nx.degree_centrality(G)
node_size = [100 + (v * 4000) for v in degree_centrality.values()]

plt.figure(figsize=(14, 14))

# Testa Kamada-Kawai istället för spring-layout
pos = nx.kamada_kawai_layout(G)

# Rita noderna
nodes = nx.draw_networkx_nodes(
    G, pos, node_size=node_size,
    node_color=list(degree_centrality.values()),
    cmap=plt.cm.plasma, alpha=0.6
)

# Koppla noderna till aktuell Axes
plt.gca().add_collection(nodes)

# Rita kanter
nx.draw_networkx_edges(
    G, pos, edge_color="gray",
    width=0.5, alpha=0.3
)

# Rita labels
nx.draw_networkx_labels(G, pos, font_size=8)

# Skapa colorbar
sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=plt.Normalize(vmin=min(degree_centrality.values()), vmax=max(degree_centrality.values())))
sm.set_array([])
plt.colorbar(sm, label="Degree Centrality", ax=plt.gca())

plt.title("Weapon Trade Network with Degree Centrality ")
plt.show()
