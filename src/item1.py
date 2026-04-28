from DecisionTree import *

# Chargement des données
df = pd.read_csv('../data/iris_extended.csv')
df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)
target     = 'species'
attributes = [c for c in df_train.columns
              if c not in ['species', 'soil_type']]

# Entraînement
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 1 : Extraire une instance aleatoire, predire et afficher la confiance ===
print("=== ITEM 1 : Prediction + confiance ===\n")
instance = df_test.sample(random_state=42)
print(f"Vraie classe : {instance[target].values[0]}\n")
_, predicted, proportion = tree.predict(instance)
print(f"Classe predite : {predicted}")
print(f"Confiance      : {proportion}%")
#On sélectionne une instance aléatoire, on la fait passer dans l’arbre jusqu’à une feuille. La classe prédite est la classe majoritaire dans ce nœud, et la confiance correspond à la proportion de cette classe.
