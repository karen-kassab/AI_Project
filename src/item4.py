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

# === ITEM 4 : Prediction avec sous-ensemble d'attributs ===
print("=== ITEM 4 : Prediction en ignorant un attribut ===\n")


instance = df_test.sample(random_state=1)


print(f"Vraie classe : {instance[target].values[0]}\n")


print("--- Prediction normale (tous les attributs) ---")


_, predicted, proportion = tree.predict(instance)

print(f"Classe predite : {predicted} ({proportion}%)\n")

# Prediction en ignorant petal_length
attribut_ignore = 'petal_length'
attributs_connus = [a for a in attributes if a != attribut_ignore]
print(f"--- Prediction en ignorant '{attribut_ignore}' ---")
pred_sans = tree.predict_subset(instance, attributs_connus)
print(f"Distribution predite : {pred_sans}")

classe_predite = max(pred_sans, key=pred_sans.get)


confiance = round(pred_sans[classe_predite] * 100, 1)

#On affiche la classe prédite et sa confiance.
print(f"Classe predite : {classe_predite} ({confiance}%)")
print(f"\nExplication : comme '{attribut_ignore}' est inconnu, l'arbre fait")
print(f"une moyenne ponderee des predictions des deux sous-arbres,")
print(f"en utilisant les proportions d'instances d'entrainement.")

#Pour l’item 4, on compare la prédiction normale avec la prédiction obtenue lorsqu’un attribut est ignoré. Si l’arbre arrive sur un nœud qui utilise cet attribut inconnu, il ne peut pas choisir gauche ou droite. Il calcule donc les prédictions des deux sous-arbres et les combine avec une moyenne pondérée selon le nombre d’instances d’entraînement dans chaque branche.
