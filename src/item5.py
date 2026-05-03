from DecisionTree import *
import numpy as np
import pandas as pd

# Chargement des donnees
df = pd.read_csv('../data/iris_extended.csv')

df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)

target = 'species'
attributes = [c for c in df_train.columns if c not in ['species', 'soil_type']]

# Pour avoir des resultats reproductibles
np.random.seed(42)

# Entrainement
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 5 : Additivite approximative ===
print("=== ITEM 5 : Additivite approximative ===\n")

instance = df_test.sample(random_state=2)

pred_all = tree.predict_subset(instance, attributes)
pred_none = tree.predict_subset(instance, [])

classe_ref = max(pred_all, key=pred_all.get)
diff_reference = pred_all[classe_ref] - pred_none.get(classe_ref, 0)

print(f"Index instance : {instance.index[0]}")
print(f"Vraie classe : {instance[target].values[0]}")
print(f"Classe de reference : {classe_ref}\n")

print(f"Prediction avec tous les attributs : {pred_all}")
print(f"Prediction avec aucun attribut     : {pred_none}\n")

print(f"Difference attendue tous - aucun : {round(diff_reference, 4)}\n")

for K in [10, 50, 100, 300, 1000]:
    somme_contributions = 0

    for attr in attributes:
        contrib, _ = attribute_contribution(tree, instance, attr, attributes, K)
        somme_contributions += contrib

    ecart = abs(diff_reference - somme_contributions)

    print(
        f"K={K:4d} | "
        f"somme contributions={round(somme_contributions, 4):8} | "
        f"ecart={round(ecart, 4)}"
    )

print("\nConclusion :")
print("La somme des contributions est proche de la difference attendue.")
print("L'egalite n'est pas exacte car les sous-ensembles sont tires aleatoirement.")
print("Quand K augmente, l'ecart devient en general plus stable, et souvent plus petit.")
