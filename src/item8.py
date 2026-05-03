from DecisionTree import *
import pandas as pd

# Chargement des donnees
df = pd.read_csv('../data/iris_extended.csv')

df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)

target = 'species'
attributes = [c for c in df_train.columns if c not in ['species', 'soil_type']]

# === ITEM 8 : Attributs correles ===
print("=== ITEM 8 : Attributs correles ===\n")

# On calcule les correlations absolues entre attributs numeriques.
corr = df_train[attributes].corr(numeric_only=True).abs()

paires = []
for i, attr1 in enumerate(attributes):
    for attr2 in attributes[i + 1:]:
        paires.append((attr1, attr2, corr.loc[attr1, attr2]))

paires = sorted(paires, key=lambda x: x[2], reverse=True)

print("Deux paires d'attributs les plus correlees :\n")

for attr1, attr2, value in paires[:2]:
    print(f"{attr1} / {attr2} : correlation = {round(value, 4)}")

print("\nDiscussion :")
print("Le calcul des contributions suppose que les attributs sont independants.")
print("Si deux attributs sont tres correles, ils apportent une information proche.")
print("Dans ce cas, la contribution peut etre partagee entre les deux attributs,")
print("ou etre attribuee surtout a celui qui apparait le plus tot dans l'arbre.")
print("Cela peut sous-estimer l'importance d'un attribut et surestimer celle de l'autre.")
print("Donc les contributions doivent etre interpretees avec prudence quand les")
print("variables sont correlees.")
