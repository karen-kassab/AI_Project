from DecisionTree import *

# Chargement des données
df = pd.read_csv('../data/iris_extended.csv')

# Séparation train / validation / test
df_test       = df.sample(frac=0.15, random_state=42)
df_reste      = df.drop(df_test.index)
df_validation = df_reste.sample(frac=0.15, random_state=42)
df_train      = df_reste.drop(df_validation.index)

target     = 'species'
attributes = [c for c in df_train.columns
              if c not in ['species', 'soil_type']]

# Entraînement
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 3 : Sur-apprentissage ===
print("=== ITEM 3 : Sur-apprentissage ===\n")

def accuracy(tree, data, target):
    correct = sum(
        1 for idx in data.index
        if tree.predict(data.loc[[idx]])[1] == data.loc[idx, target]
    )
    return round(correct / len(data) * 100, 2)

acc_train = accuracy(tree, df_train, target)
acc_val   = accuracy(tree, df_validation, target)

print(f"Taille entrainement : {len(df_train)} instances")
print(f"Taille validation   : {len(df_validation)} instances")
print(f"\nAccuracy entrainement : {acc_train}%")
print(f"Accuracy validation   : {acc_val}%")
print(f"Ecart                 : {round(acc_train - acc_val, 2)}%")

if acc_train - acc_val > 5:
    print("\n=> Le modele a sur-appris")
    print("   Il performe bien en entrainement mais generalise mal")
else:
    print("\n=> Pas de sur-apprentissage significatif")
    print("   Le modele generalise bien sur de nouvelles donnees")
#On compare les performances sur les données d’entraînement et de validation. Si le modèle est beaucoup plus performant sur l’entraînement, cela signifie qu’il a sur-appris et ne généralise pas bien.
