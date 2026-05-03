from DecisionTree import *
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Chargement des donnees
df = pd.read_csv('../data/iris_extended.csv')

df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)

target = 'species'
attributes = [c for c in df_train.columns if c not in ['species', 'soil_type']]

np.random.seed(42)
os.makedirs('../outputs', exist_ok=True)

# Entrainement
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 6 : Contributions de deux instances de la meme classe ===
print("=== ITEM 6 : Deux instances de la meme classe ===\n")

def prediction_silencieuse(tree, instance):
    pred = tree.predict_subset(instance, attributes)
    return max(pred, key=pred.get)


def contributions_instance(tree, instance, K=300):
    contribs = {}
    classe_ref = None

    for attr in attributes:
        contrib, classe_ref = attribute_contribution(tree, instance, attr, attributes, K)
        contribs[attr] = contrib

    return contribs, classe_ref


def afficher_contributions(contribs):
    for attr, value in sorted(contribs.items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"{attr:25s}: {round(value, 4)}")


def plot_contributions(contribs, title, filename):
    attrs = list(contribs.keys())
    values = list(contribs.values())
    colors = ['green' if v >= 0 else 'red' for v in values]

    plt.figure(figsize=(12, 5))
    plt.bar(attrs, values, color=colors)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()


# On cherche automatiquement une classe qui a au moins deux instances bien classees.
instances_correctes = []
classe_choisie = None

for classe in df_test[target].unique():
    candidats = []

    for idx in df_test[df_test[target] == classe].index:
        instance = df_test.loc[[idx]]
        pred = prediction_silencieuse(tree, instance)

        if pred == classe:
            candidats.append(idx)

    if len(candidats) >= 2:
        classe_choisie = classe
        instances_correctes = candidats[:2]
        break

if len(instances_correctes) < 2:
    print("Pas assez d'instances correctement classees de la meme classe dans le jeu de test.")
else:
    print(f"Classe choisie : {classe_choisie}\n")

    for numero, idx in enumerate(instances_correctes, start=1):
        instance = df_test.loc[[idx]]
        contribs, classe_ref = contributions_instance(tree, instance, K=300)

        print(f"--- Instance {numero} ---")
        print(f"Index : {idx}")
        print(f"Vraie classe : {classe_choisie}")
        print(f"Classe de reference : {classe_ref}")
        afficher_contributions(contribs)
        print()

        plot_contributions(
            contribs,
            f"Item 6 - instance {numero} - {classe_choisie}",
            f"../outputs/item6_instance_{numero}_{classe_choisie}.png"
        )

    print("Conclusion :")
    print("Deux instances de la meme classe peuvent avoir des contributions similaires")
    print("si elles passent par les memes zones de l'arbre.")
    print("Mais elles peuvent aussi etre differentes, car les contributions dependent")
    print("de l'instance precise et pas seulement de sa classe.")
