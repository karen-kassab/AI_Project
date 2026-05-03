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

# === ITEM 7 : Instance incorrecte vs correcte ===
print("=== ITEM 7 : Instance incorrectement classee vs correctement classee ===\n")

def prediction_silencieuse(tree, instance):
    pred = tree.predict_subset(instance, attributes)
    classe = max(pred, key=pred.get)
    confiance = round(pred[classe] * 100, 1)
    return classe, confiance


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


# On cherche une classe qui contient au moins une instance correcte et une incorrecte.
idx_correct = None
idx_wrong = None
classe_comparee = None

for classe in df_test[target].unique():
    corrects = []
    wrongs = []

    for idx in df_test[df_test[target] == classe].index:
        instance = df_test.loc[[idx]]
        pred, _ = prediction_silencieuse(tree, instance)

        if pred == classe:
            corrects.append(idx)
        else:
            wrongs.append(idx)

    if len(corrects) >= 1 and len(wrongs) >= 1:
        classe_comparee = classe
        idx_correct = corrects[0]
        idx_wrong = wrongs[0]
        break

if classe_comparee is None:
    print("Aucune instance incorrectement classee trouvee dans ce jeu de test.")
    print("Pour l'oral, tu peux expliquer que le modele ne fait pas d'erreur avec ce split.")
    print("Solution possible : changer le random_state ou limiter la profondeur de l'arbre")
    print("pour obtenir une instance mal classee a comparer.")
else:
    print(f"Classe reelle comparee : {classe_comparee}\n")

    # Instance correcte
    instance_correcte = df_test.loc[[idx_correct]]
    pred_correcte, conf_correcte = prediction_silencieuse(tree, instance_correcte)
    contribs_correcte, ref_correcte = contributions_instance(tree, instance_correcte, K=300)

    print("--- Instance correctement classee ---")
    print(f"Index : {idx_correct}")
    print(f"Vraie classe : {classe_comparee}")
    print(f"Classe predite : {pred_correcte} ({conf_correcte}%)")
    afficher_contributions(contribs_correcte)
    print()

    plot_contributions(
        contribs_correcte,
        f"Item 7 - correcte - {classe_comparee}",
        f"../outputs/item7_correcte_{classe_comparee}.png"
    )

    # Instance incorrecte
    instance_wrong = df_test.loc[[idx_wrong]]
    pred_wrong, conf_wrong = prediction_silencieuse(tree, instance_wrong)
    contribs_wrong, ref_wrong = contributions_instance(tree, instance_wrong, K=300)

    print("--- Instance incorrectement classee ---")
    print(f"Index : {idx_wrong}")
    print(f"Vraie classe : {classe_comparee}")
    print(f"Classe predite : {pred_wrong} ({conf_wrong}%)")
    afficher_contributions(contribs_wrong)
    print()

    plot_contributions(
        contribs_wrong,
        f"Item 7 - incorrecte - {classe_comparee}",
        f"../outputs/item7_incorrecte_{classe_comparee}.png"
    )

    print("Conclusion :")
    print("Pour une instance incorrectement classee, certaines contributions peuvent pousser")
    print("la prediction vers une mauvaise classe.")
    print("Par rapport a l'instance correcte, les attributs importants peuvent donc")
    print("avoir des signes ou des intensites differentes.")
