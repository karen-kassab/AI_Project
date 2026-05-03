from DecisionTree import *
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

# Chargement des données
df = pd.read_csv('../data/iris_extended.csv')


df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)
target     = 'species'
attributes = [c for c in df_train.columns
              if c not in ['species', 'soil_type']]

# Entraînement
#un arbre vide.
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 2 : Matrice de confusion ===
print("=== ITEM 2 : Matrice de confusion ===\n")

#On prépare deux listes :
y_true, y_pred = [], []


for idx in df_test.index:
    inst = df_test.loc[[idx]]
    _, pred, _ = tree.predict(inst)
    
    y_true.append(inst[target].values[0])
    y_pred.append(pred)


classes = ['setosa', 'versicolor', 'virginica']


cm = confusion_matrix(y_true, y_pred, labels=classes)
print(cm)

erreurs = {classes[i]: sum(cm[i]) - cm[i][i] for i in range(len(classes))}
plus_difficile = max(erreurs, key=erreurs.get)

print(f"\nClasse la plus difficile : {plus_difficile} ({erreurs[plus_difficile]} erreurs)")

# Affichage graphique
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot()
plt.title("Matrice de confusion")
os.makedirs("../outputs", exist_ok=True)
plt.savefig("../outputs/matrice_confusion.png")
plt.show()

#Pour l’item 2, on prédit toutes les instances du jeu de test, puis on compare les vraies classes aux classes prédites dans une matrice de confusion. Les lignes représentent les vraies classes et les colonnes les classes prédites. La classe la plus difficile est celle qui a le plus d’erreurs hors diagonale.
