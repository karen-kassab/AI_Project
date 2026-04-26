from DecisionTree import *
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Chargement des données
df = pd.read_csv('iris_extended.csv')
df_test  = df.sample(frac=0.15, random_state=42)
df_train = df.drop(df_test.index)
target     = 'species'
attributes = [c for c in df_train.columns
              if c not in ['species', 'soil_type']]

# Entraînement
tree = DecisionTree()
tree = tree.fit(df_train, target, attributes)

# === ITEM 2 : Matrice de confusion ===
print("=== ITEM 2 : Matrice de confusion ===\n")

y_true, y_pred = [], []
for idx in df_test.index:
    inst = df_test.loc[[idx]]
    _, pred, _ = tree.predict(inst)
    y_true.append(inst[target].values[0])
    y_pred.append(pred)

classes = ['setosa', 'versicolor', 'virginica']
cm = confusion_matrix(y_true, y_pred, labels=classes)
print(cm)

# Identifier la classe la plus difficile
erreurs = {classes[i]: sum(cm[i]) - cm[i][i] for i in range(len(classes))}
plus_difficile = max(erreurs, key=erreurs.get)
print(f"\nClasse la plus difficile : {plus_difficile} ({erreurs[plus_difficile]} erreurs)")

# Affichage graphique
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot()
plt.title("Matrice de confusion")
plt.savefig("matrice_confusion.png")
plt.show()