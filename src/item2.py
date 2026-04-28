from DecisionTree import *
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

# Chargement des données
df = pd.read_csv('../data/iris_extended.csv')

#On prend 15% des données pour le test.
#random_state=42 permet d’avoir toujours le même tirage.On fixe un random_state pour garantir la reproductibilité des résultats, afin d’avoir toujours le même découpage des données et pouvoir comparer les performances de manière fiable.
df_test  = df.sample(frac=0.15, random_state=42)

#Le reste des données sert à entraîner le modèle.
#Le modèle est entraîné sur les données d’entraînement (df_train), qui servent à construire l’arbre de décision. Les données de test sont utilisées uniquement pour évaluer ses performances.
#df_train contient les variables explicatives (attributes) et la variable cible species. L’arbre apprend à prédire species à partir des attributs.
df_train = df.drop(df_test.index)

#La colonne à prédire est species.
target     = 'species'

#On garde comme attributs toutes les colonnes sauf :
#species, car c’est la cible 
#soil_type, car on ne veut pas l’utiliser
attributes = [c for c in df_train.columns
              if c not in ['species', 'soil_type']]

# Entraînement
#un arbre vide.
tree = DecisionTree()
#On entraîne l’arbre sur les données d’entraînement.
tree = tree.fit(df_train, target, attributes)

# === ITEM 2 : Matrice de confusion ===
print("=== ITEM 2 : Matrice de confusion ===\n")

#On prépare deux listes :
#y_true pour les vraies classes
#y_pred pour les classes prédites
y_true, y_pred = [], []

#On parcourt toutes les lignes du jeu de test.
for idx in df_test.index:
    #On récupère une instance sous forme de DataFrame.
    #on met [[idx]] pour garder le format attendu par tree.predict.
    inst = df_test.loc[[idx]]
    
    #On prédit la classe.
    #tree.predict retourne :node, predicted_class, confidence
    #Ici on garde seulement pred.
    _, pred, _ = tree.predict(inst)
    
    #On ajoute la vraie classe dans y_true.
    y_true.append(inst[target].values[0])
    #On ajoute la classe prédite dans y_pred.
    y_pred.append(pred)

#On fixe l’ordre des classes dans la matrice.
classes = ['setosa', 'versicolor', 'virginica']

#On crée la matrice de confusion.
cm = confusion_matrix(y_true, y_pred, labels=classes)
print(cm)

# Identifier la classe la plus difficile
#Pour chaque classe, on calcule le nombre d’erreurs.
erreurs = {classes[i]: sum(cm[i]) - cm[i][i] for i in range(len(classes))}
#sum = total des vraies instances de la classe i.
#cm[i][i] = nombre bien prédit pour cette classe.
#sum(cm[i]) - cm[i][i] = nombre mal prédit.

#On prend la classe avec le plus d’erreurs.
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
