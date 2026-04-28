#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pandas as pd #manipule le dataset
import numpy as np #mathemthique
import matplotlib.pyplot as plt # graphique

DEBUG = False

###############################################################################
#desodre dans les classes
def entropy(df, target_name):
  classes, nb_occ = np.unique(df[target_name], return_counts=True) #recupere les classes et leur nb d occ
  df_len = np.sum(nb_occ) #nombre totale de ligne
  entropy = 0 #initialisation
  for k in range(len(classes)): #parcourir chaque classe
    nk = nb_occ[k] #combien d element de cette classe
    entropy += nk/df_len * np.log2(nk/df_len) #ici p = nk/df_len et la formule de entropy =p * log2(p)
  return -entropy # c est la formule - somme (p * log2(p))
  #un arbre de decision cherche a faire des splits qui diminue le desodre des classes 


#mesure si un attribut est bon pour couper les donnees 
def attribute_gain(df, attribute, target):#le gain mesure combien on réduit le désordre (entropie)
  H_total    = entropy(df, target) #entropie avant le split 
  df_sorted  = df.sort_values(by=attribute) #on trie les donnees selon l attribut , psq les atribut sont numerique . pour trover le seuil , on regarde les valeurs dans l ordre. 
  df_sorted  = df_sorted.reset_index(drop=True) #on remet les index propres
  attr_value = df_sorted[attribute] #garde la colonne de l att
  t1 = df_sorted[target][0]#classe de 1 ere ligne
  partitions = df #initialisation
  gain = 0
  split_value = None
  for i in range(1, df_sorted.shape[0]): #on parcourt les lignes triees 
      if df_sorted[target][i] != t1:# des le 1 er classe diff le seuil choisi est la valeur de cette ligne
          split_value  = df_sorted[attribute][i]
          partitions   = [df_sorted[attr_value < split_value],
                          df_sorted[attr_value >= split_value]]#on coupe les donnees en deux , gauche : valeur <seuil , droite >= seuil
          E_partitions = [entropy(partitions[j], target)
                          for j in range(len(partitions))] #calcule l entropie sous 2 groupes
          accu = 0.0 #On initialise l’entropie pondérée après split.
          for j in range(len(partitions)):
              accu += partitions[j].shape[0] / df_sorted.shape[0] * E_partitions[j] #On fait une moyenne pondérée des entropies. ponderee psq une branche avec beaucoup d exemple doit compter plus qu une petite branche
          gain = H_total - accu #Plus le gain est grand, meilleur est le split.
          break #on arrete des qu on trouve un seuil 
  return gain, split_value, partitions

def best_attribute(df, attributes, target):
#Cette fonction choisit le meilleur attribut parmi tous.
#initialisation
  best_gain = 0.0
  best_partitions  = []
  best_split_value = 0.0
  best_attr = None
  #On teste chaque attribut.
  for a in attributes:
  #On calcule son gain.
    gain, split_value, partitions = attribute_gain(df, a, target)
    if (gain > best_gain):#si le gain est mieux que les precedents on le garde comme le meilleur sinon on laisse 
        best_gain, best_split_value, best_partitions, best_attr = \
                        gain, split_value, partitions, a
  return best_attr, best_gain, best_partitions, best_split_value #retourne le meilleur attribut à utiliser pour le nœud.psq a chaque noeud l arbre doit choisir la question la plus utile .

###############################################################################

#C’est la classe qui représente un arbre ou un nœud de l’arbre.Chaque objet DecisionTree peut être :un nœud interne , une feuille
class DecisionTree:
  def __init__(self, attribute=None, split_value=None,
               left_branch=None, right_branch=None,
               prediction=None, isLeaf=False):#Constructeur de l’arbre.
    self.attribute    = attribute #Attribut utilisé pour couper.
    self.split_value  = split_value #Seuil du split.
    self.isLeaf       = isLeaf #Indique si le nœud est une feuille.
    self.left_branch  = left_branch #Branches gauche et droite.
    self.right_branch = right_branch
    self.prediction   = prediction #prediction stocke la distribution des classes au nœud.c est  demande de stocker la distribution des classes dans tous les nœuds, pas seulement dans les feuilles.

  def node_result(self, spacing=''): #Sert à afficher le contenu d’un nœud (les classes)
    s = ''#string vide
    for v in range(len(self.prediction.values)):#on parcourt chaque classe
    #on construit une phrase : pour afficher ce qu’il y a dans un nœud ,utile pour debug / compréhension
        s += ' Class ' + str(self.prediction.index[v]) + ' Count: ' + \
        str(self.prediction.values[v]) + '\n' + spacing
    return s

  def __str__(self):#quand tu fais print(tree)
    return '<' + str(self.split_value) + '\n' + self.node_result() + '>' 
    #affiche :le seuil les classes

  def __repr__(self):#version “technique” pour debug pour faciliter le debug
    return str(self.split_value) + ' ' + self.node_result()

  #affiche tout l’arbre
  def print_tree(self, node=None, spacing='', depth=0):
    if node == None: node = self #si rien donné → racine
    if node is None:
        return
    if node.isLeaf:#si feuille
        print(spacing + node.node_result(spacing))
        return#afficher les classes
    print(f'{spacing}[Attribute: {node.attribute}  Split value: {node.split_value}]') #afficher la question du nœud
    print(spacing + '> True')
    self.print_tree(node.left_branch, spacing + '-', depth+1)#branche gauche
    print(spacing + '> False')
    self.print_tree(node.right_branch, spacing + '-', depth+1)
    return None #branche droite 
#pour visualiser l’arbre
#L’arbre choisit les attributs qui réduisent le plus l’entropie, car cela permet de créer des groupes plus homogènes et donc de meilleures prédictions.
#Entropie = désordre
#Gain = réduction du désordre
#Arbre = cherche le max gain


  def fit(self, df, target, attributes, depth=0, max_depth=1000):#paramètres :
    if df.shape[0] == 0:#si dataset vide → rien à faire
        return None

    self.prediction = df[target].value_counts()
    #Stocker la distribution pour prédiction et pour moyenne pondérée 
    if len(df[target].unique()) == 1:#une seule classe
        self.isLeaf = True #on arrête → feuille
        return self

    if len(attributes) == 0 or depth >= max_depth:#plus de features ou profondeur max
        self.isLeaf = True
        return self

    best_attr, best_gain, best_partitions, best_split = \
        best_attribute(df, attributes, target) #Trouver le meilleur attribut,on choisit la meilleure question

    if best_attr is None or best_gain == 0: #Si aucun bon split
    #aucun gain → inutile
        self.isLeaf = True
        return self

    #Créer le nœud
    self.attribute   = best_attr
    self.split_value = best_split

    #Supprimer l’attribut utilisé pour éviter de réutiliser le même attribut
    remaining = [a for a in attributes if a != best_attr]
   
    #Construire récursivement
    self.left_branch = DecisionTree().fit(
        best_partitions[0], target, remaining, depth + 1, max_depth
    )
    self.right_branch = DecisionTree().fit(
        best_partitions[1], target, remaining, depth + 1, max_depth
    )
    #revoie l arbre 
    return self
#La fonction fit construit l’arbre récursivement en choisissant à chaque nœud l’attribut qui maximise le gain d’information, jusqu’à obtenir des feuilles pures ou qu’il n’y ait plus d’attributs.


  def predict(self, instance, tree=None, parent_attribute=None, spacing=""): #fonction qui prédit la classe d’une instance
    #Initialisation
    #si on n’a pas donné de nœud → on commence à la racine
    if tree is None:
        tree = self
    
    #Affichage (debug)
    if not tree.isLeaf:
        print(f"{spacing}Node attribute: {tree.attribute}  Split value: {tree.split_value}")#attribut du nœud
        val = instance[tree.attribute].values[0]
        print(f"{spacing}Instance's value for {tree.attribute}: {val}")#valeur de l’instance

    if tree.isLeaf:#on est arrivé à la fin
        print(f"{spacing}--> Node prediction:\n {tree.prediction}\n")
        predicted_class = tree.prediction.idxmax() #prend la classe majoritaire
        total           = tree.prediction.sum()
        proportion      = round(tree.prediction.max() / total * 100, 1) #calcule la confiance
        return tree, predicted_class, proportion

    val = instance[tree.attribute].values[0]  #Cas non-feuille
    #récupère la valeur de l’attribut
    if val < tree.split_value: #va à gauche
        return self.predict(instance, tree.left_branch,
                            tree.attribute, spacing + "-")
    else:#sinon à droite
        return self.predict(instance, tree.right_branch,
                            tree.attribute, spacing + "-")


  def predict_subset(self, instance, known_attributes, tree=None):#parametre : instance = donnée , known_attributes = attributs connus
  #Initialisation
    if tree is None:
        tree = self

    #Cas feuille
    if tree.isLeaf:
        total = tree.prediction.sum()
        return {cls: count / total
                for cls, count in tree.prediction.items()}
    #on retourne une distribution de probabilité
    if tree.attribute in known_attributes: #on peut décider normalement
        val = instance[tree.attribute].values[0] #valeur de l’attribut
        if val < tree.split_value: #aller à gauche
            return self.predict_subset(instance, known_attributes,
                                       tree.left_branch)
        else: #aller à droite
            return self.predict_subset(instance, known_attributes,
                                       tree.right_branch)
    #attribut inconnu
    else:#on ne peut PAS décider
        total   = tree.prediction.sum() #Calcul des poids nombre total d’exemples au nœud
        w_left  = tree.left_branch.prediction.sum()  / total
        w_right = tree.right_branch.prediction.sum() / total
        #poids = proportion de données
        pred_left  = self.predict_subset(instance, known_attributes,
                                         tree.left_branch)
        #Prédictions des deux branches
        #on calcule les deux prédictions
        pred_right = self.predict_subset(instance, known_attributes,
                                         tree.right_branch)

        all_classes = set(pred_left) | set(pred_right)
        return {cls: w_left  * pred_left.get(cls, 0) +
                     w_right * pred_right.get(cls, 0)
                for cls in all_classes} #Fusion moyenne ponderee
                #Si l’attribut n’est pas connu, l’arbre ne peut pas choisir une branche, donc il combine les deux sous-arbres en faisant une moyenne pondérée selon les proportions des données d’entraînement.

#predict → retourne une classe
#predict_subset → retourne une distribution
#confiance :La confiance correspond à la proportion de la classe majoritaire dans le nœud feuille atteint par l’instance.
#distributio de probabi;ity :une façon de dire à quel point chaque classe est probable. Une distribution de probabilité indique la probabilité associée à chaque classe, en normalisant les occurrences des classes dans un nœud.
###############################################################################

def test_DecisionTree(tree, test_data, target):
    if tree == None: return None#si l arbre n existe pas on arrete
    tree.print_tree() #on affiche la structure de l arbre
    for i in range(4):#on teste 4 instances aleatoire
        instance = test_data.sample() #ligne au hasard dans le test
        print(f"** Instance to predict: {instance[target]}\n")#affiche la vraie classe
        _, predicted_class, proportion = tree.predict(instance)#Fait la prédiction normale.
        print(f"Predicted class: {predicted_class} ({proportion})\n")#affiche la confiance
        #Pour vérifier rapidement que l’arbre fonctionne.
    return None


#Cette fonction génère des sous-ensembles aléatoires d’attributs sans l’attribut j.
#C’est nécessaire pour calculer la contribution de attribute_j.
def sample_subsets(attribute_j, all_attributes, K):
    other = [a for a in all_attributes if a != attribute_j] #On retire l’attribut_j qu’on veut étudier.
    subsets = []#Liste vide pour stocker les sous-ensembles. sans attribute_j
    for _ in range(K):#On répète K fois.On répète K fois pour estimer la contribution moyenne de l’attribut dans différents contextes, car son impact dépend des autres attributs présents.
    
        size = np.random.randint(0, len(other) + 1)#On choisit une taille aléatoire.
        subset = list(np.random.choice(other, size=size, replace=False))#On choisit les attributs au hasard.
        #replace=False veut dire : pas de doublons.
        subsets.append(subset) #On ajoute le subset à la liste.
    return subsets #On retourne les K subsets.
#Cette fonction sert à générer différents contextes d’attributs connus pour mesurer l’effet moyen de l’attribut étudié.


#Elle calcule l’impact moyen d’un attribut sur une instance.
def attribute_contribution(tree, instance, attribute_j, all_attributes, K=100):
#Prédiction avec tous les attributs.
    full_pred  = tree.predict_subset(instance, all_attributes)
    classe_ref = max(full_pred, key=full_pred.get)#On prend la classe prédite comme référence.
    
    subsets = sample_subsets(attribute_j, all_attributes, K)#On génère K sous-ensembles sans l’attribut étudié.
    
    differences = [] #Liste des effets.liste qui stock l’impact de l’attribut à chaque essai
    for S in subsets:
        pred_without = tree.predict_subset(instance, S) #Prédiction sans l’attribut j.
        pred_with    = tree.predict_subset(instance, S + [attribute_j]) #Prédiction avec l’attribut j.
        diff = pred_with.get(classe_ref, 0) - pred_without.get(classe_ref, 0)#Effet de l’attribut sur la classe de référence.
        differences.append(diff)#On stocke.
    
    return np.mean(differences), classe_ref #On retourne la contribution moyenne et la classe de référence.

def visualize_contributions(tree, instance, attributes, K=100, title=""):
    #Ancienne version 
    # contribs = {attr: attribute_contribution(tree, instance, attr, attributes, K)
     #      for attr in attributes}
                
    contribs = {}
    classe_ref = None

    # On calcule la contribution de chaque attribut
    for attr in attributes:
        contribution, classe_ref = attribute_contribution(
            tree, instance, attr, attributes, K
        )
        contribs[attr] = contribution
    #Liste des attributs.
    #Liste des valeurs de contribution
    attrs  = list(contribs.keys())
    values = list(contribs.values())
    colors = ['green' if v >= 0 else 'red' for v in values]
    #Vert si contribution positive, rouge si négative.
    plt.figure(figsize=(12, 5))#Crée la figure.
    plt.bar(attrs, values, color=colors)#Crée le diagramme en barres.
    plt.axhline(0, color='black', linewidth=0.8)#Ajoute une ligne horizontale à 0. Pour voir facilement les contributions positives et négatives.
    plt.xticks(rotation=45, ha='right')#Incline les noms d’attributs pour mieux les lire.
    plt.title(title)#Ajoute le titre.
    plt.tight_layout()#Évite que le texte soit coupé.
    os.makedirs("../outputs", exist_ok=True)

    filename = f"../outputs/{title.replace(' ', '_')}.png"
    plt.savefig(filename)#Sauvegarde l’image.
    plt.show()#Affiche le graphique.
    print(f"Graphique sauvegarde : {title.replace(' ', '_')}.png") #Affiche le nom du fichier sauvegardé. 
    
#La contribution d’un attribut est calculée comme la moyenne de son impact sur la prédiction, en comparant la prédiction avec et sans cet attribut sur plusieurs sous-ensembles aléatoires.


