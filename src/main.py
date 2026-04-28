from DecisionTree import *







def main():
  df = pd.read_csv('../data/iris_extended.csv')

  df_test  = df.sample(frac=0.15, random_state=42)
  df_train = df.drop(df_test.index)

  target     = 'species'
  attributes = [c for c in df_train.columns
                if c not in ['species', 'soil_type']]

  tree = DecisionTree()
  tree = tree.fit(df_train, target, attributes)

  test_DecisionTree(tree, df_test, target)

  print("\n--- Test predict_subset ---")
  instance = df_test.sample(random_state=1)

  pred_all = tree.predict_subset(instance, attributes)
  print("Tous les attributs:", pred_all)

  pred_none = tree.predict_subset(instance, [])
  print("Aucun attribut:", pred_none)

  pred_one = tree.predict_subset(instance, ['petal_length'])
  print("Avec petal_length seulement:", pred_one)

  #print("\n--- Contributions des attributs ---")
  #instance = df_test.sample(random_state=1)

  #for attr in attributes:
    #contrib = attribute_contribution(tree, instance, attr, attributes, K=100)
    #print(f"{attr}: {round(contrib, 4)}")
   #nouvelle vers contrib, classe = attribute_contribution(tree, instance, attr, attributes, K=100)
  #print(f"{attr}: {round(contrib, 4)} (classe: {classe})")
  #print("\n--- Verification additivite ---")
  #instance = df_test.sample(random_state=1)
  #K = 100

  #pred_all  = tree.predict_subset(instance, attributes)
  #pred_none = tree.predict_subset(instance, [])

  #classe = max(pred_all, key=pred_all.get)
  #diff_reference = pred_all[classe] - pred_none.get(classe, 0)

  #somme_contributions = sum(
   # attribute_contribution(tree, instance, attr, attributes, K)
    #for attr in attributes
#)

 # print(f"Classe predite : {classe}")
 # print(f"Difference reference (tous - aucun) : {round(diff_reference, 4)}")
#  print(f"Somme des contributions                : {round(somme_contributions, 4)}")
 # print(f"Ecart                                  : {round(abs(diff_reference - somme_contributions), 4)}")  

  #print("\n--- Verification additivite selon K ---")
  #for K in [10, 50, 100, 500, 1000]:
    #somme = sum(
     #   attribute_contribution(tree, instance, attr, attributes, K)
    #    for attr in attributes
   # )
  #  ecart = abs(diff_reference - somme)
 #   print(f"K={K:5d} | Somme={round(somme,4):7} | #Ecart={round(ecart,4)}")

  print("\n--- Contributions des attributs ---")
  instance = df_test.sample(random_state=1)

  for attr in attributes:
    contrib, classe = attribute_contribution(tree, instance, attr, attributes, K=100)
    print(f"{attr}: {round(contrib, 4)} (classe: {classe})")

  print("\n--- Verification additivite ---")
  instance = df_test.sample(random_state=1)
  K = 100

  pred_all  = tree.predict_subset(instance, attributes)
  pred_none = tree.predict_subset(instance, [])

  classe = max(pred_all, key=pred_all.get)
  diff_reference = pred_all[classe] - pred_none.get(classe, 0)

  somme_contributions = 0

  for attr in attributes:
    contrib, _ = attribute_contribution(tree, instance, attr, attributes, K)
    somme_contributions += contrib

  print(f"Classe predite : {classe}")
  print(f"Difference reference (tous - aucun) : {round(diff_reference, 4)}")
  print(f"Somme des contributions             : {round(somme_contributions, 4)}")
  print(f"Ecart                                : {round(abs(diff_reference - somme_contributions), 4)}")

  print("\n--- Verification additivite selon K ---")
  for K in [10, 50, 100, 500, 1000]:
    somme = 0

    for attr in attributes:
      contrib, _ = attribute_contribution(tree, instance, attr, attributes, K)
      somme += contrib

    ecart = abs(diff_reference - somme)
    print(f"K={K:5d} | Somme={round(somme, 4):7} |          Ecart={round(ecart, 4)}")
    
  print("\n--- Visualisation des contributions ---")

  # Instance correctement classee
  instance_ok = df_test[df_test['species'] == 'setosa'].sample(random_state=1)
  visualize_contributions(tree, instance_ok, attributes, K=100,
                        title="Contributions setosa correcte")

  # Instance d'une autre classe
  instance_vir = df_test[df_test['species'] == 'virginica'].sample(random_state=1)
  visualize_contributions(tree, instance_vir, attributes, K=100,
                        title="Contributions virginica")
  return None



if __name__ == "__main__":
  main()
