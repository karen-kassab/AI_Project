#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 

DEBUG = False

###############################################################################

def entropy(df, target_name):
  classes, nb_occ = np.unique(df[target_name], return_counts=True) 
  df_len = np.sum(nb_occ)
  entropy = 0
  for k in range(len(classes)):
    nk = nb_occ[k]
    entropy += nk/df_len * np.log2(nk/df_len)
  return -entropy  # classic entropy formula


def attribute_gain(df, attribute, target):
  H_total    = entropy(df, target)
  df_sorted  = df.sort_values(by=attribute)  # easier to find split
  df_sorted  = df_sorted.reset_index(drop=True)
  attr_value = df_sorted[attribute]
  t1 = df_sorted[target][0]

  gain = 0
  split_value = None
  partitions = df

  for i in range(1, df_sorted.shape[0]):
      if df_sorted[target][i] != t1:  # first change of class
          split_value  = df_sorted[attribute][i]

          partitions = [
              df_sorted[attr_value < split_value],
              df_sorted[attr_value >= split_value]
          ]

          E_partitions = [entropy(p, target) for p in partitions]

          accu = 0.0
          for j in range(len(partitions)):
              accu += partitions[j].shape[0] / df_sorted.shape[0] * E_partitions[j]

          gain = H_total - accu
          break  # stop at first valid split

  return gain, split_value, partitions


def best_attribute(df, attributes, target):
  best_gain = 0.0
  best_partitions = []
  best_split_value = 0.0
  best_attr = None

  for a in attributes:
    gain, split_value, partitions = attribute_gain(df, a, target)
    if gain > best_gain:
        best_gain, best_split_value, best_partitions, best_attr = \
            gain, split_value, partitions, a

  return best_attr, best_gain, best_partitions, best_split_value

###############################################################################

class DecisionTree:
  def __init__(self, attribute=None, split_value=None,
               left_branch=None, right_branch=None,
               prediction=None, isLeaf=False):

    self.attribute    = attribute
    self.split_value  = split_value
    self.isLeaf       = isLeaf
    self.left_branch  = left_branch
    self.right_branch = right_branch
    self.prediction   = prediction  # class distribution

  def node_result(self, spacing=''):
    s = ''
    for v in range(len(self.prediction.values)):
        s += ' Class ' + str(self.prediction.index[v]) + ' Count: ' + \
             str(self.prediction.values[v]) + '\n' + spacing
    return s

  def __str__(self):
    return '<' + str(self.split_value) + '\n' + self.node_result() + '>'

  def __repr__(self):
    return str(self.split_value) + ' ' + self.node_result()

  def print_tree(self, node=None, spacing='', depth=0):
    if node is None:
        node = self

    if node.isLeaf:
        print(spacing + node.node_result(spacing))
        return

    print(f'{spacing}[Attribute: {node.attribute}  Split: {node.split_value}]')

    print(spacing + '> True')
    self.print_tree(node.left_branch, spacing + '-', depth+1)

    print(spacing + '> False')
    self.print_tree(node.right_branch, spacing + '-', depth+1)

  def fit(self, df, target, attributes, depth=0, max_depth=1000):
    if df.shape[0] == 0:
        return None

    self.prediction = df[target].value_counts()

    # stop if pure
    if len(df[target].unique()) == 1:
        self.isLeaf = True
        return self

    # stop if no more features or too deep
    if len(attributes) == 0 or depth >= max_depth:
        self.isLeaf = True
        return self

    best_attr, best_gain, best_partitions, best_split = \
        best_attribute(df, attributes, target)

    # no useful split
    if best_attr is None or best_gain == 0:
        self.isLeaf = True
        return self

    self.attribute   = best_attr
    self.split_value = best_split

    remaining = [a for a in attributes if a != best_attr]

    # build children
    self.left_branch = DecisionTree().fit(
        best_partitions[0], target, remaining, depth + 1, max_depth
    )
    self.right_branch = DecisionTree().fit(
        best_partitions[1], target, remaining, depth + 1, max_depth
    )

    return self

  def predict(self, instance, tree=None, parent_attribute=None, spacing=""):
    if tree is None:
        tree = self

    if not tree.isLeaf:
        print(f"{spacing}Node: {tree.attribute} < {tree.split_value}")
        val = instance[tree.attribute].values[0]
        print(f"{spacing}Value: {val}")

    if tree.isLeaf:
        print(f"{spacing}--> prediction:\n {tree.prediction}\n")
        predicted_class = tree.prediction.idxmax()
        total = tree.prediction.sum()
        proportion = round(tree.prediction.max() / total * 100, 1)
        return tree, predicted_class, proportion

    val = instance[tree.attribute].values[0]

    if val < tree.split_value:
        return self.predict(instance, tree.left_branch,
                            tree.attribute, spacing + "-")
    else:
        return self.predict(instance, tree.right_branch,
                            tree.attribute, spacing + "-")

  def predict_subset(self, instance, known_attributes, tree=None):
    if tree is None:
        tree = self

    # leaf → return probabilities
    if tree.isLeaf:
        total = tree.prediction.sum()
        return {cls: count / total for cls, count in tree.prediction.items()}

    # normal case
    if tree.attribute in known_attributes:
        val = instance[tree.attribute].values[0]
        if val < tree.split_value:
            return self.predict_subset(instance, known_attributes,
                                       tree.left_branch)
        else:
            return self.predict_subset(instance, known_attributes,
                                       tree.right_branch)

    # unknown attribute → mix both branches
    total   = tree.prediction.sum()
    w_left  = tree.left_branch.prediction.sum()  / total
    w_right = tree.right_branch.prediction.sum() / total

    pred_left  = self.predict_subset(instance, known_attributes,
                                     tree.left_branch)
    pred_right = self.predict_subset(instance, known_attributes,
                                     tree.right_branch)

    all_classes = set(pred_left) | set(pred_right)

    return {
        cls: w_left * pred_left.get(cls, 0) +
             w_right * pred_right.get(cls, 0)
        for cls in all_classes
    }

###############################################################################

def test_DecisionTree(tree, test_data, target):
    if tree is None:
        return None

    tree.print_tree()

    for _ in range(4):
        instance = test_data.sample()
        print(f"** True: {instance[target]}\n")

        _, predicted_class, proportion = tree.predict(instance)
        print(f"Predicted: {predicted_class} ({proportion}%)\n")

def sample_subsets(attribute_j, all_attributes, K):
    other = [a for a in all_attributes if a != attribute_j]
    subsets = []

    for _ in range(K):
        size = np.random.randint(0, len(other) + 1)
        subset = list(np.random.choice(other, size=size, replace=False))
        subsets.append(subset)

    return subsets


def attribute_contribution(tree, instance, attribute_j, all_attributes, K=100):
    full_pred  = tree.predict_subset(instance, all_attributes)
    classe_ref = max(full_pred, key=full_pred.get)

    subsets = sample_subsets(attribute_j, all_attributes, K)

    differences = []

    for S in subsets:
        pred_without = tree.predict_subset(instance, S)
        pred_with    = tree.predict_subset(instance, S + [attribute_j])

        diff = pred_with.get(classe_ref, 0) - pred_without.get(classe_ref, 0)
        differences.append(diff)

    return np.mean(differences), classe_ref


def visualize_contributions(tree, instance, attributes, K=100, title=""):
    contribs = {}
    classe_ref = None

    for attr in attributes:
        contribution, classe_ref = attribute_contribution(
            tree, instance, attr, attributes, K
        )
        contribs[attr] = contribution

    attrs  = list(contribs.keys())
    values = list(contribs.values())

    colors = ['green' if v >= 0 else 'red' for v in values]

    plt.figure(figsize=(12, 5))
    plt.bar(attrs, values, color=colors)
    plt.axhline(0, color='black', linewidth=0.8)

    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.tight_layout()

    os.makedirs("../outputs", exist_ok=True)
    filename = f"../outputs/{title.replace(' ', '_')}.png"

    plt.savefig(filename)
    plt.show()

    print(f"Saved: {filename}")
