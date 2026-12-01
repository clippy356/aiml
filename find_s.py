
import pandas as pd
import numpy as np

# Read the CSV file
data = pd.read_csv("trainingdata.csv")
print(data)

# Extract attributes
d = np.array(data)[:, :-1]
print("The attributes are:\n", d)

# Extract target
target = np.array(data)[:, -1]
print("The target is:", target)

# FIND-S algorithm
def train(c, t):

    # Find first positive example
    for i, val in enumerate(t):
        if val == "Yes":
            specific_hypothesis = c[i].copy()
            break

    # Compare positive examples
    for i, val in enumerate(c):
        if t[i] == "Yes":
            for x in range(len(specific_hypothesis)):
                if val[x] != specific_hypothesis[x]:
                    specific_hypothesis[x] = "?"
                else:
                    pass

    return specific_hypothesis

# Print final hypothesis
print("The final hypothesis is:", train(d, target))
