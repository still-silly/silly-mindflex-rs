import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import csv
import sys

header = [
    "index",     # Will be ignored by default
    "strength",  # If strength isn't perfect, values will be thrown out
    "attention", # Will be ignored by default
    "meditation",# Will be ignored by default
    "delta",
    "theta",
    "low_alpha",
    "high_alpha",
    "low_beta",
    "high_beta",
    "low_gamma",
    "high_gamma",
]

def load_csv(file_path, expected_header):
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader, None)

        if header != expected_header:
            raise ValueError(f"Header does not match the expected header. Found: {header}")

        filtered_rows = []
        for row in reader:
            if row[1] == "0":
                filtered_rows.append([int(value) for value in row[4:]])
            else:
                print("WARN: Throwing out sample for having non-perfect signal strength.")

    return filtered_rows

if len(sys.argv) < 2:
    print("Usage: python script.py <path_to_csv>")
    sys.exit(1)

file_path = sys.argv[1]
data = load_csv(file_path, header)

df = pd.DataFrame(data, columns=[
    "delta",
    "theta",
    "low_alpha",
    "high_alpha",
    "low_beta",
    "high_beta",
    "low_gamma",
    "high_gamma",
])

# Visualize the data in a Seaborn plot
g = sns.pairplot(df)
g.fig.suptitle("EEG Values", 
               fontsize=14,  # defining the size of the title
               y=1.05)       # y = defining title y position (height)
plt.show()
