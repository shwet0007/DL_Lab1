# DL Lab 1: Code Explanation

This README explains the code in `Lab1.ipynb` in beginner-friendly language.

## What This Code Does

This code performs PCA, which means Principal Component Analysis.

PCA is used to reduce the number of features in a dataset while keeping most of the important information.

In this notebook:

1. A small dataset is created.
2. The data is standardized.
3. PCA is applied.
4. Scree plots are drawn.
5. The data is reduced from 3 features to 2 principal components.
6. A 2D scatter plot is shown.

## 1. Import Libraries

```python
import numpy as np
```

This imports the NumPy library.

NumPy is used for numerical calculations. In this code, NumPy is used for `np.cumsum()`, which calculates cumulative sum.

`np` is a short name for NumPy.

```python
import pandas as pd
```

This imports the Pandas library.

Pandas is used to create and work with table-like data.

`pd` is a short name for Pandas.

```python
import matplotlib.pyplot as plt
```

This imports the plotting part of Matplotlib.

Matplotlib is used to draw graphs and charts.

`plt` is a short name for `matplotlib.pyplot`.

```python
from sklearn.preprocessing import StandardScaler
```

This imports `StandardScaler` from scikit-learn.

`StandardScaler` is used to standardize the dataset. Standardization means converting values so that every feature is on a similar scale.

This is important before PCA because PCA is affected by the scale of the data.

```python
from sklearn.decomposition import PCA
```

This imports PCA from scikit-learn.

PCA is the main technique used in this code to reduce dimensions.

## 2. Create The Dataset

```python
data = pd.DataFrame({
```

This creates a Pandas DataFrame.

A DataFrame is like a table with rows and columns.

```python
    'Feature1': [2.5, 0.5, 2.2, 1.9, 3.1, 2.3, 2.0, 1.0, 1.5, 1.1],
```

This creates the first column named `Feature1`.

The list contains 10 numerical values.

```python
    'Feature2': [2.4, 0.7, 2.9, 2.2, 3.0, 2.7, 1.6, 1.1, 1.6, 0.9],
```

This creates the second column named `Feature2`.

It also contains 10 numerical values.

```python
    'Feature3': [1.1, 0.3, 1.5, 1.3, 1.8, 1.6, 1.0, 0.5, 1.2, 0.6]
```

This creates the third column named `Feature3`.

It also contains 10 numerical values.

```python
})
```

This closes the DataFrame.

Now the dataset has 10 rows and 3 columns.

## 3. Print The Original Dataset

```python
print("Original Dataset:")
```

This prints the heading `Original Dataset:`.

```python
print(data)
```

This prints the complete dataset.

## 4. Standardize The Dataset

```python
scaler = StandardScaler()
```

This creates a `StandardScaler` object.

Think of `scaler` as a tool that will convert all columns to a common scale.

```python
scaled_data = scaler.fit_transform(data)
```

This standardizes the dataset.

This line does two things:

1. `fit` calculates the mean and standard deviation of each column.
2. `transform` converts the original values into standardized values.

The standardized data is stored in `scaled_data`.

## 5. Print The Standardized Data

```python
print("\nStandardized Data:")
```

This prints the heading `Standardized Data:`.

`\n` means new line. It gives a blank line before the heading.

```python
print(scaled_data)
```

This prints the standardized dataset.

The values look different from the original values because they are converted to a common scale.

## 6. Apply PCA With All Components

```python
pca_full = PCA()
```

This creates a PCA object.

No number of components is given here, so PCA calculates all possible principal components.

The dataset has 3 features, so PCA can create up to 3 principal components.

```python
pca_full.fit(scaled_data)
```

This applies PCA to the standardized data.

PCA studies the data and finds new directions where the data has the most variation.

## 7. Get Explained Variance Ratio

```python
explained_variance = pca_full.explained_variance_ratio_
```

This stores the explained variance ratio of each principal component.

Explained variance ratio tells how much information each principal component contains.

For example, if the first value is high, it means the first principal component contains most of the useful information.

```python
print("\nExplained Variance Ratio:")
```

This prints the heading `Explained Variance Ratio:`.

```python
print(explained_variance)
```

This prints the explained variance ratio values.

## 8. Draw Scree Plot For Individual Variance

```python
plt.figure()
```

This creates a new empty graph figure.

```python
plt.plot(
    range(1, len(explained_variance) + 1),
    explained_variance,
    marker='o'
)
```

This draws a line graph.

`range(1, len(explained_variance) + 1)` creates the x-axis values. These are the principal component numbers, such as `1`, `2`, and `3`.

`explained_variance` gives the y-axis values.

`marker='o'` adds circle markers on the graph points.

```python
plt.xlabel('Principal Components')
```

This adds the x-axis label.

```python
plt.ylabel('Explained Variance Ratio')
```

This adds the y-axis label.

```python
plt.title('Scree Plot (Individual Variance)')
```

This adds the graph title.

```python
plt.grid()
```

This adds grid lines to the graph.

```python
plt.show()
```

This displays the graph.

This graph shows how much information each principal component contains separately.

## 9. Draw Scree Plot For Cumulative Variance

```python
plt.figure()
```

This creates another new empty graph figure.

```python
plt.plot(
    np.cumsum(explained_variance),
    marker='o'
)
```

This draws a cumulative variance graph.

`np.cumsum(explained_variance)` adds the explained variance values one by one.

Example:

1. First point means information from component 1.
2. Second point means information from component 1 plus component 2.
3. Third point means information from component 1 plus component 2 plus component 3.

```python
plt.xlabel('Number of Principal Components')
```

This adds the x-axis label.

```python
plt.ylabel('Cumulative Explained Variance')
```

This adds the y-axis label.

```python
plt.title('Scree Plot (Cumulative Variance)')
```

This adds the graph title.

```python
plt.grid()
```

This adds grid lines to the graph.

```python
plt.show()
```

This displays the cumulative variance graph.

This graph helps us decide how many principal components are enough.

## 10. Reduce Data To 2 Principal Components

```python
pca = PCA(n_components=2)
```

This creates a PCA object that keeps only 2 principal components.

The original dataset has 3 features. After this step, the data will have only 2 components.

This is called dimensionality reduction.

```python
pca_data = pca.fit_transform(scaled_data)
```

This applies PCA and converts the standardized data into 2 principal components.

The new 2D data is stored in `pca_data`.

## 11. Print The PCA Output

```python
print("\nData after PCA (2 Components):")
```

This prints the heading `Data after PCA (2 Components):`.

```python
print(pca_data)
```

This prints the new dataset after PCA.

Each row now has only 2 values instead of 3.

These 2 values are:

1. Principal Component 1
2. Principal Component 2

## 12. Draw 2D PCA Scatter Plot

```python
plt.figure()
```

This creates a new graph figure.

```python
plt.scatter(pca_data[:, 0], pca_data[:, 1])
```

This draws a scatter plot.

`pca_data[:, 0]` selects all rows from the first PCA column.

`pca_data[:, 1]` selects all rows from the second PCA column.

The scatter plot shows the data in 2D after PCA.

```python
plt.xlabel('Principal Component 1')
```

This adds the x-axis label.

```python
plt.ylabel('Principal Component 2')
```

This adds the y-axis label.

```python
plt.title('2D Visualization using PCA')
```

This adds the graph title.

```python
plt.grid()
```

This adds grid lines to the plot.

```python
plt.show()
```

This displays the final PCA scatter plot.

## Simple Summary

The notebook does the following:

1. Imports required libraries.
2. Creates a small dataset with 3 features.
3. Standardizes the dataset.
4. Applies PCA to understand variance.
5. Draws scree plots.
6. Reduces the dataset from 3 features to 2 principal components.
7. Draws a 2D scatter plot of the reduced data.

## Important Exam Points

- PCA means Principal Component Analysis.
- PCA is used for dimensionality reduction.
- Standardization is done before PCA because features may have different scales.
- Explained variance ratio tells how much information each principal component keeps.
- Scree plots help decide the number of principal components.
- `PCA(n_components=2)` converts the dataset into 2 principal components.
