import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from data_loader import load_and_preprocess_data

def perform_eda():
    """
    Perform exploratory data analysis and generate visualizations.
    """
    X_train, X_test, y_train, y_test, df = load_and_preprocess_data()

    # Add Survived back to df for EDA
    df_eda = pd.concat([X_train, y_train], axis=1)

    # Set up the matplotlib figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Histogram of Age
    sns.histplot(data=df_eda, x='Age', hue='Survived', ax=axes[0, 0])
    axes[0, 0].set_title('Age Distribution by Survival')

    # Bar plot of Pclass
    sns.barplot(data=df_eda, x='Pclass', y='Survived', ax=axes[0, 1])
    axes[0, 1].set_title('Survival Rate by Passenger Class')

    # Bar plot of Sex
    sns.barplot(data=df_eda, x='Sex', y='Survived', ax=axes[0, 2])
    axes[0, 2].set_title('Survival Rate by Sex')

    # Histogram of Fare
    sns.histplot(data=df_eda, x='Fare', hue='Survived', ax=axes[1, 0])
    axes[1, 0].set_title('Fare Distribution by Survival')

    # Bar plot of Embarked
    sns.barplot(data=df_eda, x='Embarked', y='Survived', ax=axes[1, 1])
    axes[1, 1].set_title('Survival Rate by Embarkation Port')

    # Correlation heatmap
    corr = df_eda.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=axes[1, 2])
    axes[1, 2].set_title('Correlation Heatmap')

    plt.tight_layout()
    plt.savefig('eda_visualizations.png')
    plt.show()

    # Print summary statistics
    print("Summary Statistics:")
    print(df_eda.describe())

    print("\nSurvival Rate by Gender:")
    print(df_eda.groupby('Sex')['Survived'].mean())

    print("\nSurvival Rate by Class:")
    print(df_eda.groupby('Pclass')['Survived'].mean())

if __name__ == "__main__":
    perform_eda()
