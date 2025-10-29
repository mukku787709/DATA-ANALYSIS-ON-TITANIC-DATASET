import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(file_path='Titanic-Dataset.csv'):
    """
    Load the Titanic dataset, handle missing values, encode categorical variables,
    and split into train and test sets.
    """
    # Load data
    df = pd.read_csv(file_path)

    # Handle missing values
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)

    # Drop unnecessary columns
    df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

    # Encode categorical variables
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex'])
    df['Embarked'] = le.fit_transform(df['Embarked'])

    # Split into features and target
    X = df.drop('Survived', axis=1)
    y = df['Survived']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test, df

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, df = load_and_preprocess_data()
    print("Data loaded and preprocessed successfully.")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
