import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# # Load dataset
# url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
# df = pd.read_csv(url)

# # Display first 5 rows
# print(df.head())

# # Dataset Info
# print("\n--- Data Info ---")
# df.info()

# # Summary Statistics
# print("\n--- Statistical Summary ---")
# print(df.describe())

# # Average Age
# print(f"\nAverage Age: {df['Age'].mean():.2f}")

# # Show only survived passengers
# print("\n--- Passengers Who Survived ---")
# print(df[df['Survived'] == 1])

# # Group by gender and show survival rate
# print("\n--- Survival Rate by Sex ---")
# print(df.groupby('Sex')['Survived'].mean())

# # Countplot: Survival by Gender
# sns.countplot(data=df, x="Survived", hue="Sex")

# # Histogram of Ages
# plt.figure()  # Start a new figure to separate plots
# plt.hist(df['Age'].dropna(), bins=20, edgecolor='black')
# plt.title("Age Distribution")
# plt.xlabel("Age")
# plt.ylabel("Count")

# # Show all plots
# plt.show()

# # Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# # Show how many missing values in each column
# print("\n--- Missing Values ---")
# print(df.isnull().sum())

# # Fill missing Age with median
# df['Age'] = df['Age'].fillna(df['Age'].median())

# # Fill missing Embarked with mode
# df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# # Drop Cabin column (too sparse)
# df = df.drop(columns=["Cabin"])

# # Check again
# print("\n--- Missing After Cleanup ---")
# print(df.isnull().sum())

# # Survival rate by gender
# print("\n--- Survival Rate by Gender ---")
# print(df.groupby('Sex')['Survived'].mean())

# # Average fare by passenger class
# print("\n--- Average Fare by Class ---")
# print(df.groupby('Pclass')['Fare'].mean())

# # Pivot table: Survival by class and gender
# print("\n--- Survival by Class & Gender ---")
# pivot = df.pivot_table(values='Survived', index='Pclass', columns='Sex', aggfunc='mean')
# print(pivot)

# sns.heatmap(pivot, annot=True, cmap='coolwarm')
# plt.title("Survival Rate by Class & Gender")
# plt.show()

#Create Age Groups: Use pd.cut() to bin ages into groups
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                        labels=['Child', 'Teen', 'YoungAdult', 'Adult', 'Senior'])

#Group By Age Group and Gender: Find survival rates
print("\n--- Survival by Age Group & Sex ---")
grouped = df.groupby(['AgeGroup', 'Sex'], observed=True)['Survived'].mean()
print(grouped)

#Use a bar plot to show these survival rates
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='AgeGroup', y='Survived', hue='Sex')
plt.title("Survival Rate by Age Group and Gender")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)
plt.show()

#Find the group with the highest survival rate
best_group = grouped.idxmax()
best_rate = grouped.max()
print(f"\n🔍 Best Survival Group: {best_group} with survival rate of {best_rate:.2f}")
