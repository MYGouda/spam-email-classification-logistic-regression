import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score, precision_score, recall_score,f1_score,classification_report, RocCurveDisplay
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

#Load Dataset
df=pd.read_csv('Spam_detector/spambase.csv')
print(df.info())
X=df.drop(columns='spam')
y=df['spam']

#Checking imbalance 
print(f"Data check for imbalance \n {y.value_counts()}")

#Splitting Data
X_train,X_test, y_train, y_test= train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

#Scaling features
scaler= StandardScaler()

X_train= scaler.fit_transform(X_train)
X_test= scaler.transform(X_test)

#Train model
lr= LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train,y_train)

#Prediction
y_pred= lr.predict(X_test)

#printing scoring
print(f"Accuracy score: {accuracy_score(y_test,y_pred):.4f}")
print(f'Precision Score: {precision_score(y_test,y_pred):.4f}')
print(f'Recall Score: {recall_score(y_test,y_pred):.4f}')
print(f'F1_score: {f1_score(y_test,y_pred):.4f}')
print(f'Classification Report \n {classification_report(y_test,y_pred)}')

#Plotting confusion matrix 
cm=confusion_matrix(y_test,y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not spam','Spam'], yticklabels=['Not spam','Spam'])
plt.title('Spam Detection Confusion matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('Spam Detection Confusion matrix.png')
plt.show()

RocCurveDisplay.from_estimator(lr,X_test,y_test)
plt.savefig('Spam Detection ROC-AUC.png')

plt.show()
