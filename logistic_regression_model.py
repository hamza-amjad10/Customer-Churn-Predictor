import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,StandardScaler,OneHotEncoder,LabelEncoder,OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix


# first load dataset

df=pd.read_csv("7 churn.csv")


pd.set_option('display.max_columns',None)


# remove unwanted column
df.drop('customerID',axis=1,inplace=True)

# print(df["Churn"].value_counts())


# df.info()


# in info we see obje type TotalCharges column convert into float
df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')   

# now check any nan value is null exit in TotalCharges column
# print(df['TotalCharges'].isnull().sum()) # so we get 11 null values in it 

# so I think we need to fil these null values to 0 beacuse if we see tenure column these 11 
# null values are of 0 tenure means new cutomer

df["TotalCharges"] =df["TotalCharges"].fillna(0)

# print(df['TotalCharges'].isnull().sum())


# now do train test split

X=df.drop("Churn",axis=1)
Y=df["Churn"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)



# now do scaling and encoding on features first do scaling on numerical columns are MonthlyCharges,TotalCharges,tenure

scaler=StandardScaler()
numeric_cols=["MonthlyCharges","TotalCharges","tenure"]
X_train[numeric_cols]=scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols]=scaler.transform(X_test[numeric_cols])


# now do label encoding on categorical  columns are gender,Partner,Dependents,PhoneService,OnlineSecurity,
# OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,PaperlessBilling,Churn


encoder_label=LabelEncoder()

columns_label=['gender',"Partner","Dependents","PhoneService","OnlineSecurity","OnlineBackup",
               'DeviceProtection',"TechSupport","StreamingTV","StreamingMovies","PaperlessBilling"]

for col in columns_label:
    X_train.loc[:,col]=encoder_label.fit_transform(X_train[col])
    X_test.loc[:,col]=encoder_label.transform(X_test[col])


le_target=LabelEncoder()
Y_train_encode=le_target.fit_transform(Y_train)
Y_test_encode=le_target.transform(Y_test)


# now do onehot encoding on categorical columns are MultipleLines,InternetService,PaymentMethod

ohe=OneHotEncoder(sparse_output=False,drop="first",dtype=float)

X_train_ohe=ohe.fit_transform(X_train[["MultipleLines","InternetService","PaymentMethod"]])
X_test_ohe=ohe.transform(X_test[["MultipleLines","InternetService","PaymentMethod"]])
    
    
    
X_train_final=np.hstack([X_train[numeric_cols],X_train[columns_label],X_train_ohe])
X_test_final=np.hstack([X_test[numeric_cols],X_test[columns_label],X_test_ohe])



logistic_model=LogisticRegression()

# train the model
logistic_model = LogisticRegression(class_weight='balanced', max_iter=1000)
logistic_model.fit(X_train_final,Y_train_encode)

# now make prediction
y_pred=logistic_model.predict(X_test_final)

print(y_pred)



print("accuracy score: ",accuracy_score(Y_test_encode,y_pred))
print("classification report is: ",classification_report(Y_test_encode,y_pred))
print("confusion matric is: ",confusion_matrix(Y_test_encode,y_pred))

# print(df.head().T)
# # print(df.head(10))


joblib.dump(logistic_model,"logistic_model_churn.pkl")
joblib.dump(scaler,"scaler_churn.pkl")
joblib.dump(encoder_label,"lablel_encoder_churn.pkl")
joblib.dump(ohe,"ohe_churn.pkl")
joblib.dump(le_target,"target_le_churn.pkl")

