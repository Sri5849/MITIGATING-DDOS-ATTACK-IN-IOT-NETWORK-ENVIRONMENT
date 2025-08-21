from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import seaborn as sns
import webbrowser
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle
from xgboost import XGBClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

global filename
global X,Y
global dataset
global main
global text
global accuracy, precision, recall, fscore
global X_train, X_test, y_train, y_test
global classifier
global label_encoder, labels, columns, types, pca

main = tkinter.Tk()
main.title("Mitigating DDOS Attack In IOT Network Environment")
main.geometry("1300x1200")

def getLabel(name):
    label = -1
    for i in range(len(labels)):
        if name == labels[i]:
            label = i
            break
    return label

def uploadDataset():
    global filename, dataset, labels
    text.delete('1.0', END)
    filename = filedialog.askdirectory(initialdir=".")
    text.insert(END,filename+" loaded\n\n")
    df1 = pd.read_csv(filename+"/DrDOS_DNS.csv")
    df2 = pd.read_csv(filename+"/DrDOS_LDAP.csv")
    df3 = pd.read_csv(filename+"/DrDOS_MSSQL.csv")
    df4 = pd.read_csv(filename+"/DrDOS_NTP.csv")
    df5 = pd.read_csv(filename+"/DrDOS_NetBIOS.csv")
    df6 = pd.read_csv(filename+"/DrDOS_SNMP.csv")
    df7 = pd.read_csv(filename+"/DrDOS_SSDP.csv")
    df8 = pd.read_csv(filename+"/DrDOS_UDP.csv")
    df9 = pd.read_csv(filename+"/Syn.csv")
    df10 = pd.read_csv(filename+"/UDP_LAG.csv")
    dataset = [df1, df2, df3, df4, df5, df6, df7, df8, df9, df10]
    dataset = pd.concat(dataset)
    labels = np.unique(dataset['Label']).tolist()
    text.insert(END,str(dataset.head()))
    text.update_idletasks()
    attack = dataset.groupby('Label').size()
    attack.plot(kind="bar")
    plt.xlabel('DDOS Attacks')
    plt.ylabel('Number of Records')
    plt.title('Different Attacks found in dataset')
    plt.show()

def preprocessDataset():
    global dataset, label_encoder, X, Y, columns, types, pca
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    label_encoder = []
    columns = dataset.columns
    types = dataset.dtypes.values
    for i in range(len(types)):
        name = types[i]
        if name == 'object' and columns[i] != 'Label':
            le = LabelEncoder()
            dataset[columns[i]] = pd.Series(le.fit_transform(dataset[columns[i]].astype(str)))
            label_encoder.append(le)
    dataset.fillna(0, inplace = True)
    Y = dataset['Label'].ravel()
    temp = [getLabel(label) for label in Y]
    Y = np.asarray(temp)
    dataset = dataset.values
    X = dataset[:,0:dataset.shape[1]-1]
    X = normalize(X)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    text.insert(END,"Dataset after features processing & normalization\n\n")
    text.insert(END,str(X)+"\n\n")
    text.insert(END,"Total records found in dataset : "+str(X.shape[0])+"\n")
    text.insert(END,"Total features found in dataset: "+str(X.shape[1])+"\n\n")
    pca = PCA(n_components = 50)
    X = pca.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END,"Dataset Train and Test Split\n\n")
    text.insert(END,"80% dataset records used to train ML algorithms : "+str(X_train.shape[0])+"\n")
    text.insert(END,"20% dataset records used to train ML algorithms : "+str(X_test.shape[0])+"\n")

def calculateMetrics(algorithm, predict, y_test):
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FScore    : "+str(f)+"\n\n")
    text.update_idletasks()
    conf_matrix = confusion_matrix(y_test, predict) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis", fmt ="g")
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()

def runRandomForest():
    global classifier, accuracy, precision, recall, fscore
    accuracy = []
    precision = []
    recall = []
    fscore = []
    if os.path.exists('model/rf.txt'):
        with open('model/rf.txt', 'rb') as file:
            rf = pickle.load(file)
    else:
        rf = RandomForestClassifier()
        rf.fit(X_train, y_train)
        with open('model/rf.txt', 'wb') as file:
            pickle.dump(rf, file)
    predict = rf.predict(X_test)
    classifier = rf
    calculateMetrics("Random Forest", predict, y_test)

def runXGBoost():
    if os.path.exists('model/xgb.txt'):
        with open('model/xgb.txt', 'rb') as file:
            xgb_cls = pickle.load(file)
    else:
        xgb_cls = XGBClassifier()
        xgb_cls.fit(X_train, y_train)
        with open('model/xgb.txt', 'wb') as file:
            pickle.dump(xgb_cls, file)
    predict = xgb_cls.predict(X_test)
    calculateMetrics("XGBoost", predict, y_test)

def runAdaBoost():
    if os.path.exists('model/adb.txt'):
        with open('model/adb.txt', 'rb') as file:
            adb_cls = pickle.load(file)
    else:
        adb_cls = AdaBoostClassifier()
        adb_cls.fit(X_train, y_train)
        with open('model/adb.txt', 'wb') as file:
            pickle.dump(adb_cls, file)
    predict = adb_cls.predict(X_test)
    calculateMetrics("AdaBoost", predict, y_test)

def predict():
    global label_encoder, labels, columns, types, pca
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="testData")
    testData = pd.read_csv(filename)
    count = 0
    for i in range(len(types)-1):
        name = types[i]
        if name == 'object':
            if columns[i] == 'Flow Bytes/s':
                testData[columns[i]] = pd.Series(label_encoder[count].fit_transform(testData[columns[i]].astype(str)))
            else:
                testData[columns[i]] = pd.Series(label_encoder[count].transform(testData[columns[i]].astype(str)))
            count += 1
    testData.fillna(0, inplace = True)
    testData = testData.values
    testData = normalize(testData)
    testData = pca.transform(testData)
    predict = classifier.predict(testData)
    for i in range(len(predict)):
        text.insert(END,"Test DATA : "+str(testData[i])+" ===> PREDICTED AS "+labels[predict[i]]+"\n\n")

def graph():
    output = "<html><body><table align=center border=1><tr><th>Algorithm Name</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>FSCORE</th></tr>"
    output += "<tr><td>Random Forest Algorithm</td><td>"+str(accuracy[0])+"</td><td>"+str(precision[0])+"</td><td>"+str(recall[0])+"</td><td>"+str(fscore[0])+"</td></tr>"
    output += "<tr><td>XGBoost Algorithm</td><td>"+str(accuracy[1])+"</td><td>"+str(precision[1])+"</td><td>"+str(recall[1])+"</td><td>"+str(fscore[1])+"</td></tr>"
    output += "<tr><td>AdaBoost Algorithm</td><td>"+str(accuracy[2])+"</td><td>"+str(precision[2])+"</td><td>"+str(recall[2])+"</td><td>"+str(fscore[2])+"</td></tr>"
    output += "</table></body></html>"
    f = open("table.html", "w")
    f.write(output)
    f.close()
    webbrowser.open("table.html", new=2)

    df = pd.DataFrame([
        ['Random Forest','Precision',precision[0]],['Random Forest','Recall',recall[0]],['Random Forest','F1 Score',fscore[0]],['Random Forest','Accuracy',accuracy[0]],
        ['XGBoost','Precision',precision[1]],['XGBoost','Recall',recall[1]],['XGBoost','F1 Score',fscore[1]],['XGBoost','Accuracy',accuracy[1]],
        ['AdaBoost','Precision',precision[2]],['AdaBoost','Recall',recall[2]],['AdaBoost','F1 Score',fscore[2]],['AdaBoost','Accuracy',accuracy[2]]
    ], columns=['Algorithms','Performance Output','Value'])

    df.pivot("Algorithms", "Performance Output", "Value").plot(kind='bar')
    plt.title("Performance Comparison of Algorithms")
    plt.ylabel("Metric Value")
    plt.show()

# GUI Design
font = ('times', 16, 'bold')
title = Label(main, text='Mitigating DDOS Attack In IOT Network Environment')
title.config(bg='greenyellow', fg='dodger blue', font=font, height=3, width=120)
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)

font1 = ('times', 13, 'bold')
Button(main, text="Upload DDOS Dataset", command=uploadDataset).place(x=50,y=550)
Button(main, text="Preprocess Dataset", command=preprocessDataset).place(x=330,y=550)
Button(main, text="Run Random Forest Algorithm", command=runRandomForest).place(x=50,y=600)
Button(main, text="Run XGBoost Algorithm", command=runXGBoost).place(x=330,y=600)
Button(main, text="Run AdaBoost Algorithm", command=runAdaBoost).place(x=630,y=600)
Button(main, text="Comparison Graph", command=graph).place(x=50,y=650)
Button(main, text="Predict Attack from Test Data", command=predict).place(x=330,y=650)

main.config(bg='LightSkyBlue')
main.mainloop()
