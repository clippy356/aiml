import numpy as np
import pandas as pd
data=pd.read_csv("trainingdata.csv")
print(data)
concepts=np.array(data.iloc[:,0:-1])
target=np.array(data.iloc[:,-1])
def learn(concepts,target):
    specific_h=concepts[0].copy()
    print("S:",specific_h)
    general_h=[["?" for i in range(len(specific_h))]for i in range(len(specific_h))]
    print("G:",general_h)
    for i,h in enumerate(concepts):
        print("instance:",i+1,"is",h)
        if target[i]=="Yes":
            for x in range(len(specific_h)):
                if h[x]!=specific_h[x]:
                    specific_h[x]="?"
                    general_h[x][x]="?"
        if target[i]=="No":
            print("\n negative")
            for x in range(len(specific_h)):
                if h[x]!=specific_h[x]:
                    general_h[x][x]=specific_h[x]
                else:
                    general_h[x][x]="?"
        print("\n S after:",i+1,"instance is",specific_h)
        print("\n G after:",i+1,"instance is",general_h)
    indices=[i for i,val in enumerate(general_h) if val==["?"]*len(specific_h)]
    for i in indices:
        general_h.remove(["?"]*len(specific_h))

    return specific_h,general_h
s_final,g_final=learn(concepts,target)
print("\n final S:",s_final)
print("\n final G:",g_final)
        
                
            
                