import pickle


def dataloader(l):#trainingset; 1-852 are nueutral, 969-2059 are pathogenic; pathogenic starts at 841; 0-841 neutral(841), 841-end pathogenic(1069)
    labeldir = './label.pkl'
    keydir = './key.pkl'
         
   
    with open (keydir, 'rb') as fp:
            train_keys = pickle.load(fp)
    with open (labeldir, 'rb') as fp:
            labels = pickle.load(fp) # batch 32;
    trainstartn = l
    trainstopn = l+5 
    trainstartp = l+841
    trainstopp = trainstartp+5

    teststartn = trainstopn
    teststopn = trainstopn+2
    teststartp = trainstopp
    teststopp = trainstopp+2

    traindatakeys = train_keys[trainstartn:trainstopn] + train_keys[trainstartp:trainstopp]
    traindatalabels = labels[trainstartn:trainstopn] + labels[trainstartp:trainstopp]

    testdatakeys = train_keys[teststartn:teststopn] + train_keys[teststartp:teststopp]
    testdatalabels = labels[teststartn:teststopn] + labels[teststartp:teststopp]
    
    
   
    return traindatakeys,testdatakeys,traindatalabels,testdatalabels




def dataloadernew():
    labeldirp = './trainlabelpathogenic.pkl'
    keydirp = './trainkeypathogenic.pkl'
         
   
    with open (keydirp, 'rb') as fp:
            train_keysp = pickle.load(fp)
    with open (labeldirp, 'rb') as fp:
            labelsp = pickle.load(fp) # batch 32;


    labeldirn = './trainlabelneutral.pkl'
    keydirn = './trainkeyneutral.pkl'
         
   
    with open (keydirn, 'rb') as fp:
            train_keysn = pickle.load(fp)
    with open (labeldirn, 'rb') as fp:
            labelsn = pickle.load(fp) # batch 32;        
    """trainstart = l
    trainstop = l+5
    teststart = trainstop
    teststop = teststart+2
    

    traindatakeys = train_keysp[trainstart:trainstop] + train_keysn[trainstart:trainstop]
    traindatalabels = labelsp[trainstart:trainstop] + labelsn[trainstart:trainstop]

    testdatakeys = train_keysp[teststart:teststop] + train_keysn[teststart:teststop]
    testdatalabels = labelsp[teststart:teststop] + labelsn[teststart:teststop]"""

    traindatakeys = train_keysp[0:100] + train_keysn[0:100] + train_keysp[150:300] + train_keysn[200:300]+train_keysp[50:200] + train_keysn[300:500]
    traindatalabels = labelsp[0:100] + labelsn[0:100] +labelsp[150:300] + labelsn[200:300]+labelsp[50:200] + labelsn[300:500]

    testdatakeys = train_keysp[100:150] + train_keysn[100:200]+train_keysp[700:750] 
    testdatalabels = labelsp[100:150] + labelsn[100:200] +labelsp[700:750]

    testdkeys = train_keysp[300:700]# + train_keysn[500:900]
    print(len(testdkeys))



    

    """traindatakeys = train_keysp[0:5] + train_keysn[0:5] + train_keysp[150:155] + train_keysn[200:205]
    traindatalabels = labelsp[0:5] + labelsn[0:5] +labelsp[150:155] + labelsn[200:205]

    testdatakeys = train_keysp[100:105] + train_keysn[100:105]
    testdatalabels = labelsp[100:105] + labelsn[100:105] 
    
    
    print(len(labelsp[500:575]))
    print(len(labelsn[100:200]))
    print(len(labelsp[100:200]))
    print(len(labelsn[500:575]))"""
    #print(len(labelsp))
   
    #return traindatakeys,testdatakeys,traindatalabels,testdatalabels
    print(len(traindatakeys),len(testdatakeys),len(traindatalabels),len(testdatalabels))
    return traindatakeys,testdatakeys,traindatalabels,testdatalabels
dataloadernew()

def getnextbatch(u):

    u = u*10
    
    return(dataloadernew(u))
    
   

