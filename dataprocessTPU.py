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




def dataloadernew(l):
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
    trainstart = l
    trainstop = l+5
    teststart = trainstop
    teststop = teststart+2
    

    traindatakeys = train_keysp[trainstart:trainstop] + train_keysn[trainstart:trainstop]
    traindatalabels = labelsp[trainstart:trainstop] + labelsn[trainstart:trainstop]

    testdatakeys = train_keysp[teststart:teststop] + train_keysn[teststart:teststop]
    testdatalabels = labelsp[teststart:teststop] + labelsn[teststart:teststop]
    
    
   
    return traindatakeys,testdatakeys,traindatalabels,testdatalabels


def getnextbatch(u):

    u = u*10
    
    return(dataloadernew(u))
    
   

