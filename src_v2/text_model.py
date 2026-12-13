"""Sparse candidate text plus numerical OOF evidence in one linear model."""
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
class TextModel:
 def __init__(self):
  self.scaler=StandardScaler(with_mean=False);self.char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=50000,sublinear_tf=True,dtype=np.float32);self.word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True,dtype=np.float32);self.model=LogisticRegression(C=1,solver='liblinear',max_iter=300,random_state=42)
 def transform(self,X,text,fit=False):
  return hstack([csr_matrix(self.scaler.fit_transform(X)if fit else self.scaler.transform(X)),self.char.fit_transform(text)if fit else self.char.transform(text),self.word.fit_transform(text)if fit else self.word.transform(text)],format='csr')
 def fit(self,X,y,text,sample_weight):self.model.fit(self.transform(X,text,True),y,sample_weight=sample_weight);return self
 def predict_proba(self,X,text):return self.model.predict_proba(self.transform(X,text))

class TextMix(TextModel):
 def fit(self,X,y,text,sample_weight):
  from sklearn.ensemble import HistGradientBoostingClassifier
  super().fit(X,y,text,sample_weight);self.tree=HistGradientBoostingClassifier(max_iter=150,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=5,early_stopping=False,random_state=42);self.tree.fit(X,y,sample_weight=sample_weight);return self
 def predict_proba(self,X,text):return .5*super().predict_proba(X,text)+.5*self.tree.predict_proba(X)
