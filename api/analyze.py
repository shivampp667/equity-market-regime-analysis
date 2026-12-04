from http.server import BaseHTTPRequestHandler
import json,io
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score
FEATURES=['Daily_Return','Volatility_20','MA20','MA50','Volume']
def analyze(d):
 df=pd.read_csv(io.StringIO(d['csv'])); df=df[['Date','Close']+FEATURES].dropna(); df['Date']=pd.to_datetime(df.Date).dt.strftime('%Y-%m-%d'); df=df.sort_values('Date')
 if not 10<=len(df)<=3000 or df.Date.duplicated().any(): raise ValueError('Use 10–3000 unique dated rows')
 X=StandardScaler().fit_transform(df[FEATURES]); pca=PCA(n_components=2); coords=pca.fit_transform(X)
 method=d.get('method','kmeans'); labels=(AgglomerativeClustering(n_clusters=3) if method=='hierarchical' else KMeans(n_clusters=3,random_state=42,n_init=10)).fit_predict(X)
 order=sorted(set(labels),key=lambda k:df.Daily_Return.to_numpy()[labels==k].mean()); names=dict(zip(order,['Bearish-like','Sideways-like','Bullish-like']))
 return {'silhouette':float(silhouette_score(X,labels)),'variance':float(sum(pca.explained_variance_ratio_)),'rows':[{'date':date,'close':float(close),'regime':names[k],'x':float(x),'y':float(y)} for date,close,k,(x,y) in zip(df.Date,df.Close,labels,coords)]}
class handler(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   n=int(self.headers.get('Content-Length',0)); assert 0<n<2000000
   out=analyze(json.loads(self.rfile.read(n))); status=200
  except Exception as e: out={'error':str(e) or 'Invalid request'}; status=400
  self.send_response(status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps(out).encode())
